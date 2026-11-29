"""寻找可对齐的吹氧变化和烟气变化，按流量档整理时滞证据。"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from scipy.signal import find_peaks

from signals_q2 import Curves, SAMPLE_INTERVAL_S, SPECIES


FLOW_BINS = ((0.0, 4.0, "低档"), (4.0, 6.5, "中档"), (6.5, np.inf, "高档"))
LAG_LIMIT_S = 40.0
HALF_WINDOWS_S = (12.0, 16.0, 20.0)
MIN_SCORE = 0.70
MIN_DISTINCT_MARGIN = 0.06
WINDOW_AGREEMENT_S = 5.0
WIDE_LAG_LIMIT_S = 50.0


@dataclass(frozen=True)
class Match:
    heat: int
    species: str
    time: float
    flow_before: float
    flow_after: float
    flow: float
    group: str
    signed_best: float | None
    positive_best: float | None
    score: float | None
    margin: float | None
    lag: float | None
    replay_min: float | None
    replay_max: float | None
    wide_peak: float | None
    status: str


@dataclass
class DelayBin:
    species: str
    name: str
    label: str
    tested: int
    matched: int
    heats: int
    heat_ids: tuple[int, ...]
    nominal_flow: float | None
    median_lag: float | None
    lowest_lag: float | None
    highest_lag: float | None
    replay_min: float | None
    replay_max: float | None
    model_lag: float | None = None


def sample_steps(seconds: float) -> int:
    return round(seconds / SAMPLE_INTERVAL_S)


def label_bin(flow: float) -> str:
    return next(name for lo, hi, name in FLOW_BINS if lo <= flow < hi)


def change_signal(values: np.ndarray, smooth_s: float = 2.5, half_span_s: float = 2.0) -> np.ndarray:
    """左右用一样的窗口，取这一带是上升还是下降。处理过程不会整体搬动信号。"""
    filtered = gaussian_filter1d(values, smooth_s / SAMPLE_INTERVAL_S, mode="nearest")
    reach = sample_steps(half_span_s)
    padded = np.pad(filtered, (reach, reach), mode="edge")
    return padded[2 * reach:] - padded[:-2 * reach]


def flow_events(rate: np.ndarray) -> list[tuple[int, float, float]]:
    """只在窗口两边的流量水平明显不同处取候选点。"""
    steady_range = sample_steps(7)
    filtered = gaussian_filter1d(rate, 2.5 / SAMPLE_INTERVAL_S, mode="nearest")
    baseline = np.pad(filtered, (steady_range, steady_range), mode="edge")
    difference = baseline[2 * steady_range:] - baseline[:-2 * steady_range]
    peaks, _ = find_peaks(np.abs(difference), height=0.72, prominence=0.52, distance=sample_steps(28))
    edge = sample_steps(max(HALF_WINDOWS_S) + LAG_LIMIT_S)
    inner, outer = sample_steps(4), sample_steps(11)
    events = []
    for i in peaks:
        if not edge <= i < len(rate) - edge:
            continue
        before = float(np.median(filtered[i - outer:i - inner]))
        after = float(np.median(filtered[i + inner:i + outer]))
        if abs(after - before) >= 0.62:
            events.append((i, before, after))
    return events


@dataclass(frozen=True)
class Scan:
    lags: np.ndarray
    scores: np.ndarray
    signed_index: int | None
    positive_index: int | None
    margin: float | None


def lag_scan(
    input_change: np.ndarray, gas_change: np.ndarray, center: int, half_window_s: float,
    limit_s: float = LAG_LIMIT_S,
) -> Scan:
    """让同一个吹氧片段与前后错开多种时间的烟气片段比较。"""
    reach = sample_steps(half_window_s)
    shifts = np.arange(-sample_steps(limit_s), sample_steps(limit_s) + 1)
    lags = shifts * SAMPLE_INTERVAL_S
    window = np.arange(center - reach, center + reach + 1)
    x = input_change[window]
    y = gas_change[window + shifts[:, None]]
    x = x - x.mean()
    y = y - y.mean(axis=1, keepdims=True)
    sizes = np.linalg.norm(y, axis=1)
    denominator = sizes * np.linalg.norm(x)
    valid = (sizes / np.sqrt(window.size) >= 0.065) & (denominator > 0)
    scores = np.divide(y @ x, denominator, out=np.full(len(lags), np.nan), where=valid)
    if not valid.any():
        return Scan(lags, scores, None, None, None)
    signed = int(np.nanargmax(np.abs(scores)))
    positive = (lags >= SAMPLE_INTERVAL_S) & valid
    if not positive.any():
        return Scan(lags, scores, signed, None, None)
    best = int(np.nanargmax(np.where(positive, np.abs(scores), np.nan)))
    # 比较至少相差 7 秒的第二种解释，并保留零时滞作为对照。
    other = valid & ((np.abs(lags - lags[best]) >= 7.0) | (lags == 0))
    margin = float(abs(scores[best]) - np.max(np.abs(scores[other]))) if other.any() else None
    return Scan(lags, scores, signed, best, margin)


def assess(scan: Scan, limit_s: float = LAG_LIMIT_S) -> str:
    if scan.positive_index is None:
        return "烟气变化太弱"
    i = scan.positive_index
    value, lag = scan.scores[i], scan.lags[i]
    if abs(value) < MIN_SCORE:
        return "曲线变化相似度低"
    if lag < 1.5 or lag >= limit_s - 1:
        return "正时滞靠近搜索边界"
    if scan.margin is None or scan.margin < MIN_DISTINCT_MARGIN:
        return "零时滞、反向时间或其他秒数也能对齐"
    return "初步匹配"


def event_matches(curves: Curves) -> list[Match]:
    raw_time = curves.heat.time
    rate = curves.oxygen_rate(raw_time)
    events = flow_events(rate)
    x = change_signal(rate)
    matches = []
    for k, species in enumerate(SPECIES):
        if not curves.informative[k]:
            continue
        y = change_signal(curves.gas_rates[k](raw_time))
        for i, before, after in events:
            flow = (before + after) / 2
            scans = [lag_scan(x, y, i, width) for width in HALF_WINDOWS_S]
            primary = scans[1]
            signed = None if primary.signed_index is None else float(primary.lags[primary.signed_index])
            candidate = None
            score = None
            if primary.positive_index is not None:
                candidate = float(primary.lags[primary.positive_index])
                score = float(primary.scores[primary.positive_index])
            status = assess(primary)
            lag = low = high = wide_peak = None
            if status == "初步匹配":
                if all(assess(scan) == "初步匹配" for scan in scans):
                    widths = [float(scan.lags[scan.positive_index]) for scan in scans]
                    signs = [np.sign(scan.scores[scan.positive_index]) for scan in scans]
                    low, high = min(widths), max(widths)
                    if high - low <= WINDOW_AGREEMENT_S and all(sign == signs[0] for sign in signs):
                        lag = float(np.median(widths))
                status = "换窗口后匹配不稳定"
            if lag is not None:
                # 扩大平移范围，检查原来的最佳位置是否只是搜索范围太短。
                reach = sample_steps(WIDE_LAG_LIMIT_S + HALF_WINDOWS_S[1])
                if reach <= i < len(raw_time) - reach:
                    wide = lag_scan(x, y, i, HALF_WINDOWS_S[1], WIDE_LAG_LIMIT_S)
                    if wide.signed_index is not None:
                        wide_peak = float(wide.lags[wide.signed_index])
                    if (assess(wide, WIDE_LAG_LIMIT_S) == "初步匹配" and wide_peak is not None
                            and abs(wide_peak - lag) <= WINDOW_AGREEMENT_S
                            and np.sign(wide.scores[wide.positive_index]) == np.sign(score)):
                        status = "通过窗口和搜索范围核对"
                    else:
                        lag, status = None, "扩大平移范围后匹配不稳定"
                else:
                    lag, status = None, "记录范围不足以复核"
            matches.append(Match(
                curves.heat.number, species, float(raw_time[i]), before, after, flow, label_bin(flow),
                signed, candidate, score, primary.margin, lag, low, high, wide_peak, status,
            ))
    return matches


def summarize(matches: list[Match]) -> list[DelayBin]:
    """用炉内中位数再跨炉汇总，防止一炉的多次变化盖过其他附件。"""
    result = []
    for species in SPECIES:
        group_rows = []
        for lo, hi, name in FLOW_BINS:
            tested = [row for row in matches if row.species == species and row.group == name]
            selected = [row for row in tested if row.lag is not None]
            heat_ids = tuple(sorted({row.heat for row in selected}))
            per_heat = [float(np.median([row.lag for row in selected if row.heat == heat])) for heat in heat_ids]
            boundaries = f"<{hi:g}" if lo == 0 else (f"≥{lo:g}" if np.isinf(hi) else f"{lo:g} 至 <{hi:g}")
            group_rows.append(DelayBin(
                species, name, boundaries, len(tested), len(selected), len(per_heat), heat_ids,
                float(np.median([row.flow for row in selected])) if selected else None,
                float(np.median(per_heat)) if per_heat else None,
                min(per_heat) if per_heat else None,
                max(per_heat) if per_heat else None,
                min(row.replay_min for row in selected) if selected else None,
                max(row.replay_max for row in selected) if selected else None,
            ))
        # 单调试算揭示数据和题设是否一致。证据不足的试算值仍记在表中，
        # 但不把它当跨炉时滞，也不外推到没有匹配的流量档。
        observed = [row for row in group_rows if row.median_lag is not None]
        if len(observed) >= 2:
            decreasing = isotonic_regression(
                [row.median_lag for row in observed], weights=[row.heats for row in observed], increasing=False,
            ).x
            for row, value in zip(observed, decreasing):
                row.model_lag = float(value)
        result.extend(group_rows)
    return result
