"""读取附件，清理孤立错误，重建吹氧和排烟的六条连续曲线。"""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression


SAMPLE_INTERVAL_S = 0.5
ATTACHMENT_PATTERN = re.compile(r"Attachment (\d+)\. Heat No\. ([^.]+)\.xlsb")
SPECIES = ("CO₂", "CO")


@dataclass(frozen=True)
class Heat:
    number: int
    name: str
    time: np.ndarray
    oxygen: np.ndarray
    gases: np.ndarray


@dataclass(frozen=True)
class DataNote:
    series: str
    start: int
    end: int
    old_value: float
    new_value: float | None
    note: str


@dataclass(frozen=True)
class Curves:
    heat: Heat
    oxygen_total: PchipInterpolator
    oxygen_rate: PPoly
    gas_rates: tuple[PchipInterpolator, PchipInterpolator]
    gas_integrals: tuple[PPoly, PPoly]
    informative: tuple[bool, bool]
    notes: tuple[DataNote, ...]

    def samples(self, time: np.ndarray) -> np.ndarray:
        """列顺序是时间、耗氧累计、氧枪流量、两种排烟流量、两种排烟累计。"""
        return np.column_stack((
            time, self.oxygen_total(time), self.oxygen_rate(time),
            *[curve(time) for curve in self.gas_rates],
            *[curve(time) - curve(0.0) for curve in self.gas_integrals],
        ))


def read_heats(data_dir: Path) -> list[Heat]:
    """从表尾取耗氧、CO₂ 和 CO。附件 2 的耗氧列名为 YQXH。"""
    from python_calamine import CalamineWorkbook

    tables = sorted(
        (int(match[1]), match[2], path)
        for path in data_dir.glob("*.xlsb")
        if (match := ATTACHMENT_PATTERN.fullmatch(path.name))
    )
    if [number for number, _, _ in tables] != list(range(1, 11)):
        raise ValueError(f"在 {data_dir} 中需要各有一份编号为 1 至 10 的附件")

    heats = []
    for number, name, path in tables:
        with CalamineWorkbook.from_path(path) as book:
            rows = book.get_sheet_by_index(0).to_python(skip_empty_area=False)
        values = np.array([(row[0], *row[-3:]) for row in rows[1:]], dtype=float)
        del rows
        seq, oxygen, co2, co = values.T
        if len(seq) < 30 or not np.all(np.diff(seq) == 1):
            raise ValueError(f"{path.name} 的采样序号需连续")
        if not np.isfinite(values).all() or (values[:, 1:] < 0).any():
            raise ValueError(f"{path.name} 有空值、非数值或负读数，需先核查原表")
        heats.append(Heat(number, name, (seq - seq[0]) * SAMPLE_INTERVAL_S, oxygen, np.stack((co2, co))))
    return heats


def runs(values: np.ndarray) -> list[tuple[int, int]]:
    """把相邻且相同的读数组成一组，右边界不含在内。"""
    bounds = np.r_[0, np.flatnonzero(np.diff(values) != 0) + 1, len(values)]
    return list(zip(bounds[:-1], bounds[1:]))


def clean_oxygen(values: np.ndarray) -> tuple[np.ndarray, list[DataNote]]:
    corrected = values.copy()
    notes = []
    for start, end in runs(values)[1:-1]:
        left, value, right = values[start - 1], values[start], values[end]
        # 孤立读数在两端正常水平的区间之外，且很快回到原来的累计方向。
        if end - start <= 3 and left <= right and (value < left - 0.1 or value > right + 0.1):
            fix = np.linspace(left, right, end - start + 2)[1:-1]
            corrected[start:end] = fix
            notes.append(DataNote("累计耗氧量", start, end - 1, value, float(fix.mean()), "修补短时跳出后回归的读数"))

    steps = np.diff(corrected)
    positive = steps[steps > 0]
    if len(positive):
        large = max(15.0, 4 * float(np.median(positive)))
        for index in np.flatnonzero(steps > large) + 1:
            notes.append(DataNote(
                "累计耗氧量", int(index), int(index), float(values[index]), None,
                f"短时增加 {steps[index-1]:.2f} m³ 并持续，保留累计变化",
            ))
    return corrected, notes


def clean_gas(values: np.ndarray, species: str) -> tuple[np.ndarray, list[DataNote]]:
    """只修复短暂跳起又回落的孤立读数，持续转折和开头零值留在曲线上。"""
    corrected = values.copy()
    notes = []
    for start, end in runs(values)[1:-1]:
        if end - start > 3 or start < 5 or end + 5 > len(values):
            continue
        left, right = values[start - 1], values[end]
        center = values[start]
        deviation = min(abs(center - left), abs(center - right))
        if (center - left) * (center - right) <= 0 or abs(left - right) > 0.35 * deviation:
            continue
        nearby = np.r_[values[max(0, start - 10):start], values[end:end + 10]]
        median = float(np.median(nearby))
        typical = 1.4826 * float(np.median(np.abs(nearby - median)))
        if deviation > max(0.45, 0.12 * max(median, 1), 6 * typical):
            replacement = np.linspace(left, right, end - start + 2)[1:-1]
            corrected[start:end] = replacement
            notes.append(DataNote(species, start, end - 1, center, float(replacement.mean()), "修补跳出后迅速返回的短段"))
    return corrected, notes


def fit_oxygen(time: np.ndarray, cleaned: np.ndarray, anchor_s: float) -> PchipInterpolator:
    """每隔几秒取一个累计代表点，用保形插值保证累计曲线平滑递增。"""
    step = round(anchor_s / SAMPLE_INTERVAL_S)
    indices = np.r_[np.arange(0, len(time) - 1, step), len(time) - 1]
    # 取代表点之前先平滑累计读数。这样换一条采样起点不会把台阶差误认为流量跳变。
    # 两端以近 5 秒的平均变化延长辅助数据，避免端点在平滑时被当成停吹。
    sigma = 3.0 / SAMPLE_INTERVAL_S
    span = min(round(5.0 / SAMPLE_INTERVAL_S), len(time) - 1)
    padding = round(4 * sigma)
    start_rate = (cleaned[span] - cleaned[0]) / span
    end_rate = (cleaned[-1] - cleaned[-1 - span]) / span
    before = cleaned[0] - np.arange(padding, 0, -1) * start_rate
    after = cleaned[-1] + np.arange(1, padding + 1) * end_rate
    padded = np.r_[before, cleaned, after]
    values = gaussian_filter1d(padded, sigma)[indices + padding]
    # 两端保留累计读数。把少数可能颠倒的中间代表点调成递增。
    values[[0, -1]] = cleaned[[0, -1]]
    if values[-1] < values[0]:
        raise ValueError("累计耗氧终点低于起点")
    values = isotonic_regression(np.clip(values, values[0], values[-1])).x
    return PchipInterpolator(time[indices], values, extrapolate=False)


def reconstruct(heat: Heat, anchor_s: float = 5.0) -> Curves:
    cleaned, notes = clean_oxygen(heat.oxygen)
    oxygen = fit_oxygen(heat.time, cleaned, anchor_s)
    gases = []
    informative = []
    for index, species in enumerate(SPECIES):
        values, entries = clean_gas(heat.gases[index], species)
        notes.extend(entries)
        varies = bool(np.ptp(values) > 0)
        if not varies:
            notes.append(DataNote(species, 0, len(values) - 1, values[0], None, "全程常数，缺少可用于匹配的变化"))
        informative.append(varies)
        gases.append(PchipInterpolator(heat.time, values, extrapolate=False))
    return Curves(heat, oxygen, oxygen.derivative(), tuple(gases),
                  tuple(gas.antiderivative() for gas in gases), tuple(informative), tuple(notes))
