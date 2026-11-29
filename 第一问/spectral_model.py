"""读取单炉光谱、修补孤立异常点，构建连续曲面并做留点验证。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from python_calamine import CalamineWorkbook
from scipy.interpolate import RegularGridInterpolator


SAMPLE_INTERVAL_S = 0.5
POSSIBLE_SATURATION = 65535


@dataclass(frozen=True)
class HeatSpectrum:
    sequence: np.ndarray
    time_s: np.ndarray
    wavelength_nm: np.ndarray
    intensity: np.ndarray


@dataclass(frozen=True)
class SpikeRule:
    # 两个方向分别看前后各两个点。门槛随邻近读数和局部波动大小变化。
    minimum_prominence: float = 150.0
    nearest_neighbor_fraction: float = 0.35
    local_median_fraction: float = 0.45
    robust_scale_factor: float = 6.0


@dataclass(frozen=True)
class CleanSpectrum:
    intensity: np.ndarray
    repaired: np.ndarray
    possible_saturation: np.ndarray


@dataclass(frozen=True)
class HoldoutErrors:
    count: int
    mae: float
    rmse: float
    normalized_mae_pct: float


def read_spectrum(path: Path) -> HeatSpectrum:
    """按实测列头读取波长。首列是序号，末三列是耗氧和烟气。"""
    with CalamineWorkbook.from_path(path) as workbook:
        rows = workbook.get_sheet_by_index(0).to_python(skip_empty_area=False)

    try:
        wavelength = np.asarray(rows[0][1:-3], dtype=np.float64)
        sequence = np.asarray([row[0] for row in rows[1:]], dtype=np.float64)
        intensity = np.asarray([row[1:-3] for row in rows[1:]], dtype=np.float64)
    except (IndexError, ValueError, TypeError) as exc:
        raise ValueError(f"{path.name} 的序号、波长或光强含有无法读取的值") from exc

    if len(sequence) < 5 or len(wavelength) < 5:
        raise ValueError(f"{path.name} 的时间或波长采样点太少")
    if not np.all(np.isfinite(sequence)) or not np.all(np.diff(sequence) == 1):
        raise ValueError(f"{path.name} 的采样序号不连续")
    if not np.all(np.isfinite(wavelength)) or not np.all(np.diff(wavelength) > 0):
        raise ValueError(f"{path.name} 的波长列头应按数值递增")
    if not np.all(np.isfinite(intensity)) or np.any(intensity < 0):
        raise ValueError(f"{path.name} 的光强存在空值、无穷值或负值")

    time_s = (sequence - sequence[0]) * SAMPLE_INTERVAL_S
    return HeatSpectrum(sequence, time_s, wavelength, intensity)


def _exceeds_local_threshold(
    center: np.ndarray,
    neighbors: np.ndarray,
    sign: np.ndarray,
    rule: SpikeRule,
) -> np.ndarray:
    """用附近的中位数估水平，用偏差的中位数估波动。"""
    baseline = np.median(neighbors, axis=1)
    mad = np.median(np.abs(neighbors - baseline[:, None]), axis=1)
    threshold = np.maximum.reduce((
        np.full_like(baseline, rule.minimum_prominence),
        rule.local_median_fraction * baseline,
        rule.robust_scale_factor * 1.4826 * mad,
    ))
    return (center - baseline) * sign > threshold


def clean_spikes(intensity: np.ndarray, rule: SpikeRule = SpikeRule()) -> CleanSpectrum:
    """筛出孤立尖刺，以有效的最近邻中位数修补。疑似到顶值单独标记。"""
    possible_saturation = intensity == POSSIBLE_SATURATION
    repaired = np.zeros_like(possible_saturation)
    clean = intensity.copy()

    # 初筛只看上下左右。必须同时高于四邻点，或同时低于四邻点。
    # 四周要能看到两个点，所以边界各两行、两列保留实测读数。
    center = intensity[2:-2, 2:-2]
    up = intensity[1:-3, 2:-2]
    down = intensity[3:-1, 2:-2]
    left = intensity[2:-2, 1:-3]
    right = intensity[2:-2, 3:-1]
    highest = np.maximum.reduce((up, down, left, right))
    lowest = np.minimum.reduce((up, down, left, right))
    high_margin = np.maximum(rule.minimum_prominence, rule.nearest_neighbor_fraction * highest)
    low_margin = np.maximum(rule.minimum_prominence, rule.nearest_neighbor_fraction * lowest)
    isolated_high = (center - highest) > high_margin
    isolated_low = (lowest - center) > low_margin
    interior_i, interior_j = np.nonzero(
        (isolated_high | isolated_low) & ~possible_saturation[2:-2, 2:-2]
    )
    rows = interior_i + 2
    cols = interior_j + 2

    # 复查两个方向的局部波动。饱和区附近的点留给人工对照。
    offsets = np.array([-2, -1, 1, 2])
    time_neighbors = intensity[rows[:, None] + offsets, cols[:, None]]
    wavelength_neighbors = intensity[rows[:, None], cols[:, None] + offsets]
    sign = np.where(isolated_high[interior_i, interior_j], 1, -1)
    checked = (
        _exceeds_local_threshold(intensity[rows, cols], time_neighbors, sign, rule)
        & _exceeds_local_threshold(intensity[rows, cols], wavelength_neighbors, sign, rule)
        & np.all(time_neighbors != POSSIBLE_SATURATION, axis=1)
        & np.all(wavelength_neighbors != POSSIBLE_SATURATION, axis=1)
    )
    rows, cols = rows[checked], cols[checked]

    # 同时修补，避免先修的值影响后修的结果。候选点不作为其他点的邻居。
    candidate = np.zeros_like(repaired)
    candidate[rows, cols] = True
    for i, j in zip(rows, cols):
        neighbor_rows = np.array([i - 1, i + 1, i, i])
        neighbor_cols = np.array([j, j, j - 1, j + 1])
        use = ~candidate[neighbor_rows, neighbor_cols]
        if np.count_nonzero(use) >= 2:
            clean[i, j] = np.median(intensity[neighbor_rows[use], neighbor_cols[use]])
            repaired[i, j] = True

    return CleanSpectrum(clean, repaired, possible_saturation)


def make_surface(
    time_s: np.ndarray,
    wavelength_nm: np.ndarray,
    intensity: np.ndarray,
) -> RegularGridInterpolator:
    """传入时间和波长即可查询光强。矩形内按两方向的实际距离加权。"""
    return RegularGridInterpolator(
        (time_s, wavelength_nm), intensity, method="linear", bounds_error=True,
    )


def validate_by_hiding_points(
    spectrum: HeatSpectrum,
    clean: CleanSpectrum,
    sample_count: int,
    seed: int,
) -> HoldoutErrors:
    """用附近四角的读数，补回被遮住的实测点。"""
    usable = ~(clean.repaired | clean.possible_saturation)
    # 目标用偶数行、偶数列的点，四角在奇数行、奇数列，永远不使用其他被遮住的点。
    # 四角和待预测点都要是未修过、未到顶的实测读数。
    allowed = (
        usable[1:-1, 1:-1]
        & usable[:-2, :-2] & usable[:-2, 2:]
        & usable[2:, :-2] & usable[2:, 2:]
    )
    rows, cols = np.nonzero(allowed[1::2, 1::2])
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(rows), size=min(sample_count, len(rows)), replace=False)
    if not len(selected):
        raise ValueError("没有可以用于留点验证的实测点")
    i = 2 * rows[selected] + 2
    j = 2 * cols[selected] + 2

    time = spectrum.time_s
    wavelength = spectrum.wavelength_nm
    values = spectrum.intensity
    time_weight = (time[i] - time[i - 1]) / (time[i + 1] - time[i - 1])
    wavelength_weight = (
        (wavelength[j] - wavelength[j - 1]) / (wavelength[j + 1] - wavelength[j - 1])
    )
    earlier = (1 - wavelength_weight) * values[i - 1, j - 1] + wavelength_weight * values[i - 1, j + 1]
    later = (1 - wavelength_weight) * values[i + 1, j - 1] + wavelength_weight * values[i + 1, j + 1]
    estimate = (1 - time_weight) * earlier + time_weight * later
    observed = values[i, j]
    residual = estimate - observed
    mae = float(np.mean(np.abs(residual)))
    observed_mean = float(np.mean(observed))
    normalized_mae = 100 * mae / observed_mean if observed_mean else float("nan")
    return HoldoutErrors(len(i), mae, float(np.sqrt(np.mean(residual**2))), normalized_mae)
