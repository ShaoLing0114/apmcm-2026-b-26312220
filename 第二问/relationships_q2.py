"""用耗氧量作横坐标，比较排放水平和多吹一段氧气后的增量。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from delay_q2 import Match
from signals_q2 import Curves, SPECIES


VOLUME_STEP_M3 = 500
ALIGNED_HALF_WIDTH_S = 8


@dataclass(frozen=True)
class VolumeBand:
    heat: int
    start: int
    stop: int
    time_start: float
    time_stop: float
    co2_rate_mid: float
    co_rate_mid: float
    co2_per_100: float
    co_per_100: float


@dataclass(frozen=True)
class AlignedWindow:
    heat: int
    species: str
    when: float
    oxygen_at_center: float
    flow: float
    lag: float
    gas_rate_unshifted: float
    gas_rate_shifted: float
    per_100_unshifted: float
    per_100_shifted: float


def volume_bands(curves: Curves) -> list[VolumeBand]:
    """每多吹入 500 m³ 氧气，比较两种气体各累计排出了多少。"""
    if not all(curves.informative):
        return []
    oxygen = curves.oxygen_total
    initial = float(oxygen(0.0))
    stop = curves.heat.time[-1]
    count = int((oxygen(stop) - initial) // VOLUME_STEP_M3)
    boundaries = np.arange(count + 1) * VOLUME_STEP_M3

    def time_at(volume):
        return brentq(lambda t: float(oxygen(t)) - initial - volume, 0.0, stop)

    times = [0.0] + [time_at(value) for value in boundaries[1:]]
    rows = []
    for lo, hi, ta, tb in zip(boundaries[:-1], boundaries[1:], times[:-1], times[1:]):
        middle = time_at((lo + hi) / 2)
        rates = [float(c(middle)) for c in curves.gas_rates]
        per_100 = [100 * float(p(tb) - p(ta)) / (hi - lo) for p in curves.gas_integrals]
        rows.append(VolumeBand(curves.heat.number, int(lo), int(hi), ta, tb, *rates, *per_100))
    return rows


def aligned_windows(curves: Curves, matches: list[Match]) -> list[AlignedWindow]:
    """用通过局部匹配的时滞，把同一段烟气窗口整体对应回较早的耗氧窗口。"""
    result = []
    for row in matches:
        if row.lag is None:
            continue
        ta, tb = row.time - ALIGNED_HALF_WIDTH_S, row.time + ALIGNED_HALF_WIDTH_S
        use = SPECIES.index(row.species)
        instantaneous, total = curves.gas_rates[use], curves.gas_integrals[use]
        oxygen_used = curves.oxygen_total(tb) - curves.oxygen_total(ta)
        if oxygen_used > 0:
            result.append(AlignedWindow(
                row.heat, row.species, row.time,
                float(curves.oxygen_total(row.time) - curves.oxygen_total(0.0)), row.flow, row.lag,
                float(instantaneous(row.time)), float(instantaneous(row.time + row.lag)),
                float(100 * (total(tb) - total(ta)) / oxygen_used),
                float(100 * (total(tb + row.lag) - total(ta + row.lag)) / oxygen_used),
            ))
    return result
