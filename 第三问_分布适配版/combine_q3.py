"""组合方式的嵌套选参与预测：合训、单炉集成、相似炉集成、6B/6C 分组。

每个组合方式在自己的内层训练炉上选参，外层测试炉只参与评价。
相似炉权重在 9.5 秒（第 20 帧）之后才生效，之前保持等权。
"""

import numpy as np
from scipy.signal import lfilter

from model_q3 import CONFIGS, TAUS, components, fit_models, mixed, signature, source_weights, WARMUP_POLICY

HORIZONS = [0, 10, 20, 30, 40]
GASES = ["CO2", "CO"]
ARMS = ["合训", "单炉集成", "相似炉集成", "分组迁移"]
WARMUP_FRAMES = 19
POLICIES = [(mode, float(alpha), float(tau)) for mode, alpha in CONFIGS for tau in TAUS]


def group_of(heat):
    """附件 2 至 4 为 6B，附件 5 至 10 为 6C。"""
    return "6B" if int(heat["number"]) <= 4 else "6C"


def candidate_policy(candidate):
    mode, alpha, tau = candidate
    return dict(modes=[mode, mode], alphas=[alpha, alpha], taus=[tau, tau])


def _smooth_segment(values, tau, previous=None):
    """一阶递推的快速实现，等价于逐帧平滑。"""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values.copy()
    a = 0.5 / (0.5 + float(tau))
    if previous is None:
        out = np.empty_like(values)
        out[0] = values[0]
        if len(values) > 1:
            zi = (1.0 - a) * values[0][None, :]
            out[1:], _ = lfilter([a], [1.0, -(1.0 - a)], values[1:], axis=0, zi=zi)
        return out
    zi = (1.0 - a) * np.asarray(previous, dtype=float)[None, :]
    out, _ = lfilter([a], [1.0, -(1.0 - a)], values, axis=0, zi=zi)
    return out


def predict_from_components(phase, optical, policy):
    """前 19 帧用暖机策略，之后用选定参数，与主模型同口径。"""
    raw = mixed(phase, optical, WARMUP_POLICY)
    ready = min(WARMUP_FRAMES, len(phase))
    if ready < len(phase):
        raw[ready:] = mixed(phase, optical, policy)[ready:]
    out = np.empty_like(raw, dtype=float)
    for g in range(raw.shape[2]):
        warm = _smooth_segment(raw[:ready, :, g], WARMUP_POLICY["taus"][g])
        out[:ready, :, g] = warm
        if ready < len(raw):
            previous = warm[-1] if len(warm) else None
            out[ready:, :, g] = _smooth_segment(raw[ready:, :, g], policy["taus"][g], previous)
    return out


def normalized_rmse(heat, pred, gas_index):
    """五个提前量的归一化均方根误差等权平均。"""
    valid = np.isfinite(heat["y"]).all(axis=(1, 2))
    values = []
    for k in range(len(HORIZONS)):
        y = heat["y"][valid, k, gas_index]
        p = pred[valid, k, gas_index]
        values.append(float(np.sqrt(np.mean((y - p) ** 2)) / max(float(np.std(y)), 1.0)))
    return float(np.mean(values))


def choose_best(scores):
    """同分时先取较短递推时间，再优先直接回归，最后取较强正则。"""
    means = {c: float(np.mean(v)) for c, v in scores.items() if v}
    best_score = min(means.values())
    tied = [c for c, value in means.items() if np.isclose(value, best_score, rtol=0.0, atol=1e-12)]
    return min(tied, key=lambda c: (c[2], 0 if c[0] == "direct" else 1, -c[1])), means


def support_coverage(bundle, heat):
    """残差分支落在训练起始亮度区间内的帧比例。"""
    x = heat["stage_x"]
    if len(x) <= WARMUP_FRAMES:
        return float("nan")
    lo, hi = bundle["initial_bounds"]
    eligible = (x[:, 0] >= 9.5 / 500) & (x[:, 51] >= lo) & (x[:, 51] <= hi)
    return float(np.mean(eligible[WARMUP_FRAMES:]))


def weighted_ensemble(predictions, weights):
    """前 19 帧等权，之后按相似炉权重合成。"""
    stack = np.stack(predictions, axis=0)
    equal = stack.mean(axis=0)
    out = equal.copy()
    if len(out) > WARMUP_FRAMES:
        out[WARMUP_FRAMES:] = np.tensordot(weights, stack[:, WARMUP_FRAMES:], axes=(0, 0))
    return equal, out


class ArmRunner:
    """缓存单炉与多炉模型及其组件，避免重复拟合。"""

    def __init__(self):
        self.single = {}
        self.multi = {}
        self.components = {}

    def single_bundle(self, heat):
        key = int(heat["number"])
        if key not in self.single:
            self.single[key] = fit_models([heat])
        return self.single[key]

    def multi_bundle(self, heats, prefix):
        key = (prefix, tuple(sorted(int(h["number"]) for h in heats)))
        if key not in self.multi:
            self.multi[key] = fit_models(heats)
        return key, self.multi[key]

    def component(self, bundle_key, bundle, heat):
        key = (bundle_key, int(heat["number"]))
        if key not in self.components:
            self.components[key] = components(bundle, heat["stage_x"])
        return self.components[key]


def candidate_predictions(phase, optical):
    return {c: predict_from_components(phase, optical, candidate_policy(c)) for c in POLICIES}


def source_bank(sources):
    return dict(heats=[int(h["number"]) for h in sources],
                signatures=[signature(h["stage_x"][WARMUP_FRAMES]).tolist() for h in sources])


def single_candidates(sources, target, runner):
    """单炉集成与相似炉集成在 18 组候选下的等权、加权预测。"""
    bank = source_bank(sources)
    weights = source_weights(bank, signature(target["stage_x"][WARMUP_FRAMES]))
    n = len(target["stage_x"])
    equal = {c: np.zeros((n, 5, 2)) for c in POLICIES}
    weighted = {c: np.zeros((n, 5, 2)) for c in POLICIES}
    for i, source in enumerate(sources):
        bundle = runner.single_bundle(source)
        key = ("single", int(source["number"]))
        phase, optical = runner.component(key, bundle, target)
        for c, pred in candidate_predictions(phase, optical).items():
            equal[c] += pred / len(sources)
            weighted[c][:WARMUP_FRAMES] += pred[:WARMUP_FRAMES] / len(sources)
            weighted[c][WARMUP_FRAMES:] += pred[WARMUP_FRAMES:] * weights[i]
    return equal, weighted, weights
