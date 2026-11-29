"""Build all LaTeX tables directly from the saved result files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from common import ROOT, Q1, Q2, Q3, PAPER, TAB, read_csv

Q1S = read_csv(Q1 / "每炉验证汇总.csv")
BA = pd.read_csv(PAPER / "audit" / "q1_holdout_audit.csv", skiprows=1,
                 names=["file", "n", "mae_bilinear", "rmse_bilinear", "r2_bilinear",
                        "obs_mean", "obs_std", "mae_bicubic", "rmse_bicubic", "r2_bicubic"])
PA = read_csv(PAPER / "audit" / "q1_poly_audit.csv")
Q2S = read_csv(Q2 / "每炉重建校验.csv")
BANDS = read_csv(Q2 / "耗氧分段与排烟增量.csv")
EV = read_csv(Q3 / "第二问有效时滞.csv")
BINS = read_csv(Q2 / "分流量时滞.csv")
Q3M = read_csv(Q3 / "十炉宏平均.csv")
Q3H = read_csv(Q3 / "逐炉指标.csv")
Q3C = read_csv(Q3 / "组合方式_十炉宏平均.csv")
Q3D = read_csv(Q3 / "逐炉分布差异.csv")

HORIZONS = [0, 10, 20, 30, 40]


def f(x, nd=2, dash=True):
    if pd.isna(x):
        return "--" if dash else ""
    return f"{x:.{nd}f}"


def write(name, body):
    path = TAB / name
    path.write_text(body, encoding="utf-8")
    print("wrote", path)


def table(env, caption, label, colspec, header, rows, size="\\small", note=None):
    lines = [r"\begin{table}[!ht]", r"\centering", size,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule"]
    lines += rows
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\vspace{1pt}{\footnotesize " + note + "}"]
    lines += [r"\end{table}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ T1 data
rows = []
for _, r in Q1S.iterrows():
    num = int(r["附件"])
    d = Q3D[Q3D["附件"] == num].iloc[0]
    gas = "valid"
    rows.append(f"{num} & {r['炉号']} & {int(r['采样时刻数'])} & {r['记录时长（s）']:.1f} & "
                f"{r['起始波长（nm）']:.2f}--{r['末端波长（nm）']:.2f} & "
                f"{d['起始对数总光强']:.2f} & {gas} \\\\")
write("t1.tex", table(
    "table", "Overview of the ten converter heats used in this study.",
    "tab:data", "ccccccc",
    r"Att. & Heat no. & Frames & Duration (s) & Wavelength range (nm) & Initial $\ln I$ & Flue gas \\",
    rows, size="\\footnotesize",
    note=r"All ten heats have measured gas labels, including the supplemented Heat 1."))


# ------------------------------------------------------------------ T2 Q1
rows = []
for _, r in Q1S.iterrows():
    num = int(r["附件"])
    b = BA[BA["file"].astype(str).str.startswith(f"{num:02d}")].iloc[0]
    p = PA[PA["attachment"] == num].iloc[0]
    rows.append(f"{num} & {int(r['修补点数'])} & {int(r['疑似到顶点数'])} & "
                f"{b['mae_bilinear']:.0f} & {b['r2_bilinear']:.3f} & "
                f"{p['mae']:.0f} & {p['r2']:.3f} \\\\")
rows.append(r"\midrule")
rows.append(f"Mean & {int(Q1S['修补点数'].sum())} & {int(Q1S['疑似到顶点数'].sum())} & "
            f"{BA['mae_bilinear'].mean():.0f} & {BA['r2_bilinear'].mean():.3f} & "
            f"{PA['mae'].mean():.0f} & {PA['r2'].mean():.3f} \\\\")
write("t2.tex", table(
    "table", "Q1 screening results and leave-point-out reconstruction error (5000 hidden points per heat).",
    "tab:q1", "ccccccc",
    r"Att. & Repaired & Saturated & MAE$_{\rm bil}$ & $R^2_{\rm bil}$ & MAE$_{\rm lq}$ & $R^2_{\rm lq}$ \\",
    rows, size="\\footnotesize",
    note=r"MAE in W/cm$^2$. Saturated readings (65535) are flagged and retained. `bil' is bilinear interpolation, `lq' the local quadratic surface."))


# ------------------------------------------------------------------ T3 Q2 signals
rows = []
for _, r in Q2S.iterrows():
    num = int(r["附件"])
    status = "valid"
    rows.append(f"{num} & {r['氧枪流量中位数（m³/s）']:.2f} & {r['记录期间累计增加（m³）']:.0f} & "
                f"{r['CO₂ 累计排放（m³）']:.0f} & {r['CO 累计排放（m³）']:.0f} & {status} \\\\")
write("t3.tex", table(
    "table", "Reconstructed oxygen and flue-gas signals for the ten heats.",
    "tab:q2signals", "cccccc",
    r"Att. & Median lance flow (m$^3$/s) & $\Delta V_{\rm O_2}$ (m$^3$) & $V_{\rm CO_2}$ (m$^3$) & $V_{\rm CO}$ (m$^3$) & Gas \\",
    rows, size="\\footnotesize"))


# ------------------------------------------------------------------ T4 increments
starts = list(range(0, 3500, 500))
rows = []
for s in starts:
    sub = BANDS[BANDS["累计耗氧区间起点（m³）"] == s]
    n = len(sub)
    c2 = sub["每多吹 100 m³ 氧的 CO₂ 排量（m³）"].dropna()
    co = sub["每多吹 100 m³ 氧的 CO 排量（m³）"].dropna()
    if n == 0:
        continue
    rows.append(f"{s}--{s+500} & {n} & {np.median(c2):.1f} [{np.percentile(c2,25):.1f}, {np.percentile(c2,75):.1f}] & "
                f"{np.median(co):.1f} [{np.percentile(co,25):.1f}, {np.percentile(co,75):.1f}] \\\\")
write("t4.tex", table(
    "table", "Flue-gas volume produced per 100 m$^3$ of oxygen, by cumulative-oxygen band.",
    "tab:q2inc", "cccc",
    r"O$_2$ band (m$^3$) & Heats & CO$_2$ (m$^3$/100 m$^3$) & CO (m$^3$/100 m$^3$) \\",
    rows, size="\\footnotesize",
    note=r"Median with interquartile range across heats; all heats with a complete oxygen band are included."))


# ------------------------------------------------------------------ T5 delay events
rows = []
for _, r in EV.iterrows():
    gas = "CO$_2$" if r["气体"] == "CO₂" else "CO"
    rows.append(f"{int(r['附件'])} & {gas} & {r['吹氧变化时刻（s）']:.1f} & {r['变化前流量（m³/s）']:.2f} & "
                f"{r['变化后流量（m³/s）']:.2f} & {r['代表流量（m³/s）']:.2f} & "
                f"{r['复核后局部时滞（s）']:.1f} & {r['相关系数']:.2f} & "
                f"{r['换窗口最小值（s）']:.1f}--{r['换窗口最大值（s）']:.1f} \\\\")
write("t5.tex", table(
    "table", "Delay events that passed the window, margin and wide-search checks.",
    "tab:q2events", "ccccccccc",
    r"Att. & Gas & $t$ (s) & $Q_-$ & $Q_+$ & $\bar Q$ & Lag (s) & $r$ & Window (s) \\",
    rows, size="\\footnotesize",
    note=r"$Q_-$ and $Q_+$ are the median lance flows before and after the change; $\bar Q$ is their mean. $r$ is the correlation at the selected shift."))


# ------------------------------------------------------------------ T6 delay bins
rows = []
for _, r in BINS.iterrows():
    gas = "CO$_2$" if r["气体"] == "CO₂" else "CO"
    rng = str(r["流量范围（m³/s）"]).strip()
    if "至" in rng:
        lo, hi = rng.split("至")
        rng = f"{lo.strip()}--{hi.strip().lstrip('<').strip()}"
    else:
        rng = rng.replace("≥", "$\\ge$")
    med = f(r["复核后局部时滞中位数（s）"], 1)
    iso = f(r["单调约束试算（s）"], 2)
    heats = int(r["通过炉次"]) if not pd.isna(r["通过炉次"]) else 0
    rows.append(f"{gas} & {rng} & {int(r['筛查片段数'])} & {int(r['通过片段数'])} & {heats} & {med} & {iso} \\\\")
write("t6.tex", table(
    "table", "Delay evidence aggregated by lance-flow level.",
    "tab:q2bins", "ccccccc",
    r"Gas & Flow range (m$^3$/s) & Tested & Passed & Heats & Median lag (s) & Isotonic fit (s) \\",
    rows, size="\\footnotesize",
    note=r"`Tested' counts candidate events before the stability checks. The isotonic fit enforces a non-increasing delay with flow and is reported only when two or more bins are observed."))


# ------------------------------------------------------------------ T7 Q3 horizons
def row_for(gas, metric, nd=2):
    vals = []
    for h in HORIZONS:
        v = Q3M[(Q3M["model"] == "相似炉选参") & (Q3M["gas"] == gas) & (Q3M["horizon_s"] == h)][metric].iloc[0]
        vals.append(f(v, nd))
    return " & ".join(vals)

rows = [
    "CO$_2$ & MAE & " + row_for("CO2", "MAE") + r" \\",
    "CO$_2$ & RMSE & " + row_for("CO2", "RMSE") + r" \\",
    "CO$_2$ & $R^2$ & " + row_for("CO2", "R2", 3) + r" \\",
    r"\midrule",
    "CO & MAE & " + row_for("CO", "MAE") + r" \\",
    "CO & RMSE & " + row_for("CO", "RMSE") + r" \\",
    "CO & $R^2$ & " + row_for("CO", "R2", 3) + r" \\",
]
write("t7.tex", table(
    "table", "Accuracy of the proposed predictor as a function of the forecast horizon (ten-heat macro average).",
    "tab:q3horizon", "ccccccc",
    r"Gas & Metric & $\tau=0$ & $\tau=10$ & $\tau=20$ & $\tau=30$ & $\tau=40$ \\",
    rows, size="\\footnotesize",
    note=r"MAE and RMSE in m$^3$/s. All ten heats are scored with equal heat weights."))


# ------------------------------------------------------------------ T8 Q3 models
models = [("相似炉选参", "Proposed (similar-heat selection)"),
          ("统一参数对照", "Uniform hyper-parameters"),
          ("未递推回归", "No output smoothing"),
          ("上一版阶段残差", "Stage-residual regression"),
          ("仅时间基线", "Time-only baseline")]
rows = []
for key, label in models:
    c2 = Q3M[(Q3M["model"] == key) & (Q3M["gas"] == "CO2") & (Q3M["horizon_s"] == 20)].iloc[0]
    co = Q3M[(Q3M["model"] == key) & (Q3M["gas"] == "CO") & (Q3M["horizon_s"] == 20)].iloc[0]
    rows.append(f"{label} & {c2['MAE']:.2f} & {c2['R2']:.3f} & {co['MAE']:.2f} & {co['R2']:.3f} \\\\")
write("t8.tex", table(
    "table", "Ablation and baseline comparison at a 20 s horizon (ten-heat macro average).",
    "tab:q3models", "ccccc",
    r"Model & CO$_2$ MAE & CO$_2$ $R^2$ & CO MAE & CO $R^2$ \\",
    rows, size="\\footnotesize",
    note=r"MAE in m$^3$/s. All models use the same ten-heat leave-one-out splits. The time-only baseline omits spectral predictors; the stage-residual comparator is refitted."))


# ------------------------------------------------------------------ T9 Q3 per heat
rows = []
for num in range(1, 11):
    c2 = Q3H[(Q3H["model"] == "相似炉选参") & (Q3H["gas"] == "CO2") &
             (Q3H["horizon_s"] == 20) & (Q3H["attachment"] == num)].iloc[0]
    co = Q3H[(Q3H["model"] == "相似炉选参") & (Q3H["gas"] == "CO") &
             (Q3H["horizon_s"] == 20) & (Q3H["attachment"] == num)].iloc[0]
    rows.append(f"{num} & {c2['MAE']:.2f} & {f(c2['R2'], 3)} & {co['MAE']:.2f} & {f(co['R2'], 3)} \\\\")
write("t9.tex", table(
    "table", "Per-heat accuracy at a 20 s horizon.",
    "tab:q3heat", "ccccc",
    r"Att. & CO$_2$ MAE & CO$_2$ $R^2$ & CO MAE & CO $R^2$ \\",
    rows, size="\\footnotesize",
    note=r"MAE in m$^3$/s. Heat 1 is evaluated against the supplemented measurements using a model trained only on the other nine heats."))


# ------------------------------------------------------------------ T10 Q3 combination
rows = []
for arm, label in [("合训", "Pooled (all training heats)"),
                   ("单炉集成", "Per-heat ensemble"),
                   ("相似炉集成", "Similarity-weighted ensemble"),
                   ("分组迁移", "Group transfer")]:
    c2 = Q3C[(Q3C["组合方式"] == arm) & (Q3C["气体"] == "CO2") &
             (Q3C["提前量（s）"] == 20)].iloc[0]
    co = Q3C[(Q3C["组合方式"] == arm) & (Q3C["气体"] == "CO") &
             (Q3C["提前量（s）"] == 20)].iloc[0]
    rows.append(f"{label} & {c2['平均绝对误差（m³/s）']:.2f} & {co['平均绝对误差（m³/s）']:.2f} \\\\")
write("t10.tex", table(
    "table", "Combination strategies at a 20 s horizon (ten-heat macro average).",
    "tab:q3arms", "ccc",
    r"Strategy & CO$_2$ MAE & CO MAE \\",
    rows, size="\\footnotesize",
    note=r"MAE in m$^3$/s. `Group transfer' trains on one heat family (6B or 6C) and tests on the other."))

print("all tables written")
