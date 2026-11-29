"""Q3 figures: prediction examples, error versus horizon, per-heat errors."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (Q3, FIG, load_q3_pred, style, save, light_grid, TEAL,
                    ORANGE, BLUE, MUTED, GRID, GREY, PURPLE, read_csv)

style()
HORIZONS = [0, 10, 20, 30, 40]


def prediction_figure():
    fig, axes = plt.subplots(2, 2, figsize=(5.7, 3.6), sharex="col")
    for r, num in enumerate([1, 8]):
        df = load_q3_pred(num)
        t = df["time_s"].to_numpy()
        for c, (gas, color, name) in enumerate([("CO2", TEAL, "CO$_2$"),
                                                ("CO", ORANGE, "CO")]):
            ax = axes[r, c]
            truth = df[f"{gas}_truth_20s"].to_numpy()
            pred = df[f"{gas}_prediction_20s"].to_numpy()
            base = df[f"{gas}_time_baseline_20s"].to_numpy()
            ax.plot(t, truth, color="black", lw=1.1, label="measured")
            ax.plot(t, pred, color=color, lw=1.0, label="prediction (20 s ahead)")
            ax.plot(t, base, color=GREY, lw=0.8, ls="--", label="time baseline")
            ax.set_xlim(0, t[-1] - 40)
            ax.set_ylim(bottom=0)
            ax.set_ylabel(f"{name} flow (m$^3$/s)", fontsize=7.4)
            light_grid(ax)
            ax.tick_params(labelsize=7)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=6.2, loc="upper right")
            ax.set_title(f"Heat {num}: {name}", loc="left", fontsize=7.8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=7.6)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10, top=0.93,
                        hspace=0.36, wspace=0.28)
    save(fig, "q3_predictions.png")


def horizon_figure():
    df = read_csv(Q3 / "十炉宏平均.csv")
    models = [("相似炉选参", "Proposed model", None, "-", "o"),
              ("统一参数对照", "Uniform hyper-parameters", BLUE, "--", "s"),
              ("仅时间基线", "Time-only baseline", GREY, ":", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.45), sharey=False)
    for ax, gas in zip(axes, ["CO2", "CO"]):
        sub = df[df["gas"] == gas]
        for key, label, color, ls, marker in models:
            row = sub[sub["model"] == key].sort_values("horizon_s")
            ax.plot(row["horizon_s"], row["MAE"], color=color or (TEAL if gas == "CO2" else ORANGE),
                    ls=ls, marker=marker, ms=3, lw=1.3, label=label)
        ax.set_xlabel("Forecast horizon $\\tau$ (s)", fontsize=7.6)
        ax.set_ylabel(f"{'CO$_2$' if gas == 'CO2' else 'CO'} MAE (m$^3$/s)", fontsize=7.4)
        ax.set_xticks(HORIZONS)
        light_grid(ax)
        ax.tick_params(labelsize=7)
        ax.set_title(f"({'a' if gas == 'CO2' else 'b'}) {'CO$_2$' if gas == 'CO2' else 'CO'}",
                     loc="left", fontsize=8.2)
    axes[0].legend(frameon=False, fontsize=6.6, loc="lower right")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.18, top=0.90, wspace=0.32)
    save(fig, "q3_horizon.png")


def perheat_figure():
    df = read_csv(Q3 / "逐炉指标.csv")
    main = df[(df["model"] == "相似炉选参") & (df["horizon_s"] == 20)]
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.35))
    for ax, gas, color in [(axes[0], "CO2", TEAL), (axes[1], "CO", ORANGE)]:
        sub = main[(main["gas"] == gas)].sort_values("attachment")
        x = np.arange(len(sub))
        vals = sub["MAE"].to_numpy()
        ax.bar(x, vals, width=0.72, color=color, alpha=0.85, edgecolor="none")
        ax.axhline(vals.mean(), color=MUTED, lw=0.8, ls="--")
        ax.text(len(sub) - 0.4, vals.mean() + 0.04 * max(vals),
                f"mean = {vals.mean():.2f}", ha="right", va="bottom",
                fontsize=6.3, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in sub["attachment"]])
        ax.set_xlabel("Attachment (heat)", fontsize=7.6)
        ax.set_ylabel(f"{'CO$_2$' if gas == 'CO2' else 'CO'} MAE (m$^3$/s)", fontsize=7.4)
        ax.set_ylim(0, max(vals) * 1.22)
        light_grid(ax)
        ax.tick_params(labelsize=7)
        ax.set_title(f"({'a' if gas == 'CO2' else 'b'}) {'CO$_2$' if gas == 'CO2' else 'CO'} at 20 s",
                     loc="left", fontsize=8.2)
    axes[0].text(0.03, 0.95, "all ten heats scored",
                 transform=axes[0].transAxes, fontsize=6.0, color=MUTED, va="top")
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.19, top=0.91, wspace=0.30)
    save(fig, "q3_perheat.png")


if __name__ == "__main__":
    prediction_figure()
    horizon_figure()
    perheat_figure()
