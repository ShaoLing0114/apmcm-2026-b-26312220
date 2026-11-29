"""Q2 figures: six continuous signals, oxygen-emission relations, delay evidence."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from common import (FIG, Q2, Q3, load_q2, style, save, light_grid, TEAL, ORANGE,
                    BLUE, MUTED, GRID, INK, GREY, read_csv)

style()
SAMPLE_DT = 0.5


def signals_figure(num=2, name=None):
    df = load_q2(num)
    t = df["t"].to_numpy()
    heat_id = next(Q2.joinpath("连续曲线数据").glob(f"{num:02d}_*.csv")).stem.split("_")[1]
    fig, axes = plt.subplots(3, 2, figsize=(5.7, 3.9), sharex=True)
    series = [
        ("v", "Cumulative oxygen (m$^3$)", BLUE),
        ("q", "Lance flow rate (m$^3$/s)", BLUE),
        ("co2", "CO$_2$ flow rate (m$^3$/s)", TEAL),
        ("co", "CO flow rate (m$^3$/s)", ORANGE),
        ("Vco2", "Cumulative CO$_2$ (m$^3$)", TEAL),
        ("Vco", "Cumulative CO (m$^3$)", ORANGE),
    ]
    for ax, (col, label, color) in zip(axes.flat, series):
        ax.plot(t, df[col], color=color, lw=1.0)
        ax.set_ylabel(label, fontsize=7.4)
        light_grid(ax)
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=7.6)
    fig.suptitle(f"Heat {num} ({heat_id}): reconstructed process signals",
                 fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.09, top=0.925,
                        hspace=0.32, wspace=0.30)
    save(fig, name or f"q2_signals_{num:02d}.png")


def relation_figure():
    heats = list(range(1, 11))
    fig, axes = plt.subplots(3, 2, figsize=(5.7, 5.0))
    common = np.linspace(0, 3200, 321)
    for num in heats:
        df = load_q2(num)
        used = df["v"].to_numpy() - df["v"].iloc[0]
        for col, ax in [(3, axes[0, 0]), (4, axes[0, 1])]:
            ax.plot(used, df.iloc[:, col], color=GREY, lw=0.55, alpha=0.55)
        for col, ax in [(5, axes[1, 0]), (6, axes[1, 1])]:
            ax.plot(used, df.iloc[:, col], color=GREY, lw=0.55, alpha=0.55)
    for num, color in [(2, BLUE), (5, TEAL)]:
        df = load_q2(num)
        used = df["v"].to_numpy() - df["v"].iloc[0]
        axes[0, 0].plot(used, df["co2"], color=color, lw=1.0, label=f"Heat {num}")
        axes[0, 1].plot(used, df["co"], color=color, lw=1.0, label=f"Heat {num}")
        axes[1, 0].plot(used, df["Vco2"], color=color, lw=1.0)
        axes[1, 1].plot(used, df["Vco"], color=color, lw=1.0)
    for ax in axes.flat[:4]:
        ax.set_xlim(0, 3300)
        light_grid(ax)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("CO$_2$ flow (m$^3$/s)", fontsize=7.4)
    axes[0, 1].set_ylabel("CO flow (m$^3$/s)", fontsize=7.4)
    axes[1, 0].set_ylabel("Cumulative CO$_2$ (m$^3$)", fontsize=7.4)
    axes[1, 1].set_ylabel("Cumulative CO (m$^3$)", fontsize=7.4)
    axes[1, 0].set_xlabel("Oxygen blown (m$^3$)", fontsize=7.6)
    axes[1, 1].set_xlabel("Oxygen blown (m$^3$)", fontsize=7.6)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")

    bands = read_csv(Q2 / "耗氧分段与排烟增量.csv")
    starts = list(range(0, 3500, 500))
    for j, (col, ax, color, name) in enumerate([
            ("每多吹 100 m³ 氧的 CO₂ 排量（m³）", axes[2, 0], TEAL, "CO$_2$"),
            ("每多吹 100 m³ 氧的 CO 排量（m³）", axes[2, 1], ORANGE, "CO")]):
        med, lo, hi, ns = [], [], [], []
        for s in starts:
            vals = bands.loc[bands["累计耗氧区间起点（m³）"] == s, col].to_numpy()
            vals = vals[np.isfinite(vals)]
            if len(vals):
                med.append(np.median(vals)); lo.append(np.percentile(vals, 25))
                hi.append(np.percentile(vals, 75)); ns.append(len(vals))
            else:
                med.append(np.nan); lo.append(np.nan); hi.append(np.nan); ns.append(0)
        x = np.arange(len(starts))
        ax.fill_between(x, lo, hi, color=color, alpha=0.16, lw=0)
        ax.plot(x, med, "o-", color=color, lw=1.4, ms=3.2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s//500}" for s in starts], fontsize=7)
        ax.set_xlabel("Oxygen band (×500 m$^3$)", fontsize=7.6)
        ax.set_ylabel(f"{name} per 100 m$^3$ O$_2$ (m$^3$)", fontsize=7.4)
        light_grid(ax)
        ax.tick_params(labelsize=7)
        for xi, m, n in zip(x, med, ns):
            if n:
                ax.annotate(f"n={n}", (xi, m), textcoords="offset points",
                            xytext=(0, 5), ha="center", fontsize=5.8, color=MUTED)
    fig.suptitle("Oxygen consumption, flue-gas flow and cumulative emissions",
                 fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.075, top=0.945,
                        hspace=0.62, wspace=0.34)
    save(fig, "q2_relation.png")


def change_signal(values, smooth_s=2.5, half_span_s=2.0):
    filtered = gaussian_filter1d(values, smooth_s / SAMPLE_DT, mode="nearest")
    reach = round(half_span_s / SAMPLE_DT)
    padded = np.pad(filtered, (reach, reach), mode="edge")
    return padded[2 * reach:] - padded[:-2 * reach]


def lag_scan(x, y, center, half_window_s=16.0, limit_s=40.0):
    reach = round(half_window_s / SAMPLE_DT)
    shifts = np.arange(-round(limit_s / SAMPLE_DT), round(limit_s / SAMPLE_DT) + 1)
    lags = shifts * SAMPLE_DT
    win = np.arange(center - reach, center + reach + 1)
    a = x[win]
    b = y[win + shifts[:, None]]
    a = a - a.mean()
    b = b - b.mean(axis=1, keepdims=True)
    den = np.linalg.norm(b, axis=1) * np.linalg.norm(a)
    valid = (np.linalg.norm(b, axis=1) / np.sqrt(len(win)) >= 0.065) & (den > 0)
    scores = np.divide(b @ a, den, out=np.full(len(lags), np.nan), where=valid)
    return lags, scores


def delay_figure():
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.55))
    ax = axes[0]
    df = load_q2(8)
    t = df["t"].to_numpy()
    q = change_signal(df["q"].to_numpy())
    cases = [("co2", 224.5, 17.0, TEAL, "CO$_2$ (17.0 s)"),
             ("co", 117.0, 3.0, ORANGE, "CO (3.0 s)")]
    for col, when, lag, color, label in cases:
        y = change_signal(df[col].to_numpy())
        lags, scores = lag_scan(q, y, int(round(when / SAMPLE_DT)))
        ax.plot(lags, np.abs(scores), color=color, lw=1.1, label=label)
        ax.axvline(lag, color=color, lw=0.7, ls=":")
    ax.axhline(0, color=GRID, lw=0.6)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Shift of flue-gas signal (s)", fontsize=7.6)
    ax.set_ylabel("|Cross-correlation|", fontsize=7.4)
    ax.set_title("(a) Aligning one flow change (heat 8)", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    light_grid(ax)
    ax.tick_params(labelsize=7)

    ax = axes[1]
    ev = read_csv(Q3 / "第二问有效时滞.csv")
    for gas, color, marker in [("CO₂", TEAL, "o"), ("CO", ORANGE, "s")]:
        sub = ev[ev["气体"] == gas]
        ax.scatter(sub["代表流量（m³/s）"], sub["复核后局部时滞（s）"],
                   s=14, color=color, marker=marker, edgecolor="white", lw=0.3,
                   label=gas, zorder=3)
    ax.axvspan(0, 4, color=GRID, alpha=0.20, lw=0)
    ax.axvspan(6.5, 12.5, color=GRID, alpha=0.20, lw=0)
    # bin medians drawn as horizontal segments, with a small display offset
    ax.hlines(17.0 + 0.7, 4.0, 6.5, color=TEAL, lw=1.8, alpha=0.85, zorder=4)
    ax.text(6.6, 19.4, "17.0 s (n=1)", color=TEAL, fontsize=6.4, va="center")
    ax.hlines(17.0 - 0.7, 4.0, 6.5, color=ORANGE, lw=1.8, alpha=0.85, zorder=4)
    ax.text(6.6, 14.3, "17.0 s (n=5)", color=ORANGE, fontsize=6.4, va="center")
    ax.hlines(37.5, 6.5, 12.0, color=TEAL, lw=1.8, alpha=0.85, zorder=4)
    ax.text(9.2, 34.8, "37.5 s (n=1)", color=TEAL, fontsize=6.4, ha="center")
    ax.text(2.7, 43.0, "no low-flow\nmatch", fontsize=6.0, color=MUTED, va="top")
    ax.text(8.2, 44.0, "no CO high-flow match", fontsize=6.0, color=MUTED,
            va="top", ha="center")
    ax.set_xlim(2.5, 12.5)
    ax.set_ylim(0, 47)
    ax.set_xlabel("Representative lance flow (m$^3$/s)", fontsize=7.6)
    ax.set_ylabel("Local delay (s)", fontsize=7.4)
    ax.set_title("(b) Delay estimates by flow level", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.8, loc="center left", bbox_to_anchor=(0.01, 0.55))
    light_grid(ax)
    ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.90, wspace=0.30)
    save(fig, "q2_delay.png")


def appendix_signals():
    for num in range(1, 11):
        signals_figure(num, f"app_q2_signals_{num:02d}.png")


if __name__ == "__main__":
    signals_figure(2)
    relation_figure()
    delay_figure()
    appendix_signals()
