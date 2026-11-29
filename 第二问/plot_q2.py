"""绘制单炉曲线、耗氧关系和时滞核对图。"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from delay_q2 import change_signal, sample_steps
from signals_q2 import SPECIES

INK = "#162e3a"
MUTED = "#45606a"
EDGE = "#b8cbd0"
BLUE = "#246585"
TEAL = "#12756f"
ORANGE = "#a24822"
HEAT_COLORS = ["#849197", "#285989", "#b75d40", "#7c5686", "#b37c16",
               "#2d7b64", "#b14767", "#4c7394", "#666a34", "#387c84"]


def setup_fonts(font_path: Path | None) -> None:
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font_path is not None or windows.is_file():
        source = font_path or windows
        font_manager.fontManager.addfont(source)
        family = font_manager.FontProperties(fname=source).get_name()
    else:
        available = {face.name for face in font_manager.fontManager.ttflist}
        family = next((name for name in ("Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "SimHei")
                       if name in available), None)
        if family is None:
            raise RuntimeError("请用 --font 指定中文字体文件")
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"], "axes.unicode_minus": False,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "savefig.facecolor": "white",
    })


def style_axis(ax):
    ax.grid(axis="y", color=EDGE, linewidth=.55, alpha=.66)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(EDGE)
    ax.tick_params(labelsize=9)


def headline(fig, title, subtitle):
    fig.text(.085, .945, title, fontsize=22, weight="bold", va="top")
    fig.text(.085, .894, subtitle, fontsize=10.5, color=MUTED, va="top")


def draw_heat(curves, path):
    heat = curves.heat
    t = np.linspace(0, heat.time[-1], 4 * len(heat.time))
    sampled = curves.samples(t)
    titles = ("累计吹入的氧气（m³）", "氧枪流量（m³/s）", "CO₂ 排烟流量（m³/s）",
              "CO 排烟流量（m³/s）", "CO₂ 累计排放（m³）", "CO 累计排放（m³）")
    colors = [BLUE, BLUE, TEAL, ORANGE, TEAL, ORANGE]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True)
    fig.subplots_adjust(left=.086, right=.958, bottom=.131, top=.815, wspace=.27, hspace=.53)
    comment = f"附件 {heat.number}    炉号 {heat.name}    采样间隔 0.5 s"
    if not any(curves.informative):
        comment += "    CO₂ 和 CO 原始读数全为零"
    headline(fig, "一炉的吹氧和排烟", comment)
    for j, ax in enumerate(axes.flat):
        ax.plot(t, sampled[:, j + 1], color=colors[j], linewidth=1.45)
        if j in (0, 2, 3):
            original = heat.oxygen if j == 0 else heat.gases[j - 2]
            ax.scatter(heat.time[::5], original[::5], color="#7b8e96", s=4, alpha=.35)
        ax.set_title(titles[j], fontsize=11, loc="left", pad=9, weight="bold")
        ax.set_xlim(0, t[-1])
        ax.set_ylim(bottom=-.035 * max(1, float(np.max(sampled[:, j + 1]))))
        style_axis(ax)
    for ax in axes[-1]:
        ax.set_xlabel("记录时间（s）", fontsize=10)
    fig.text(.085, .042, "灰点为原始读数。累计排烟量从本份记录起点计。", fontsize=9, color=MUTED)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_relationships(curves_list, bands, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.1))
    fig.subplots_adjust(left=.087, right=.965, bottom=.09, top=.804, wspace=.28, hspace=.62)
    headline(fig, "多吹一段氧气，排烟怎样变",
             "烟气按记录时刻绘制。末行每档跨炉取中位数，淡色带标出中间一半炉次。")
    keys, labels = [], []
    for curves in curves_list:
        if not all(curves.informative):
            continue
        number = curves.heat.number
        color = HEAT_COLORS[number - 1]
        sampled = curves.samples(np.linspace(0, curves.heat.time[-1], 1000))
        oxygen = sampled[:, 1] - sampled[0, 1]
        for j in range(2):
            key, = axes[0, j].plot(oxygen, sampled[:, 3 + j], color=color, linewidth=1.15, alpha=.82)
            axes[1, j].plot(oxygen, sampled[:, 5 + j], color=color, linewidth=1.15, alpha=.82)
        keys.append(key)
        labels.append(f"附件 {number}")
    fig.legend(keys, labels, loc="upper center", bbox_to_anchor=(.53, .854), frameon=False,
               ncol=9, fontsize=8, handletextpad=.4, columnspacing=.8)

    starts = sorted({row.start for row in bands})
    for col, name in enumerate(SPECIES):
        axes[0, col].set_title(f"累计耗氧与 {name} 排烟流量（m³/s）", fontsize=11, loc="left", weight="bold")
        axes[1, col].set_title(f"累计耗氧与 {name} 累计排放（m³）", fontsize=11, loc="left", weight="bold")
        axes[2, col].set_title(f"每多吹 100 m³ 氧，{name} 多排多少（m³）", fontsize=11, loc="left", weight="bold")
        data = [[(row.co2_per_100 if col == 0 else row.co_per_100) for row in bands if row.start == lo]
                for lo in starts]
        pct = np.asarray([np.percentile(values, [25, 50, 75]) for values in data])
        xd = np.arange(len(starts))
        ax = axes[2, col]
        color = (TEAL, ORANGE)[col]
        ax.fill_between(xd, pct[:, 0], pct[:, 2], color=color, alpha=.15)
        ax.plot(xd, pct[:, 1], "o-", color=color, linewidth=1.8, markersize=4)
        ax.set_xticks(xd, [f"{a}–{a+500}\n{len(y)} 炉" for a, y in zip(starts, data)])
        ax.set_xlabel("累计耗氧区间（m³）", fontsize=9)
        for top in axes[:2, col]:
            top.set_xlabel("从记录起点累计耗氧（m³）", fontsize=9)
            top.set_ylim(bottom=0)
    for ax in axes.flat:
        style_axis(ax)
    for ax in axes[2]:
        ax.tick_params(axis="x", labelsize=7)
    fig.savefig(path, dpi=215)
    plt.close(fig)


def standardized(values):
    return (values - values.mean()) / max(1e-10, float(np.std(values)))


def draw_matches(curves_list, matches, bins, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 7.4))
    fig.subplots_adjust(left=.086, right=.964, bottom=.10, top=.765, wspace=.26, hspace=.50)
    headline(fig, "烟气往前挪几秒，两边的变化才更像",
             "展示各档有代表性的配对。纵轴统一了变化尺度，方便比形状。")
    by_heat = {c.heat.number: c for c in curves_list}
    examples = []
    for group in bins:
        selected = [row for row in matches
                    if row.species == group.species and row.group == group.name and row.lag is not None]
        if selected:
            examples.append(min(selected, key=lambda row: (abs(row.lag - group.median_lag),
                                                           abs(row.flow - group.nominal_flow))))
    keys = None
    for ax, row in zip(axes.flat[:3], examples[:3]):
        c = by_heat[row.heat]
        t = c.heat.time
        offsets = np.arange(-32, 33)
        window = sample_steps(row.time) + offsets
        gas = change_signal(c.gas_rates[SPECIES.index(row.species)](t))
        x = offsets * .5
        q = standardized(change_signal(c.oxygen_rate(t))[window])
        factor = 1 if row.score >= 0 else -1
        before = factor * standardized(gas[window])
        shifted = factor * standardized(gas[window + sample_steps(row.lag)])
        a, = ax.plot(x, q, color=BLUE, linewidth=1.75, label="吹氧变化")
        b, = ax.plot(x, before, color="#89969c", linestyle="--", linewidth=1.1, label="烟气原时刻")
        d, = ax.plot(x, shifted, color=ORANGE, linewidth=1.55, label="烟气对齐后")
        keys = (a, b, d)
        direction = "，烟气翻转后比较" if factor < 0 else ""
        ax.set_title(f"附件 {row.heat}    {row.species}    前移 {row.lag:g} s{direction}",
                     fontsize=10.3, loc="left", weight="bold")
        ax.axvline(0, color=EDGE, linewidth=.9)
        ax.set_xlabel("距吹氧变化时刻（s）", fontsize=9)
        ax.set_ylabel("相对变化", fontsize=9)
        style_axis(ax)
    if keys:
        fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.53, .857),
                   frameon=False, ncol=3, fontsize=9)
    for ax in list(axes.flat)[len(examples[:3]):3]:
        ax.axis("off")
    ax = axes[1, 1]
    ax.axis("off")
    ax.text(.0, 1.04, "各档有多少片段能复核", transform=ax.transAxes, fontsize=11, weight="bold")
    for index, row in enumerate(bins):
        y = .86 - .134 * index
        ax.text(.02, y, f"{row.species}  {row.name}", transform=ax.transAxes, fontsize=10)
        ax.text(.34, y, f"{row.matched} 个通过，检查了 {row.tested} 个", transform=ax.transAxes,
                fontsize=9.5, color=MUTED)
    fig.savefig(path, dpi=215)
    plt.close(fig)


def draw_logic(path):
    fig = plt.figure(figsize=(9.5, 11.0), facecolor="#f4f8f9")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.071, .948, "从吹氧读数到烟气时滞", fontsize=30, weight="bold", va="center")
    ax.text(.071, .899, "2026 APMCM B 题第二问", fontsize=13, color=MUTED, va="center")

    def box(x, y, w, h, title, detail, fill="white", color=INK):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.013",
            edgecolor=EDGE, facecolor=fill, linewidth=1.15,
        ))
        ax.text(x, y + h * .20, title, fontsize=15, color=color, weight="bold", ha="center", va="center")
        ax.text(x, y - h * .17, detail, fontsize=11, color=MUTED, ha="center", va="center", linespacing=1.55)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#607d87",
                                     linewidth=1.2, shrinkA=0, shrinkB=0))

    cool = "#e6f1f3"
    box(.50, .822, .79, .071, "读入十炉记录", "每半秒一行，取累计耗氧和两列烟气")
    box(.280, .699, .403, .103, "看耗氧曲线有多陡",
        "先用几秒的读数抹平台阶\n曲线越陡，氧枪吹得越快", cool, BLUE)
    box(.720, .699, .403, .103, "把排烟速度加成总量",
        "先筛查跳出后很快回来的短段\n把每一小段排出的气体加起来", cool, TEAL)
    arrow((.37, .779), (.28, .759))
    arrow((.63, .779), (.72, .759))
    box(.50, .578, .79, .072, "每炉画六条曲线",
        "累计耗氧、氧枪流量，两种气体的流量和累计排放")
    arrow((.28, .640), (.38, .621))
    arrow((.72, .640), (.62, .621))
    box(.50, .459, .79, .090, "试着把烟气往前挪", "只比明显变化的片段，换时间窗口再核对")
    arrow((.50, .536), (.50, .511))
    box(.280, .329, .403, .097, "对得稳，记下晚了几秒",
        "按事件附近的吹氧流量分档\n记录每档有几炉、几个片段", "#e7f5ef", TEAL)
    box(.720, .329, .403, .097, "对不稳，写清证据不足",
        "附件 1 的烟气全为零\n这一炉保留曲线，时滞留空", "#fff1e8", ORANGE)
    arrow((.37, .407), (.28, .387))
    arrow((.63, .407), (.72, .387))
    box(.50, .200, .79, .087, "核对流量越高、时滞越短的要求",
        "先看数据给出的时滞，再按题意做单调试算")
    arrow((.28, .274), (.38, .252))
    arrow((.72, .274), (.62, .252))
    box(.50, .082, .79, .079, "对比多吹的氧气和多排的烟气",
        "用同一耗氧刻度比较，有稳定配对的片段再做时间对齐", cool, BLUE)
    arrow((.50, .149), (.50, .128))
    fig.savefig(path, dpi=205, facecolor=fig.get_facecolor())
    plt.close(fig)
