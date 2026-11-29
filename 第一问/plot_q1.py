"""绘制连续光谱、清洗对照和白话逻辑图。"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np

from spectral_model import CleanSpectrum, HeatSpectrum, POSSIBLE_SATURATION, make_surface


INK = "#172b38"
MUTED = "#465b67"
EDGE = "#b9c9d0"
BLUE = "#135f85"
ORANGE = "#a04a1b"
TEAL = "#147768"
INTENSITY_LABEL = "光强（W/cm²）"


def configure_fonts(font_path: Path | None) -> None:
    """优先使用 Windows 自带的微软雅黑，也支持手工指定中文字体。"""
    windows_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font_path is not None or windows_font.is_file():
        path = font_path if font_path is not None else windows_font
        font_manager.fontManager.addfont(path)
        family = font_manager.FontProperties(fname=path).get_name()
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        family = next(
            (name for name in ("Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "SimHei")
             if name in available),
            None,
        )
        if family is None:
            raise RuntimeError("未找到中文字体，请用 --font 指定字体文件")
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "savefig.facecolor": "white",
    })


def draw_surface(
    spectrum: HeatSpectrum,
    clean: CleanSpectrum,
    attachment: int,
    heat_id: str,
    output: Path,
    grid: tuple[int, int],
) -> None:
    """在展示网格上查询连续模型，曲面高度和颜色都表示光强。"""
    time = spectrum.time_s
    wave = spectrum.wavelength_nm
    peak_i, peak_j = np.unravel_index(np.argmax(clean.intensity), clean.intensity.shape)

    # 展示网格控制绘图开销。在最高点附近加回实测坐标，保留峰顶及两侧形状。
    display_time = np.union1d(
        np.linspace(time[0], time[-1], grid[0]), time[max(0, peak_i - 1):peak_i + 2],
    )
    display_wave = np.union1d(
        np.linspace(wave[0], wave[-1], grid[1]), wave[max(0, peak_j - 1):peak_j + 2],
    )
    t_grid, w_grid = np.meshgrid(display_time, display_wave, indexing="ij")
    model = make_surface(time, wave, clean.intensity)
    height = model((t_grid, w_grid))
    top = max(POSSIBLE_SATURATION, float(np.max(clean.intensity)))

    fig = plt.figure(figsize=(10.3, 7.6))
    ax = fig.add_axes((0.075, 0.12, 0.77, 0.75), projection="3d")
    surface = ax.plot_surface(
        t_grid, w_grid, height, rcount=len(display_time), ccount=len(display_wave),
        cmap="viridis", norm=Normalize(0, top), linewidth=0, antialiased=False, shade=False,
    )
    ax.set(xlim=(time[0], time[-1]), ylim=(wave[0], wave[-1]), zlim=(0, top))
    ax.set_xlabel("时间（s）", labelpad=10, fontsize=11)
    ax.set_ylabel("波长（nm）", labelpad=9, fontsize=11)
    ax.set_zlabel(INTENSITY_LABEL, labelpad=11, fontsize=11)
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.zaxis.set_major_locator(MultipleLocator(20000))
    ax.zaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(labelsize=9)
    ax.zaxis.set_tick_params(colors=MUTED)
    ax.set_box_aspect((1.36, 1.15, 0.77))
    ax.view_init(elev=26, azim=-56)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#f2f6f7")
        axis.pane.set_edgecolor(EDGE)

    legend_axis = fig.add_axes((0.865, 0.27, 0.020, 0.46))
    scale = fig.colorbar(
        surface, cax=legend_axis, ticks=[0, 20000, 40000, 60000],
        format=StrMethodFormatter("{x:,.0f}"),
    )
    scale.ax.tick_params(labelsize=9)
    scale.outline.set_edgecolor(EDGE)
    scale.set_label(INTENSITY_LABEL, fontsize=10, labelpad=9)

    fig.text(0.09, 0.938, "炉口火焰连续光谱", fontsize=23, weight="bold")
    fig.text(0.09, 0.894, f"附件 {attachment}    炉号 {heat_id}", fontsize=12, color=MUTED)
    fig.text(
        0.09, 0.060,
        f"{len(time):,} 个采样时刻    {len(wave):,} 个波长    "
        f"{np.count_nonzero(clean.repaired):,} 个点修补    "
        f"{np.count_nonzero(clean.possible_saturation):,} 个点疑似到顶",
        color=MUTED, fontsize=10,
    )
    fig.savefig(output, dpi=230)
    plt.close(fig)


def draw_cleaning_examples(spectrum: HeatSpectrum, clean: CleanSpectrum, output: Path) -> None:
    """对照附件 1 中修补幅度最大的点和原表中最高的峰。"""
    raw = spectrum.intensity
    i, j = np.unravel_index(np.argmax(np.abs(raw - clean.intensity)), raw.shape)
    pi, pj = np.unravel_index(np.argmax(raw), raw.shape)
    time_slice = slice(max(0, i - 5), i + 6)
    wave_slice = slice(max(0, pj - 6), pj + 7)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.19, top=0.73, wspace=0.38)
    fig.text(0.09, 0.90, "同一炉的两种高读数", fontsize=22, weight="bold")
    fig.text(0.09, 0.83, "附件 1    炉号 6B03205", color=MUTED, fontsize=11)

    ax = axes[0]
    ax.set_title(f"单点突起    {spectrum.wavelength_nm[j]:.3f} nm", loc="left", pad=11)
    ax.plot(spectrum.time_s[time_slice], raw[time_slice, j], "o--", color=ORANGE, label="清洗前")
    ax.plot(spectrum.time_s[time_slice], clean.intensity[time_slice, j], "o-", color=BLUE, label="清洗后")
    ax.set(xlabel="时间（s）", ylabel=INTENSITY_LABEL, ylim=(0, raw[i, j] * 1.18))
    ax.annotate(f"{raw[i, j]:,.0f}", (spectrum.time_s[i], raw[i, j]),
                xytext=(8, 5), textcoords="offset points", color=ORANGE)
    ax.annotate(f"{clean.intensity[i, j]:,.1f}", (spectrum.time_s[i], clean.intensity[i, j]),
                xytext=(0, -21), textcoords="offset points", ha="center", color=BLUE)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    ax = axes[1]
    ax.set_title(f"相邻波长共同变亮    第 {int(spectrum.sequence[pi])} 条记录", loc="left", pad=11)
    ax.plot(spectrum.wavelength_nm[wave_slice], clean.intensity[pi, wave_slice], "o-", color=TEAL)
    ax.set(xlabel="波长（nm）", ylabel=INTENSITY_LABEL, ylim=(0, raw[pi, pj] * 1.16))
    ax.annotate(f"{clean.intensity[pi, pj]:,.0f}，保留", (spectrum.wavelength_nm[pj], raw[pi, pj]),
                xytext=(0, 11), textcoords="offset points", ha="center", color=TEAL)

    for ax in axes:
        ax.grid(axis="y", color=EDGE, alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(EDGE)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.savefig(output, dpi=230)
    plt.close(fig)


def draw_logic_chart(output: Path) -> None:
    """用四邻点判断、修补、插值和验证的顺序绘制逻辑图。"""
    fig = plt.figure(figsize=(9.1, 11.1), facecolor="#f5f8f8")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.075, 0.946, "从亮度表到三维光谱", fontsize=30, weight="bold", va="center")
    ax.text(0.075, 0.902, "2026 APMCM B 题第一问", fontsize=13, color=MUTED, va="center")

    def step(x, y, width, height, title, description, fill="#ffffff", title_color=INK):
        left, bottom = x - width / 2, y - height / 2
        box = FancyBboxPatch(
            (left, bottom), width, height, boxstyle="round,pad=0.006,rounding_size=0.013",
            linewidth=1.0, edgecolor=EDGE, facecolor=fill,
        )
        ax.add_patch(box)
        ax.text(x, y + height * 0.16, title, fontsize=15, weight="bold",
                color=title_color, ha="center", va="center")
        ax.text(x, y - height * 0.20, description, fontsize=11, color=MUTED,
                ha="center", va="center", linespacing=1.4)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.25,
            color="#5e7985", shrinkA=0, shrinkB=0, zorder=1,
        ))

    step(0.5, 0.823, 0.76, 0.077, "读入每炉的亮度表", "每半秒是一行，波长用各表自己的列头")
    step(0.5, 0.715, 0.76, 0.077, "标出疑似到顶的读数", "等于 65535 的点保留原值，并做标记")
    step(0.5, 0.602, 0.76, 0.083, "这个点在两个方向都特别高或特别低吗？",
         "和前后时刻、相邻波长比，再看附近通常波动多大", fill="#e6f0f3", title_color=BLUE)
    arrow(0.5, 0.778, 0.5, 0.760)
    arrow(0.5, 0.669, 0.5, 0.650)

    step(0.28, 0.478, 0.39, 0.081, "用附近读数修补", "将有效邻点排序，取中间水平", fill="#edf6f1", title_color=TEAL)
    step(0.72, 0.478, 0.39, 0.081, "保留原读数", "相邻波长一起变亮的峰继续保留")
    arrow(0.40, 0.553, 0.28, 0.525)
    arrow(0.60, 0.553, 0.72, 0.525)
    ax.text(0.283, 0.540, "是", fontsize=11, color=TEAL, ha="center", va="center")
    ax.text(0.717, 0.540, "否", fontsize=11, color=MUTED, ha="center", va="center")

    step(0.5, 0.350, 0.76, 0.083, "用四个角补出中间的亮度", "先在每一行补波长，再在两行之间补时间")
    arrow(0.28, 0.430, 0.40, 0.399)
    arrow(0.72, 0.430, 0.60, 0.399)
    step(0.5, 0.235, 0.76, 0.081, "藏起一部分实测点，再补回来", "把估计值和原读数比较，并核对清洗前后的峰形")
    arrow(0.5, 0.302, 0.5, 0.282)
    step(0.5, 0.119, 0.76, 0.084, "每炉画一张三维图", "时间和波长是底面坐标，光强是高度", fill="#e6f0f3", title_color=BLUE)
    arrow(0.5, 0.188, 0.5, 0.168)

    fig.savefig(output, dpi=205, facecolor=fig.get_facecolor())
    plt.close(fig)
