"""Overall modelling framework figure."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import style, save, INK, MUTED, TEAL, ORANGE, BLUE, GRID

style()


def box(ax, x, y, w, h, title, detail, color, fill):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                       linewidth=0.8, edgecolor=color, facecolor=fill)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
            fontsize=7.2, color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.27, detail, ha="center", va="center",
            fontsize=6.2, color=MUTED, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.75, color=color,
                                 shrinkA=0, shrinkB=0))


def framework():
    fig, ax = plt.subplots(figsize=(5.7, 3.55))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    box(ax, 0.02, 0.79, 0.44, 0.16, "Flame spectra (10 heats)",
        "2047 wavelengths, 0.5 s, 340.5–1027.7 nm", TEAL, "#e7f2f0")
    box(ax, 0.54, 0.79, 0.44, 0.16, "Oxygen and flue-gas series",
        "cumulative O$_2$, CO$_2$ and CO, 0.5 s", ORANGE, "#f8ece7")

    box(ax, 0.02, 0.53, 0.44, 0.17, "Q1  spectral reconstruction",
        "robust spike screen + local quadratic surface\ncontinuous 3-D field for every heat", TEAL, "#f2f8f7")
    box(ax, 0.54, 0.53, 0.44, 0.17, "Q2  signal reconstruction",
        "shape-preserving PCHIP, flow = dV/dt\nwindowed lag search by flow level", ORANGE, "#fcf4f1")

    box(ax, 0.10, 0.30, 0.80, 0.15, "Dual-modal aligned dataset",
        "51 causal spectral features  |  elapsed time  |  delay-aware targets $y(t+\\tau)$",
        BLUE, "#eaf0f6")

    box(ax, 0.10, 0.05, 0.80, 0.17, "Q3  real-time prediction",
        "time-spline baseline + Nyström kernel ridge + output smoothing\nCO$_2$ and CO at $\\tau$ = 0, 10, 20, 30, 40 s",
        BLUE, "#eaf0f6")

    arrow(ax, 0.24, 0.79, 0.24, 0.70, TEAL)
    arrow(ax, 0.76, 0.79, 0.76, 0.70, ORANGE)
    arrow(ax, 0.24, 0.53, 0.35, 0.45, TEAL)
    arrow(ax, 0.76, 0.53, 0.65, 0.45, ORANGE)
    arrow(ax, 0.50, 0.30, 0.50, 0.22, BLUE)

    ax.text(0.01, 0.985, "Data flow of the proposed dual-modal framework",
            fontsize=8.5, color=INK, va="top")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
    save(fig, "framework.png")


if __name__ == "__main__":
    framework()
