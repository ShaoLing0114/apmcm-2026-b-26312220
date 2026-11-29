"""Shared paths, plotting style and data loaders for the APMCM paper."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "论文"
FIG = PAPER / "figures"
TAB = PAPER / "tables"
DATA = PAPER / "data"
for d in (FIG, TAB, DATA):
    d.mkdir(parents=True, exist_ok=True)

Q1 = ROOT / "第一问" / "结果"
Q2 = ROOT / "第二问" / "结果"
Q3 = ROOT / "第三问_分布适配版" / "结果"

# colour-blind friendly academic palette
INK = "#1c2b33"
MUTED = "#5a6b73"
GRID = "#c9d4d8"
BLUE = "#2E5E8C"
TEAL = "#0F6E6A"
ORANGE = "#B4522D"
GOLD = "#B8860B"
PURPLE = "#6B4C7A"
GREY = "#7b8b92"
HEAT_COLORS = ["#849197", "#285989", "#b75d40", "#7c5686", "#b37c16",
               "#2d7b64", "#b14767", "#4c7394", "#666a34", "#387c84"]


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def light_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)


def save(fig, name, width=None):
    path = FIG / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------- Q1
def q1_kernel(half=2, sigma=0.9):
    """Equivalent 5x5 weights of a local quadratic fit evaluated at the centre
    with the centre observation removed."""
    di = np.arange(-half, half + 1)
    dv, du = np.meshgrid(di, di, indexing="ij")
    mask = ~((du == 0) & (dv == 0))
    u = du[mask] / half
    v = dv[mask] / half
    wgt = np.exp(-(u**2 + v**2) / (2 * sigma**2))
    cols = [np.ones_like(u)]
    for p in range(1, 3):
        for q in range(p + 1):
            cols.append(u**(p - q) * v**q)
    A = np.stack(cols, axis=1)
    W = np.diag(wgt)
    weights = np.linalg.solve(A.T @ W @ A, A.T @ W)[0]
    k = np.zeros((2 * half + 1, 2 * half + 1))
    k[dv[mask] + half, du[mask] + half] = weights
    return k


Q1_KERNEL = q1_kernel()


def load_q1(number, smooth=True):
    path = next(Q1.joinpath("连续光谱模型").glob(f"{number:02d}_*.npz"))
    with np.load(path) as d:
        t = d["time_s"]; w = d["wavelength_nm"]; raw = d["intensity"]
        repaired = d["repaired"]; sat = d["possible_saturation"]
    surface = raw
    if smooth:
        surface = np.clip(convolve(raw, Q1_KERNEL, mode="nearest"), 0, None)
        surface[sat] = np.minimum(surface[sat], 65535)
    return dict(path=path, t=t, w=w, raw=raw, surface=surface,
                repaired=repaired, sat=sat)


# ---------------------------------------------------------------- Q2
def load_q2(number):
    path = next(Q2.joinpath("连续曲线数据").glob(f"{number:02d}_*.csv"))
    df = pd.read_csv(path)
    df.columns = ["t", "v", "q", "co2", "co", "Vco2", "Vco"]
    return df


# ---------------------------------------------------------------- Q3
def load_q3_pred(number):
    path = next(Q3.glob(f"{number:02d}_*_留炉预测.csv"))
    return pd.read_csv(path)


def read_csv(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def tex_escape(s):
    return (str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            .replace("#", r"\#"))
