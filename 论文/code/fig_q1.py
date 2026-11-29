"""Q1 figures: cleaning example, 3-D surfaces, hold-out parity, appendix surfaces."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from common import (FIG, Q1, load_q1, style, save, light_grid, TEAL, ORANGE,
                    BLUE, MUTED, GRID, INK, Q1_KERNEL)
from scipy.ndimage import convolve

style()


def cleaning_figure():
    d = load_q1(1, smooth=False)
    t, w = d["t"], d["w"]
    rep = d["repaired"]
    i0, j0 = np.nonzero(rep)
    i0, j0 = int(i0[0]), int(j0[0])
    raw = d["raw"].copy()
    raw[i0, j0] = 1767.0          # value recorded before screening
    clean = d["raw"].copy()

    # zoom window
    tm = (t >= 11) & (t <= 18)
    wm = (w >= 509.5) & (w <= 516.0)
    Zraw = raw[np.ix_(tm, wm)]
    Zcln = clean[np.ix_(tm, wm)]
    tz, wz = t[tm], w[wm]

    fig = plt.figure(figsize=(5.6, 3.8))
    gs = GridSpec(2, 2, height_ratios=[1.2, 1], hspace=0.45, wspace=0.16)
    vmax = 1200.0
    norm = Normalize(vmin=0, vmax=vmax)
    for k, (Z, title) in enumerate([(Zraw, "(a) Raw readings"), (Zcln, "(b) After screening")]):
        ax = fig.add_subplot(gs[0, k])
        im = ax.pcolormesh(tz, wz, Z.T, cmap="magma", norm=norm, shading="auto")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("Time (s)", fontsize=8)
        if k == 0:
            ax.set_ylabel("Wavelength (nm)", fontsize=8)
            ax.annotate("spike 1767\n$\\rightarrow$ 523.5",
                        xy=(14.5, 512.6), xytext=(15.2, 514.9),
                        fontsize=6.8, color="white",
                        arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=2, labelsize=7)
    cax = fig.add_axes([0.92, 0.57, 0.012, 0.28])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Intensity (W/cm$^2$)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    ax = fig.add_subplot(gs[1, :])
    ax.plot(t, raw[:, j0], color=MUTED, lw=0.9, label="raw", zorder=1)
    ax.plot(t, clean[:, j0], color=TEAL, lw=1.1, label="screened", zorder=2)
    ax.scatter([t[i0]], [raw[i0, j0]], s=26, facecolor="none", edgecolor=ORANGE,
               lw=1.1, zorder=3, label="replaced point")
    ax.axvspan(tz[0], tz[-1], color=GRID, alpha=0.35, lw=0)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Intensity at 512.659 nm", fontsize=8)
    ax.set_title("(c) Time trace at the repaired wavelength", loc="left", fontsize=8.5)
    light_grid(ax)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, loc="upper right", ncol=3, handlelength=1.3,
              columnspacing=0.8, fontsize=7)
    save(fig, "q1_cleaning.png")


def surface_panel(ax, d, number, heat_id, vmax=65000, stride=1):
    t, w, I = d["t"], d["w"], d["surface"]
    ti = np.linspace(0, len(t) - 1, 150).astype(int)
    wi = np.linspace(0, len(w) - 1, 230).astype(int)
    T, W = np.meshgrid(t[ti], w[wi], indexing="ij")
    Z = I[np.ix_(ti, wi)]
    ax.plot_surface(T, W, Z, cmap="viridis", rstride=stride, cstride=stride,
                    linewidth=0, antialiased=True, vmin=0, vmax=vmax,
                    shade=False)
    ax.view_init(elev=24, azim=-126)
    ax.xaxis.set_rotate_label(False)
    ax.yaxis.set_rotate_label(False)
    ax.zaxis.set_rotate_label(False)
    ax.set_xlabel("Time (s)", fontsize=6.8, labelpad=0)
    ax.set_ylabel("Wavelength (nm)", fontsize=6.8, labelpad=9)
    ax.set_zlabel("")
    ax.set_yticks([400, 600, 800, 1000])
    ax.set_zlim(0, vmax)
    ax.set_zticks([0, 20000, 40000, 60000])
    ax.set_zticklabels(["0", "20k", "40k", "60k"], fontsize=6)
    ax.tick_params(pad=-1, labelsize=6, length=2)
    ax.set_box_aspect((1.5, 1.0, 0.70))
    ax.set_title(f"Heat {number} ({heat_id})", fontsize=8, pad=-4)


def surfaces_figure():
    fig = plt.figure(figsize=(5.7, 2.95))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.20, top=0.94, wspace=0.02)
    for k, (num, name) in enumerate([(1, "6B03205"), (5, "6C02057")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        surface_panel(ax, load_q1(num), num, name)
    sm = cm.ScalarMappable(norm=Normalize(0, 65000), cmap="viridis")
    cax = fig.add_axes([0.30, 0.05, 0.42, 0.022])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Intensity (W/cm$^2$)", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=6.5, length=2)
    save(fig, "q1_surfaces.png")


def appendix_surfaces():
    for num in range(1, 11):
        d = load_q1(num)
        heat_id = d["path"].stem.split("_")[1]
        fig = plt.figure(figsize=(4.9, 3.5))
        ax = fig.add_subplot(111, projection="3d")
        t, w, I = d["t"], d["w"], d["surface"]
        ti = np.linspace(0, len(t) - 1, 170).astype(int)
        wi = np.linspace(0, len(w) - 1, 260).astype(int)
        T, W = np.meshgrid(t[ti], w[wi], indexing="ij")
        Z = I[np.ix_(ti, wi)]
        ax.plot_surface(T, W, Z, cmap="viridis", rstride=1, cstride=1,
                        linewidth=0, antialiased=True, vmin=0, vmax=65000)
        ax.view_init(elev=24, azim=-126)
        ax.xaxis.set_rotate_label(False)
        ax.set_xlabel("Time (s)", fontsize=7.5, labelpad=2)
        ax.set_ylabel("")
        ax.set_zlabel("Intensity (W/cm$^2$)", fontsize=7.5, labelpad=4)
        ax.set_yticks([400, 600, 800, 1000])
        ax.tick_params(axis="y", labelsize=6.2, pad=-1)
        ax.set_zlim(0, 65000)
        ax.set_zticks([0, 20000, 40000, 60000])
        ax.set_zticklabels(["0", "20k", "40k", "60k"])
        ax.set_box_aspect((1.5, 1.0, 0.72))
        ax.set_title(f"Heat {num} ({heat_id})", fontsize=9)
        fig.subplots_adjust(left=0.02, right=0.92, bottom=0.10, top=0.94)
        save(fig, f"app_q1_3d_{num:02d}.png")


def parity_figure():
    rng = np.random.default_rng(2026)
    xs_b, ys_b, xs_p, ys_p = [], [], [], []
    for num in range(1, 11):
        d = load_q1(num, smooth=False)
        t, w, I = d["t"], d["w"], d["raw"]
        usable = ~(d["repaired"] | d["sat"])
        allowed = (usable[1:-1, 1:-1] & usable[:-2, :-2] & usable[:-2, 2:]
                   & usable[2:, :-2] & usable[2:, 2:])
        r, c = np.nonzero(allowed[1::2, 1::2])
        i = 2 * r + 2; j = 2 * c + 2
        ok = (i <= I.shape[0] - 3) & (j <= I.shape[1] - 3)
        i, j = i[ok], j[ok]
        sel = rng.choice(len(i), size=min(4000, len(i)), replace=False)
        i, j = i[sel], j[sel]
        tw = 0.5
        ww = (w[j] - w[j - 1]) / (w[j + 1] - w[j - 1])
        early = (1 - ww) * I[i - 1, j - 1] + ww * I[i - 1, j + 1]
        late = (1 - ww) * I[i + 1, j - 1] + ww * I[i + 1, j + 1]
        bil = (1 - tw) * early + tw * late

        di = np.arange(-2, 3)
        dv, du = np.meshgrid(di, di, indexing="ij")
        mask = ~((du == 0) & (dv == 0))
        Z = I[i[:, None] + dv[mask][None, :], j[:, None] + du[mask][None, :]]
        poly = Z @ Q1_KERNEL[dv[mask] + 2, du[mask] + 2]
        obs = I[i, j]
        xs_b.append(bil); ys_b.append(obs); xs_p.append(poly); ys_p.append(obs)

    xb = np.concatenate(xs_b); yb = np.concatenate(ys_b)
    xp = np.concatenate(xs_p); yp = np.concatenate(ys_p)
    keep = (xb > 0) & (yb > 0) & (xp > 0) & (yp > 0)
    xb, yb, xp, yp = xb[keep], yb[keep], xp[keep], yp[keep]

    def stats(x, y):
        res = x - y
        sst = np.sum((y - y.mean()) ** 2)
        return np.mean(np.abs(res)), 1 - np.sum(res ** 2) / sst

    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.55))
    for ax, x, y, tag in [(axes[0], xb, yb, "(a) Bilinear baseline"),
                          (axes[1], xp, yp, "(b) Local quadratic")]:
        hb = ax.hexbin(y, x, gridsize=55, xscale="log", yscale="log",
                       cmap="viridis", mincnt=1, bins="log", linewidths=0)
        lim = (1e2, 1e5)
        ax.plot(lim, lim, color=ORANGE, lw=0.9, ls="--")
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel("Observed intensity (W/cm$^2$)")
        if ax is axes[0]:
            ax.set_ylabel("Reconstructed intensity (W/cm$^2$)")
        mae, r2 = stats(x, y)
        ax.text(0.04, 0.95, f"{tag}\nMAE = {mae:,.0f}\n$R^2$ = {r2:.3f}",
                transform=ax.transAxes, va="top", fontsize=7.8)
        ax.tick_params(length=2)
    cb = fig.colorbar(hb, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label("Point density", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.subplots_adjust(wspace=0.18)
    save(fig, "q1_parity.png")


if __name__ == "__main__":
    cleaning_figure()
    surfaces_figure()
    parity_figure()
    appendix_surfaces()
