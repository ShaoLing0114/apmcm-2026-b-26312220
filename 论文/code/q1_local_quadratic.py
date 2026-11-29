"""Paper extension for Question 1: local quadratic reconstruction and audit.

The original Q1 package provides the robust screen and the bilinear baseline.
This script adds the local quadratic surface used in Table 5 of the paper and
reports the paired leave-point-out error.

Usage:
    python q1_local_quadratic.py --models <Q1>/结果/连续光谱模型 --output out
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve


def kernel(half: int = 2, sigma: float = 0.9) -> np.ndarray:
    """Equivalent 5x5 weights of a local quadratic fit, centre excluded."""
    di = np.arange(-half, half + 1)
    dv, du = np.meshgrid(di, di, indexing="ij")
    mask = ~((du == 0) & (dv == 0))
    u, v = du[mask] / half, dv[mask] / half
    wgt = np.exp(-(u**2 + v**2) / (2 * sigma**2))
    cols = [np.ones_like(u)]
    for p in range(1, 3):
        for q in range(p + 1):
            cols.append(u ** (p - q) * v**q)
    A = np.stack(cols, axis=1)
    W = np.diag(wgt)
    weights = np.linalg.solve(A.T @ W @ A, A.T @ W)[0]
    K = np.zeros((2 * half + 1, 2 * half + 1))
    K[dv[mask] + half, du[mask] + half] = weights
    return K


def holdout(I: np.ndarray, repaired: np.ndarray, sat: np.ndarray,
            K: np.ndarray, seed: int, n: int = 5000):
    usable = ~(repaired | sat)
    allowed = (usable[1:-1, 1:-1] & usable[:-2, :-2] & usable[:-2, 2:]
               & usable[2:, :-2] & usable[2:, 2:])
    r, c = np.nonzero(allowed[1::2, 1::2])
    i, j = 2 * r + 2, 2 * c + 2
    keep = (i <= I.shape[0] - 3) & (j <= I.shape[1] - 3)
    i, j = i[keep], j[keep]
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(i), size=min(n, len(i)), replace=False)
    i, j = i[sel], j[sel]

    di = np.arange(-2, 3)
    dv, du = np.meshgrid(di, di, indexing="ij")
    mask = ~((du == 0) & (dv == 0))
    Z = I[i[:, None] + dv[mask][None, :], j[:, None] + du[mask][None, :]]
    est = Z @ K[dv[mask] + 2, du[mask] + 2]
    obs = I[i, j]
    res = est - obs
    sst = float(np.sum((obs - obs.mean()) ** 2))
    return (len(obs), float(np.mean(np.abs(res))),
            float(np.sqrt(np.mean(res**2))),
            float(1 - np.sum(res**2) / sst) if sst else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True,
                    help="folder with the Q1 连续光谱模型 NPZ files")
    ap.add_argument("--output", type=Path, default=Path("q1_local_quadratic"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    K = kernel()
    rows = []
    for path in sorted(args.models.glob("*.npz")):
        with np.load(path) as d:
            I = d["intensity"]
            repaired = d["repaired"]
            sat = d["possible_saturation"]
            surface = np.clip(convolve(I, K, mode="nearest"), 0, None)
            surface[sat] = np.minimum(surface[sat], 65535)
            np.savez_compressed(args.output / path.name,
                                intensity=surface, wavelength_nm=d["wavelength_nm"],
                                time_s=d["time_s"], repaired=repaired,
                                possible_saturation=sat)
            n, mae, rmse, r2 = holdout(I, repaired, sat, K, 2026 + int(path.name[:2]))
        rows.append((int(path.name[:2]), n, mae, rmse, r2))
        print(f"{path.name} n={n} MAE={mae:.1f} RMSE={rmse:.1f} R2={r2:.3f}")
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["attachment", "n", "mae", "rmse", "r2"])
        for row in rows:
            w.writerow([row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}", f"{row[4]:.4f}"])
    a = np.array([[r[2], r[3], r[4]] for r in rows])
    print("mean MAE %.1f RMSE %.1f R2 %.3f" % tuple(a.mean(axis=0)))


if __name__ == "__main__":
    main()
