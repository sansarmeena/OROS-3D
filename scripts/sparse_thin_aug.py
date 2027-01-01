"""
Standalone pure-NumPy implementation of OROS-JEPA multi-scale structured ALS thinning.
Bit-equivalent to `oros3d_v2_ssl._structured_thin_multiscale` without importing `forpt`
or `pointcept`, so both LitePT and MALiBU3D PTv3 fine-tuning controls share the exact
same density augmentation distribution:
  - 20% dense (keep = 1.0)
  - 45% operational (keep ~ U[0.30, 0.60])
  - 35% ultra-sparse (keep ~ U[0.14, 0.30])
"""
from __future__ import annotations

import numpy as np


def structured_thin_multiscale(
    coord: np.ndarray,
    keep_ratio: float,
    rng: np.random.Generator,
    min_pts: int = 2048,
    strip_range: tuple[float, float] = (0.35, 0.90),
    occ_strength: float = 0.60,
) -> tuple[np.ndarray, float]:
    n = len(coord)
    if keep_ratio >= 0.999:
        return np.arange(n, dtype=np.int64), 0.0
    raw_keep = int(round(n * keep_ratio))
    floor_keep = min(min_pts, n)
    clipped = 1.0 if raw_keep < floor_keep else 0.0
    n_keep = min(max(raw_keep, floor_keep), n)
    if n_keep >= n:
        return np.arange(n, dtype=np.int64), clipped

    theta = float(rng.uniform(0.0, np.pi))
    u = coord[:, 0] * np.cos(theta) + coord[:, 1] * np.sin(theta)
    strip_period = float(rng.uniform(strip_range[0], strip_range[1]))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    w_strip = 0.20 + 0.80 * (0.5 * (1.0 + np.cos(2.0 * np.pi * u / strip_period + phase)))

    gx = np.floor((coord[:, 0] - coord[:, 0].min()) / 2.0).astype(np.int64)
    gy = np.floor((coord[:, 1] - coord[:, 1].min()) / 2.0).astype(np.int64)
    cell = gx * (int(gy.max()) + 1) + gy
    _, inv = np.unique(cell, return_inverse=True)
    z = coord[:, 2]
    n_cells = int(inv.max()) + 1
    z_max = np.full(n_cells, -1e9, dtype=np.float32)
    z_min = np.full(n_cells, 1e9, dtype=np.float32)
    np.maximum.at(z_max, inv, z)
    np.minimum.at(z_min, inv, z)
    col_h = np.maximum(z_max[inv] - z_min[inv], 0.1)
    rel_h = np.clip((z - z_min[inv]) / col_h, 0.0, 1.0)
    tall = (col_h > 5.0).astype(np.float32)
    mid_zone = ((rel_h > 0.05) & (rel_h < 0.65)).astype(np.float32)
    w_occ = 1.0 - occ_strength * tall * mid_zone

    probs = (w_strip * w_occ).astype(np.float64)
    probs = np.maximum(probs, 1e-6)
    probs /= probs.sum()
    idx = rng.choice(n, size=n_keep, replace=False, p=probs)
    idx.sort()
    return idx, clipped


def apply_oros_multiscale_sparse_aug(coord: np.ndarray, seg: np.ndarray, min_pts: int = 2048):
    rng = np.random.default_rng()
    u = float(rng.random())
    if u < 0.20:
        keep = 1.0
    elif u < 0.65:
        keep = float(rng.uniform(0.30, 0.60))
    else:
        keep = float(rng.uniform(0.14, 0.30))
    if keep < 0.999 and len(coord) > min_pts:
        sel, _ = structured_thin_multiscale(coord, keep, rng, min_pts=min_pts)
        return coord[sel], seg[sel]
    return coord, seg
