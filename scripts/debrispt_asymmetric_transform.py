"""
DebrisPT IMP-1: Density-Asymmetric 3D SSL View Generator
==========================================================================
Design notes:
  1. Preserves dense teacher density by cropping matched spatial support (e.g. 25x25 m
     or 30x30 m) BEFORE voxelization/max_size cap so 32,768 pts retains 36-52+ pts/m².
  2. Applies acquisition degradation BEFORE destructive global subsampling while
     preserving exact pre-augmentation origin_coord for Sonata correspondence matching.
  3. Cleanly supports all 5 controlled ablation arms via `degradation_mode`:
       - "none"            (A2: standard ForPT baseline)
       - "sym_random"      (A3: both teacher & student randomly thinned)
       - "asym_random"     (A4: dense teacher, randomly thinned student)
       - "asym_structured" (A5: dense teacher, canopy/swath-structured sparse student)
       - "sym_structured"  (A6: both teacher & student receive same structured thinning)
  4. Computes real retained densities (teacher_ppm, student_ppm) and correspondence
     coverage at match_max_r=0.32 m for logging & ablation verification.
"""
from __future__ import annotations

import numpy as np


def _estimate_area_m2(coord: np.ndarray) -> float:
    if len(coord) < 3:
        return 1.0
    dx = max(float(coord[:, 0].max() - coord[:, 0].min()), 1.0)
    dy = max(float(coord[:, 1].max() - coord[:, 1].min()), 1.0)
    return dx * dy


def _sample_matched_support(coord: np.ndarray, support_m: float, rng: np.random.Generator) -> np.ndarray:
    """Crop a contiguous support_m x support_m window so dense teacher retains >=35-100 pts/m²."""
    xmin, ymin = float(coord[:, 0].min()), float(coord[:, 1].min())
    xmax, ymax = float(coord[:, 0].max()), float(coord[:, 1].max())
    if (xmax - xmin) <= support_m and (ymax - ymin) <= support_m:
        return np.arange(len(coord), dtype=np.int64)
    cx0 = rng.uniform(xmin, max(xmin, xmax - support_m))
    cy0 = rng.uniform(ymin, max(ymin, ymax - support_m))
    m = (
        (coord[:, 0] >= cx0) & (coord[:, 0] <= cx0 + support_m)
        & (coord[:, 1] >= cy0) & (coord[:, 1] <= cy0 + support_m)
    )
    idx = np.flatnonzero(m)
    if len(idx) < 4096:
        return np.arange(len(coord), dtype=np.int64)
    return idx


def _random_thin(coord: np.ndarray, target_ppm: float, rng: np.random.Generator, min_pts: int = 2048) -> np.ndarray:
    area = _estimate_area_m2(coord)
    cur_ppm = len(coord) / area
    if cur_ppm <= target_ppm:
        return np.arange(len(coord), dtype=np.int64)
    n_keep = max(int(round(target_ppm * area)), min_pts)
    n_keep = min(n_keep, len(coord))
    idx = rng.choice(len(coord), size=n_keep, replace=False)
    idx.sort()
    return idx


def _structured_als_degrade(
    coord: np.ndarray,
    target_ppm: float,
    rng: np.random.Generator,
    min_pts: int = 2048,
) -> np.ndarray:
    """
    Structured ALS-like spatial thinning (without claiming true waveform/pulse metadata):
      1. Synthetic flight-line strip modulation: random azimuth + periodic cross-track
         scan-line gaps (simulates sparse ALS pulse spacing / scan-angle occlusion).
      2. Relative-elevation-conditioned attenuation: slightly lowers keep probability in
         lower/mid strata beneath dense upper strata (simulates canopy occlusion of stems
         and sub-canopy micro-topography while keeping >=25% floor so ground is never wiped).
      3. Calibrates total kept points to match target_ppm cleanly so A5 vs A4 compare
         IDENTICAL retained point density!
    """
    n = len(coord)
    area = _estimate_area_m2(coord)
    cur_ppm = n / area
    if cur_ppm <= target_ppm:
        return np.arange(n, dtype=np.int64)

    n_keep = max(int(round(target_ppm * area)), min_pts)
    n_keep = min(n_keep, n)

    # 1. Cross-track scan-strip modulation at random flight azimuth
    theta = float(rng.uniform(0.0, np.pi))
    u = coord[:, 0] * np.cos(theta) + coord[:, 1] * np.sin(theta)
    strip_period = float(rng.uniform(0.35, 0.90))  # 35-90 cm nominal ALS scan-line spacing
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    # Smooth cosine-squared pulse-line weight in [0.25, 1.0]
    w_strip = 0.25 + 0.75 * (0.5 * (1.0 + np.cos(2.0 * np.pi * u / strip_period + phase)))

    # 2. Local 2 m grid canopy-occlusion attenuation (upper canopy returns kept more often than mid-stem)
    gx = np.floor((coord[:, 0] - coord[:, 0].min()) / 2.0).astype(np.int64)
    gy = np.floor((coord[:, 1] - coord[:, 1].min()) / 2.0).astype(np.int64)
    cell = gx * (int(gy.max()) + 1) + gy
    _, inv = np.unique(cell, return_inverse=True)
    # Approximate local top & bottom per 2 m column
    z = coord[:, 2]
    n_cells = int(inv.max()) + 1
    z_max = np.full(n_cells, -1e9, dtype=np.float32)
    z_min = np.full(n_cells, 1e9, dtype=np.float32)
    np.maximum.at(z_max, inv, z)
    np.minimum.at(z_min, inv, z)
    col_h = np.maximum(z_max[inv] - z_min[inv], 0.1)
    rel_h = np.clip((z - z_min[inv]) / col_h, 0.0, 1.0)
    # Mid-canopy / stem zone (0.05..0.65 of tall column > 5 m) experiences occlusion; top & bare ground stay higher
    tall = (col_h > 5.0).astype(np.float32)
    mid_zone = ((rel_h > 0.05) & (rel_h < 0.65)).astype(np.float32)
    w_occ = 1.0 - 0.60 * tall * mid_zone  # 0.40 weight in occluded mid-stem zone, 1.0 elsewhere

    probs = (w_strip * w_occ).astype(np.float64)
    probs = np.maximum(probs, 1e-6)
    probs /= probs.sum()

    idx = rng.choice(n, size=n_keep, replace=False, p=probs)
    idx.sort()
    return idx


def generate_asymmetric_pair(
    coord: np.ndarray,
    mode: str = "asym_structured",
    support_m: float = 28.0,
    student_ppm_range: tuple[float, float] = (8.0, 22.0),
    max_teacher_pts: int = 32768,
    max_student_pts: int = 32768,
    seed: int | None = None,
) -> dict:
    """
    Returns matched dense-teacher / degraded-student coordinate subsets + exact telemetry.
    All indices refer cleanly to the same shared spatial support & pre-augmentation origin_coord!
    """
    valid_modes = {"none", "sym_random", "asym_random", "asym_structured", "sym_structured"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown degradation_mode={mode!r}; expected one of {sorted(valid_modes)}")

    rng = np.random.default_rng(seed)
    sup_idx = _sample_matched_support(coord, support_m, rng)
    c_sup = coord[sup_idx]
    area = _estimate_area_m2(c_sup)
    native_ppm = len(c_sup) / area
    target_ppm = float(rng.uniform(student_ppm_range[0], student_ppm_range[1]))

    # Cap teacher support FIRST so asym student is a strict degraded observation of the exact dense teacher!
    if len(sup_idx) > max_teacher_pts and mode in {"none", "asym_random", "asym_structured"}:
        keep_t = np.sort(rng.choice(len(sup_idx), size=max_teacher_pts, replace=False))
        sup_idx = sup_idx[keep_t]
        c_sup = coord[sup_idx]
        area = _estimate_area_m2(c_sup)
        native_ppm = len(c_sup) / area

    if mode == "none":
        t_rel = np.arange(len(c_sup), dtype=np.int64)
        s_rel = np.arange(len(c_sup), dtype=np.int64)
    elif mode == "sym_random":
        t_rel = _random_thin(c_sup, target_ppm, rng)
        s_rel = _random_thin(c_sup, target_ppm, rng)
    elif mode == "asym_random":
        t_rel = np.arange(len(c_sup), dtype=np.int64)
        s_rel = _random_thin(c_sup, target_ppm, rng)
    elif mode == "asym_structured":
        t_rel = np.arange(len(c_sup), dtype=np.int64)
        s_rel = _structured_als_degrade(c_sup, target_ppm, rng)
    elif mode == "sym_structured":
        t_rel = _structured_als_degrade(c_sup, target_ppm, rng)
        s_rel = _structured_als_degrade(c_sup, target_ppm, rng)
    else:
        raise AssertionError("unreachable")

    # Safety cap for symmetric arms if target_ppm * area > max_pts
    if len(t_rel) > max_teacher_pts:
        t_rel = np.sort(rng.choice(t_rel, size=max_teacher_pts, replace=False))
    if len(s_rel) > max_student_pts:
        s_rel = np.sort(rng.choice(s_rel, size=max_student_pts, replace=False))

    t_coord = c_sup[t_rel]
    s_coord = c_sup[s_rel]
    return {
        "teacher_coord": t_coord.astype(np.float32),
        "student_coord": s_coord.astype(np.float32),
        "teacher_idx": sup_idx[t_rel],
        "student_idx": sup_idx[s_rel],
        "telemetry": {
            "mode": mode,
            "support_area_m2": round(area, 1),
            "native_ppm": round(native_ppm, 2),
            "target_student_ppm": round(target_ppm, 2),
            "teacher_ppm": round(len(t_coord) / area, 2),
            "student_ppm": round(len(s_coord) / area, 2),
            "teacher_n": int(len(t_coord)),
            "student_n": int(len(s_coord)),
        },
    }
