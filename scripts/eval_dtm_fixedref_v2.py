"""
OROS-JEPA Fixed-Reference + Same-Density + Oracle-Thinning 1 m DTM Evaluator (v2)
==================================================================================================
Design notes:
  1. FIXED NATIVE REFERENCE DTM: builds the 1 m ground-truth raster (x0, y0, nx, ny), native GT elevation
     surface (gt_dtm_nat), native ground slope (gt_sl_nat), and fixed steep (>30 deg) cell mask ONCE on
     the full unthinned native point cloud. All densities (Native, 8 ppm, 4 ppm) and all models are scored
     against this IDENTICAL fixed reference grid, origin, and steep mask!
  2. ORACLE THINNING LOWER BOUND: evaluates the thinned TRUE ground returns against the fixed native DTM
     so sampling-induced degradation is cleanly separated from classification-induced degradation.
  3. SAME-DENSITY DTM (Secondary): retains classification-induced error on the thinned ground reference
     for backward comparability, explicitly separated from fixed-reference error.
  4. COVERAGE & INTERPOLATION DIAGNOSTICS: records ground-cell coverage (all & steep), nearest-neighbor
     interpolation distance median/P95 (m), and valid cell/tile counts.
  5. DISTRIBUTION STATS: reports macro-mean, median, IQR (Q75-Q25), Alpine-6, External-6, and per-catchment.
  6. DECOUPLED TIMING & SEEDS: strictly decouples evaluation thinning seed (`thin_seed`, default 42) from
     training seed, and times model-only forward pass (CUDA-synchronized) separately from total E2E time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

PROJ_ROOT = Path(os.environ.get("PROJ_ROOT", "."))
CODE_DIR = PROJ_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "forpt_pkg") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "forpt_pkg"))


def sha256_file(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _grid_mean_z(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                 x0: float, y0: float, nx: int, ny: int, cell_m: float):
    gx = np.floor((x - x0) / cell_m).astype(np.int32)
    gy = np.floor((y - y0) / cell_m).astype(np.int32)
    inb = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    gx, gy, zv = gx[inb], gy[inb], z[inb]
    z_sum = np.zeros((nx, ny), dtype=np.float64)
    cnt = np.zeros((nx, ny), dtype=np.int32)
    if len(gx) > 0:
        np.add.at(z_sum, (gx, gy), zv)
        np.add.at(cnt, (gx, gy), 1)
    out = np.full((nx, ny), np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = z_sum[ok] / cnt[ok]
    return out, ok


def build_native_reference(xyz_nat: np.ndarray, gt_g_nat: np.ndarray,
                           eval_mask_nat: np.ndarray, steep_m_nat: np.ndarray,
                           cell_m: float = 1.0) -> dict:
    x, y, z = xyz_nat[:, 0], xyz_nat[:, 1], xyz_nat[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    nx = int(np.floor((float(x.max()) - x0) / cell_m)) + 1
    ny = int(np.floor((float(y.max()) - y0) / cell_m)) + 1

    gt_sel = eval_mask_nat & (gt_g_nat == 1)
    if int(gt_sel.sum()) < 50:
        return {"valid": False, "x0": x0, "y0": y0, "nx": nx, "ny": ny, "cell_m": cell_m}

    gt_dtm, gt_ok = _grid_mean_z(x[gt_sel], y[gt_sel], z[gt_sel], x0, y0, nx, ny, cell_m)
    gx_e = np.floor((x[eval_mask_nat] - x0) / cell_m).astype(np.int32)
    gy_e = np.floor((y[eval_mask_nat] - y0) / cell_m).astype(np.int32)
    steep_cnt = np.zeros((nx, ny), dtype=np.int32)
    tot_cnt = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(steep_cnt, (gx_e, gy_e), steep_m_nat[eval_mask_nat].astype(np.int32))
    np.add.at(tot_cnt, (gx_e, gy_e), 1)
    cell_steep = (steep_cnt * 2 >= np.maximum(tot_cnt, 1)) & gt_ok

    _, gt_ni = distance_transform_edt(~gt_ok, return_indices=True)
    gt_filled = gt_dtm[gt_ni[0], gt_ni[1]]
    if nx >= 2 and ny >= 2:
        gz_x, gz_y = np.gradient(gt_filled, cell_m)
        gt_sl = np.degrees(np.arctan(np.hypot(gz_x, gz_y)))
    else:
        gt_sl = np.zeros((nx, ny), dtype=np.float64)

    return {
        "valid": True,
        "x0": x0, "y0": y0, "nx": nx, "ny": ny, "cell_m": cell_m,
        "gt_dtm": gt_dtm, "gt_ok": gt_ok, "gt_sl": gt_sl, "cell_steep": cell_steep,
        "n_all_cells": int(gt_ok.sum()),
        "n_steep_cells": int(cell_steep.sum()),
    }


def score_surface_against_ref(xyz_pts: np.ndarray, pts_mask: np.ndarray, ref: dict) -> dict:
    empty = {
        "all_rmse_cm": None, "all_mae_cm": None,
        "steep_rmse_cm": None, "steep_mae_cm": None, "steep_p95_m": None,
        "steep_slope_err_deg": None,
        "gt_cov_pct": 0.0, "steep_cov_pct": 0.0,
        "interp_dist_median_m": None, "interp_dist_p95_m": None,
        "steep_interp_dist_p95_m": None,
        "n_all_cells": ref.get("n_all_cells", 0),
        "n_steep_cells": ref.get("n_steep_cells", 0),
    }
    if not ref.get("valid", False) or int(pts_mask.sum()) < 20:
        return empty

    x0, y0, nx, ny, cell_m = ref["x0"], ref["y0"], ref["nx"], ref["ny"], ref["cell_m"]
    pr_dtm, pr_ok = _grid_mean_z(
        xyz_pts[pts_mask, 0], xyz_pts[pts_mask, 1], xyz_pts[pts_mask, 2],
        x0, y0, nx, ny, cell_m
    )
    if int(pr_ok.sum()) < 20:
        return empty

    dist_cells, nearest_idx = distance_transform_edt(~pr_ok, return_indices=True)
    dist_m = dist_cells * cell_m
    pr_filled = pr_dtm[nearest_idx[0], nearest_idx[1]]
    if nx >= 2 and ny >= 2:
        pz_x, pz_y = np.gradient(pr_filled, cell_m)
        pr_sl = np.degrees(np.arctan(np.hypot(pz_x, pz_y)))
    else:
        pr_sl = np.zeros((nx, ny), dtype=np.float64)

    gt_ok = ref["gt_ok"]
    gt_dtm = ref["gt_dtm"]
    gt_sl = ref["gt_sl"]
    cell_steep = ref["cell_steep"]

    diff_all = np.abs(pr_filled[gt_ok] - gt_dtm[gt_ok])
    d_all_m = dist_m[gt_ok]
    res = {
        "all_rmse_cm": round(float(np.sqrt(np.mean(diff_all ** 2)) * 100.0), 3),
        "all_mae_cm": round(float(np.mean(diff_all) * 100.0), 3),
        "gt_cov_pct": round(float((gt_ok & pr_ok).sum() / max(gt_ok.sum(), 1) * 100.0), 2),
        "interp_dist_median_m": round(float(np.median(d_all_m)), 3),
        "interp_dist_p95_m": round(float(np.percentile(d_all_m, 95)), 3),
        "n_all_cells": int(gt_ok.sum()),
        "n_steep_cells": int(cell_steep.sum()),
    }
    if int(cell_steep.sum()) >= 20:
        d_st = np.abs(pr_filled[cell_steep] - gt_dtm[cell_steep])
        sl_err = np.abs(pr_sl[cell_steep] - gt_sl[cell_steep])
        res["steep_rmse_cm"] = round(float(np.sqrt(np.mean(d_st ** 2)) * 100.0), 3)
        res["steep_mae_cm"] = round(float(np.mean(d_st) * 100.0), 3)
        res["steep_p95_m"] = round(float(np.percentile(d_st, 95)), 3)
        res["steep_slope_err_deg"] = round(float(np.mean(sl_err)), 3)
        res["steep_cov_pct"] = round(float((cell_steep & pr_ok).sum() / max(cell_steep.sum(), 1) * 100.0), 2)
        res["steep_interp_dist_p95_m"] = round(float(np.percentile(dist_m[cell_steep], 95)), 3)
    else:
        res.update({
            "steep_rmse_cm": None, "steep_mae_cm": None, "steep_p95_m": None,
            "steep_slope_err_deg": None, "steep_cov_pct": 0.0, "steep_interp_dist_p95_m": None,
        })
    return res


def compute_binary_metrics_local(gt_g: np.ndarray, pred_g: np.ndarray, mask: np.ndarray) -> dict:
    if int(mask.sum()) == 0:
        return {"n": 0, "g_iou": None, "g_f1": None, "g_prec": None, "g_rec": None, "oa": None}
    g, p = gt_g[mask], pred_g[mask]
    tp = int(np.sum((g == 1) & (p == 1)))
    fp = int(np.sum((g == 0) & (p == 1)))
    fn = int(np.sum((g == 1) & (p == 0)))
    tn = int(np.sum((g == 0) & (p == 0)))
    return {
        "n": int(mask.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "g_iou": round(tp / max(tp + fp + fn, 1) * 100.0, 3),
        "g_f1": round(2 * tp / max(2 * tp + fp + fn, 1) * 100.0, 3),
        "g_prec": round(tp / max(tp + fp, 1) * 100.0, 3),
        "g_rec": round(tp / max(tp + fn, 1) * 100.0, 3),
        "oa": round((tp + tn) / max(tp + tn + fp + fn, 1) * 100.0, 3),
    }


def _agg_dist(vals: list[float]) -> dict:
    if not vals:
        return {"mean": None, "median": None, "iqr": None, "q25": None, "q75": None, "n": 0}
    a = np.asarray(vals, dtype=np.float64)
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {
        "mean": round(float(np.mean(a)), 3),
        "median": round(float(q50), 3),
        "iqr": round(float(q75 - q25), 3),
        "q25": round(float(q25), 3),
        "q75": round(float(q75), 3),
        "n": int(len(a)),
    }


@torch.no_grad()
def eval_pred_fn_fixedref(
    name: str,
    pred_fn,
    cache_dir: Path,
    target_ppm: float | None,
    thin_seed: int = 42,
    ckpt_path: str | None = None,
    ckpt_sha256: str | None = None,
    cell_m: float = 1.0,
) -> dict:
    idx_data = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    per_tile = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_e2e0 = time.perf_counter()
    model_inf_sec = 0.0
    tot_pts = 0

    for ti, t in enumerate(idx_data["tiles"]):
        arr = np.load(cache_dir / t["npz"])
        xyz_nat = arr["xyz"]
        gt_g_nat = arr["gt_g"].astype(np.int32)
        eval_mask_nat = arr["eval_mask"].astype(bool)
        steep_m_nat = arr["steep_m"].astype(bool)
        under_can_m_nat = arr["under_can_m"].astype(bool)

        # 1. Fixed native 1 m reference surface (IDENTICAL across all densities & models)
        nat_ref = build_native_reference(xyz_nat, gt_g_nat, eval_mask_nat, steep_m_nat, cell_m=cell_m)

        # 2. Deterministic decoupled thinning
        xyz, gt_g = xyz_nat, gt_g_nat
        eval_mask, steep_m, under_can_m = eval_mask_nat, steep_m_nat, under_can_m_nat
        eff_dens = float(t["density_ppm"])
        if target_ppm is not None and eff_dens > target_ppm:
            rng = np.random.default_rng(thin_seed + ti * 997)
            area_m2 = max(float((xyz[:, 0].max() - xyz[:, 0].min()) * (xyz[:, 1].max() - xyz[:, 1].min())), 1.0)
            n_keep = max(int(round(target_ppm * area_m2)), 2048)
            if n_keep < len(xyz):
                sel = np.sort(rng.choice(len(xyz), size=n_keep, replace=False))
                xyz, gt_g = xyz[sel], gt_g[sel]
                eval_mask, steep_m, under_can_m = eval_mask[sel], steep_m[sel], under_can_m[sel]
                eff_dens = len(xyz) / area_m2

        tot_pts += len(xyz)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tm0 = time.perf_counter()
        pred_g = pred_fn(xyz)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        model_inf_sec += (time.perf_counter() - tm0)

        # 3a. Primary: Fixed-Reference DTM error (pred vs FIXED native GT DTM)
        dtm_fixed = score_surface_against_ref(xyz, eval_mask & (pred_g == 1), nat_ref)
        # 3b. Oracle Thinning Lower Bound: thinned TRUE ground vs FIXED native GT DTM
        dtm_oracle = score_surface_against_ref(xyz, eval_mask & (gt_g == 1), nat_ref)
        # 3c. Secondary: Same-Density DTM error (pred vs thinned GT DTM on SAME fixed raster grid!)
        same_ref = build_native_reference(xyz, gt_g, eval_mask, steep_m, cell_m=cell_m)
        dtm_same = score_surface_against_ref(xyz, eval_mask & (pred_g == 1), same_ref)

        per_tile.append({
            **t,
            "eval_density_ppm": round(eff_dens, 2),
            "all": compute_binary_metrics_local(gt_g, pred_g, eval_mask),
            "steep30": compute_binary_metrics_local(gt_g, pred_g, eval_mask & steep_m),
            "under_canopy": compute_binary_metrics_local(gt_g, pred_g, eval_mask & under_can_m),
            "dtm_fixed_ref": dtm_fixed,
            "dtm_oracle_thin": dtm_oracle,
            "dtm_same_density": dtm_same,
        })

    e2e_sec = time.perf_counter() - t_e2e0
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0

    # Aggregate tile -> catchment (macro over tiles per catchment), then catchment-level stats
    c_rows = []
    for cid in sorted({x["catchment_id"] for x in per_tile}):
        sub = [x for x in per_tile if x["catchment_id"] == cid]
        def _m(k1, k2):
            vs = [x[k1][k2] for x in sub if x[k1].get(k2) is not None]
            return round(float(np.mean(vs)), 3) if vs else None
        c_rows.append({
            "catchment_id": cid,
            "domain_type": sub[0]["domain_type"],
            "n_tiles": len(sub),
            "n_steep_cells_total": int(sum(x["dtm_fixed_ref"]["n_steep_cells"] for x in sub)),
            "g_iou": _m("all", "g_iou"),
            "steep30_g_iou": _m("steep30", "g_iou"),
            "under_canopy_g_rec": _m("under_canopy", "g_rec"),
            # Fixed-reference (PRIMARY)
            "fixed_all_rmse_cm": _m("dtm_fixed_ref", "all_rmse_cm"),
            "fixed_steep_rmse_cm": _m("dtm_fixed_ref", "steep_rmse_cm"),
            "fixed_steep_mae_cm": _m("dtm_fixed_ref", "steep_mae_cm"),
            "fixed_steep_p95_m": _m("dtm_fixed_ref", "steep_p95_m"),
            "fixed_steep_slope_err_deg": _m("dtm_fixed_ref", "steep_slope_err_deg"),
            "fixed_gt_cov_pct": _m("dtm_fixed_ref", "gt_cov_pct"),
            "fixed_steep_cov_pct": _m("dtm_fixed_ref", "steep_cov_pct"),
            "fixed_interp_dist_p95_m": _m("dtm_fixed_ref", "interp_dist_p95_m"),
            # Oracle thinning lower bound
            "oracle_steep_rmse_cm": _m("dtm_oracle_thin", "steep_rmse_cm"),
            "oracle_steep_slope_err_deg": _m("dtm_oracle_thin", "steep_slope_err_deg"),
            "oracle_steep_cov_pct": _m("dtm_oracle_thin", "steep_cov_pct"),
            # Same-density (SECONDARY, backward-compatible)
            "same_all_rmse_cm": _m("dtm_same_density", "all_rmse_cm"),
            "same_steep_rmse_cm": _m("dtm_same_density", "steep_rmse_cm"),
            "same_steep_slope_err_deg": _m("dtm_same_density", "steep_slope_err_deg"),
        })

    def _stats(k):
        vs = [c[k] for c in c_rows if c[k] is not None]
        alp = [c[k] for c in c_rows if (not c["catchment_id"].endswith("_EXT")) and c[k] is not None]
        ext = [c[k] for c in c_rows if c["catchment_id"].endswith("_EXT") and c[k] is not None]
        st = _agg_dist(vs)
        st["alpine6_mean"] = round(float(np.mean(alp)), 3) if alp else None
        st["external6_mean"] = round(float(np.mean(ext)), 3) if ext else None
        return st

    summ = {
        "model_name": name,
        "target_ppm": target_ppm,
        "thin_seed": thin_seed,
        "cell_m": cell_m,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "ckpt_sha256": ckpt_sha256 or sha256_file(ckpt_path),
        "n_catchments": len(c_rows),
        "n_tiles": len(per_tile),
        "total_points": int(tot_pts),
        # Headline flat fields + full distribution objects
        "macro_g_iou": _stats("g_iou")["mean"],
        "macro_steep30_g_iou": _stats("steep30_g_iou")["mean"],
        "macro_under_canopy_g_rec": _stats("under_canopy_g_rec")["mean"],
        "alpine6_g_iou": _stats("g_iou")["alpine6_mean"],
        "external6_g_iou": _stats("g_iou")["external6_mean"],
        # Fixed-reference DTM (PRIMARY)
        "fixed_steep_rmse_cm": _stats("fixed_steep_rmse_cm"),
        "fixed_all_rmse_cm": _stats("fixed_all_rmse_cm"),
        "fixed_steep_mae_cm": _stats("fixed_steep_mae_cm"),
        "fixed_steep_p95_m": _stats("fixed_steep_p95_m"),
        "fixed_steep_slope_err_deg": _stats("fixed_steep_slope_err_deg"),
        "fixed_gt_cov_pct": _stats("fixed_gt_cov_pct"),
        "fixed_steep_cov_pct": _stats("fixed_steep_cov_pct"),
        "fixed_interp_dist_p95_m": _stats("fixed_interp_dist_p95_m"),
        # Oracle thinning lower bound
        "oracle_steep_rmse_cm": _stats("oracle_steep_rmse_cm"),
        "oracle_steep_slope_err_deg": _stats("oracle_steep_slope_err_deg"),
        "oracle_steep_cov_pct": _stats("oracle_steep_cov_pct"),
        # Same-density DTM (SECONDARY)
        "same_steep_rmse_cm": _stats("same_steep_rmse_cm"),
        "same_steep_slope_err_deg": _stats("same_steep_slope_err_deg"),
        # Separate model-only vs E2E throughput
        "model_inf_sec": round(model_inf_sec, 3),
        "model_pts_per_sec": round(tot_pts / max(model_inf_sec, 1e-6), 0),
        "e2e_sec": round(e2e_sec, 3),
        "e2e_pts_per_sec": round(tot_pts / max(e2e_sec, 1e-6), 0),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "per_catchment": c_rows,
    }
    lbl = f"{target_ppm:.0f}ppm" if target_ppm else "NATIVE"
    fr = summ["fixed_steep_rmse_cm"]
    orc = summ["oracle_steep_rmse_cm"]
    sd = summ["same_steep_rmse_cm"]
    print(
        f"[{lbl:<6} | {name:<28}] G={summ['macro_g_iou']:.2f}% Steep={summ['macro_steep30_g_iou']:.2f}% | "
        f"FixedRMSE={fr['mean']:.1f}cm (med={fr['median']:.1f}, IQR={fr['iqr']:.1f}) "
        f"[Oracle={orc['mean']:.1f}cm | SameDens={sd['mean']:.1f}cm] | "
        f"Cov={summ['fixed_steep_cov_pct']['mean']:.1f}% | "
        f"Model={summ['model_pts_per_sec']/1e3:.0f}k E2E={summ['e2e_pts_per_sec']/1e3:.0f}k pts/s | "
        f"VRAM={summ['peak_vram_mb']:.0f}MB",
        flush=True,
    )
    return summ


def eval_litept_ckpt(name: str, ckpt_path: Path, cache_dir: Path, thin_seed: int = 42) -> dict:
    from forpt.models import build_model
    from forpt.utils.config import Config
    from run_als_transfer_12c import force_native_spconv, predict_chunk30m

    cfg = Config.fromfile(str(CODE_DIR / "configs" / "semseg-forinstancev2-linprobe-bench.py"))
    cfg.model.num_classes = 2
    cfg.model.freeze_backbone = False
    model = build_model(cfg.model).cuda()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    force_native_spconv(model)
    model.eval()
    csha = sha256_file(ckpt_path)
    fn = lambda xyz: (predict_chunk30m(model, xyz, grid_size=0.05, chunk_m=30.0) == 0).astype(np.int32)
    res = {
        "native": eval_pred_fn_fixedref(name, fn, cache_dir, None, thin_seed, str(ckpt_path), csha),
        "als_8ppm": eval_pred_fn_fixedref(name, fn, cache_dir, 8.0, thin_seed, str(ckpt_path), csha),
        "als_4ppm": eval_pred_fn_fixedref(name, fn, cache_dir, 4.0, thin_seed, str(ckpt_path), csha),
    }
    del model
    torch.cuda.empty_cache()
    return res


def eval_malibu_ckpt(name: str, ckpt_path: Path, cache_dir: Path, thin_seed: int = 42) -> dict:
    if str(CODE_DIR / "malibu3d_pkg") not in sys.path:
        sys.path.insert(0, str(CODE_DIR / "malibu3d_pkg"))
    from run_malibu3d_ft_12c import load_pretrained_malibu_ptv3, predict_malibu_chunk30m

    model = load_pretrained_malibu_ptv3()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    csha = sha256_file(ckpt_path)
    fn = lambda xyz: (predict_malibu_chunk30m(model, xyz, grid_size=0.10, chunk_m=30.0) == 0).astype(np.int32)
    res = {
        "native": eval_pred_fn_fixedref(name, fn, cache_dir, None, thin_seed, str(ckpt_path), csha),
        "als_8ppm": eval_pred_fn_fixedref(name, fn, cache_dir, 8.0, thin_seed, str(ckpt_path), csha),
        "als_4ppm": eval_pred_fn_fixedref(name, fn, cache_dir, 4.0, thin_seed, str(ckpt_path), csha),
    }
    del model
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single_litept", "single_malibu", "sweep_all"], default="sweep_all")
    ap.add_argument("--name", default="model")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--thin-seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=str(PROJ_ROOT / "benchmarks" / "global_12catchments" / "cached_48tiles_v1"))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    if args.mode == "single_litept":
        out = eval_litept_ckpt(args.name, Path(args.ckpt), cache_dir, args.thin_seed)
    elif args.mode == "single_malibu":
        out = eval_malibu_ckpt(args.name, Path(args.ckpt), cache_dir, args.thin_seed)
    else:
        from eval_malibu_and_pmf8_cached12 import b5_pmf
        out = {}
        out["B5_PMF"] = {
            "native": eval_pred_fn_fixedref("B5_PMF", b5_pmf, cache_dir, None, args.thin_seed),
            "als_8ppm": eval_pred_fn_fixedref("B5_PMF", b5_pmf, cache_dir, 8.0, args.thin_seed),
            "als_4ppm": eval_pred_fn_fixedref("B5_PMF", b5_pmf, cache_dir, 4.0, args.thin_seed),
        }
        runs_dir = PROJ_ROOT / "benchmarks" / "runs_als_transfer_12c"
        for mname in ["T3FT_B0_scratch", "T3FT_B1_forpt_e30", "T3FT_FD_A5_asym_structured"]:
            p = runs_dir / mname / "model_best.pth"
            if p.is_file():
                out[mname] = eval_litept_ckpt(mname, p, cache_dir, args.thin_seed)
        for mname in ["T3LP_B3_MALiBU3D_PTv3", "T3FT_B3_MALiBU3D_PTv3"]:
            p = runs_dir / mname / "model_best.pth"
            if p.is_file():
                out[mname] = eval_malibu_ckpt(mname, p, cache_dir, args.thin_seed)
        bo_dir = PROJ_ROOT / "benchmarks" / "runs_jepa_bakeoff"
        for mname in ["BO_pure_jepa_T3FT", "BO_hybrid_jepa_nogeom_T3FT", "BO_hybrid_jepa_T3FT", "BO_oros_jepa_40km2_T3FT"]:
            p = bo_dir / mname / "model_best.pth"
            if p.is_file():
                out[mname] = eval_litept_ckpt(mname, p, cache_dir, args.thin_seed)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"[DONE] Saved fixed-reference DTM results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
