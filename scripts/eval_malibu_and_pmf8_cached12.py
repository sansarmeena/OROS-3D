"""
Evaluate B3 MALiBU3D (PTv3, geometry-only XYZ) AND B5_PMF (classical geometric filter)
on our exact cached 48 sealed 12-catchment global benchmark windows at BOTH:
  - Native operational ALS (11-49 pts/m²)
  - Ultra-sparse legacy national ALS (8 pts/m²)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import grey_opening

PROJ_ROOT = Path(os.environ.get("PROJ_ROOT", "."))
CODE_DIR = PROJ_ROOT / "code"
CACHE_DIR = PROJ_ROOT / "cache"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "malibu3d_pkg"))

import torch_scatter  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.utils.config import Config  # noqa: E402


def center_shift(c: np.ndarray, apply_z: bool = True) -> np.ndarray:
    c = c.copy()
    xmin, ymin, zmin = c.min(axis=0)
    xmax, ymax, _ = c.max(axis=0)
    c -= np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, zmin if apply_z else 0.0], dtype=np.float32)
    return c


def fast_voxel_unique(gc: np.ndarray):
    g0 = gc - gc.min(axis=0, keepdims=True)
    keys = (g0[:, 0].astype(np.int64) << 42) | (g0[:, 1].astype(np.int64) << 21) | g0[:, 2].astype(np.int64)
    _, uniq_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
    return uniq_idx, inv_idx


def load_ptv3():
    from huggingface_hub import hf_hub_download
    ckpt_path = hf_hub_download(
        repo_id="LouisGeist/MALiBU3D-backbones",
        filename="ptv3/model.pth",
        cache_dir=str(CACHE_DIR / "huggingface"),
    )
    cfg = Config.fromfile(str(CODE_DIR / "malibu3d_pkg" / "configs" / "malibu3d" / "multi-ptv3-v1m0-malibu3d.py"))
    if "enable_flash" in cfg.model.backbone:
        cfg.model.backbone.enable_flash = False
    if "shuffle_orders" in cfg.model.backbone:
        cfg.model.backbone.shuffle_orders = False
    model = build_model(cfg.model).cuda()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_malibu(model, xyz: np.ndarray, grid_size: float = 0.10) -> np.ndarray:
    n = len(xyz)
    color = np.zeros((n, 3), dtype=np.float32)
    strength = np.zeros((n, 1), dtype=np.float32)
    c_loc = (xyz - xyz.mean(axis=0, keepdims=True)).astype(np.float32)
    c0 = center_shift(c_loc, apply_z=True)
    c0[:, 2] -= c0[:, 2].min()
    gc = np.floor((c0 - c0.min(axis=0, keepdims=True)) / grid_size).astype(np.int64)
    uniq_idx, inv_idx = fast_voxel_unique(gc)
    c_v = center_shift(c0[uniq_idx], apply_z=False)
    gc_v = gc[uniq_idx]
    n_vox = len(c_v)
    feat_np = np.concatenate([c_v * 0.01, color[uniq_idx], strength[uniq_idx]], axis=1).astype(np.float32)
    inp = dict(
        coord=torch.from_numpy(c_v).cuda(),
        grid_coord=torch.from_numpy(gc_v).cuda(),
        feat=torch.from_numpy(feat_np).cuda(),
        offset=torch.tensor([n_vox], device="cuda", dtype=torch.long),
        grid_size=torch.tensor([grid_size], device="cuda", dtype=torch.float32),
        color_mask=torch.ones(n_vox, device="cuda", dtype=torch.bool),
        color_feat_start=3, color_feat_end=6,
        strength_mask=torch.ones(n_vox, device="cuda", dtype=torch.bool),
        strength_feat_start=6, strength_feat_end=7,
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model._fill_masked_feat_with_learned_value(inp)
        feat, _ = model._forward_backbone(inp)
        seg_logits = model.seg_heads["segment"](feat)
    pred_v = seg_logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
    seg = pred_v[inv_idx]
    del inp, feat, seg_logits
    return np.isin(seg, [2, 3, 13, 14]).astype(np.int32)


def b5_pmf(xyz: np.ndarray) -> np.ndarray:
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    cell = 1.0
    gx = np.floor((x - x0) / cell).astype(np.int32)
    gy = np.floor((y - y0) / cell).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    zmin = np.full((nx, ny), np.inf, dtype=np.float32)
    np.minimum.at(zmin, (gx, gy), z)
    valid = np.isfinite(zmin)
    med = float(np.median(zmin[valid])) if valid.any() else 0.0
    surf = np.where(valid, zmin, med)
    surf_o = np.minimum(grey_opening(surf, size=(3, 3)), surf)
    surf_o2 = grey_opening(surf_o, size=(7, 7))
    dzx, dzy = np.gradient(surf_o, cell)
    loc_slope = np.hypot(dzx, dzy)
    ref = np.where(loc_slope > 0.5, surf_o, np.minimum(surf_o, surf_o2 + 0.6))
    thresh = 0.45 + 0.35 * np.clip(loc_slope, 0.0, 1.5)
    return ((z - ref[gx, gy]) <= thresh[gx, gy]).astype(np.int32)


def compute_binary_metrics(gt_g: np.ndarray, pred_g: np.ndarray, mask: np.ndarray) -> dict:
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


def eval_regime(model, cache_dir: Path, target_ppm: float | None, seed: int = 42) -> dict:
    idx_data = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    out_by_m = {"B3_MALiBU3D_PTv3": [], "B5_PMF": []}
    for ti, t in enumerate(idx_data["tiles"]):
        arr = np.load(cache_dir / t["npz"])
        xyz = arr["xyz"]
        gt_g = arr["gt_g"].astype(np.int32)
        eval_mask = arr["eval_mask"].astype(bool)
        steep_m = arr["steep_m"].astype(bool)
        under_can_m = arr["under_can_m"].astype(bool)
        eff_dens = float(t["density_ppm"])
        if target_ppm is not None and eff_dens > target_ppm:
            rng = np.random.default_rng(seed + ti * 997)
            area_m2 = max(float((xyz[:, 0].max() - xyz[:, 0].min()) * (xyz[:, 1].max() - xyz[:, 1].min())), 1.0)
            n_keep = max(int(round(target_ppm * area_m2)), 2048)
            if n_keep < len(xyz):
                sel = np.sort(rng.choice(len(xyz), size=n_keep, replace=False))
                xyz, gt_g = xyz[sel], gt_g[sel]
                eval_mask, steep_m, under_can_m = eval_mask[sel], steep_m[sel], under_can_m[sel]
                eff_dens = len(xyz) / area_m2
        for mname, pred_g in [("B3_MALiBU3D_PTv3", predict_malibu(model, xyz)), ("B5_PMF", b5_pmf(xyz))]:
            out_by_m[mname].append({
                **t, "eval_density_ppm": round(eff_dens, 2),
                "all": compute_binary_metrics(gt_g, pred_g, eval_mask),
                "steep30": compute_binary_metrics(gt_g, pred_g, eval_mask & steep_m),
                "under_canopy": compute_binary_metrics(gt_g, pred_g, eval_mask & under_can_m),
            })
        torch.cuda.empty_cache()

    res = {}
    for mname, per_tile in out_by_m.items():
        c_rows = []
        for cid in sorted({x["catchment_id"] for x in per_tile}):
            sub = [x for x in per_tile if x["catchment_id"] == cid]
            g_vals = [x["all"]["g_iou"] for x in sub if x["all"]["g_iou"] is not None]
            s_vals = [x["steep30"]["g_iou"] for x in sub if x["steep30"]["g_iou"] is not None]
            u_vals = [x["under_canopy"]["g_rec"] for x in sub if x["under_canopy"]["g_rec"] is not None]
            c_rows.append({
                "catchment_id": cid, "domain_type": sub[0]["domain_type"],
                "g_iou": round(float(np.mean(g_vals)), 3) if g_vals else None,
                "steep30_g_iou": round(float(np.mean(s_vals)), 3) if s_vals else None,
                "under_canopy_g_rec": round(float(np.mean(u_vals)), 3) if u_vals else None,
            })
        alp = [c["g_iou"] for c in c_rows if not c["catchment_id"].endswith("_EXT")]
        ext = [c["g_iou"] for c in c_rows if c["catchment_id"].endswith("_EXT")]
        summ = {
            "n_catchments": len(c_rows),
            "macro_g_iou": round(float(np.mean([c["g_iou"] for c in c_rows])), 3),
            "macro_steep30_g_iou": round(float(np.mean([c["steep30_g_iou"] for c in c_rows if c["steep30_g_iou"] is not None])), 3),
            "macro_under_canopy_g_rec": round(float(np.mean([c["under_canopy_g_rec"] for c in c_rows if c["under_canopy_g_rec"] is not None])), 3),
            "alpine6_g_iou": round(float(np.mean(alp)), 3),
            "external6_g_iou": round(float(np.mean(ext)), 3),
            "per_catchment": c_rows,
        }
        res[mname] = {"summary": summ, "per_tile": per_tile}
        lbl = f"{target_ppm}ppm" if target_ppm else "NATIVE"
        print(f"[{lbl:<6} | {mname:<18}] G_IoU={summ['macro_g_iou']:.2f}% | Steep>30={summ['macro_steep30_g_iou']:.2f}% | "
              f"UnderCan={summ['macro_under_canopy_g_rec']:.2f}% | Alpine6={summ['alpine6_g_iou']:.2f}% | Ext6={summ['external6_g_iou']:.2f}%", flush=True)
    return res


def main():
    t0 = time.perf_counter()
    cache_dir = PROJ_ROOT / "benchmarks" / "global_12catchments" / "cached_48tiles_v1"
    model = load_ptv3()
    out = {
        "native": eval_regime(model, cache_dir, None),
        "als_8ppm": eval_regime(model, cache_dir, 8.0),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = PROJ_ROOT / "benchmarks" / "runs_als_transfer_12c" / "B3_MALiBU3D_and_B5_PMF_eval12.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"[DONE] Saved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
