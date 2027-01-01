"""
Fair Head-to-Head MALiBU3D (PTv3, 46M params) Transfer Probe & Fine-Tune on 20 Alpine Tiles
============================================================================================
Trains BOTH:
  - T3LP_B3_MALiBU3D_PTv3 (Frozen PTv3 backbone + 2-class linear head)
  - T3FT_B3_MALiBU3D_PTv3 (End-to-End PTv3 fine-tuning, differential LR 2e-4 / 2e-3)
on the BIT-EXACT same 20 Alpine tiles (240 train + 48 val patches, alpine_als_transfer_v1)
used by ForPT & OROS-3D, then evaluates ZERO-SHOT across all 12 sealed global catchments at:
  - Native operational ALS (11-49 ppm)
  - Ultra-sparse national ALS (8 ppm)
  - Extreme sparse legacy ALS (4 ppm)
AND computes geomorphological Bare-Earth 1m DTM Elevation RMSE (cm), MAE (cm), P95 error (m),
and Slope Error (deg) on steep (>30 deg) terrain + exact throughput & peak VRAM!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJ_ROOT = Path(os.environ.get("PROJ_ROOT", "."))
CODE_DIR = PROJ_ROOT / "code"
CACHE_DIR = PROJ_ROOT / "cache"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "malibu3d_pkg"))

import torch_scatter  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.utils.config import Config  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def center_shift(c: np.ndarray, apply_z: bool = True) -> np.ndarray:
    c = c.astype(np.float32, copy=True)
    xmin, ymin, zmin = c.min(axis=0)
    xmax, ymax, _ = c.max(axis=0)
    c -= np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, zmin if apply_z else 0.0], dtype=np.float32)
    return c


def fast_voxel_unique(gc: np.ndarray):
    g0 = gc - gc.min(axis=0, keepdims=True)
    keys = (g0[:, 0].astype(np.int64) << 42) | (g0[:, 1].astype(np.int64) << 21) | g0[:, 2].astype(np.int64)
    _, uniq_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
    return uniq_idx, inv_idx


def prepare_malibu_voxel(coord: np.ndarray, segment: np.ndarray | None = None, grid_size: float = 0.10):
    c_loc = (coord - coord.mean(axis=0, keepdims=True)).astype(np.float32)
    c0 = center_shift(c_loc, apply_z=True)
    c0[:, 2] -= c0[:, 2].min()
    gc = np.floor((c0 - c0.min(axis=0, keepdims=True)) / grid_size).astype(np.int64)
    uniq_idx, inv_idx = fast_voxel_unique(gc)
    c_v = center_shift(c0[uniq_idx], apply_z=False)
    gc_v = gc[uniq_idx]
    n_vox = len(c_v)
    feat_np = np.zeros((n_vox, 7), dtype=np.float32)
    feat_np[:, :3] = c_v * 0.01
    seg_v = segment[uniq_idx] if segment is not None else None
    return c_v, gc_v, feat_np, seg_v, inv_idx


class AlpineALSMalibuDataset(Dataset):
    def __init__(self, data_root: Path, split: str, train: bool = True, max_pts: int = 65536,
                 grid_size: float = 0.10, sparse_aug: bool = False):
        all_dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
        assert len(all_dirs) > 0, f"No patches in {data_root / split}"
        self.dirs = all_dirs
        self.train = train
        self.max_pts = max_pts
        self.grid_size = grid_size
        self.sparse_aug = bool(sparse_aug)
        self.cache = {}
        for d in all_dirs:
            c = np.load(d / "coord.npy").astype(np.float32)
            s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)
            self.cache[d.name] = (c, s)

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx):
        c, s = self.cache[self.dirs[idx].name]
        c, s = c.copy(), s.copy()
        if self.train:
            if self.sparse_aug:
                from sparse_thin_aug import apply_oros_multiscale_sparse_aug
                c, s = apply_oros_multiscale_sparse_aug(c, s, min_pts=2048)
            ang = np.random.uniform(-np.pi, np.pi)
            ca, sa = np.cos(ang), np.sin(ang)
            rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float32)
            c = c @ rot.T
            c *= np.random.uniform(0.92, 1.08)
            if np.random.rand() < 0.5:
                c[:, 0] = -c[:, 0]
            c += np.clip(np.random.normal(0, 0.01, c.shape), -0.03, 0.03).astype(np.float32)
        c_v, gc_v, feat_v, seg_v, _ = prepare_malibu_voxel(c, s, self.grid_size)
        if len(c_v) > self.max_pts:
            sel = np.random.choice(len(c_v), self.max_pts, replace=False)
            c_v, gc_v, feat_v, seg_v = c_v[sel], gc_v[sel], feat_v[sel], seg_v[sel]
        return {
            "coord": torch.from_numpy(c_v),
            "grid_coord": torch.from_numpy(gc_v),
            "feat": torch.from_numpy(feat_v),
            "segment": torch.from_numpy(seg_v),
        }


def collate_malibu(batch, grid_size: float = 0.10):
    coords, gcoords, feats, segs, offs = [], [], [], [], []
    cur = 0
    for b in batch:
        n = b["coord"].shape[0]
        coords.append(b["coord"]); gcoords.append(b["grid_coord"])
        feats.append(b["feat"]); segs.append(b["segment"])
        cur += n; offs.append(cur)
    n_tot = cur
    return {
        "coord": torch.cat(coords, dim=0),
        "grid_coord": torch.cat(gcoords, dim=0),
        "feat": torch.cat(feats, dim=0),
        "segment": torch.cat(segs, dim=0),
        "offset": torch.tensor(offs, dtype=torch.long),
        "grid_size": torch.tensor([grid_size], dtype=torch.float32),
        "color_mask": torch.ones(n_tot, dtype=torch.bool),
        "color_feat_start": 3, "color_feat_end": 6,
        "strength_mask": torch.ones(n_tot, dtype=torch.bool),
        "strength_feat_start": 6, "strength_feat_end": 7,
    }


class MalibuBinaryAdapter(nn.Module):
    """Wraps pretrained MALiBU3D PTv3 backbone with a clean 2-class Ground/Veg linear head."""
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model
        seg_head = base_model.seg_heads["segment"]
        in_ch = getattr(seg_head, "in_features", None) or getattr(seg_head, "in_channels", None)
        assert in_ch is not None, f"Cannot infer feature dim from {type(seg_head)}"
        self.bin_head = nn.Linear(in_ch, 2)

    def forward(self, inp: dict) -> torch.Tensor:
        self.base._fill_masked_feat_with_learned_value(inp)
        feat, _ = self.base._forward_backbone(inp)
        return self.bin_head(feat)


def load_pretrained_malibu_ptv3():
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
    base = build_model(cfg.model)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
    return MalibuBinaryAdapter(base).cuda()


def compute_dtm_metrics(xyz: np.ndarray, gt_g: np.ndarray, pred_g: np.ndarray,
                        eval_mask: np.ndarray, steep_m: np.ndarray, cell_m: float = 1.0) -> dict:
    """
    Compute 1 m Bare-Earth DTM Elevation Error (cm) & Slope Error (deg) on evaluated cells
    and strictly on steep (>30 deg) cells where BOTH GT and Pred have ground returns.
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    gx = np.floor((x - x0) / cell_m).astype(np.int32)
    gy = np.floor((y - y0) / cell_m).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1

    gt_sel = eval_mask & (gt_g == 1)
    pr_sel = eval_mask & (pred_g == 1)
    if int(gt_sel.sum()) < 50 or int(pr_sel.sum()) < 50:
        return {"all_rmse_cm": None, "all_mae_cm": None, "steep_rmse_cm": None,
                "steep_mae_cm": None, "steep_p95_m": None, "steep_slope_err_deg": None, "gt_cov_pct": 0.0}

    def grid_mean_z(mask):
        z_sum = np.zeros((nx, ny), dtype=np.float64)
        cnt = np.zeros((nx, ny), dtype=np.int32)
        np.add.at(z_sum, (gx[mask], gy[mask]), z[mask])
        np.add.at(cnt, (gx[mask], gy[mask]), 1)
        out = np.full((nx, ny), np.nan, dtype=np.float64)
        ok = cnt > 0
        out[ok] = z_sum[ok] / cnt[ok]
        return out, ok

    # Fill missing pred ground cells via nearest valid cell (standard DTM interpolation fallback)
    from scipy.ndimage import distance_transform_edt
    gt_dtm, gt_ok = grid_mean_z(gt_sel)
    pr_dtm, pr_ok = grid_mean_z(pr_sel)

    # Steepness mask per 1m cell (majority of steep points in cell)
    steep_cnt = np.zeros((nx, ny), dtype=np.int32)
    tot_cnt = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(steep_cnt, (gx[eval_mask], gy[eval_mask]), steep_m[eval_mask].astype(np.int32))
    np.add.at(tot_cnt, (gx[eval_mask], gy[eval_mask]), 1)
    cell_steep = (steep_cnt * 2 >= np.maximum(tot_cnt, 1)) & gt_ok

    # Interpolate empty predicted-ground cells using nearest predicted ground cell
    # (penalizes missed ground under canopy / steep slopes honestly like a real DTM!)
    _, nearest_idx = distance_transform_edt(~pr_ok, return_indices=True)
    pr_filled = pr_dtm[nearest_idx[0], nearest_idx[1]]

    # Also fill GT for gradient computation only on valid neighborhood
    _, gt_ni = distance_transform_edt(~gt_ok, return_indices=True)
    gt_filled = gt_dtm[gt_ni[0], gt_ni[1]]
    gz_x, gz_y = np.gradient(gt_filled, cell_m)
    pz_x, pz_y = np.gradient(pr_filled, cell_m)
    gt_sl = np.degrees(np.arctan(np.hypot(gz_x, gz_y)))
    pr_sl = np.degrees(np.arctan(np.hypot(pz_x, pz_y)))

    diff_all = np.abs(pr_filled[gt_ok] - gt_dtm[gt_ok])
    res = {
        "all_rmse_cm": round(float(np.sqrt(np.mean(diff_all ** 2)) * 100.0), 2),
        "all_mae_cm": round(float(np.mean(diff_all) * 100.0), 2),
        "gt_cov_pct": round(float((gt_ok & pr_ok).sum() / max(gt_ok.sum(), 1) * 100.0), 2),
    }
    if int(cell_steep.sum()) >= 20:
        d_st = np.abs(pr_filled[cell_steep] - gt_dtm[cell_steep])
        sl_err = np.abs(pr_sl[cell_steep] - gt_sl[cell_steep])
        res["steep_rmse_cm"] = round(float(np.sqrt(np.mean(d_st ** 2)) * 100.0), 2)
        res["steep_mae_cm"] = round(float(np.mean(d_st) * 100.0), 2)
        res["steep_p95_m"] = round(float(np.percentile(d_st, 95)), 3)
        res["steep_slope_err_deg"] = round(float(np.mean(sl_err)), 2)
    else:
        res.update({"steep_rmse_cm": None, "steep_mae_cm": None, "steep_p95_m": None, "steep_slope_err_deg": None})
    return res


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


@torch.no_grad()
def predict_malibu_chunk30m(model: MalibuBinaryAdapter, xyz: np.ndarray, grid_size: float = 0.10, chunk_m: float = 30.0) -> np.ndarray:
    """Predict binary Ground (0) vs Veg (1) using exact same 30x30m chunking as LitePT."""
    n = len(xyz)
    out_pred = np.full(n, 1, dtype=np.uint8)
    x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    cx = np.floor((xyz[:, 0] - x0) / chunk_m).astype(np.int32)
    cy = np.floor((xyz[:, 1] - y0) / chunk_m).astype(np.int32)
    cell_id = cx * (int(cy.max()) + 1) + cy
    order = np.argsort(cell_id, kind="mergesort")
    splits = np.flatnonzero(np.diff(cell_id[order])) + 1
    for g_idx in np.split(order, splits):
        if len(g_idx) < 32:
            out_pred[g_idx] = 0
            continue
        c_v, gc_v, feat_v, _, inv = prepare_malibu_voxel(xyz[g_idx], None, grid_size)
        n_vox = len(c_v)
        inp = {
            "coord": torch.from_numpy(c_v).cuda(non_blocking=True),
            "grid_coord": torch.from_numpy(gc_v).cuda(non_blocking=True),
            "feat": torch.from_numpy(feat_v).cuda(non_blocking=True),
            "offset": torch.tensor([n_vox], device="cuda", dtype=torch.long),
            "grid_size": torch.tensor([grid_size], device="cuda", dtype=torch.float32),
            "color_mask": torch.ones(n_vox, device="cuda", dtype=torch.bool),
            "color_feat_start": 3, "color_feat_end": 6,
            "strength_mask": torch.ones(n_vox, device="cuda", dtype=torch.bool),
            "strength_feat_start": 6, "strength_feat_end": 7,
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
        v_pred = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        out_pred[g_idx] = v_pred[inv]
    return out_pred


@torch.no_grad()
def evaluate_val(model: MalibuBinaryAdapter, val_ds: AlpineALSMalibuDataset) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    for c, s in val_ds.cache.values():
        c_v, gc_v, feat_v, _, inv = prepare_malibu_voxel(c, None, val_ds.grid_size)
        n_vox = len(c_v)
        inp = {
            "coord": torch.from_numpy(c_v).cuda(),
            "grid_coord": torch.from_numpy(gc_v).cuda(),
            "feat": torch.from_numpy(feat_v).cuda(),
            "offset": torch.tensor([n_vox], device="cuda", dtype=torch.long),
            "grid_size": torch.tensor([val_ds.grid_size], device="cuda", dtype=torch.float32),
            "color_mask": torch.ones(n_vox, device="cuda", dtype=torch.bool),
            "color_feat_start": 3, "color_feat_end": 6,
            "strength_mask": torch.ones(n_vox, device="cuda", dtype=torch.bool),
            "strength_feat_start": 6, "strength_feat_end": 7,
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
        pred = logits.argmax(dim=1).cpu().numpy()[inv]
        valid = (s == 0) | (s == 1)
        gt_g = (s[valid] == 0)
        pr_g = (pred[valid] == 0)
        tp += int(np.sum(gt_g & pr_g))
        fp += int(np.sum((~gt_g) & pr_g))
        fn += int(np.sum(gt_g & (~pr_g)))
        tn += int(np.sum((~gt_g) & (~pr_g)))
    iou_g = tp / max(tp + fp + fn, 1) * 100.0
    iou_v = tn / max(tn + fp + fn, 1) * 100.0
    return {"g_iou": round(iou_g, 2), "v_iou": round(iou_v, 2), "miou": round(0.5 * (iou_g + iou_v), 2)}


@torch.no_grad()
def evaluate_cached_12c_full(model: MalibuBinaryAdapter, cache_dir: Path, target_ppm: float | None, seed: int = 42) -> dict:
    model.eval()
    idx_data = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    per_tile = []
    torch.cuda.reset_peak_memory_stats()
    t_inf0 = time.perf_counter()
    tot_pts = 0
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
        tot_pts += len(xyz)
        pred_cls = predict_malibu_chunk30m(model, xyz, grid_size=0.10, chunk_m=30.0)
        pred_g = (pred_cls == 0).astype(np.int32)
        per_tile.append({
            **t,
            "eval_density_ppm": round(eff_dens, 2),
            "all": compute_binary_metrics(gt_g, pred_g, eval_mask),
            "steep30": compute_binary_metrics(gt_g, pred_g, eval_mask & steep_m),
            "under_canopy": compute_binary_metrics(gt_g, pred_g, eval_mask & under_can_m),
            "dtm": compute_dtm_metrics(xyz, gt_g, pred_g, eval_mask, steep_m, cell_m=1.0),
        })
    inf_sec = time.perf_counter() - t_inf0
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6

    c_rows = []
    for cid in sorted({x["catchment_id"] for x in per_tile}):
        sub = [x for x in per_tile if x["catchment_id"] == cid]
        def _m(k1, k2):
            vs = [x[k1][k2] for x in sub if x[k1].get(k2) is not None]
            return round(float(np.mean(vs)), 3) if vs else None
        c_rows.append({
            "catchment_id": cid, "domain_type": sub[0]["domain_type"],
            "g_iou": _m("all", "g_iou"),
            "steep30_g_iou": _m("steep30", "g_iou"),
            "under_canopy_g_rec": _m("under_canopy", "g_rec"),
            "dtm_all_rmse_cm": _m("dtm", "all_rmse_cm"),
            "dtm_steep_rmse_cm": _m("dtm", "steep_rmse_cm"),
            "dtm_steep_mae_cm": _m("dtm", "steep_mae_cm"),
            "dtm_steep_p95_m": _m("dtm", "steep_p95_m"),
            "dtm_steep_slope_err_deg": _m("dtm", "steep_slope_err_deg"),
        })

    def _macro(k):
        vs = [c[k] for c in c_rows if c[k] is not None]
        return round(float(np.mean(vs)), 3) if vs else None

    alp = [c["g_iou"] for c in c_rows if not c["catchment_id"].endswith("_EXT")]
    ext = [c["g_iou"] for c in c_rows if c["catchment_id"].endswith("_EXT")]
    summary = {
        "n_catchments": len(c_rows),
        "macro_g_iou": _macro("g_iou"),
        "macro_steep30_g_iou": _macro("steep30_g_iou"),
        "macro_under_canopy_g_rec": _macro("under_canopy_g_rec"),
        "alpine6_g_iou": round(float(np.mean(alp)), 3),
        "external6_g_iou": round(float(np.mean(ext)), 3),
        "macro_dtm_all_rmse_cm": _macro("dtm_all_rmse_cm"),
        "macro_dtm_steep_rmse_cm": _macro("dtm_steep_rmse_cm"),
        "macro_dtm_steep_mae_cm": _macro("dtm_steep_mae_cm"),
        "macro_dtm_steep_p95_m": _macro("dtm_steep_p95_m"),
        "macro_dtm_steep_slope_err_deg": _macro("dtm_steep_slope_err_deg"),
        "inf_sec": round(inf_sec, 2),
        "pts_per_sec": round(tot_pts / max(inf_sec, 1e-6), 0),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "per_catchment": c_rows,
    }
    return {"summary": summary, "per_tile": per_tile}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--mode", choices=["linprobe", "finetune"], required=True)
    ap.add_argument("--backbone-lr", type=float, default=0.0002)
    ap.add_argument("--head-lr", type=float, default=0.002)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-thin-seed", type=int, default=42, help="Decoupled fixed thinning seed for 12-catchment evaluation")
    ap.add_argument("--train-sparse-aug", action="store_true", help="Apply OROS multi-scale structured thinning during fine-tuning (baseline control)")
    ap.add_argument("--data-root", default=str(PROJ_ROOT / "benchmarks" / "alpine_als_transfer_v1"))
    ap.add_argument("--cache12-dir", default=str(PROJ_ROOT / "benchmarks" / "global_12catchments" / "cached_48tiles_v1"))
    ap.add_argument("--out-dir", default=str(PROJ_ROOT / "benchmarks" / "runs_als_transfer_12c"))
    args = ap.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    finetune = (args.mode == "finetune")

    model = load_pretrained_malibu_ptv3()
    total_params = sum(p.numel() for p in model.base.backbone.parameters()) + sum(p.numel() for p in model.bin_head.parameters())

    bb_params, hd_params = [], []
    for n, p in model.named_parameters():
        if n.startswith("bin_head."):
            p.requires_grad = True
            hd_params.append(p)
        elif finetune and (n.startswith("base.backbone.") or "mask" in n):
            p.requires_grad = True
            bb_params.append(p)
        else:
            p.requires_grad = False

    if finetune:
        param_groups = [
            {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.05},
            {"params": hd_params, "lr": args.head_lr, "weight_decay": 0.05},
        ]
        max_lrs = [args.backbone_lr, args.head_lr]
    else:
        param_groups = [{"params": hd_params, "lr": args.head_lr, "weight_decay": 0.05}]
        max_lrs = [args.head_lr]

    train_ds = AlpineALSMalibuDataset(Path(args.data_root), "train", train=True, sparse_aug=args.train_sparse_aug)
    val_ds = AlpineALSMalibuDataset(Path(args.data_root), "val", train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                              persistent_workers=True, collate_fn=collate_malibu, drop_last=False, pin_memory=True)
    print(f"[{args.exp_name}] MALiBU3D PTv3 mode={args.mode} sparse_aug={args.train_sparse_aug} "
          f"seed={args.seed} eval_thin_seed={args.eval_thin_seed} backbone_params={total_params:,} "
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.08)

    best_val = -1.0
    best_path = out_dir / "model_best.pth"
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        if not finetune:
            model.base.eval()
        ep_loss = 0.0
        for step_idx, batch in enumerate(train_loader):
            seg = batch.pop("segment").cuda(non_blocking=True)
            inp = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits, seg, ignore_index=-1)
            loss.backward()
            if ep == 1 and step_idx == 0 and finetune:
                assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in bb_params), "Zero PTv3 grad!"
                print("  [MALIBU-FT-GRAD-OK] Verified non-zero PTv3 backbone gradients on Ep 1 Step 0!", flush=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
        ep_loss /= max(len(train_loader), 1)
        if ep % 5 == 0 or ep == args.epochs:
            vr = evaluate_val(model, val_ds)
            is_best = vr["miou"] > best_val
            if is_best:
                best_val = vr["miou"]
                tmp_p = out_dir / "model_best.tmp.pth"
                torch.save({"epoch": ep, "val": vr, "state_dict": model.state_dict()}, tmp_p)
                os.replace(tmp_p, best_path)
            print(f"  [Ep {ep:2d}/{args.epochs}] loss={ep_loss:.4f} | val_mIoU={vr['miou']:.2f}% (G={vr['g_iou']:.2f}% V={vr['v_iou']:.2f}%) {'*BEST*' if is_best else ''}", flush=True)

    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)

    eval_nat = evaluate_cached_12c_full(model, Path(args.cache12_dir), None, args.eval_thin_seed)
    eval_8p = evaluate_cached_12c_full(model, Path(args.cache12_dir), 8.0, args.eval_thin_seed)
    eval_4p = evaluate_cached_12c_full(model, Path(args.cache12_dir), 4.0, args.eval_thin_seed)
    for lbl, ev in [("NATIVE", eval_nat), ("8PPM", eval_8p), ("4PPM", eval_4p)]:
        s = ev["summary"]
        print(f"[{lbl:<6} | {args.exp_name}] G_IoU={s['macro_g_iou']:.2f}% | Steep>30={s['macro_steep30_g_iou']:.2f}% | "
              f"UnderCan={s['macro_under_canopy_g_rec']:.2f}% | Ext6={s['external6_g_iou']:.2f}% | "
              f"SteepDTM_RMSE={s['macro_dtm_steep_rmse_cm']:.1f}cm | SlopeErr={s['macro_dtm_steep_slope_err_deg']:.2f}deg | "
              f"{s['pts_per_sec']/1e3:.1f}k pts/s | VRAM={s['peak_vram_mb']:.0f}MB", flush=True)

    out_js = {
        "exp_name": args.exp_name, "mode": args.mode, "train_seed": args.seed,
        "eval_thin_seed": args.eval_thin_seed, "train_sparse_aug": args.train_sparse_aug,
        "backbone_params": total_params,
        "best_epoch": ck["epoch"], "best_val": ck["val"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        **eval_nat,
        "eval12_8ppm": eval_8p,
        "eval12_4ppm": eval_4p,
    }
    tmp_js = out_dir / "eval12_results.json.tmp"
    tmp_js.write_text(json.dumps(out_js, indent=2), encoding="utf-8")
    os.replace(tmp_js, out_dir / "eval12_results.json")


if __name__ == "__main__":
    main()
