"""
DebrisPT Paper-1 Table 3: Zero-Overlap Mountain-ALS Transfer Probe & Fine-Tune
==============================================================================
Trains a 2-class Ground (0) vs. Vegetation (1) segmentation model on 20 strictly
non-overlapping Alpine SSL-domain tiles (240 30x30m patches, >=2.0 km from ALL
12 held-out catchments), selects best epoch strictly on 4 separate Alpine val tiles,
and evaluates ZERO-SHOT across ALL 12 Independent Global Catchments (48 cached tiles,
6 countries, 2 hemispheres, 0 overlap) stratified by All / Steep >30 deg / Under-Canopy!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJ_ROOT = Path(os.environ.get("PROJ_ROOT", "."))
CODE_DIR = PROJ_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "forpt_pkg"))

from forpt.models import build_model  # noqa: E402
from forpt.utils.config import Config  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def force_native_spconv(model: nn.Module):
    from spconv.pytorch.conv import SparseConvolution
    for m in model.modules():
        if isinstance(m, SparseConvolution):
            m.algo = spconv.ConvAlgo.Native


def center_shift(c: np.ndarray, apply_z: bool = True) -> np.ndarray:
    c = c.astype(np.float32, copy=True)
    xmin, ymin, zmin = c.min(axis=0)
    xmax, ymax, _ = c.max(axis=0)
    c -= np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, zmin if apply_z else 0.0], dtype=np.float32)
    return c


def voxel_grid_sample(coord: np.ndarray, segment: np.ndarray, grid_size: float = 0.05):
    c0 = center_shift(coord, apply_z=True)
    gc = np.floor((c0 - c0.min(axis=0, keepdims=True)) / grid_size).astype(np.int64)
    g0 = gc - gc.min(axis=0, keepdims=True)
    keys = (g0[:, 0] << 42) | (g0[:, 1] << 21) | g0[:, 2]
    _, uniq_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
    c_v = center_shift(c0[uniq_idx], apply_z=False)
    gc_v = gc[uniq_idx]
    seg_v = segment[uniq_idx]
    return c_v, gc_v, seg_v, inv_idx


class AlpineALSPatchDataset(Dataset):
    def __init__(self, data_root: Path, split: str, train: bool = True, max_pts: int = 65536,
                 max_tiles: int = 0, repeat: int = 1, sparse_aug: bool = False):
        all_dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
        if max_tiles > 0:
            allowed_prefixes = {f"T{i:02d}_" for i in range(max_tiles)}
            all_dirs = [d for d in all_dirs if any(d.name.startswith(pf) for pf in allowed_prefixes)]
        assert len(all_dirs) > 0, f"No patches in {data_root / split} (max_tiles={max_tiles})"
        self.base_dirs = all_dirs
        self.dirs = all_dirs * max(int(repeat), 1)
        self.train = train
        self.max_pts = max_pts
        self.sparse_aug = bool(sparse_aug)
        self.cache = {}
        for d in self.base_dirs:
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
        c_v, gc_v, seg_v, _ = voxel_grid_sample(c, s, 0.05)
        if len(c_v) > self.max_pts:
            sel = np.random.choice(len(c_v), self.max_pts, replace=False)
            c_v, gc_v, seg_v = c_v[sel], gc_v[sel], seg_v[sel]
        return {
            "coord": torch.from_numpy(c_v),
            "grid_coord": torch.from_numpy(gc_v),
            "feat": torch.from_numpy(c_v),
            "segment": torch.from_numpy(seg_v),
        }


def collate_fn(batch):
    coords, gcoords, feats, segs, offs = [], [], [], [], []
    cur = 0
    for b in batch:
        n = b["coord"].shape[0]
        coords.append(b["coord"]); gcoords.append(b["grid_coord"])
        feats.append(b["feat"]); segs.append(b["segment"])
        cur += n; offs.append(cur)
    return {
        "coord": torch.cat(coords, dim=0),
        "grid_coord": torch.cat(gcoords, dim=0),
        "feat": torch.cat(feats, dim=0),
        "segment": torch.cat(segs, dim=0),
        "offset": torch.tensor(offs, dtype=torch.long),
        "grid_size": torch.tensor([0.05], dtype=torch.float32),
    }


def load_ssl_backbone(model: nn.Module, ckpt_path: str | None) -> dict:
    if not ckpt_path or ckpt_path.lower() == "none":
        return {"mode": "scratch", "loaded_keys": 0}
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    mapped = OrderedDict()
    for k, v in sd.items():
        k_clean = k[7:] if k.startswith("module.") else k
        if k_clean.startswith("student.backbone."):
            mapped["backbone." + k_clean[len("student.backbone."):]] = v
        elif k_clean.startswith("backbone."):
            mapped[k_clean] = v
    missing, _ = model.load_state_dict(mapped, strict=False)
    non_head_missing = [m for m in missing if not m.startswith("seg_head.")]
    if non_head_missing:
        raise RuntimeError(f"Backbone load mismatch: {non_head_missing[:10]}")
    print(f"[LOAD-OK] Loaded {len(mapped)} backbone tensors from {ckpt_path} (epoch={ck.get('epoch')})", flush=True)
    return {"mode": "ssl_loaded", "ckpt": ckpt_path, "ckpt_epoch": ck.get("epoch"), "loaded_keys": len(mapped)}


@torch.no_grad()
def evaluate_val(model: nn.Module, val_ds: AlpineALSPatchDataset) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    for c, s in val_ds.cache.values():
        c_v, gc_v, _, inv = voxel_grid_sample(c, s, 0.05)
        inp = {
            "coord": torch.from_numpy(c_v).cuda(),
            "grid_coord": torch.from_numpy(gc_v).cuda(),
            "feat": torch.from_numpy(c_v).cuda(),
            "offset": torch.tensor([len(c_v)], device="cuda", dtype=torch.long),
            "grid_size": torch.tensor([0.05], device="cuda", dtype=torch.float32),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(inp)
        pred = out["seg_logits"].argmax(dim=1).cpu().numpy()[inv]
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
def predict_chunk30m(model: nn.Module, xyz: np.ndarray, grid_size: float = 0.05, chunk_m: float = 30.0) -> np.ndarray:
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
        c = xyz[g_idx].astype(np.float32)
        c0 = c - np.array([
            0.5 * (c[:, 0].min() + c[:, 0].max()),
            0.5 * (c[:, 1].min() + c[:, 1].max()),
            c[:, 2].min(),
        ], dtype=np.float32)
        gc = np.floor((c0 - c0.min(axis=0, keepdims=True)) / grid_size).astype(np.int64)
        g0 = gc - gc.min(axis=0, keepdims=True)
        keys = (g0[:, 0] << 42) | (g0[:, 1] << 21) | g0[:, 2]
        _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
        sub_c = c0[first_idx]
        sub_c = sub_c - np.array([
            0.5 * (sub_c[:, 0].min() + sub_c[:, 0].max()),
            0.5 * (sub_c[:, 1].min() + sub_c[:, 1].max()),
            sub_c[:, 2].min(),
        ], dtype=np.float32)
        sub_gc = gc[first_idx] - gc[first_idx].min(axis=0, keepdims=True)
        inp = {
            "coord": torch.from_numpy(sub_c).cuda(non_blocking=True),
            "grid_coord": torch.from_numpy(sub_gc).cuda(non_blocking=True),
            "feat": torch.from_numpy(sub_c).cuda(non_blocking=True),
            "offset": torch.tensor([len(sub_c)], device="cuda", dtype=torch.long),
            "grid_size": torch.tensor([grid_size], device="cuda", dtype=torch.float32),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(inp)
        v_pred = out["seg_logits"].argmax(dim=1).cpu().numpy().astype(np.uint8)
        out_pred[g_idx] = v_pred[inv]
    return out_pred


def compute_binary_metrics(gt_g: np.ndarray, pred_g: np.ndarray, mask: np.ndarray) -> dict:
    if int(mask.sum()) == 0:
        return {"n": 0, "g_iou": None, "g_f1": None, "g_prec": None, "g_rec": None, "oa": None}
    g = gt_g[mask]
    p = pred_g[mask]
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
def evaluate_cached_12catchments(model: nn.Module, cache_dir: Path, target_ppm: float | None = None, seed: int = 42) -> dict:
    model.eval()
    idx_data = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    per_tile = []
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
        pred_cls = predict_chunk30m(model, xyz, grid_size=0.05, chunk_m=30.0)
        pred_g = (pred_cls == 0).astype(np.int32)
        per_tile.append({
            **t,
            "eval_density_ppm": round(eff_dens, 2),
            "all": compute_binary_metrics(gt_g, pred_g, eval_mask),
            "steep30": compute_binary_metrics(gt_g, pred_g, eval_mask & steep_m),
            "under_canopy": compute_binary_metrics(gt_g, pred_g, eval_mask & under_can_m),
        })

    c_rows = []
    for cid in sorted({x["catchment_id"] for x in per_tile}):
        sub = [x for x in per_tile if x["catchment_id"] == cid]
        g_vals = [x["all"]["g_iou"] for x in sub if x["all"]["g_iou"] is not None]
        s_vals = [x["steep30"]["g_iou"] for x in sub if x["steep30"]["g_iou"] is not None]
        u_vals = [x["under_canopy"]["g_rec"] for x in sub if x["under_canopy"]["g_rec"] is not None]
        c_rows.append({
            "catchment_id": cid,
            "domain_type": sub[0]["domain_type"],
            "mean_dens": round(float(np.mean([x["density_ppm"] for x in sub])), 2),
            "g_iou": round(float(np.mean(g_vals)), 3) if g_vals else None,
            "steep30_g_iou": round(float(np.mean(s_vals)), 3) if s_vals else None,
            "under_canopy_g_rec": round(float(np.mean(u_vals)), 3) if u_vals else None,
        })
    alp = [c["g_iou"] for c in c_rows if not c["catchment_id"].endswith("_EXT")]
    ext = [c["g_iou"] for c in c_rows if c["catchment_id"].endswith("_EXT")]
    summary = {
        "n_catchments": len(c_rows),
        "macro_g_iou": round(float(np.mean([c["g_iou"] for c in c_rows])), 3),
        "macro_steep30_g_iou": round(float(np.mean([c["steep30_g_iou"] for c in c_rows if c["steep30_g_iou"] is not None])), 3),
        "macro_under_canopy_g_rec": round(float(np.mean([c["under_canopy_g_rec"] for c in c_rows if c["under_canopy_g_rec"] is not None])), 3),
        "alpine6_g_iou": round(float(np.mean(alp)), 3),
        "external6_g_iou": round(float(np.mean(ext)), 3),
        "per_catchment": c_rows,
    }
    return {"summary": summary, "per_tile": per_tile}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--weight", default="none")
    ap.add_argument("--mode", choices=["linprobe", "finetune"], default="linprobe")
    ap.add_argument("--backbone-lr", type=float, default=0.0002)
    ap.add_argument("--head-lr", type=float, default=0.002)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tiles", type=int, default=0, help="Optional low-label cap on number of Alpine training tiles (e.g. 2)")
    ap.add_argument("--repeat", type=int, default=1, help="Dataset repeat factor when max-tiles is small")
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

    cfg = Config.fromfile(str(CODE_DIR / "configs" / "semseg-forinstancev2-linprobe-bench.py"))
    cfg.model.num_classes = 2
    cfg.model.freeze_backbone = (not finetune)
    model = build_model(cfg.model).cuda()
    assert bool(getattr(model, "freeze_backbone", False)) == (not finetune)
    load_info = load_ssl_backbone(model, args.weight)
    force_native_spconv(model)

    if finetune:
        bb_params, hd_params = [], []
        for n, p in model.named_parameters():
            p.requires_grad = True
            (hd_params if n.startswith("seg_head.") else bb_params).append(p)
        param_groups = [
            {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.05},
            {"params": hd_params, "lr": args.head_lr, "weight_decay": 0.05},
        ]
        max_lrs = [args.backbone_lr, args.head_lr]
    else:
        bb_params, hd_params = [], []
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("seg_head.")
            if p.requires_grad:
                hd_params.append(p)
        param_groups = [{"params": hd_params, "lr": args.head_lr, "weight_decay": 0.05}]
        max_lrs = [args.head_lr]

    train_ds = AlpineALSPatchDataset(Path(args.data_root), "train", train=True,
                                     max_tiles=args.max_tiles, repeat=args.repeat,
                                     sparse_aug=args.train_sparse_aug)
    val_ds = AlpineALSPatchDataset(Path(args.data_root), "val", train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                              persistent_workers=True, collate_fn=collate_fn, drop_last=False, pin_memory=True)
    print(f"[{args.exp_name}] mode={args.mode} sparse_aug={args.train_sparse_aug} seed={args.seed} "
          f"eval_thin_seed={args.eval_thin_seed} train={len(train_ds)} val={len(val_ds)} "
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
            model.backbone.eval()
        ep_loss = 0.0
        for step_idx, batch in enumerate(train_loader):
            inp = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inp)
                loss = out["loss"]
            loss.backward()
            if ep == 1 and step_idx == 0 and finetune:
                assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in bb_params), "Zero backbone grad!"
                print("  [FT-GRAD-OK] Verified non-zero backbone gradients on Ep 1 Step 0!", flush=True)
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
    force_native_spconv(model)
    eval12 = evaluate_cached_12catchments(model, Path(args.cache12_dir), target_ppm=None, seed=args.eval_thin_seed)
    eval12_8p = evaluate_cached_12catchments(model, Path(args.cache12_dir), target_ppm=8.0, seed=args.eval_thin_seed)
    s = eval12["summary"]
    s8 = eval12_8p["summary"]
    print(f"\n[12-CATCHMENT NATIVE | {args.exp_name}] G_IoU={s['macro_g_iou']:.2f}% | "
          f"Steep>30={s['macro_steep30_g_iou']:.2f}% | UnderCan={s['macro_under_canopy_g_rec']:.2f}% | "
          f"Alpine6={s['alpine6_g_iou']:.2f}% | Ext6={s['external6_g_iou']:.2f}%", flush=True)
    print(f"[12-CATCHMENT 8PPM   | {args.exp_name}] G_IoU={s8['macro_g_iou']:.2f}% | "
          f"Steep>30={s8['macro_steep30_g_iou']:.2f}% | UnderCan={s8['macro_under_canopy_g_rec']:.2f}% | "
          f"Alpine6={s8['alpine6_g_iou']:.2f}% | Ext6={s8['external6_g_iou']:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    out_js = {
        "exp_name": args.exp_name, "mode": args.mode, "train_seed": args.seed,
        "eval_thin_seed": args.eval_thin_seed, "train_sparse_aug": args.train_sparse_aug,
        "load_info": load_info,
        "best_epoch": ck["epoch"], "best_val": ck["val"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        **eval12,
        "eval12_8ppm": eval12_8p,
    }
    tmp_js = out_dir / "eval12_results.json.tmp"
    tmp_js.write_text(json.dumps(out_js, indent=2), encoding="utf-8")
    os.replace(tmp_js, out_dir / "eval12_results.json")


if __name__ == "__main__":
    main()
