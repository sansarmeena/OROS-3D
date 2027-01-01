"""
DebrisPT Step-2 Controlled Benchmark: FOR-instanceV2 Linear Probe + Density Degradation Ladder
==============================================================================================
apples-to-apples evaluation of frozen 3D SSL backbones on official
FOR-instanceV2 (48 train / 17 val / 29 test) across:
  - Native density (full ULS/TLS/ALS FOR-instanceV2)
  - Controlled operational ALS thinning: 50, 30, and 15 pts/m² (deterministic per-plot seed)

Reports exact per-class Precision, Recall, F1, IoU (Ground, Wood, Leaf), mIoU, OA,
and Reference vs. Predicted class prevalence (resolving Wood prevalence vs. Wood recall!).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    for m in model.modules():
        if hasattr(m, "algo"):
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


def thin_to_density(coord: np.ndarray, seg: np.ndarray, target_ppm: float | None, rng: np.random.Generator):
    """Thin plot uniformly to target_ppm (pts/m²) based on XY bounding area."""
    if target_ppm is None:
        return coord, seg
    dx = max(float(coord[:, 0].max() - coord[:, 0].min()), 1.0)
    dy = max(float(coord[:, 1].max() - coord[:, 1].min()), 1.0)
    area = dx * dy
    cur_ppm = len(coord) / area
    if cur_ppm <= target_ppm:
        return coord, seg
    n_keep = max(int(round(target_ppm * area)), 512)
    idx = rng.choice(len(coord), size=n_keep, replace=False)
    idx.sort()
    return coord[idx], seg[idx]


class ForInstancePlotDataset(Dataset):
    def __init__(self, data_root: Path, split: str, train: bool = True, max_pts: int = 102400, radius: float = 10.0):
        self.dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
        self.train = train
        self.max_pts = max_pts
        self.radius = radius
        # Cache small 48-plot train split in RAM (only ~1.5 GB!) for ultra-fast GPU training
        self.cache = {}
        if train:
            for d in self.dirs:
                c = np.load(d / "coord.npy").astype(np.float32)
                s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)
                self.cache[d.name] = (c, s)

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx):
        d = self.dirs[idx]
        if d.name in self.cache:
            c, s = self.cache[d.name]
            c, s = c.copy(), s.copy()
        else:
            c = np.load(d / "coord.npy").astype(np.float32)
            s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)

        if self.train:
            # Official ForPT training augmentations: random dropout, z-rot, scale, flip, jitter, cylinder crop
            if len(c) > 2000:
                keep = np.random.rand(len(c)) > 0.2
                if keep.sum() > 1000:
                    c, s = c[keep], s[keep]
            # Random 10 m cylinder crop centered on a random point
            center_xy = c[np.random.randint(len(c)), :2]
            dist2 = ((c[:, :2] - center_xy) ** 2).sum(axis=1)
            m = dist2 <= (self.radius ** 2)
            if m.sum() >= 1000:
                c, s = c[m], s[m]
            # Random Z rotation + scale + flip + jitter
            ang = np.random.uniform(-np.pi, np.pi)
            ca, sa = np.cos(ang), np.sin(ang)
            rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float32)
            c = c @ rot.T
            c *= np.random.uniform(0.9, 1.1)
            if np.random.rand() < 0.5:
                c[:, 0] = -c[:, 0]
            c += np.clip(np.random.normal(0, 0.005, c.shape), -0.02, 0.02).astype(np.float32)
            c_v, gc_v, seg_v, _ = voxel_grid_sample(c, s, 0.05)
            if len(c_v) > self.max_pts:
                sel = np.random.choice(len(c_v), self.max_pts, replace=False)
                c_v, gc_v, seg_v = c_v[sel], gc_v[sel], seg_v[sel]
            return {
                "coord": torch.from_numpy(c_v),
                "grid_coord": torch.from_numpy(gc_v),
                "feat": torch.from_numpy(c_v),
                "segment": torch.from_numpy(seg_v),
                "name": d.name,
            }
        return {"coord": c, "segment": s, "name": d.name}


def collate_train(batch):
    coords, gcoords, feats, segs, offs = [], [], [], [], []
    cur = 0
    for b in batch:
        n = b["coord"].shape[0]
        coords.append(b["coord"])
        gcoords.append(b["grid_coord"])
        feats.append(b["feat"])
        segs.append(b["segment"])
        cur += n
        offs.append(cur)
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
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    non_head_missing = [m for m in missing if not m.startswith("seg_head.")]
    if non_head_missing:
        raise RuntimeError(f"Backbone load mismatch! Missing non-head keys: {non_head_missing[:10]}")
    print(f"[LOAD-OK] Loaded {len(mapped)} backbone tensors from {ckpt_path} (epoch={ck.get('epoch')}, non_head_missing=0)", flush=True)
    return {"mode": "ssl_loaded", "ckpt": ckpt_path, "ckpt_epoch": ck.get("epoch"), "loaded_keys": len(mapped)}


@torch.no_grad()
def evaluate_split(model: nn.Module, data_root: Path, split: str, target_ppm: float | None = None, seed: int = 42):
    model.eval()
    dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
    conf = np.zeros((3, 3), dtype=np.int64)
    per_plot = []
    dens_list = []

    for i, d in enumerate(dirs):
        c = np.load(d / "coord.npy").astype(np.float32)
        s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)
        rng = np.random.default_rng(seed + i * 1009)
        c, s = thin_to_density(c, s, target_ppm, rng)

        dx = max(float(c[:, 0].max() - c[:, 0].min()), 1.0)
        dy = max(float(c[:, 1].max() - c[:, 1].min()), 1.0)
        dens = len(c) / (dx * dy)
        dens_list.append(dens)

        c_v, gc_v, _, inv_idx = voxel_grid_sample(c, s, 0.05)
        inp = {
            "coord": torch.from_numpy(c_v).cuda(),
            "grid_coord": torch.from_numpy(gc_v).cuda(),
            "feat": torch.from_numpy(c_v).cuda(),
            "offset": torch.tensor([len(c_v)], device="cuda", dtype=torch.long),
            "grid_size": torch.tensor([0.05], device="cuda", dtype=torch.float32),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(inp)
        pred_v = out["seg_logits"].argmax(dim=1).cpu().numpy().astype(np.int64)
        pred = pred_v[inv_idx]
        del inp, out
        torch.cuda.empty_cache()

        valid = (s >= 0) & (s < 3)
        gt_v = s[valid]
        pr_v = pred[valid]
        p_conf = np.bincount(gt_v * 3 + pr_v, minlength=9).reshape(3, 3)
        conf += p_conf

        # Per-plot summary
        p_ious = []
        for cls in range(3):
            tp = int(p_conf[cls, cls])
            denom = int(p_conf[cls, :].sum() + p_conf[:, cls].sum() - tp)
            p_ious.append(tp / denom if denom > 0 else float("nan"))
        per_plot.append({
            "plot": d.name,
            "n_pts": int(len(c)),
            "dens_ppm": round(dens, 2),
            "gt_wood_pct": round(float((gt_v == 1).mean() * 100.0), 3),
            "pred_wood_pct": round(float((pr_v == 1).mean() * 100.0), 3),
            "ground_iou": round(p_ious[0], 4) if not np.isnan(p_ious[0]) else None,
            "wood_iou": round(p_ious[1], 4) if not np.isnan(p_ious[1]) else None,
            "leaf_iou": round(p_ious[2], 4) if not np.isnan(p_ious[2]) else None,
        })

    names = ["ground", "wood", "leaf"]
    metrics = {}
    ious = []
    tot = int(conf.sum())
    oa = float(np.trace(conf) / max(tot, 1))
    for cls, nm in enumerate(names):
        tp = int(conf[cls, cls])
        fp = int(conf[:, cls].sum() - tp)
        fn = int(conf[cls, :].sum() - tp)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        iou = tp / max(tp + fp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ious.append(iou)
        metrics[nm] = {
            "iou": round(iou * 100.0, 2),
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "gt_pct": round(float(conf[cls, :].sum() / max(tot, 1) * 100.0), 3),
            "pred_pct": round(float(conf[:, cls].sum() / max(tot, 1) * 100.0), 3),
        }
    return {
        "split": split,
        "target_ppm": target_ppm,
        "mean_actual_ppm": round(float(np.mean(dens_list)), 2),
        "n_plots": len(dirs),
        "oa": round(oa * 100.0, 2),
        "miou": round(float(np.mean(ious)) * 100.0, 2),
        "classes": metrics,
        "per_plot": per_plot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--weight", default="none", help="SSL checkpoint path or 'none' for random scratch")
    ap.add_argument("--data-root", default=str(PROJ_ROOT / "benchmarks" / "forinstancev2_sem"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-thin-seed", type=int, default=42, help="Decoupled fixed thinning seed for test density ladder")
    args = ap.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    cfg = Config.fromfile(str(CODE_DIR / "configs" / "semseg-forinstancev2-linprobe-bench.py"))
    model = build_model(cfg.model).cuda()
    load_info = load_ssl_backbone(model, args.weight)
    force_native_spconv(model)

    # Strictly freeze backbone (linear probe = seg_head only!)
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("seg_head.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[{args.exp_name}] host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} | "
          f"trainable_params={sum(p.numel() for p in trainable):,} | epochs={args.epochs}", flush=True)

    train_ds = ForInstancePlotDataset(data_root, "train", train=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                              collate_fn=collate_train, drop_last=False, pin_memory=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.05)

    best_val_miou = -1.0
    best_path = out_dir / "model_best.pth"
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()  # Keep frozen BN/norm stats deterministic in linear probe!
        ep_loss = 0.0
        for batch in train_loader:
            inp = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inp)
                loss = out["loss"]
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
        ep_loss /= max(len(train_loader), 1)

        if ep % 10 == 0 or ep == args.epochs:
            val_res = evaluate_split(model, data_root, "val", target_ppm=None, seed=args.seed)
            vm = val_res["miou"]
            is_best = vm > best_val_miou
            if is_best:
                best_val_miou = vm
                tmp_p = out_dir / "model_best.tmp.pth"
                torch.save({"epoch": ep, "val_miou": vm, "state_dict": model.state_dict()}, tmp_p)
                os.replace(tmp_p, best_path)
            print(f"  [Ep {ep:3d}/{args.epochs}] loss={ep_loss:.4f} | val_mIoU={vm:.2f}% "
                  f"(G={val_res['classes']['ground']['iou']:.1f} W={val_res['classes']['wood']['iou']:.1f} "
                  f"L={val_res['classes']['leaf']['iou']:.1f}) {'*BEST*' if is_best else ''}", flush=True)

    # Load best val checkpoint and evaluate exact density degradation ladder on 29 official test plots!
    ck_best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_best["state_dict"], strict=True)
    force_native_spconv(model)

    ladder = {}
    for label, ppm in [("native", None), ("als_50ppm", 50.0), ("als_30ppm", 30.0), ("als_15ppm", 15.0)]:
        res = evaluate_split(model, data_root, "test", target_ppm=ppm, seed=args.eval_thin_seed)
        ladder[label] = res
        c = res["classes"]
        print(f"[TEST {args.exp_name} | {label:<9} ({res['mean_actual_ppm']:6.1f} pts/m²)] "
              f"mIoU={res['miou']:5.2f}% OA={res['oa']:5.2f}% | "
              f"G_IoU={c['ground']['iou']:5.2f}% | "
              f"W_IoU={c['wood']['iou']:5.2f}% (Rec={c['wood']['recall']:5.2f}%, Prec={c['wood']['precision']:5.2f}%, "
              f"GT={c['wood']['gt_pct']:.2f}% vs Pred={c['wood']['pred_pct']:.2f}%) | "
              f"L_IoU={c['leaf']['iou']:5.2f}%", flush=True)

    # Also evaluate 5th regime: structured 15 ppm flight-line + canopy occlusion
    from run_forinstancev2_ft_bench import evaluate_split as eval_split_struct
    res_s15 = eval_split_struct(model, data_root, "test", target_ppm=15.0, seed=args.eval_thin_seed, structured=True)
    ladder["als_15ppm_struct"] = res_s15
    cs = res_s15["classes"]
    print(f"[TEST {args.exp_name} | als_15str ({res_s15['mean_actual_ppm']:6.1f} pts/m²)] "
          f"mIoU={res_s15['miou']:5.2f}% OA={res_s15['oa']:5.2f}% | "
          f"G_IoU={cs['ground']['iou']:5.2f}% | W_IoU={cs['wood']['iou']:5.2f}% | L_IoU={cs['leaf']['iou']:5.2f}%", flush=True)

    summary = {
        "exp_name": args.exp_name,
        "load_info": load_info,
        "seed": args.seed,
        "eval_thin_seed": args.eval_thin_seed,
        "epochs": args.epochs,
        "best_val_miou": best_val_miou,
        "best_epoch": ck_best["epoch"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "test_density_ladder": ladder,
    }
    tmp_js = out_dir / "eval_density_ladder.json.tmp"
    tmp_js.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_js, out_dir / "eval_density_ladder.json")
    print(f"[DONE {args.exp_name}] Saved {out_dir / 'eval_density_ladder.json'} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
