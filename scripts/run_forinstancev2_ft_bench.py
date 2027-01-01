"""
DebrisPT Paper-1 Table 2: Official FOR-instanceV2 End-to-End Fine-Tuning (10% Low-Label & 100%)
+ 5-Regime Density Ladder (native, 50, 30, 15 uniform, 15 structured canopy/swath occlusion!)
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
from torch.utils.data import DataLoader, Dataset

PROJ_ROOT = Path(os.environ.get("PROJ_ROOT", "."))
CODE_DIR = PROJ_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "forpt_pkg"))

from forpt.models import build_model  # noqa: E402
from forpt.utils.config import Config  # noqa: E402
from debrispt_asymmetric_transform import _structured_als_degrade  # noqa: E402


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


def thin_to_density(coord: np.ndarray, seg: np.ndarray, target_ppm: float | None, rng: np.random.Generator, structured: bool = False):
    if target_ppm is None:
        return coord, seg
    dx = max(float(coord[:, 0].max() - coord[:, 0].min()), 1.0)
    dy = max(float(coord[:, 1].max() - coord[:, 1].min()), 1.0)
    area = dx * dy
    cur_ppm = len(coord) / area
    if cur_ppm <= target_ppm:
        return coord, seg
    if structured:
        idx = _structured_als_degrade(coord, target_ppm, rng, min_pts=512)
    else:
        n_keep = max(int(round(target_ppm * area)), 512)
        idx = rng.choice(len(coord), size=min(n_keep, len(coord)), replace=False)
        idx.sort()
    return coord[idx], seg[idx]


class ForInstancePlotDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split: str,
        train: bool = True,
        max_pts: int = 102400,
        radius: float = 10.0,
        split_file: str | None = None,
        repeat: int = 1,
        train_ppm_min: float = 0.0,
        train_ppm_max: float = 0.0,
    ):
        all_dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
        if split_file:
            sf = data_root / split_file if not Path(split_file).is_absolute() else Path(split_file)
            allowed = {Path(l.strip()).name for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()}
            all_dirs = [d for d in all_dirs if d.name in allowed]
            assert len(all_dirs) > 0, f"Zero plots matched split_file={sf}!"
        self.base_dirs = all_dirs
        self.dirs = all_dirs * max(int(repeat), 1)
        self.train = train
        self.max_pts = max_pts
        self.radius = radius
        self.train_ppm_min = float(train_ppm_min)
        self.train_ppm_max = float(train_ppm_max)
        self.cache = {}
        if train:
            for d in self.base_dirs:
                c = np.load(d / "coord.npy").astype(np.float32)
                s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)
                self.cache[d.name] = (c, s)

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx):
        d = self.dirs[idx]
        c, s = self.cache[d.name]
        c, s = c.copy(), s.copy()
        if self.train_ppm_max > 0.0:
            t_ppm = float(np.random.uniform(max(self.train_ppm_min, 5.0), self.train_ppm_max))
            rng = np.random.default_rng()
            c, s = thin_to_density(c, s, t_ppm, rng, structured=(np.random.rand() < 0.5))
        elif len(c) > 2000:
            keep = np.random.rand(len(c)) > 0.2
            if keep.sum() > 1000:
                c, s = c[keep], s[keep]
        center_xy = c[np.random.randint(len(c)), :2]
        dist2 = ((c[:, :2] - center_xy) ** 2).sum(axis=1)
        m = dist2 <= (self.radius ** 2)
        if m.sum() >= 1000:
            c, s = c[m], s[m]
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
        }


def collate_train(batch):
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
def evaluate_split(model: nn.Module, data_root: Path, split: str, target_ppm: float | None = None, seed: int = 42, structured: bool = False):
    model.eval()
    dirs = sorted([p for p in (data_root / split).iterdir() if p.is_dir() and (p / "coord.npy").is_file()])
    conf = np.zeros((3, 3), dtype=np.int64)
    dens_list = []
    for i, d in enumerate(dirs):
        c = np.load(d / "coord.npy").astype(np.float32)
        s = np.load(d / "segment.npy").reshape(-1).astype(np.int64)
        rng = np.random.default_rng(seed + i * 1009)
        c, s = thin_to_density(c, s, target_ppm, rng, structured=structured)
        dx = max(float(c[:, 0].max() - c[:, 0].min()), 1.0)
        dy = max(float(c[:, 1].max() - c[:, 1].min()), 1.0)
        dens_list.append(len(c) / (dx * dy))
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
        pred = out["seg_logits"].argmax(dim=1).cpu().numpy().astype(np.int64)[inv_idx]
        del inp, out
        torch.cuda.empty_cache()
        valid = (s >= 0) & (s < 3)
        conf += np.bincount(s[valid] * 3 + pred[valid], minlength=9).reshape(3, 3)

    names = ["ground", "wood", "leaf"]
    metrics, ious = {}, []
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
        "split": split, "target_ppm": target_ppm, "structured": structured,
        "mean_actual_ppm": round(float(np.mean(dens_list)), 2),
        "n_plots": len(dirs), "oa": round(oa * 100.0, 2),
        "miou": round(float(np.mean(ious)) * 100.0, 2), "classes": metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--weight", default="none")
    ap.add_argument("--split-file", default="", help="Optional train_10.txt for 10% low-label regime")
    ap.add_argument("--repeat", type=int, default=1, help="Dataset repeat factor for low-label splits")
    ap.add_argument("--finetune", action="store_true", help="End-to-end fine-tuning (unfreeze backbone)")
    ap.add_argument("--backbone-lr", type=float, default=0.0002)
    ap.add_argument("--head-lr", type=float, default=0.002)
    ap.add_argument("--data-root", default=str(PROJ_ROOT / "benchmarks" / "forinstancev2_sem"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--train-ppm-min", type=float, default=0.0, help="Optional ALS-density training lower bound")
    ap.add_argument("--train-ppm-max", type=float, default=0.0, help="Optional ALS-density training upper bound")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    cfg = Config.fromfile(str(CODE_DIR / "configs" / "semseg-forinstancev2-linprobe-bench.py"))
    cfg.model.freeze_backbone = (not args.finetune)
    model = build_model(cfg.model).cuda()
    assert bool(getattr(model, "freeze_backbone", False)) == (not args.finetune), (
        f"freeze_backbone mismatch: model={getattr(model, 'freeze_backbone', None)} vs finetune={args.finetune}"
    )
    load_info = load_ssl_backbone(model, args.weight)
    force_native_spconv(model)

    if args.finetune:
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
        hd_params = []
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("seg_head.")
            if p.requires_grad:
                hd_params.append(p)
        param_groups = [{"params": hd_params, "lr": args.head_lr, "weight_decay": 0.05}]
        max_lrs = [args.head_lr]

    train_ds = ForInstancePlotDataset(
        data_root, "train", train=True, split_file=args.split_file or None, repeat=args.repeat,
        train_ppm_min=args.train_ppm_min, train_ppm_max=args.train_ppm_max,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                              persistent_workers=True, collate_fn=collate_train, drop_last=False, pin_memory=True)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.exp_name}] finetune={args.finetune} plots={len(train_ds.base_dirs)} (x{args.repeat}) "
          f"trainable={n_trainable:,} epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.08)

    best_val_miou = -1.0
    best_path = out_dir / "model_best.pth"
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        if not args.finetune:
            model.backbone.eval()
        ep_loss = 0.0
        for step_idx, batch in enumerate(train_loader):
            inp = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inp)
                loss = out["loss"]
            loss.backward()
            if ep == 1 and step_idx == 0 and args.finetune:
                bb_grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in bb_params)
                assert bb_grad_ok, "FATAL: finetune=True but zero backbone gradients flowed!"
                print(f"  [FT-GRAD-OK] Verified non-zero backbone gradients on Ep 1 Step 0!", flush=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
        ep_loss /= max(len(train_loader), 1)

        if ep % 10 == 0 or ep == args.epochs:
            val_ppm = 15.0 if args.train_ppm_max > 0.0 else None
            val_res = evaluate_split(model, data_root, "val", target_ppm=val_ppm, seed=args.seed)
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

    ck_best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_best["state_dict"], strict=True)
    force_native_spconv(model)

    ladder = {}
    for label, ppm, struct in [
        ("native", None, False),
        ("als_50ppm", 50.0, False),
        ("als_30ppm", 30.0, False),
        ("als_15ppm", 15.0, False),
        ("als_15ppm_struct", 15.0, True),
    ]:
        res = evaluate_split(model, data_root, "test", target_ppm=ppm, seed=args.seed, structured=struct)
        ladder[label] = res
        c = res["classes"]
        print(f"[TEST {args.exp_name} | {label:<16} ({res['mean_actual_ppm']:6.1f} ppm)] "
              f"mIoU={res['miou']:5.2f}% OA={res['oa']:5.2f}% | "
              f"G={c['ground']['iou']:5.2f}% W={c['wood']['iou']:5.2f}% (Rec={c['wood']['recall']:.1f}%, Prec={c['wood']['precision']:.1f}%) "
              f"L={c['leaf']['iou']:5.2f}%", flush=True)

    summary = {
        "exp_name": args.exp_name, "finetune": args.finetune, "split_file": args.split_file,
        "load_info": load_info, "seed": args.seed, "epochs": args.epochs,
        "best_val_miou": best_val_miou, "best_epoch": ck_best["epoch"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "test_density_ladder": ladder,
    }
    tmp_js = out_dir / "eval_density_ladder.json.tmp"
    tmp_js.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_js, out_dir / "eval_density_ladder.json")
    print(f"[DONE {args.exp_name}] Saved in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
