"""
OROS-3D Checkpoint Verification & Non-Neural Geometric Diagnostic CLI
=====================================================================
Release utility:
  1. Verifies cryptographic SHA-256 integrity and tensor structure of the released
     OROS-JEPA 12.4M LitePT-S checkpoint (encoder-only or full training state).
  2. Optionally computes a NON-NEURAL 2 m minimum-envelope terrain slope (>30°)
     and relief diagnostic preview on a .las / .laz / .ply file.

IMPORTANT: This standalone utility does NOT execute the 12.4M LitePT-S neural
network, and the released checkpoint is the self-supervised
pretrained SSL backbone (NOT a fine-tuned 2-class segmentation checkpoint).
Running 2-class DTM evaluation via `scripts/eval_dtm_fixedref_v2.py` requires
first fine-tuning a downstream segmentation head on labeled ground/vegetation
tiles inside a PyTorch + LitePT/ForPT CUDA environment (see README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

KNOWN_SHA256 = {
    "e98b786f203d6b658ca37912c69bb934bdc2242cc2014da0da4a5e3af288532f": "encoder_only (OROS-JEPA-24, main model)",
    "52d296d06cc0cdb9b566fb7555d233400ea3a204064db7104defbeaa140d67d1": "encoder_only (OROS-JEPA-8)",
    "3cd732933a3dd89b9f63c6eaf5fb42830ac8a57ba6e6fcee805cc09b4702dbdb": "full_training_state (OROS-JEPA-8)",
}


def load_point_cloud(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in {".las", ".laz"}:
        import laspy
        las = laspy.read(str(path))
        return np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
    if ext == ".ply":
        from plyfile import PlyData
        v = PlyData.read(str(path))["vertex"]
        return np.vstack([v["x"], v["y"], v["z"]]).T.astype(np.float64)
    if ext == ".npy":
        return np.load(str(path))[:, :3].astype(np.float64)
    raise ValueError(f"Unsupported format: {ext} (supported: .las, .laz, .ply, .npy)")


def compute_non_neural_terrain_diagnostic(xyz: np.ndarray, cell_m: float = 2.0) -> dict:
    """Non-neural 2 m minimum-envelope slope (>30°) and relief diagnostic (NOT neural inference)."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    gx = np.floor((x - x0) / cell_m).astype(np.int32)
    gy = np.floor((y - y0) / cell_m).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    z_min = np.full((nx, ny), np.inf, dtype=np.float32)
    np.minimum.at(z_min, (gx, gy), z.astype(np.float32))
    valid = np.isfinite(z_min)
    med = float(np.median(z_min[valid])) if valid.any() else 0.0
    dem = np.where(valid, z_min, med)
    if nx >= 2 and ny >= 2:
        dz_dx, dz_dy = np.gradient(dem, cell_m)
        slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    else:
        slope_deg = np.zeros((nx, ny), dtype=np.float32)
    pt_slope = slope_deg[gx, gy]
    return {
        "mode": "non_neural_geometric_diagnostic_only",
        "num_points": int(len(xyz)),
        "relief_dz_m": round(float(z.max() - z.min()), 2),
        "steep_gt30_pct": round(float((pt_slope > 30.0).mean() * 100.0), 2),
        "note": "Non-neural 2 m minimum-envelope terrain diagnostic. Full neural DTM evaluation requires fine-tuning the released SSL backbone with a 2-class head in a LitePT/ForPT GPU environment.",
    }


def verify_checkpoint(weights_path: Path) -> dict:
    # Security-first: unconditionally verify cryptographic SHA-256 BEFORE torch.load!
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if sha not in KNOWN_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch for {weights_path}!\n"
            f"  Expected one of: {', '.join(KNOWN_SHA256)}\n"
            f"  Actual:   {sha}\n"
            "Fail-closed: refusing to deserialize unverified checkpoint."
        )
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    opt = ckpt.get("optimizer", {})
    opt_steps = sorted({
        int(st["step"].item() if hasattr(st["step"], "item") else st["step"])
        for st in opt.get("state", {}).values()
        if "step" in st
    })
    return {
        "weights": str(weights_path),
        "checkpoint_type": "self_supervised_pretrained_backbone_not_2class_seg_head",
        "sha256": sha,
        "sha256_verified": True,
        "contents": KNOWN_SHA256[sha],
        "epoch": ckpt.get("epoch", None),
        "optimizer_updates": opt_steps,
        "total_tensors": len(state),
    }


def main():
    p = argparse.ArgumentParser(description="OROS-3D SSL Checkpoint Verifier & Non-Neural Terrain Diagnostic")
    p.add_argument("--verify-weights", type=Path, required=True, help="Path to a released OROS-3D checkpoint")
    p.add_argument("--diagnostic-input", type=Path, default=None, help="Optional .las/.laz/.ply for non-neural 2m slope/relief diagnostic")
    args = p.parse_args()

    report = {"checkpoint": verify_checkpoint(args.verify_weights)}
    if args.diagnostic_input is not None:
        xyz = load_point_cloud(args.diagnostic_input)
        report["terrain_diagnostic"] = compute_non_neural_terrain_diagnostic(xyz, cell_m=2.0)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
