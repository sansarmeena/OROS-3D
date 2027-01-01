"""
Clean torchrun DDP launcher for DebrisPT (Sonata-ForPT & Sonata-DebrisPT) without nested mp.spawn.
Steps:
  1. Verifies frozen_train_manifest.json crop count & SHA256 membership BEFORE training.
  2. Resolves & persists DEBRISPT_DEGRADATION_MODE explicitly into cfg BEFORE cfg.dump().
  3. Restricts Blackwell spconv.ConvAlgo.Native strictly to spconv SparseConvolution classes.
  4. Broadcasts timestamped save_path cleanly across ranks.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from time import gmtime, strftime

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _verify_frozen_manifest(data_root: str, rank: int) -> dict:
    root = Path(data_root)
    if (root / "crop_index_v2.json").is_file():
        idx_p = root / "crop_index_v2.json"
        sha_p = root / "crop_index_v2.sha256"
        assert sha_p.is_file(), f"Fail-closed: missing sealed {sha_p}"
        expected_file_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
        raw_bytes = idx_p.read_bytes()
        actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_file_sha != expected_file_sha:
            raise RuntimeError(f"v2 crop_index_v2.json SHA256 mismatch: {actual_file_sha} != {expected_file_sha}")
        manifest = json.loads(raw_bytes.decode("utf-8"))
        files = manifest["files"]
        expected_n = int(manifest["n_crops"])
        if len(files) != expected_n or expected_n == 0:
            raise RuntimeError(f"v2 crop index count mismatch: {len(files)} != {expected_n}")
        # Physical spot-check across head/mid/tail crops on disk (non-self-referential check!)
        for idx_chk in (0, len(files) // 2, len(files) - 1):
            fp = root / files[idx_chk]
            if not fp.is_file() or fp.stat().st_size < 1024:
                raise RuntimeError(f"Missing/corrupt physical crop on disk: {fp}")
        if rank == 0:
            print(
                f"[MANIFEST-V2-VERIFIED] Sealed file_sha={actual_file_sha[:16]}... | "
                f"{len(files):,} crops ({manifest.get('unique_area_km2')} km2) | inv_sha={manifest['inventory_sha256'][:16]}...",
                flush=True,
            )
        return {"valid_crops": len(files), "inventory_sha256": manifest["inventory_sha256"], "index_file_sha256": actual_file_sha}

    mp_file = root / "frozen_train_manifest.json"
    if not mp_file.is_file():
        raise FileNotFoundError(f"Missing frozen_train_manifest.json under {root} (BLOCK-08 fail-closed)")
    manifest = json.loads(mp_file.read_text(encoding="utf-8"))
    expected_n = int(manifest["valid_crops"])
    expected_sha = str(manifest["inventory_sha256"])

    train_dir = root / "train"
    actual_dirs = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if len(actual_dirs) != expected_n:
        raise RuntimeError(
            f"Frozen corpus mismatch! Expected {expected_n} crops per manifest, found {len(actual_dirs)} in {train_dir}"
        )
    actual_sha = hashlib.sha256("\n".join(actual_dirs).encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Frozen corpus SHA256 MISMATCH (BLOCK-01 fail-closed)! "
            f"Expected inventory_sha256={expected_sha}, got actual={actual_sha}"
        )
    if rank == 0:
        print(
            f"[MANIFEST-VERIFIED] Exact cryptographic match: {len(actual_dirs)} crops | sha256={actual_sha}",
            flush=True,
        )
    return {"valid_crops": len(actual_dirs), "inventory_sha256": actual_sha}


def _resolve_degradation_mode_in_cfg(cfg):
    """Resolve degradation_mode='ENV' and propagate cfg.seed into view generators BEFORE cfg.dump()."""
    mode = os.environ.get("DEBRISPT_DEGRADATION_MODE")
    def _patch_list(tlist):
        if not isinstance(tlist, list):
            return
        for t in tlist:
            if isinstance(t, dict) and t.get("type") == "AsymmetricMultiViewGenerator":
                if mode and t.get("degradation_mode") == "ENV":
                    t["degradation_mode"] = mode
                t["experiment_seed"] = int(cfg.seed)
            elif isinstance(t, dict) and t.get("type") == "MultiScaleAsymViewGenerator":
                t["experiment_seed"] = int(cfg.seed)
    if "transform" in cfg:
        _patch_list(cfg.transform)
    if "data" in cfg and "train" in cfg.data:
        if "transform" in cfg.data.train:
            _patch_list(cfg.data.train["transform"])
        ds_list = cfg.data.train.get("datasets", [])
        for ds in ds_list:
            if "transform" in ds:
                _patch_list(ds["transform"])


def main():
    mp.set_start_method("forkserver", force=True)
    mp.set_sharing_strategy("file_system")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import debrispt_asymmetric_ssl  # noqa: F401 - registers AsymmetricMultiViewGenerator & Sonata-DebrisPT
    try:
        import oros3d_v2_ssl  # noqa: F401 - registers OROS3DBucketDataset, MultiScaleAsymViewGenerator, OROS3D-v2
    except ImportError:
        pass

    from forpt.engines.defaults import (
        default_argument_parser,
        default_setup,
        get_random_seed,
    )
    from forpt.engines.train import TRAINERS
    from forpt.utils import comm
    from forpt.utils.config import Config

    args = default_argument_parser().parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        comm._LOCAL_PROCESS_GROUP = dist.new_group(list(range(world_size)))

    cfg = Config.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    if cfg.seed is None:
        cfg.seed = get_random_seed()
    cfg.data.train.loop = cfg.epoch // cfg.eval_epoch

    # Resolve ENV mode & propagate seed into MultiScaleAsymViewGenerator BEFORE dumping config
    _resolve_degradation_mode_in_cfg(cfg)

    # Verify frozen manifest membership BEFORE launching training
    if "datasets" in cfg.data.train:
        data_root = cfg.data.train.datasets[0].data_root
    else:
        data_root = cfg.data.train.data_root
    manifest_info = _verify_frozen_manifest(data_root, rank)

    if not cfg.resume:
        ts_box = [strftime("%Y-%m-%d-%H-%M-%S", gmtime()) if rank == 0 else ""]
        if world_size > 1:
            dist.broadcast_object_list(ts_box, src=0)
        cfg.save_path = f"{cfg.save_path}_{ts_box[0]}"

    if rank == 0:
        os.makedirs(os.path.join(cfg.save_path, "model"), exist_ok=True)
        if not cfg.resume:
            cfg.dump(os.path.join(cfg.save_path, "config.py"))
            meta = {
                "degradation_mode": os.environ.get("DEBRISPT_DEGRADATION_MODE", "unknown"),
                "seed": int(cfg.seed),
                "epoch": int(cfg.epoch),
                "batch_size": int(cfg.batch_size),
                "world_size": world_size,
                **manifest_info,
            }
            Path(os.path.join(cfg.save_path, "run_audit_meta.json")).write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        print(
            f"[DebrisPT-DDP] world_size={world_size} save_path={cfg.save_path} "
            f"mode={os.environ.get('DEBRISPT_DEGRADATION_MODE')} resume={cfg.resume} epoch={cfg.epoch}",
            flush=True,
        )

    if world_size > 1:
        comm.synchronize()

    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    if torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] >= 12:
        from spconv.pytorch.conv import SparseConvolution
        import spconv.pytorch as spconv
        patched = 0
        for m in trainer.model.modules():
            if isinstance(m, SparseConvolution):
                m.algo = spconv.ConvAlgo.Native
                patched += 1
        if rank == 0:
            print(f"[BLACKWELL-OK] Set ConvAlgo.Native on {patched} spconv SparseConvolution layers", flush=True)

    # Frozen-Teacher Enforcement: lock requires_grad=False & eval() on teacher when momentum_base >= 1.0
    raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    if getattr(raw_model, "momentum_base", 0.0) >= 1.0 and hasattr(raw_model, "teacher"):
        for p in raw_model.teacher.parameters():
            p.requires_grad = False
        raw_model.teacher.eval()
        # Verify zero teacher parameters exist in optimizer param_groups
        teacher_ids = {id(p) for p in raw_model.teacher.parameters()}
        opt_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
        leaked = teacher_ids & opt_ids
        assert len(leaked) == 0, f"FAIL-CLOSED: {len(leaked)} teacher params found in optimizer!"
        # Verify pretrained checkpoint key coverage explicitly (only geom_head.* may be newly initialized)
        if cfg.weight and not cfg.resume and Path(cfg.weight).is_file():
            ck = torch.load(cfg.weight, map_location="cpu", weights_only=False)
            sd = ck.get("state_dict", ck)
            ck_keys = {k[7:] if k.startswith("module.") else k for k in sd.keys()}
            model_keys = set(raw_model.state_dict().keys())
            missing = sorted(k for k in (model_keys - ck_keys) if not k.endswith("num_batches_tracked"))
            disallowed = [
                k for k in missing
                if not k.startswith(("geom_head.", "jepa_norm.", "jepa_predictor."))
            ]
            assert len(disallowed) == 0, f"FAIL-CLOSED: unexpected uninitialized keys: {disallowed[:10]}"
            if rank == 0:
                print(
                    f"[FROZEN-TEACHER-OK] All {len(model_keys)-len(missing)} pretrained keys verified; "
                    f"only approved new keys={missing}; teacher requires_grad=False & excluded from optimizer!",
                    flush=True,
                )

    trainer.train()

    if world_size > 1:
        comm.synchronize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
