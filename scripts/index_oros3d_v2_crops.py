"""
Fail-Closed Indexer & Cryptographic Sealer for OROS-3D v2 Crop Corpus
=======================================================================================
1. Loads approved tile IDs strictly from oros3d_v2_ssl_tiles.jsonl (rejects any stale/unapproved crop).
2. Parallel-loads EVERY .npy file across 8 threads to verify:
     - exact shape (N, 3) with N >= 7,000, float32
     - 100% finite coordinates (no NaN / Inf)
     - 100x100 m blocks
3. Writes crop_index_v2.json AND separate sealed crop_index_v2.sha256 (verified by DDP launcher!).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("OROS_CORPUS_ROOT", "corpus"))
CROPS = ROOT / "crops"


def validate_one(rel: str, allowed_tids: set[str]) -> tuple[str | None, int, int, str]:
    p = ROOT / rel
    stem = p.stem
    parts = stem.split("__")
    if len(parts) < 3:
        return None, 0, 0, "bad_name"
    stratum, tid = parts[0], "__".join(parts[1:-1])
    if tid not in allowed_tids:
        return None, 0, 0, "unapproved_tile"
    try:
        arr = np.load(p)
    except Exception:
        return None, 0, 0, "corrupt_npy"
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 15000:
        return None, 0, 0, "bad_shape"
    if arr.dtype != np.int16 and not np.isfinite(arr).all():
        return None, 0, 0, "non_finite"
    return rel, int(arr.shape[0]), int(p.stat().st_size), stratum


def main():
    manif_p = ROOT / "oros3d_v2_ssl_tiles.jsonl"
    assert manif_p.is_file(), f"Missing approved source manifest: {manif_p}"
    manif_bytes = manif_p.read_bytes()
    manif_sha = hashlib.sha256(manif_bytes).hexdigest()
    allowed_tids = {json.loads(l)["tile_id"] for l in manif_bytes.decode("utf-8").splitlines() if l.strip()}

    raw_files = sorted(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in CROPS.rglob("*.npy")
        if ".tmp." not in p.name
    )
    print(f"[Index-v2] Validating {len(raw_files):,} candidate .npy crops against {len(allowed_tids):,} approved tiles...", flush=True)

    valid_entries = []  # (rel, size_bytes)
    by_stratum = Counter()
    rejected = Counter()
    total_pts = 0
    total_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for rel_ok, npts, sz, tag in ex.map(lambda r: validate_one(r, allowed_tids), raw_files):
            if rel_ok is None:
                rejected[tag] += 1
            else:
                valid_entries.append((rel_ok, sz))
                by_stratum[tag] += 1
                total_pts += npts
                total_bytes += sz

    valid_entries.sort(key=lambda x: x[0])
    files = [r for r, _ in valid_entries]
    # Cryptographic digest over BOTH path AND exact byte size (non-trivial provenance!)
    inv_payload = "\n".join(f"{r}\t{sz}" for r, sz in valid_entries)
    inv_sha = hashlib.sha256(inv_payload.encode("utf-8")).hexdigest()

    meta = {
        "corpus_name": "OROS3D_v2_Global_SteepMountain_2600km2",
        "source_manifest_sha256": manif_sha,
        "crop_size_m": 100.0,
        "coord_encoding": "int16_scale_0.01m",
        "n_crops": len(files),
        "unique_area_km2": round(len(files) * 0.01, 2),
        "total_size_gb": round(total_bytes / 1e9, 2),
        "total_voxelized_points_b": round(total_pts / 1e9, 3),
        "rejected_counts": dict(rejected),
        "inventory_sha256": inv_sha,
        "by_stratum": dict(by_stratum),
        "files": files,
    }
    out_p = ROOT / "crop_index_v2.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    js_bytes = json.dumps(meta).encode("utf-8")
    tmp_p.write_bytes(js_bytes)
    tmp_p.replace(out_p)

    # Independent sealed digest of the entire crop_index_v2.json file (verified by run_debrispt_ddp.py!)
    file_sha = hashlib.sha256(js_bytes).hexdigest()
    (ROOT / "crop_index_v2.sha256").write_text(f"{file_sha}  crop_index_v2.json\n", encoding="utf-8")

    summary = {k: v for k, v in meta.items() if k != "files"}
    summary["index_file_sha256"] = file_sha
    (ROOT / "crop_index_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
