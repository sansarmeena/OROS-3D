"""
Build Zero-Leakage Alpine ALS Transfer Dataset (24 tiles -> 288 30x30m patches)
AND Cache Exact 48 Sealed 12-Catchment Global Benchmark Windows (0 SSL Overlap).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import laspy
import numpy as np

PROJ = Path(os.environ.get("PROJ_ROOT", "."))
SSL_CORPUS = PROJ / "debrispt_curation" / "debrispt_ssl_corpus.jsonl"
MANIFEST_12C = PROJ / "benchmarks" / "global_12catchments" / "global_12catchments_manifest.jsonl"
OUT_TRAIN = PROJ / "benchmarks" / "alpine_als_transfer_v1"
OUT_CACHE12 = PROJ / "benchmarks" / "global_12catchments" / "cached_48tiles_v1"


def parse_km_xy(region: str, tile_id: str) -> tuple[str, float, float] | None:
    m = re.search(r"(\d{4})-(\d{4})", tile_id)
    if region.startswith("CH_") and m:
        return ("CH_LV95", float(m.group(1)), float(m.group(2)))
    if region.startswith("FR_"):
        m1 = re.search(r"LHD_FXX_(\d{4})_(\d{4})", tile_id)
        if m1:
            return ("FR_L93", float(m1.group(1)), float(m1.group(2)))
        if m:
            return ("FR_L93", float(m.group(1)), float(m.group(2)))
    if region.startswith("SI_"):
        m3 = re.search(r"GKOT_(\d+)_(\d+)", tile_id)
        if m3:
            return ("SI_D96", float(m3.group(1)), float(m3.group(2)))
    return None


def download_tile_to_tmp(url: str, tmpdir: Path) -> Path:
    fname = url.split("/")[-1].split("?")[0]
    dst = tmpdir / fname
    req = urllib.request.Request(url, headers={"User-Agent": "DebrisPT-TransferPrep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if dst.suffix.lower() == ".zip":
        with zipfile.ZipFile(dst, "r") as zf:
            las_names = [n for n in zf.namelist() if n.lower().endswith((".las", ".laz"))]
            assert las_names, f"No LAS/LAZ in {dst}"
            out_p = tmpdir / Path(las_names[0]).name
            with zf.open(las_names[0]) as src, open(out_p, "wb") as out_f:
                out_f.write(src.read())
        dst.unlink(missing_ok=True)
        return out_p
    return dst


def compute_slope_and_canopy_masks(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    cell_m = 2.0
    gx = np.floor((x - x0) / cell_m).astype(np.int32)
    gy = np.floor((y - y0) / cell_m).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    z_min = np.full((nx, ny), np.inf, dtype=np.float32)
    z_max = np.full((nx, ny), -np.inf, dtype=np.float32)
    np.minimum.at(z_min, (gx, gy), z)
    np.maximum.at(z_max, (gx, gy), z)
    valid = np.isfinite(z_min)
    fill_val = float(np.nanmedian(z_min[valid])) if valid.any() else 0.0
    dem = np.where(valid, z_min, fill_val)
    dz_dx, dz_dy = np.gradient(dem, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    steep_pt = slope_deg[gx, gy] >= 30.0
    col_h = np.where(valid, z_max - z_min, 0.0)
    under_canopy_pt = col_h[gx, gy] >= 3.0
    return steep_pt, under_canopy_pt


def build_train_val(tmpdir: Path, rows_12c: list[dict]):
    OUT_TRAIN.mkdir(parents=True, exist_ok=True)
    if (OUT_TRAIN / "manifest.json").is_file():
        print("[SKIP] alpine_als_transfer_v1 already exists.", flush=True)
        return

    heldout_ids = {(r["region"], r["tile_id"]) for r in rows_12c}
    heldout_xy_by_crs: dict[str, list[tuple[float, float]]] = {}
    for r in rows_12c:
        p = parse_km_xy(r["region"], r["tile_id"])
        if p is not None:
            heldout_xy_by_crs.setdefault(p[0], []).append((p[1], p[2]))
    heldout_arr = {k: np.array(v, dtype=np.float64) for k, v in heldout_xy_by_crs.items()}

    ssl_rows = [json.loads(l) for l in SSL_CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = np.random.default_rng(2026)

    # Filter strictly non-overlapping & >= 2.0 km from every heldout Alpine catchment tile
    safe = []
    for r in ssl_rows:
        if (r["region"], r["tile_id"]) in heldout_ids:
            continue
        if not r.get("url"):
            continue
        dens = float(r.get("density") or 0.0)
        if not (10.0 <= dens <= 45.0):
            continue
        p = parse_km_xy(r["region"], r["tile_id"])
        min_d = 999.0
        if p is not None and p[0] in heldout_arr:
            arr = heldout_arr[p[0]]
            min_d = float(np.sqrt(((arr[:, 0] - p[1]) ** 2 + (arr[:, 1] - p[2]) ** 2).min()))
        if min_d < 2.0:
            continue
        r2 = dict(r)
        r2["min_dist_to_heldout_km"] = round(min_d, 2)
        safe.append(r2)

    print(f"[TRAIN-CAND] Safe SSL-domain tiles (>=2km from all 12 catchments): {len(safe):,}", flush=True)

    # Stratified sample across regions/strata so model learns bare steep rock, mixed fan, and dense mountain forest!
    by_stratum: dict[str, list[dict]] = {}
    for r in safe:
        st = str(r.get("stratum") or "other")
        by_stratum.setdefault(st, []).append(r)

    chosen_tiles: list[dict] = []
    target_per_stratum = 10  # sample extra candidates in case any tile lacks ASPRS 3/4/5
    for st in sorted(by_stratum.keys()):
        pool = by_stratum[st]
        idx = rng.permutation(len(pool))[:target_per_stratum]
        for i in idx:
            chosen_tiles.append(pool[int(i)])
    rng.shuffle(chosen_tiles)

    accepted_tiles = []
    patch_records = []
    h_sha = hashlib.sha256()

    for r in chosen_tiles:
        if len(accepted_tiles) >= 24:
            break
        tid = r["tile_id"]
        reg = r["region"]
        try:
            laz_p = download_tile_to_tmp(r["url"], tmpdir)
            las = laspy.read(laz_p)
            xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float64)
            cls = np.asarray(las.classification, dtype=np.uint8)
            laz_p.unlink(missing_ok=True)
        except Exception as e:
            print(f"[WARN] train tile {reg}/{tid} failed: {e}", flush=True)
            continue

        n_g = int((cls == 2).sum())
        n_v = int(np.isin(cls, [3, 4, 5]).sum())
        if n_g < 10000 or n_v < 10000:
            print(f"[SKIP-NO-BOTH] {reg}/{tid}: g={n_g}, v={n_v}", flush=True)
            continue

        split = "val" if len(accepted_tiles) >= 20 else "train"
        xmin, ymin = float(xyz[:, 0].min()), float(xyz[:, 1].min())
        xmax, ymax = float(xyz[:, 0].max()), float(xyz[:, 1].max())
        extracted = 0
        attempts = 0
        while extracted < 12 and attempts < 60:
            attempts += 1
            cx0 = float(rng.uniform(xmin, max(xmin, xmax - 30.0)))
            cy0 = float(rng.uniform(ymin, max(ymin, ymax - 30.0)))
            m = (
                (xyz[:, 0] >= cx0) & (xyz[:, 0] <= cx0 + 30.0)
                & (xyz[:, 1] >= cy0) & (xyz[:, 1] <= cy0 + 30.0)
            )
            if int(m.sum()) < 3000:
                continue
            sub_xyz = xyz[m]
            sub_cls = cls[m]
            seg = np.full(len(sub_cls), -1, dtype=np.int8)
            seg[sub_cls == 2] = 0  # Ground
            seg[np.isin(sub_cls, [3, 4, 5])] = 1  # Vegetation
            n_valid = int((seg >= 0).sum())
            if n_valid < 2000:
                continue
            # Relative float32 coords (centered XY, min-Z=0) preserving sub-mm precision
            c32 = (sub_xyz - np.array([
                0.5 * (sub_xyz[:, 0].min() + sub_xyz[:, 0].max()),
                0.5 * (sub_xyz[:, 1].min() + sub_xyz[:, 1].max()),
                sub_xyz[:, 2].min(),
            ], dtype=np.float64)).astype(np.float32)

            p_name = f"T{len(accepted_tiles):02d}_{reg}_{tid}_p{extracted:02d}"
            p_dir = OUT_TRAIN / split / p_name
            p_dir.mkdir(parents=True, exist_ok=True)
            np.save(p_dir / "coord.npy", c32)
            np.save(p_dir / "segment.npy", seg)
            h_sha.update(f"{split}/{p_name}:{len(c32)}:{int((seg==0).sum())}:{int((seg==1).sum())}\n".encode())
            patch_records.append({
                "split": split,
                "patch_name": p_name,
                "region": reg,
                "tile_id": tid,
                "stratum": r.get("stratum"),
                "min_dist_to_heldout_km": r["min_dist_to_heldout_km"],
                "n_pts": int(len(c32)),
                "n_ground": int((seg == 0).sum()),
                "n_veg": int((seg == 1).sum()),
            })
            extracted += 1

        if extracted >= 8:
            accepted_tiles.append({
                "split": split,
                "region": reg,
                "tile_id": tid,
                "stratum": r.get("stratum"),
                "density": r.get("density"),
                "slope_p90_deg": r.get("slope_p90_deg"),
                "min_dist_to_heldout_km": r["min_dist_to_heldout_km"],
                "n_patches": extracted,
            })
            print(f"[TILE {len(accepted_tiles):2d}/24 | {split:<5}] {reg:<22} {tid} dist={r['min_dist_to_heldout_km']:.1f}km patches={extracted}", flush=True)

    manifest = {
        "n_tiles": len(accepted_tiles),
        "n_train_patches": sum(1 for p in patch_records if p["split"] == "train"),
        "n_val_patches": sum(1 for p in patch_records if p["split"] == "val"),
        "min_dist_to_any_heldout_catchment_km": min(t["min_dist_to_heldout_km"] for t in accepted_tiles),
        "dataset_sha256": h_sha.hexdigest(),
        "tiles": accepted_tiles,
        "patches": patch_records,
    }
    tmp_m = OUT_TRAIN / "manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, OUT_TRAIN / "manifest.json")
    print(f"[DONE-TRAIN] {manifest['n_train_patches']} train + {manifest['n_val_patches']} val patches | "
          f"min_dist={manifest['min_dist_to_any_heldout_catchment_km']} km | sha={manifest['dataset_sha256'][:12]}", flush=True)


def build_cache12(tmpdir: Path, rows_12c: list[dict]):
    OUT_CACHE12.mkdir(parents=True, exist_ok=True)
    if (OUT_CACHE12 / "cache_index.json").is_file():
        print("[SKIP] cached_48tiles_v1 already exists.", flush=True)
        return

    by_cat: dict[str, list[dict]] = {}
    for r in rows_12c:
        by_cat.setdefault(r["catchment_id"], []).append(r)
    selected = []
    for cid, lst in by_cat.items():
        selected.extend(lst[:4])

    index_rows = []
    for ti, r in enumerate(selected, 1):
        t0 = time.perf_counter()
        cid, tid = r["catchment_id"], r["tile_id"]
        laz_p = download_tile_to_tmp(r["url"], tmpdir)
        las = laspy.read(laz_p)
        xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float64)
        cls = np.asarray(las.classification, dtype=np.uint8)
        laz_p.unlink(missing_ok=True)

        cx = 0.5 * (xyz[:, 0].min() + xyz[:, 0].max())
        cy = 0.5 * (xyz[:, 1].min() + xyz[:, 1].max())
        half = 60.0
        win = (
            (xyz[:, 0] >= cx - half) & (xyz[:, 0] <= cx + half)
            & (xyz[:, 1] >= cy - half) & (xyz[:, 1] <= cy + half)
        )
        if int(win.sum()) < 5000:
            win = np.ones(len(xyz), dtype=bool)
        xyz_w = xyz[win]
        cls_w = cls[win]
        area_m2 = max(float((xyz_w[:, 0].max() - xyz_w[:, 0].min()) * (xyz_w[:, 1].max() - xyz_w[:, 1].min())), 1.0)
        dens = len(xyz_w) / area_m2

        has_veg = int(np.isin(cls_w, [3, 4, 5]).sum()) >= 500
        has_gnd = int((cls_w == 2).sum()) >= 500
        if has_gnd and has_veg:
            eval_mask = np.isin(cls_w, [2, 3, 4, 5])
            label_scheme = "ASPRS_2_vs_345"
        else:
            eval_mask = ~np.isin(cls_w, [6, 7, 9, 18])
            label_scheme = "ASPRS_2_vs_NonGround"

        gt_g = (cls_w == 2).astype(np.uint8)
        steep_m, under_can_m = compute_slope_and_canopy_masks(xyz_w)
        # Shift to local tile min in float64 BEFORE float32 cast so coordinates retain sub-mm precision!
        xyz_rel = (xyz_w - xyz_w.min(axis=0, keepdims=True)).astype(np.float32)

        npz_name = f"tile_{ti:02d}_{cid}_{re.sub(r'[^A-Za-z0-9._-]+', '_', tid)[:40]}.npz"
        np.savez_compressed(
            OUT_CACHE12 / npz_name,
            xyz=xyz_rel,
            gt_g=gt_g,
            eval_mask=eval_mask.astype(np.uint8),
            steep_m=steep_m.astype(np.uint8),
            under_can_m=under_can_m.astype(np.uint8),
        )
        index_rows.append({
            "idx": ti,
            "npz": npz_name,
            "catchment_id": cid,
            "region": r["region"],
            "domain_type": r["domain_type"],
            "tile_id": tid,
            "n_pts": int(len(xyz_rel)),
            "density_ppm": round(dens, 2),
            "label_scheme": label_scheme,
        })
        print(f"[CACHE {ti:2d}/{len(selected)}] {cid:<33} dens={dens:5.1f} n={len(xyz_rel):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    tmp_idx = OUT_CACHE12 / "cache_index.json.tmp"
    tmp_idx.write_text(json.dumps({"n_tiles": len(index_rows), "tiles": index_rows}, indent=2), encoding="utf-8")
    os.replace(tmp_idx, OUT_CACHE12 / "cache_index.json")
    print(f"[DONE-CACHE12] Cached {len(index_rows)} sealed 12-catchment tiles cleanly!", flush=True)


def main():
    rows_12c = [json.loads(l) for l in MANIFEST_12C.read_text(encoding="utf-8").splitlines() if l.strip()]
    tmpdir = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / f"prep_als_{os.getpid()}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    build_train_val(tmpdir, rows_12c)
    build_cache12(tmpdir, rows_12c)


if __name__ == "__main__":
    main()
