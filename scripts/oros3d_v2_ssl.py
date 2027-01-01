"""
OROS-3D v2: Multi-Scale Frozen-Teacher Density-Asymmetric + Dense-Geometry 3D SSL
==================================================================================
Built directly on our deadlock-free SonataDebrisPT DDP engine:
  1. OROS3DBucketDataset: O(1)-startup flat 256-bucket crop loader reading crop_index_v2.json
     (scales cleanly to 320,327 non-overlapping 100x100 m blocks / 3,203 km² on NFS).
  2. MultiScaleAsymViewGenerator:
       - Computes dense-teacher topographic geometry targets (sin_slope, log_hag) on the
         unmasked 28x28 m native support BEFORE thinning (<1.5 ms CPU).
       - Keeps teacher strictly INTACT DENSE (corpus mean about 22 ppm) while sampling student across
         THREE density regimes per batch:
           * 20% Intact Dense (keep=1.0) -> eliminates native dense-plot forgetting
           * 45% Operational Structured ALS (keep in [0.30, 0.60], swath + canopy occlusion)
           * 35% Ultra-Sparse National ALS (keep in [0.14, 0.30], wide swath 0.6-1.4m + occlusion)
  3. OROS3Dv2Model (MODELS: "OROS3D-v2"):
       - Strictly locked dense teacher (m = 1.0, stop-grad, distributed Sinkhorn-Knopp).
       - Adds lightweight Topographic Geometry Distillation Head (900 -> 256 -> 2, 0.23M params,
         discarded at inference so LitePT-S 12.4M backbone stays 100% drop-in compatible!)
         predicting dense-teacher (sin_slope, log_hag) from sparse+masked student features.
       - Zero DDP unused-parameter risk + synchronized finite-loss checks across all 8 ranks.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from forpt.datasets.builder import DATASETS
from forpt.datasets.transform import TRANSFORMS, Compose
from forpt.models.builder import MODELS
from forpt.models.utils import batch2offset
from forpt.models.utils.structure import Point

from debrispt_asymmetric_transform import _estimate_area_m2
from debrispt_asymmetric_ssl import (
    SonataDebrisPT,
    _crop_seed_int,
    _sample_populated_support,
    _slice_view,
)


def compute_dense_topographic_targets(coord: np.ndarray, cell_m: float = 2.0) -> np.ndarray:
    """
    Compute self-supervised dense topographic targets per point from unmasked native ALS support:
      - col 0: sin(local_slope_deg) in [0, 1] from 2 m bare-envelope DEM gradient
      - col 1: clip(log1p(max(z - z_min_2m, 0)) / 3.5, 0, 1.5) (normalized height-above-ground)
    """
    x, y, z = coord[:, 0], coord[:, 1], coord[:, 2]
    x0, y0 = float(x.min()), float(y.min())
    gx = np.floor((x - x0) / cell_m).astype(np.int32)
    gy = np.floor((y - y0) / cell_m).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    z_min = np.full((nx, ny), np.inf, dtype=np.float32)
    np.minimum.at(z_min, (gx, gy), z)
    valid = np.isfinite(z_min)
    med = float(np.median(z_min[valid])) if valid.any() else 0.0
    dem = np.where(valid, z_min, med)
    if nx >= 2 and ny >= 2:
        dz_dx, dz_dy = np.gradient(dem, cell_m)
        grad_mag = np.hypot(dz_dx, dz_dy)
        # sin(atan(g)) = g / sqrt(1 + g^2) — exact, fast, bounded in [0, 1)
        sin_sl = (grad_mag / np.sqrt(1.0 + grad_mag * grad_mag)).astype(np.float32)
    else:
        sin_sl = np.zeros((nx, ny), dtype=np.float32)

    pt_sin_sl = sin_sl[gx, gy]
    hag = np.maximum(z - dem[gx, gy], 0.0)
    pt_log_hag = np.clip(np.log1p(hag) / 3.5, 0.0, 1.5).astype(np.float32)
    return np.stack([pt_sin_sl, pt_log_hag], axis=1).astype(np.float32)


def _structured_thin_multiscale(
    coord: np.ndarray,
    keep_ratio: float,
    rng: np.random.Generator,
    min_pts: int,
    strip_range: tuple[float, float] = (0.35, 0.90),
    occ_strength: float = 0.60,
) -> tuple[np.ndarray, float]:
    n = len(coord)
    if keep_ratio >= 0.999:
        return np.arange(n, dtype=np.int64), 0.0
    raw_keep = int(round(n * keep_ratio))
    floor_keep = min(min_pts, n)
    clipped = 1.0 if raw_keep < floor_keep else 0.0
    n_keep = min(max(raw_keep, floor_keep), n)
    if n_keep >= n:
        return np.arange(n, dtype=np.int64), clipped

    theta = float(rng.uniform(0.0, np.pi))
    u = coord[:, 0] * np.cos(theta) + coord[:, 1] * np.sin(theta)
    strip_period = float(rng.uniform(strip_range[0], strip_range[1]))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    w_strip = 0.20 + 0.80 * (0.5 * (1.0 + np.cos(2.0 * np.pi * u / strip_period + phase)))

    gx = np.floor((coord[:, 0] - coord[:, 0].min()) / 2.0).astype(np.int64)
    gy = np.floor((coord[:, 1] - coord[:, 1].min()) / 2.0).astype(np.int64)
    cell = gx * (int(gy.max()) + 1) + gy
    _, inv = np.unique(cell, return_inverse=True)
    z = coord[:, 2]
    n_cells = int(inv.max()) + 1
    z_max = np.full(n_cells, -1e9, dtype=np.float32)
    z_min = np.full(n_cells, 1e9, dtype=np.float32)
    np.maximum.at(z_max, inv, z)
    np.minimum.at(z_min, inv, z)
    col_h = np.maximum(z_max[inv] - z_min[inv], 0.1)
    rel_h = np.clip((z - z_min[inv]) / col_h, 0.0, 1.0)
    tall = (col_h > 5.0).astype(np.float32)
    mid_zone = ((rel_h > 0.05) & (rel_h < 0.65)).astype(np.float32)
    w_occ = 1.0 - occ_strength * tall * mid_zone

    probs = (w_strip * w_occ).astype(np.float64)
    probs = np.maximum(probs, 1e-6)
    probs /= probs.sum()
    idx = rng.choice(n, size=n_keep, replace=False, p=probs)
    idx.sort()
    return idx, clipped


@DATASETS.register_module("OROS3DBucketDataset")
class OROS3DBucketDataset(Dataset):
    """Fast O(1)-init bucketed .npy crop dataset reading crop_index_v2.json."""

    def __init__(
        self,
        data_root: str,
        index_file: str = "crop_index_v2.json",
        transform=None,
        test_mode: bool = False,
        loop: int = 1,
        **kwargs,
    ):
        self.data_root = Path(data_root)
        idx_path = self.data_root / index_file
        assert idx_path.is_file(), f"Missing crop index: {idx_path}"
        meta = json.loads(idx_path.read_text(encoding="utf-8"))
        self.files = meta["files"]
        assert len(self.files) > 0, f"Empty crop index: {idx_path}"
        self.transform = Compose(transform)
        self.test_mode = test_mode
        self.loop = int(loop)

    def __len__(self):
        return len(self.files) * self.loop

    def __getitem__(self, idx):
        rel = self.files[idx % len(self.files)]
        p = self.data_root / rel
        arr = np.load(p)
        if arr.dtype == np.int16:
            coord = arr.astype(np.float32) * 0.01
        else:
            coord = arr.astype(np.float32)
        # Fast pre-crop to ~44x44 m when loading 100x100 m blocks so GridSample(0.05) stays <2 ms!
        if len(coord) > 55_000:
            c_pt = coord[np.random.randint(0, len(coord))]
            m = (np.abs(coord[:, 0] - c_pt[0]) <= 22.0) & (np.abs(coord[:, 1] - c_pt[1]) <= 22.0)
            if int(m.sum()) >= 4096:
                coord = coord[m]
        coord[:, 2] -= float(coord[:, 2].min())
        data_dict = {
            "coord": coord,
            "name": Path(rel).stem,
            "index_valid_keys": ["coord"],
        }
        if self.transform is not None:
            data_dict = self.transform(data_dict)
        return data_dict


@TRANSFORMS.register_module("MultiScaleAsymViewGenerator")
class MultiScaleAsymViewGenerator(object):
    """
    OROS-3D v2 Multi-Scale Density-Asymmetric + Topographic Geometry View Generator:
      - Computes dense-teacher (sin_slope, log_hag) on unmasked 28x28 m support.
      - Teacher view is ALWAYS unthinned dense (corpus mean about 22 ppm).
      - Student view samples across 3 density regimes:
          * p_dense (0.20): keep = 1.0 (zero dense forgetting!)
          * p_oper  (0.45): keep in [0.30, 0.60], strip 0.35-0.90m (operational ALS)
          * p_ultra (0.35): keep in [0.14, 0.30], strip 0.60-1.40m (ultra-sparse 4-8 ppm ALS)
    """

    def __init__(
        self,
        experiment_seed: int = 42,
        support_m: float = 28.0,
        p_dense: float = 0.20,
        p_oper: float = 0.45,
        oper_keep_range: tuple[float, float] = (0.30, 0.60),
        ultra_keep_range: tuple[float, float] = (0.14, 0.30),
        min_global_pts: int = 1024,
        min_local_pts: int = 512,
        global_view_num: int = 2,
        global_view_scale: tuple[float, float] = (0.4, 1.0),
        local_view_num: int = 4,
        local_view_scale: tuple[float, float] = (0.1, 0.4),
        global_shared_transform=None,
        global_transform=None,
        local_transform=None,
        max_size: int = 32768,
        view_keys: tuple[str, ...] = ("coord", "origin_coord", "origin_geom"),
    ):
        self.experiment_seed = int(experiment_seed)
        self.support_m = float(support_m)
        self.p_dense = float(p_dense)
        self.p_oper = float(p_oper)
        self.oper_keep_range = tuple(oper_keep_range)
        self.ultra_keep_range = tuple(ultra_keep_range)
        self.min_global_pts = int(min_global_pts)
        self.min_local_pts = int(min_local_pts)
        self.global_view_num = int(global_view_num)
        self.global_view_scale = global_view_scale
        self.local_view_num = int(local_view_num)
        self.local_view_scale = local_view_scale
        self.global_shared_transform = Compose(global_shared_transform)
        self.global_transform = Compose(global_transform)
        self.local_transform = Compose(local_transform)
        self.max_size = int(max_size)
        self.view_keys = tuple(view_keys)
        self._call_counter = 0

    def _get_view(self, point: dict, center: np.ndarray, scale: tuple[float, float], rng: np.random.Generator) -> dict:
        coord = point["coord"]
        max_size = min(self.max_size, coord.shape[0])
        size = max(int(rng.uniform(*scale) * max_size), min(self.min_local_pts, coord.shape[0]))
        index = np.argsort(np.sum(np.square(coord - center), axis=-1))[:size]
        view = dict(index=index)
        for key in point.keys():
            if key in self.view_keys:
                view[key] = point[key][index].copy()
        if "index_valid_keys" in point.keys():
            view["index_valid_keys"] = list(point["index_valid_keys"])
        return view

    def __call__(self, data_dict: dict) -> dict:
        self._call_counter += 1
        crop_id = _crop_seed_int(data_dict.get("name", "crop"))
        root_ss = np.random.SeedSequence([self.experiment_seed, crop_id, self._call_counter])
        support_ss, target_ss, gv_ss, lv_ss = root_ss.spawn(4)
        support_rng = np.random.default_rng(support_ss)
        target_rng = np.random.default_rng(target_ss)
        gv_streams = gv_ss.spawn(self.global_view_num)
        lv_streams = lv_ss.spawn(self.local_view_num)

        # 1. Sample populated 28x28 m support window
        support_fallback = 0.0
        sup_idx, support_fallback = _sample_populated_support(data_dict["origin_coord"], self.support_m, support_rng)
        work = {}
        for k, v in data_dict.items():
            if k in ("coord", "origin_coord") and isinstance(v, np.ndarray) and len(v) == len(data_dict["coord"]):
                work[k] = v[sup_idx].copy()
            else:
                work[k] = copy.deepcopy(v)

        # 2. Compute dense-teacher topographic targets on intact unmasked support BEFORE any thinning!
        work["origin_geom"] = compute_dense_topographic_targets(work["origin_coord"], cell_m=2.0)
        work["index_valid_keys"] = ["coord", "origin_coord", "origin_geom"]

        coord = work["coord"]
        point = self.global_shared_transform(copy.deepcopy(work))
        major_center = coord[int(support_rng.integers(0, len(coord)))]
        major_view = self._get_view(point, major_center, self.global_view_scale, support_rng)
        major_coord = major_view["coord"]

        global_views = [major_view] + [
            self._get_view(
                point=point,
                center=major_coord[int(support_rng.integers(0, major_coord.shape[0]))],
                scale=self.global_view_scale,
                rng=support_rng,
            )
            for _ in range(self.global_view_num - 1)
        ]

        major_local_pool = {k: major_view[k].copy() for k in self.view_keys if k in major_view}
        major_local_pool["index_valid_keys"] = list(self.view_keys)
        cover_mask = np.zeros(major_coord.shape[0], dtype=bool)
        local_views = []
        for _ in range(self.local_view_num):
            if int(np.sum(~cover_mask)) == 0:
                cover_mask[:] = False
            c_idx = int(support_rng.choice(np.where(~cover_mask)[0]))
            lv = self._get_view(major_local_pool, major_coord[c_idx], self.local_view_scale, support_rng)
            local_views.append(lv)
            cover_mask[lv["index"]] = True

        # 3. Sample multi-scale student density regime (teacher ALWAYS stays intact dense!)
        u_reg = float(target_rng.random())
        if u_reg < self.p_dense:
            keep_ratio = 1.0
            strip_range = (0.35, 0.90)
            occ_strength = 0.0
        elif u_reg < self.p_dense + self.p_oper:
            keep_ratio = float(target_rng.uniform(*self.oper_keep_range))
            strip_range = (0.35, 0.90)
            occ_strength = 0.60
        else:
            keep_ratio = float(target_rng.uniform(*self.ultra_keep_range))
            strip_range = (0.60, 1.40)
            occ_strength = 0.65

        view_dict: dict[str, list] = {}
        t_ppms, s_ppms, l_ppms, clip_flags, ratios = [], [], [], [], []

        for g_i, gv in enumerate(global_views):
            gv.pop("index", None)
            orig = gv["origin_coord"]
            area = _estimate_area_m2(orig)
            s_rng = np.random.default_rng(gv_streams[g_i])

            t_idx = np.arange(len(orig), dtype=np.int64)
            s_idx, s_clip = _structured_thin_multiscale(
                orig, keep_ratio, s_rng, min_pts=self.min_global_pts,
                strip_range=strip_range, occ_strength=occ_strength,
            )
            clip_flags.append(s_clip)

            # Note: global_transform only mutates "coord"; origin_coord & origin_geom stay intact!
            gv_aug = self.global_transform(gv)
            t_view = _slice_view(gv_aug, t_idx, self.view_keys)
            s_view = _slice_view(gv_aug, s_idx, ("coord", "origin_coord"))

            t_ppms.append(len(t_view["coord"]) / area)
            s_ppms.append(len(s_view["coord"]) / area)
            ratios.append(float(len(t_view["coord"])) / max(float(len(s_view["coord"])), 1.0))

            for key in self.view_keys:
                view_dict.setdefault(f"global_{key}", []).append(t_view[key])
            for key in ("coord", "origin_coord"):
                view_dict.setdefault(f"student_global_{key}", []).append(s_view[key])

        view_dict["global_offset"] = np.cumsum([d.shape[0] for d in view_dict["global_coord"]])
        view_dict["student_global_offset"] = np.cumsum([d.shape[0] for d in view_dict["student_global_coord"]])

        for l_i, lv in enumerate(local_views):
            lv.pop("index", None)
            orig_l = lv["origin_coord"]
            area_l = _estimate_area_m2(orig_l)
            l_rng = np.random.default_rng(lv_streams[l_i])
            l_idx, l_clip = _structured_thin_multiscale(
                orig_l, keep_ratio, l_rng, min_pts=self.min_local_pts,
                strip_range=strip_range, occ_strength=occ_strength,
            )
            clip_flags.append(l_clip)
            lv_aug = self.local_transform(lv)
            lv_deg = _slice_view(lv_aug, l_idx, ("coord", "origin_coord"))
            l_ppms.append(len(lv_deg["coord"]) / area_l)
            for key in ("coord", "origin_coord"):
                view_dict.setdefault(f"local_{key}", []).append(lv_deg[key])

        view_dict["local_offset"] = np.cumsum([d.shape[0] for d in view_dict["local_coord"]])

        for key in list(view_dict.keys()):
            if "offset" not in key:
                view_dict[key] = np.concatenate(view_dict[key], axis=0)

        view_dict["teacher_ppm"] = np.array([float(np.mean(t_ppms))], dtype=np.float32)
        view_dict["student_ppm"] = np.array([float(np.mean(s_ppms))], dtype=np.float32)
        view_dict["local_ppm"] = np.array([float(np.mean(l_ppms))], dtype=np.float32)
        view_dict["realized_ratio"] = np.array([float(np.mean(ratios))], dtype=np.float32)
        view_dict["clipped_frac"] = np.array([float(np.mean(clip_flags))], dtype=np.float32)
        view_dict["support_fallback_frac"] = np.array([float(support_fallback)], dtype=np.float32)

        data_dict.update(view_dict)
        return data_dict


@MODELS.register_module("OROS3D-v2")
class OROS3Dv2Model(SonataDebrisPT):
    """
    OROS-3D / OROS-JEPA: Frozen-Teacher Multi-Scale Density-Asymmetric 3D-JEPA +
    Self-Supervised Dense Topographic Geometry Distillation (sin_slope, log_hag).
    Supports clean controlled ablations via:
      - jepa_loss_weight  (>0: continuous latent-space 3D-JEPA predictor against LN(teacher_feat))
      - proto_loss_weight (0.0 = Pure 3D-JEPA; >0 = Hybrid JEPA + Sinkhorn prototypes)
      - geom_loss_weight  (>0: dense topographic slope + height-above-ground distillation)
    """

    def __init__(
        self,
        geom_loss_weight: float = 0.25,
        jepa_loss_weight: float = 1.0,
        proto_loss_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.geom_loss_weight = float(geom_loss_weight)
        self.jepa_loss_weight = float(jepa_loss_weight)
        self.proto_loss_weight = float(proto_loss_weight)
        head_in = int(kwargs.get("head_in_channels", 900))
        self.head_in_channels = head_in

        # Lightweight continuous 3D-JEPA latent predictor (discarded at inference -> 12.4M LitePT-S unchanged!)
        self.jepa_norm = nn.LayerNorm(head_in)
        self.jepa_predictor = nn.Sequential(
            nn.Linear(head_in, head_in),
            nn.GELU(),
            nn.Linear(head_in, head_in),
        )
        # Lightweight topographic geometry head (discarded at inference)
        self.geom_head = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

        # Clean DDP parameter hygiene: freeze disabled heads so find_unused_parameters=False never triggers
        if self.proto_loss_weight <= 0.0:
            for p in self.student.mask_head.parameters():
                p.requires_grad = False
            for p in self.student.unmask_head.parameters():
                p.requires_grad = False
        if self.jepa_loss_weight <= 0.0:
            for p in self.jepa_norm.parameters():
                p.requires_grad = False
            for p in self.jepa_predictor.parameters():
                p.requires_grad = False
        if self.geom_loss_weight <= 0.0:
            for p in self.geom_head.parameters():
                p.requires_grad = False

    def _safe_jepa_loss(
        self,
        pred_feat: torch.Tensor,
        target_feat_ln: torch.Tensor,
        match_index: torch.Tensor,
        batch_ids: torch.Tensor,
        device: torch.device,
        branch_name: str,
    ) -> torch.Tensor:
        """Continuous 3D-JEPA masked latent regression: 0.5*SmoothL1(LN) + 0.5*(1 - cos_sim)."""
        distributed = dist.is_available() and dist.is_initialized()
        world = dist.get_world_size() if distributed else 1

        if match_index.shape[0] > 0:
            ids = batch_ids[match_index[:, 0]].long()
            p_m = pred_feat[match_index[:, 0]].float()
            t_m = target_feat_ln[match_index[:, 1]].float()
            l1 = F.smooth_l1_loss(p_m, t_m, beta=0.5, reduction="none").mean(dim=-1)
            cos = 1.0 - F.cosine_similarity(p_m, t_m, dim=-1, eps=1e-6)
            per_pt = 0.5 * l1 + 0.5 * cos
            _, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
            sums = per_pt.new_zeros(counts.numel()).scatter_add(0, inverse, per_pt)
            local_sum = (sums / counts.to(per_pt.dtype)).sum()
            local_count = int(counts.numel())
        else:
            local_sum = pred_feat.float().sum() * 0.0
            local_count = 0

        bad = (~torch.isfinite(local_sum)).to(torch.int32)
        count = torch.tensor(local_count, device=device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        if bad.item():
            raise FloatingPointError(f"Non-finite JEPA loss in branch={branch_name}")
        if count.item() == 0:
            raise RuntimeError(f"Zero global correspondence groups in JEPA branch={branch_name}")
        return local_sum * world / count.to(local_sum.dtype)

    def _safe_geom_loss(self, pred_geom: torch.Tensor, target_geom: torch.Tensor,
                        target_valid: torch.Tensor, match_index: torch.Tensor,
                        batch_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        distributed = dist.is_available() and dist.is_initialized()
        world = dist.get_world_size() if distributed else 1

        if match_index.shape[0] > 0:
            vm = target_valid[match_index[:, 1]]
            mi = match_index[vm]
        else:
            mi = match_index

        cov_geom = self._distributed_coverage(mi, int(pred_geom.shape[0]), device)

        if mi.shape[0] > 0:
            ids = batch_ids[mi[:, 0]].long()
            err = F.smooth_l1_loss(
                pred_geom[mi[:, 0]].float(),
                target_geom[mi[:, 1]].float(),
                beta=0.10,
                reduction="none",
            ).mean(dim=-1)
            _, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
            sums = err.new_zeros(counts.numel()).scatter_add(0, inverse, err)
            local_sum = (sums / counts.to(err.dtype)).sum()
            local_count = int(counts.numel())
        else:
            local_sum = pred_geom.float().sum() * 0.0
            local_count = 0

        bad = (~torch.isfinite(local_sum)).to(torch.int32)
        count = torch.tensor(local_count, device=device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        if bad.item():
            raise FloatingPointError("Non-finite topographic geometry loss in OROS3Dv2Model")
        if count.item() == 0:
            return local_sum * 0.0, cov_geom
        return local_sum * world / count.to(local_sum.dtype), cov_geom

    def forward(self, data_dict, return_point=False):
        if return_point:
            return super().forward(data_dict, return_point=True)

        # guarantee frozen teacher remains strictly in eval() even after trainer calls model.train()
        if self.momentum_base >= 1.0:
            self.teacher.eval()

        s_feat = data_dict["student_global_feat"]
        s_coord = data_dict["student_global_coord"]
        s_origin = data_dict["student_global_origin_coord"]
        s_offset = data_dict["student_global_offset"]
        g_geom_in = data_dict["global_origin_geom"]

        with torch.no_grad():
            global_point = Point(
                feat=data_dict["global_feat"],
                coord=data_dict["global_coord"],
                origin_coord=data_dict["global_origin_coord"],
                origin_geom=g_geom_in,
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"][0],
            )
            global_mask, _ = self.generate_mask(s_coord, s_offset)
            mask_student_coord = s_coord.clone().detach()
            if self.mask_jitter is not None:
                mask_student_coord[global_mask] += torch.clip(
                    torch.randn_like(mask_student_coord[global_mask]).mul(self.mask_jitter),
                    min=-self.mask_jitter * 2,
                    max=self.mask_jitter * 2,
                )

            mask_global_point = Point(
                feat=s_feat,
                coord=mask_student_coord,
                origin_coord=s_origin,
                mask=global_mask,
                offset=s_offset,
                grid_size=data_dict["grid_size"][0],
            )

            local_point = Point(
                feat=data_dict["local_feat"],
                coord=data_dict["local_coord"],
                origin_coord=data_dict["local_origin_coord"],
                offset=data_dict["local_offset"],
                grid_size=data_dict["grid_size"][0],
            )

            loss_terms = []
            telemetry = {}
            global_point_ = self.teacher.backbone(global_point)
            global_point_ = self.up_cast(global_point_, self.up_cast_level)
            global_feat = global_point_.feat

            # Deterministic scatter-mean mapping of dense-teacher origin_geom onto up_cast global_point_
            # with explicit validity mask (ZERO race overwrite, ZERO fabricated [0,0] labels!)
            dense_match = self.match_neighbour(
                global_point_.origin_coord,
                global_point_.offset,
                data_dict["global_origin_coord"],
                data_dict["global_offset"],
            )
            n_t = int(global_point_.origin_coord.shape[0])
            t_geom_sum = torch.zeros((n_t, 2), device=global_feat.device, dtype=torch.float32)
            t_geom_cnt = torch.zeros((n_t, 1), device=global_feat.device, dtype=torch.float32)
            if dense_match.shape[0] > 0:
                q_idx = dense_match[:, 0].long()
                src_g = g_geom_in[dense_match[:, 1].long()].float()
                t_geom_sum.index_add_(0, q_idx, src_g)
                t_geom_cnt.index_add_(0, q_idx, torch.ones((q_idx.shape[0], 1), device=global_feat.device, dtype=torch.float32))
            t_geom_valid = (t_geom_cnt.squeeze(-1) > 0)
            t_geom = t_geom_sum / t_geom_cnt.clamp_min(1.0)

        device = global_feat.device
        # LayerNorm-normalized continuous dense teacher latents for 3D-JEPA regression
        with torch.no_grad():
            global_feat_ln = F.layer_norm(global_feat.float(), (global_feat.shape[-1],))

        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            if self.proto_loss_weight > 0.0:
                with torch.no_grad():
                    global_point_.feat = self.teacher.mask_head(global_feat)
            mask_global_point_ = self.student.backbone(mask_global_point)
            mask_global_point_ = self.up_cast(mask_global_point_, self.up_cast_level)
            student_decoded_feat = mask_global_point_.feat
            mask_pred_sim = self.student.mask_head(student_decoded_feat) if self.proto_loss_weight > 0.0 else None
            if self.jepa_loss_weight > 0.0:
                s_norm = self.jepa_norm(student_decoded_feat)
                mask_pred_jepa = s_norm + self.jepa_predictor(s_norm)
            else:
                mask_pred_jepa = None
            pred_geom = self.geom_head(student_decoded_feat) if self.geom_loss_weight > 0.0 else None

            if self.mask_loss_weight > 0:
                with torch.no_grad():
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        global_point_.origin_coord,
                        global_point_.offset,
                    )
                    telemetry["cov_mask"] = self._distributed_coverage(
                        match_index, int(mask_global_point_.origin_coord.shape[0]), device
                    )
                    if self.proto_loss_weight > 0.0:
                        mask_target_sim = self.sinkhorn_knopp(
                            global_point_.feat[match_index[:, 1]],
                            self.teacher_temp,
                        )
                if self.proto_loss_weight > 0.0:
                    mask_loss = self._safe_ce_loss(
                        mask_pred_sim, mask_target_sim, match_index, mask_global_point_.batch, device, "mask"
                    )
                    telemetry["mask_loss"] = mask_loss.detach().clone()
                    loss_terms.append(mask_loss * self.mask_loss_weight * self.proto_loss_weight)

                if self.jepa_loss_weight > 0.0:
                    jepa_m_loss = self._safe_jepa_loss(
                        mask_pred_jepa, global_feat_ln, match_index, mask_global_point_.batch, device, "jepa_mask"
                    )
                    telemetry["jepa_mask_loss"] = jepa_m_loss.detach().clone()
                    loss_terms.append(jepa_m_loss * self.mask_loss_weight * self.jepa_loss_weight)

                if self.geom_loss_weight > 0.0:
                    geom_loss, cov_geom = self._safe_geom_loss(
                        pred_geom, t_geom, t_geom_valid, match_index, mask_global_point_.batch, device
                    )
                    telemetry["geom_loss"] = geom_loss.detach().clone()
                    telemetry["cov_geom"] = cov_geom
                    loss_terms.append(geom_loss * self.geom_loss_weight)

            if self.roll_mask_loss_weight > 0:
                # Roll teacher coordinates & features across paired global views
                roll_global_point_ = self.roll_point(global_point_)
                with torch.no_grad():
                    # Build exact rolled view indices matching SonataForPT.roll_point
                    # (swap view 0 <-> view 1 inside each sample)
                    if self.jepa_loss_weight > 0.0:
                        roll_feat_pt = Point(
                            feat=global_feat_ln,
                            coord=global_point_.coord,
                            origin_coord=global_point_.origin_coord,
                            offset=global_point_.offset,
                            batch=global_point_.batch,
                        )
                        roll_feat_ln = self.roll_point(roll_feat_pt).feat
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        roll_global_point_.origin_coord,
                        roll_global_point_.offset,
                    )
                    telemetry["cov_roll"] = self._distributed_coverage(
                        match_index, int(mask_global_point_.origin_coord.shape[0]), device
                    )
                    if self.proto_loss_weight > 0.0:
                        roll_mask_target_sim = self.sinkhorn_knopp(
                            roll_global_point_.feat[match_index[:, 1]],
                            self.teacher_temp,
                        )
                if self.proto_loss_weight > 0.0:
                    roll_mask_loss = self._safe_ce_loss(
                        mask_pred_sim, roll_mask_target_sim, match_index, mask_global_point_.batch, device, "roll_mask"
                    )
                    telemetry["roll_mask_loss"] = roll_mask_loss.detach().clone()
                    loss_terms.append(roll_mask_loss * self.roll_mask_loss_weight * self.proto_loss_weight)
                if self.jepa_loss_weight > 0.0:
                    jepa_r_loss = self._safe_jepa_loss(
                        mask_pred_jepa, roll_feat_ln, match_index, mask_global_point_.batch, device, "jepa_roll"
                    )
                    telemetry["jepa_roll_loss"] = jepa_r_loss.detach().clone()
                    loss_terms.append(jepa_r_loss * self.roll_mask_loss_weight * self.jepa_loss_weight)

        if self.unmask_loss_weight > 0:
            if self.proto_loss_weight > 0.0:
                with torch.no_grad():
                    global_point_.feat = self.teacher.unmask_head(global_feat)
            local_point_ = self.student.backbone(local_point)
            local_point_ = self.up_cast(local_point_, self.up_cast_level)
            unmask_pred_sim = self.student.unmask_head(local_point_.feat) if self.proto_loss_weight > 0.0 else None
            if self.jepa_loss_weight > 0.0:
                l_norm = self.jepa_norm(local_point_.feat)
                local_pred_jepa = l_norm + self.jepa_predictor(l_norm)
            else:
                local_pred_jepa = None
            with torch.no_grad():
                principal_view_mask = global_point_.batch % self.num_global_view == 0
                principal_view_batch = (
                    global_point_.batch[principal_view_mask] // self.num_global_view
                )
                match_index = self.match_neighbour(
                    local_point_.origin_coord,
                    local_point_.offset[self.num_local_view - 1 :: self.num_local_view],
                    global_point_.origin_coord[principal_view_mask],
                    batch2offset(principal_view_batch),
                )
                telemetry["cov_local"] = self._distributed_coverage(
                    match_index, int(local_point_.origin_coord.shape[0]), device
                )
                if self.proto_loss_weight > 0.0:
                    unmask_target_sim = self.sinkhorn_knopp(
                        global_point_.feat[principal_view_mask][match_index[:, 1]],
                        self.teacher_temp,
                    )
            if self.proto_loss_weight > 0.0:
                unmask_loss = self._safe_ce_loss(
                    unmask_pred_sim, unmask_target_sim, match_index, local_point_.batch, device, "unmask"
                )
                telemetry["unmask_loss"] = unmask_loss.detach().clone()
                loss_terms.append(unmask_loss * self.unmask_loss_weight * self.proto_loss_weight)
            if self.jepa_loss_weight > 0.0:
                jepa_l_loss = self._safe_jepa_loss(
                    local_pred_jepa, global_feat_ln[principal_view_mask], match_index, local_point_.batch, device, "jepa_local"
                )
                telemetry["jepa_local_loss"] = jepa_l_loss.detach().clone()
                loss_terms.append(jepa_l_loss * self.unmask_loss_weight * self.jepa_loss_weight)

        total_loss = sum(loss_terms)
        distributed = dist.is_available() and dist.is_initialized()
        bad = (~torch.isfinite(total_loss)).to(torch.int32)
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise FloatingPointError("Non-finite total loss detected in OROS3Dv2Model")

        result_dict = {"loss": total_loss}
        for k in ("teacher_ppm", "student_ppm", "local_ppm", "realized_ratio", "clipped_frac", "support_fallback_frac"):
            if k in data_dict:
                telemetry[k] = data_dict[k].float().mean().to(device)

        world = dist.get_world_size() if distributed else 1
        for key, val in telemetry.items():
            v = val.detach().clone()
            if distributed and not key.startswith("cov_"):
                dist.all_reduce(v, op=dist.ReduceOp.SUM)
                v.div_(world)
            result_dict[key] = v

        return result_dict
