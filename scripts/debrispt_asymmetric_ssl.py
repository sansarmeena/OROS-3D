"""
DebrisPT IMP-1: Density-Asymmetric 3D SSL Module
==================================================================
Design notes:
  - Deadlock-free distributed Sinkhorn (every rank joins count/sum/row collectives).
  - Local differentiable loss only; detached copies reduced for telemetry;
                         globally weighted correspondence CE loss (no in-place autograd all_reduce).
  - Explicit per-view correspondence counts via torch.unique + scatter_add;
                         never silently discards NaN/Inf; synchronized distributed fault flag.
  - Crisp, contradiction-free relative keep-ratio thinning protocol:
                         `student_keep_ratio_range=(0.25, 0.40)` (exact 2.5x-4.0x reduction per crop).
  - Independent deterministic SeedSequence streams (support, target, teacher,
                         student, locals) guaranteeing IDENTICAL student indices across paired
                         A3/A4 and A5/A6 arms!
  - [BLOCK-07]           Populated 28m support window (up to 8 retries centered on actual points)
                         + local views restricted strictly inside `major_view` principal support!
  - [WARN-E]             Fail-closed on missing DEBRISPT_DEGRADATION_MODE & missing student_global_*.
"""
from __future__ import annotations

import copy
import hashlib
import os
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch_scatter
except ImportError:
    torch_scatter = None

from forpt.datasets.transform import TRANSFORMS, Compose

if torch_scatter is not None:
    from forpt.models.builder import MODELS
    from forpt.models.ssl.sonata_forpt import SonataForPT
    from forpt.models.utils import batch2offset
    from forpt.models.utils.structure import Point
    from forpt.utils.comm import get_world_size
else:
    MODELS = None
    SonataForPT = None
    batch2offset = None
    Point = None
    get_world_size = None

from debrispt_asymmetric_transform import _estimate_area_m2

VALID_MODES = {"none", "sym_random", "asym_random", "asym_structured", "sym_structured"}


def _crop_seed_int(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(str(name).encode("utf-8"), digest_size=4).digest(), "little")


def _sample_populated_support(coord: np.ndarray, support_m: float, rng: np.random.Generator, min_pts: int = 4096) -> tuple[np.ndarray, float]:
    """Sample a contiguous support_m x support_m window centered on actual points (up to 8 retries).
    Returns (indices, fallback_flag) where fallback_flag=1.0 iff best 28m window had <2048 pts."""
    n = len(coord)
    xmin, ymin = float(coord[:, 0].min()), float(coord[:, 1].min())
    xmax, ymax = float(coord[:, 0].max()), float(coord[:, 1].max())
    if (xmax - xmin) <= support_m and (ymax - ymin) <= support_m:
        return np.arange(n, dtype=np.int64), 0.0

    half = 0.5 * support_m
    best_idx = None
    for _ in range(8):
        pt = coord[int(rng.integers(0, n))]
        cx0 = float(np.clip(pt[0] - half, xmin, max(xmin, xmax - support_m)))
        cy0 = float(np.clip(pt[1] - half, ymin, max(ymin, ymax - support_m)))
        m = (
            (coord[:, 0] >= cx0) & (coord[:, 0] <= cx0 + support_m)
            & (coord[:, 1] >= cy0) & (coord[:, 1] <= cy0 + support_m)
        )
        idx = np.flatnonzero(m)
        if best_idx is None or len(idx) > len(best_idx):
            best_idx = idx
        if len(idx) >= min_pts:
            return idx, 0.0
    if best_idx is not None and len(best_idx) >= 2048:
        return best_idx, 0.0
    return np.arange(n, dtype=np.int64), 1.0


def _random_thin_ratio(n: int, keep_ratio: float, rng: np.random.Generator, min_pts: int) -> tuple[np.ndarray, float]:
    raw_keep = int(round(n * keep_ratio))
    floor_keep = min(min_pts, n)
    clipped = 1.0 if raw_keep < floor_keep else 0.0
    n_keep = min(max(raw_keep, floor_keep), n)
    if n_keep >= n:
        return np.arange(n, dtype=np.int64), clipped
    idx = rng.choice(n, size=n_keep, replace=False)
    idx.sort()
    return idx, clipped


def _structured_thin_ratio(
    coord: np.ndarray,
    keep_ratio: float,
    rng: np.random.Generator,
    min_pts: int,
) -> tuple[np.ndarray, float]:
    """
    Targeted relative structured ALS-like thinning subject to min_pts floor:
      1. Cross-track scan-line strip modulation at random flight azimuth (0.35-0.90 m period).
      2. Relative-elevation canopy occlusion weighting (attenuates mid-stem zone 0.05..0.65
         inside tall >=5 m 2 m columns; probabilistic weighting).
    Returns (indices, clipped_flag).
    """
    n = len(coord)
    raw_keep = int(round(n * keep_ratio))
    floor_keep = min(min_pts, n)
    clipped = 1.0 if raw_keep < floor_keep else 0.0
    n_keep = min(max(raw_keep, floor_keep), n)
    if n_keep >= n:
        return np.arange(n, dtype=np.int64), clipped

    theta = float(rng.uniform(0.0, np.pi))
    u = coord[:, 0] * np.cos(theta) + coord[:, 1] * np.sin(theta)
    strip_period = float(rng.uniform(0.35, 0.90))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    w_strip = 0.25 + 0.75 * (0.5 * (1.0 + np.cos(2.0 * np.pi * u / strip_period + phase)))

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
    w_occ = 1.0 - 0.60 * tall * mid_zone

    probs = (w_strip * w_occ).astype(np.float64)
    probs = np.maximum(probs, 1e-6)
    probs /= probs.sum()

    idx = rng.choice(n, size=n_keep, replace=False, p=probs)
    idx.sort()
    return idx, clipped


def _slice_view(view: dict, idx: np.ndarray, view_keys: tuple[str, ...]) -> dict:
    out = {}
    for k in view_keys:
        if k in view:
            out[k] = view[k][idx].copy()
    if "index_valid_keys" in view:
        out["index_valid_keys"] = list(view["index_valid_keys"])
    return out


@TRANSFORMS.register_module("AsymmetricMultiViewGenerator")
class AsymmetricMultiViewGenerator(object):
    """
    multi-view generator for controlled arms A2..A6:
      - Uses independent deterministic SeedSequence child streams for support, target ratio,
        teacher degradation, student degradation, and each local view.
      - Guarantees EXACT IDENTICAL student point subsets between A3 & A4 (random) and between
        A5 & A6 (structured) when given identical input views & seeds.
      - Uses contradiction-free relative keep-ratio thinning `keep_ratio ~ U(0.25, 0.40)`
        yielding clean 2.5x-4.0x teacher:student density contrast across the Alpine corpus.
      - Restricts local views strictly inside `major_view` principal support.
      - Fail-closed when DEBRISPT_DEGRADATION_MODE is unset if degradation_mode="ENV".
    """

    def __init__(
        self,
        degradation_mode: str = "ENV",
        experiment_seed: int = 42,
        support_m: float = 28.0,
        student_keep_ratio_range: tuple[float, float] = (0.25, 0.40),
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
        center_height_scale: tuple[float, float] = (0.0, 1.0),
        shared_global_view: bool = False,
        view_keys: tuple[str, ...] = ("coord", "origin_coord"),
    ):
        if degradation_mode == "ENV":
            if "DEBRISPT_DEGRADATION_MODE" not in os.environ:
                raise RuntimeError("DEBRISPT_DEGRADATION_MODE environment variable must be explicitly set (fail-closed)!")
            degradation_mode = os.environ["DEBRISPT_DEGRADATION_MODE"]
        if degradation_mode not in VALID_MODES:
            raise ValueError(
                f"Invalid degradation_mode={degradation_mode!r}; expected one of {sorted(VALID_MODES)}"
            )
        self.degradation_mode = degradation_mode
        self.experiment_seed = int(experiment_seed)
        self.support_m = float(support_m)
        self.student_keep_ratio_range = (float(student_keep_ratio_range[0]), float(student_keep_ratio_range[1]))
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
        self.center_height_scale = center_height_scale
        self.shared_global_view = shared_global_view
        self.view_keys = tuple(view_keys)
        self._call_counter = 0
        assert "coord" in self.view_keys and "origin_coord" in self.view_keys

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

    def _select_indices(
        self,
        origin_coord: np.ndarray,
        keep_ratio: float,
        rng: np.random.Generator,
        role: str,
        min_pts: int,
    ) -> tuple[np.ndarray, float]:
        n = len(origin_coord)
        mode = self.degradation_mode
        if mode == "none":
            return np.arange(n, dtype=np.int64), 0.0
        if role == "teacher":
            if mode in {"asym_random", "asym_structured"}:
                return np.arange(n, dtype=np.int64), 0.0
            if mode == "sym_random":
                return _random_thin_ratio(n, keep_ratio, rng, min_pts=min_pts)
            if mode == "sym_structured":
                return _structured_thin_ratio(origin_coord, keep_ratio, rng, min_pts=min_pts)
        else:
            if mode in {"sym_random", "asym_random"}:
                return _random_thin_ratio(n, keep_ratio, rng, min_pts=min_pts)
            if mode in {"asym_structured", "sym_structured"}:
                return _structured_thin_ratio(origin_coord, keep_ratio, rng, min_pts=min_pts)
        raise AssertionError(f"Unhandled mode={mode} role={role}")

    def __call__(self, data_dict: dict) -> dict:
        self._call_counter += 1
        crop_id = _crop_seed_int(data_dict.get("name", "crop"))
        # Independent child streams: ZERO RNG drift between paired A3/A4 and A5/A6 arms!
        root_ss = np.random.SeedSequence([self.experiment_seed, crop_id, self._call_counter])
        support_ss, target_ss, gv_ss, lv_ss = root_ss.spawn(4)
        support_rng = np.random.default_rng(support_ss)
        target_rng = np.random.default_rng(target_ss)
        gv_streams = gv_ss.spawn(self.global_view_num)
        lv_streams = lv_ss.spawn(self.local_view_num)

        # 1. Sample populated 28x28 m spatial support window (records support_fallback_frac telemetry)
        support_fallback = 0.0
        if self.support_m > 0:
            sup_idx, support_fallback = _sample_populated_support(data_dict["origin_coord"], self.support_m, support_rng)
            work = {}
            for k, v in data_dict.items():
                if k in self.view_keys and isinstance(v, np.ndarray) and len(v) == len(data_dict["coord"]):
                    work[k] = v[sup_idx].copy()
                else:
                    work[k] = copy.deepcopy(v)
        else:
            work = copy.deepcopy(data_dict)

        coord = work["coord"]
        point = self.global_shared_transform(copy.deepcopy(work))
        z_min = float(coord[:, 2].min())
        z_max = float(coord[:, 2].max())
        z_min_ = z_min + (z_max - z_min) * self.center_height_scale[0]
        z_max_ = z_min + (z_max - z_min) * self.center_height_scale[1]
        center_mask = np.logical_and(coord[:, 2] >= z_min_, coord[:, 2] <= z_max_)
        cand_idx = np.where(center_mask)[0]
        if len(cand_idx) == 0:
            cand_idx = np.arange(len(coord))

        major_center = coord[int(support_rng.choice(cand_idx))]
        major_view = self._get_view(point, major_center, self.global_view_scale, support_rng)
        major_coord = major_view["coord"]

        if not self.shared_global_view:
            global_views = [
                self._get_view(
                    point=point,
                    center=major_coord[int(support_rng.integers(0, major_coord.shape[0]))],
                    scale=self.global_view_scale,
                    rng=support_rng,
                )
                for _ in range(self.global_view_num - 1)
            ]
        else:
            global_views = [
                {key: (val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val)) for key, val in major_view.items()}
                for _ in range(self.global_view_num - 1)
            ]
        global_views = [major_view] + global_views

        # Local views restricted STRICTLY inside major_view principal support (BLOCK-07 fix!)
        major_local_pool = {k: major_view[k].copy() for k in self.view_keys if k in major_view}
        if "index_valid_keys" in major_view:
            major_local_pool["index_valid_keys"] = list(major_view["index_valid_keys"])
        cover_mask = np.zeros(major_coord.shape[0], dtype=bool)
        local_views = []
        for i in range(self.local_view_num):
            if int(np.sum(~cover_mask)) == 0:
                cover_mask[:] = False
            c_idx = int(support_rng.choice(np.where(~cover_mask)[0]))
            local_view = self._get_view(
                point=major_local_pool,
                center=major_coord[c_idx],
                scale=self.local_view_scale,
                rng=support_rng,
            )
            local_views.append(local_view)
            cover_mask[local_view["index"]] = True

        # Shared keep_ratio drawn from independent target_rng (identical across all paired arms!)
        keep_ratio = float(target_rng.uniform(self.student_keep_ratio_range[0], self.student_keep_ratio_range[1]))

        view_dict: dict[str, list] = {}
        t_ppms, s_ppms, l_ppms, clip_flags, ratios = [], [], [], [], []

        for g_i, gv in enumerate(global_views):
            gv.pop("index", None)
            orig = gv["origin_coord"]
            area = _estimate_area_m2(orig)

            # Strictly independent teacher & student RNG streams
            t_ss, s_ss = gv_streams[g_i].spawn(2)
            t_rng = np.random.default_rng(t_ss)
            s_rng = np.random.default_rng(s_ss)

            t_idx, t_clip = self._select_indices(orig, keep_ratio, t_rng, role="teacher", min_pts=self.min_global_pts)
            if self.degradation_mode == "none":
                s_idx, s_clip = t_idx, 0.0
            else:
                s_idx, s_clip = self._select_indices(orig, keep_ratio, s_rng, role="student", min_pts=self.min_global_pts)
            clip_flags.append(s_clip)

            gv_aug = self.global_transform(gv)
            t_view = _slice_view(gv_aug, t_idx, self.view_keys)
            s_view = _slice_view(gv_aug, s_idx, self.view_keys)

            t_ppms.append(len(t_view["coord"]) / area)
            s_ppms.append(len(s_view["coord"]) / area)
            ratios.append(float(len(t_view["coord"])) / max(float(len(s_view["coord"])), 1.0))

            for key in self.view_keys:
                view_dict.setdefault(f"global_{key}", []).append(t_view[key])
                view_dict.setdefault(f"student_global_{key}", []).append(s_view[key])

        view_dict["global_offset"] = np.cumsum([d.shape[0] for d in view_dict["global_coord"]])
        view_dict["student_global_offset"] = np.cumsum([d.shape[0] for d in view_dict["student_global_coord"]])

        for l_i, lv in enumerate(local_views):
            lv.pop("index", None)
            orig_l = lv["origin_coord"]
            area_l = _estimate_area_m2(orig_l)
            l_rng = np.random.default_rng(lv_streams[l_i])
            l_idx, l_clip = self._select_indices(orig_l, keep_ratio, l_rng, role="local", min_pts=self.min_local_pts)
            clip_flags.append(l_clip)
            lv_aug = self.local_transform(lv)
            lv_deg = _slice_view(lv_aug, l_idx, self.view_keys)
            l_ppms.append(len(lv_deg["coord"]) / area_l)
            for key in self.view_keys:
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


_SonataBase = SonataForPT if SonataForPT is not None else object


class SonataDebrisPT(_SonataBase):
    """
    Density-Asymmetric Self-Distillation (IMP-1):
      - Deadlock-free Sinkhorn across all DDP ranks.
      - Globally weighted correspondence CE with synchronized NaN/Inf detection.
      - Local differentiable loss preserved; detached telemetry reduced cleanly.
      - Fail-closed mandatory student_global_* inputs.
    """

    @staticmethod
    def sinkhorn_knopp(feat, temp, num_iter=3):
        feat = feat.float()
        distributed = dist.is_available() and dist.is_initialized()

        count = torch.tensor(feat.shape[0], device=feat.device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(count, op=dist.ReduceOp.SUM)

        n = int(count.item())
        if n == 0:
            return feat

        k = feat.shape[1]
        if feat.shape[0] > 0:
            shifted = (feat - feat.amax(dim=1, keepdim=True)) / max(float(temp), 1e-6)
            q = shifted.exp().t().contiguous()
        else:
            q = feat.new_empty((k, 0))

        total = q.sum()
        if distributed:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        q = q / total.clamp_min(1e-12)

        for _ in range(num_iter):
            rows = q.sum(dim=1, keepdim=True)
            if distributed:
                dist.all_reduce(rows, op=dist.ReduceOp.SUM)
            q = q / rows.clamp_min(1e-12) / k
            cols = q.sum(dim=0, keepdim=True)
            q = q / cols.clamp_min(1e-12) / n

        return (q * n).t().contiguous()

    def _safe_ce_loss(self, pred_sim, target_sim, match_index, batch_ids, device, branch_name: str):
        distributed = dist.is_available() and dist.is_initialized()
        world = dist.get_world_size() if distributed else 1

        if match_index.shape[0] > 0:
            ids = batch_ids[match_index[:, 0]].long()
            ce = -(
                target_sim.float()
                * F.log_softmax(pred_sim[match_index[:, 0]].float() / self.student_temp, dim=-1)
            ).sum(dim=-1)
            _, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
            sums = ce.new_zeros(counts.numel()).scatter_add(0, inverse, ce)
            local_sum = (sums / counts.to(ce.dtype)).sum()
            local_count = int(counts.numel())
        else:
            local_sum = pred_sim.float().sum() * 0.0
            local_count = 0

        bad = (~torch.isfinite(local_sum)).to(torch.int32)
        count = torch.tensor(local_count, device=device, dtype=torch.int64)
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)

        if bad.item():
            rank = dist.get_rank() if distributed else 0
            raise FloatingPointError(
                f"Non-finite correspondence loss in branch={branch_name} rank={rank} local_count={local_count}"
            )
        if count.item() == 0:
            raise RuntimeError(f"Zero global correspondence groups in branch={branch_name}")

        return local_sum * world / count.to(local_sum.dtype)

    @staticmethod
    def _distributed_coverage(match_index: torch.Tensor, n_queries: int, device: torch.device) -> torch.Tensor:
        uniq_q = int(torch.unique(match_index[:, 0]).numel()) if match_index.shape[0] > 0 else 0
        num = torch.tensor(uniq_q, device=device, dtype=torch.float32)
        den = torch.tensor(max(n_queries, 0), device=device, dtype=torch.float32)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(num, op=dist.ReduceOp.SUM)
            dist.all_reduce(den, op=dist.ReduceOp.SUM)
        return num / den.clamp_min(1.0)

    def forward(self, data_dict, return_point=False):
        if return_point:
            return super().forward(data_dict, return_point=True)

        # Fail-closed mandatory student global inputs
        s_feat = data_dict["student_global_feat"]
        s_coord = data_dict["student_global_coord"]
        s_origin = data_dict["student_global_origin_coord"]
        s_offset = data_dict["student_global_offset"]

        with torch.no_grad():
            global_point = Point(
                feat=data_dict["global_feat"],
                coord=data_dict["global_coord"],
                origin_coord=data_dict["global_origin_coord"],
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

        device = global_feat.device

        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            with torch.no_grad():
                global_point_.feat = self.teacher.mask_head(global_feat)
            mask_global_point_ = self.student.backbone(mask_global_point)
            mask_global_point_ = self.up_cast(mask_global_point_, self.up_cast_level)
            mask_pred_sim = self.student.mask_head(mask_global_point_.feat)

            if self.mask_loss_weight > 0:
                with torch.no_grad():
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        global_point_.origin_coord,
                        global_point_.offset,
                    )
                    mask_target_sim = self.sinkhorn_knopp(
                        global_point_.feat[match_index[:, 1]],
                        self.teacher_temp,
                    )
                    telemetry["cov_mask"] = self._distributed_coverage(
                        match_index, int(mask_global_point_.origin_coord.shape[0]), device
                    )
                mask_loss = self._safe_ce_loss(
                    mask_pred_sim, mask_target_sim, match_index, mask_global_point_.batch, device, "mask"
                )
                telemetry["mask_loss"] = mask_loss.detach().clone()
                loss_terms.append(mask_loss * self.mask_loss_weight)

            if self.roll_mask_loss_weight > 0:
                roll_global_point_ = self.roll_point(global_point_)
                with torch.no_grad():
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        roll_global_point_.origin_coord,
                        roll_global_point_.offset,
                    )
                    roll_mask_target_sim = self.sinkhorn_knopp(
                        roll_global_point_.feat[match_index[:, 1]],
                        self.teacher_temp,
                    )
                    telemetry["cov_roll"] = self._distributed_coverage(
                        match_index, int(mask_global_point_.origin_coord.shape[0]), device
                    )
                roll_mask_loss = self._safe_ce_loss(
                    mask_pred_sim, roll_mask_target_sim, match_index, mask_global_point_.batch, device, "roll_mask"
                )
                telemetry["roll_mask_loss"] = roll_mask_loss.detach().clone()
                loss_terms.append(roll_mask_loss * self.roll_mask_loss_weight)

        if self.unmask_loss_weight > 0:
            with torch.no_grad():
                global_point_.feat = self.teacher.unmask_head(global_feat)
            local_point_ = self.student.backbone(local_point)
            local_point_ = self.up_cast(local_point_, self.up_cast_level)
            unmask_pred_sim = self.student.unmask_head(local_point_.feat)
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
                unmask_target_sim = self.sinkhorn_knopp(
                    global_point_.feat[principal_view_mask][match_index[:, 1]],
                    self.teacher_temp,
                )
                telemetry["cov_local"] = self._distributed_coverage(
                    match_index, int(local_point_.origin_coord.shape[0]), device
                )
            unmask_loss = self._safe_ce_loss(
                unmask_pred_sim, unmask_target_sim, match_index, local_point_.batch, device, "unmask"
            )
            telemetry["unmask_loss"] = unmask_loss.detach().clone()
            loss_terms.append(unmask_loss * self.unmask_loss_weight)

        total_loss = sum(loss_terms)
        distributed = dist.is_available() and dist.is_initialized()
        bad = (~torch.isfinite(total_loss)).to(torch.int32)
        if distributed:
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise FloatingPointError("Non-finite total loss detected across distributed ranks in SonataDebrisPT")

        # Separate local differentiable optimization loss from detached reduced telemetry
        result_dict = {"loss": total_loss}
        for k in ("teacher_ppm", "student_ppm", "local_ppm", "realized_ratio", "clipped_frac", "support_fallback_frac"):
            if k in data_dict:
                telemetry[k] = data_dict[k].float().mean().to(device)

        world = dist.get_world_size() if distributed else 1
        for key, val in telemetry.items():
            v = val.detach().clone()
            if distributed and not key.startswith("cov_"):  # cov_* already globally normalized
                dist.all_reduce(v, op=dist.ReduceOp.SUM)
                v.div_(world)
            result_dict[key] = v

        return result_dict


if SonataForPT is not None:
    MODELS.register_module("Sonata-DebrisPT", module=SonataDebrisPT)
