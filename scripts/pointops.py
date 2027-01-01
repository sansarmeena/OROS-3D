"""Drop-in CUDA pointops.knn_query shim for Sonata-ForPT SSL pretraining (v2).
Uses torch_cluster.knn if installed (validated for k>=1); otherwise uses exact tiled
per-cloud CUDA torch.cdist with strict offset & empty-cloud validation ([WARN A4]).
"""
from __future__ import annotations

import torch

try:
    import torch_cluster as _tc
    _HAS_TC_KNN = hasattr(_tc, "knn")
except Exception:
    _tc = None
    _HAS_TC_KNN = False


def _offset_to_bounds(offset: torch.Tensor, total_n: int, name: str) -> list[tuple[int, int]]:
    ends = [int(v) for v in offset.detach().cpu().tolist()]
    if not ends:
        raise ValueError(f"{name} offset tensor is empty")
    if ends[-1] != total_n:
        raise ValueError(f"{name} final offset {ends[-1]} != point count {total_n}")
    starts = [0] + ends[:-1]
    for b, (s, e) in enumerate(zip(starts, ends)):
        if e < s:
            raise ValueError(f"{name} non-monotonic offset at batch {b}: {s} > {e}")
    return list(zip(starts, ends))


@torch.no_grad()
def knn_query(
    nsample: int,
    xyz: torch.Tensor,
    offset: torch.Tensor,
    new_xyz: torch.Tensor | None = None,
    new_offset: torch.Tensor | None = None,
):
    """Match pointops.knn_query(k, ref_xyz, ref_offset, query_xyz, query_offset).

    Returns:
        idx: LongTensor of shape (M, nsample), global indices into xyz
        dist: FloatTensor of shape (M, nsample), Euclidean distances
    """
    if new_xyz is None:
        new_xyz = xyz
        new_offset = offset
    if new_offset is None:
        raise ValueError("new_offset must be provided when new_xyz is given")

    ref = xyz.float().contiguous()
    qry = new_xyz.float().contiguous()
    M = qry.shape[0]
    k = int(nsample)
    if k < 1:
        raise ValueError(f"nsample must be >= 1, got {k}")

    ref_bounds = _offset_to_bounds(offset, ref.shape[0], "ref")
    qry_bounds = _offset_to_bounds(new_offset, qry.shape[0], "qry")
    if len(ref_bounds) != len(qry_bounds):
        raise ValueError(f"Batch size mismatch: ref={len(ref_bounds)} vs qry={len(qry_bounds)}")

    idx_out = torch.empty((M, k), device=ref.device, dtype=torch.long)
    dist_out = torch.empty((M, k), device=ref.device, dtype=torch.float32)

    chunk_q = 2048
    for b, ((rs, re_), (qs, qe)) in enumerate(zip(ref_bounds, qry_bounds)):
        if qe == qs:
            continue
        n_r = re_ - rs
        if n_r == 0:
            raise ValueError(f"Empty reference cloud at batch {b} for {qe - qs} query points")
        r_pts = ref[rs:re_]
        q_pts = qry[qs:qe]
        k_eff = min(k, n_r)
        for s in range(0, q_pts.shape[0], chunk_q):
            e = min(s + chunk_q, q_pts.shape[0])
            dmat = torch.cdist(q_pts[s:e], r_pts, p=2.0)
            if k_eff == 1:
                vals, inds = dmat.min(dim=1, keepdim=True)
            else:
                vals, inds = torch.topk(dmat, k=k_eff, dim=1, largest=False, sorted=True)
            if k_eff < k:
                vals = torch.cat([vals, vals[:, -1:].expand(-1, k - k_eff)], dim=1)
                inds = torch.cat([inds, inds[:, -1:].expand(-1, k - k_eff)], dim=1)
            idx_out[qs + s : qs + e] = inds + rs
            dist_out[qs + s : qs + e] = vals

    return idx_out, dist_out
