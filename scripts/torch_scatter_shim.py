"""
Exact PyTorch-native CUDA shim for torch_scatter (segment_coo, segment_csr, scatter_add, scatter_mean, scatter).
Used ONLY inside cache/wheels_blk96 on Python 3.13 / Blackwell sm_120 where PyG torch_scatter wheels
are unavailable. Supports arbitrary-dim _expand_index + autograd-preserving empty path.
"""
from __future__ import annotations

import torch

_REDUCE_MAP = {
    "sum": "sum",
    "add": "sum",
    "mean": "mean",
    "min": "amin",
    "max": "amax",
}


def _expand_index(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    dim %= src.ndim
    idx = index.long()
    if idx.ndim == 1:
        shape = [1] * src.ndim
        shape[dim] = idx.numel()
        idx = idx.reshape(shape)
    else:
        while idx.ndim < src.ndim:
            idx = idx.unsqueeze(-1)
    return idx.expand_as(src)


def segment_coo(
    src: torch.Tensor,
    index: torch.Tensor,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    if out is not None:
        raise NotImplementedError("torch_scatter_shim.segment_coo does not support in-place `out` tensor")
    mode = _REDUCE_MAP[reduce]
    idx = index.long()
    dim = idx.ndim - 1
    if dim_size is None:
        dim_size = int(idx.max().item()) + 1 if idx.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    base = torch.zeros(shape, dtype=src.dtype, device=src.device)
    if src.numel() == 0 or dim_size == 0:
        return base + src.sum() * 0
    exp_idx = _expand_index(idx, src, dim)
    return base.scatter_reduce(dim, exp_idx, src, reduce=mode, include_self=False)


def segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    if out is not None:
        raise NotImplementedError("torch_scatter_shim.segment_csr does not support in-place `out` tensor")
    if indptr.ndim != 1:
        raise NotImplementedError(f"torch_scatter_shim.segment_csr only supports 1D indptr, got ndim={indptr.ndim}")
    counts = indptr[1:] - indptr[:-1]
    n_seg = int(counts.shape[0])
    index = torch.repeat_interleave(
        torch.arange(n_seg, device=src.device, dtype=torch.long),
        counts.long(),
    )
    return segment_coo(src, index, dim_size=n_seg, reduce=reduce)


def scatter_add(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    if out is not None:
        raise NotImplementedError("torch_scatter_shim.scatter_add does not support in-place `out` tensor")
    dim = dim % src.ndim
    idx = index.long()
    if dim_size is None:
        dim_size = int(idx.max().item()) + 1 if idx.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    base = torch.zeros(shape, dtype=src.dtype, device=src.device)
    if src.numel() == 0 or dim_size == 0:
        return base + src.sum() * 0
    exp_idx = _expand_index(idx, src, dim)
    return base.scatter_add(dim, exp_idx, src)


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)


def scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    return scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="mean")


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    raise NotImplementedError("torch_scatter_shim.scatter_max (argmin/argmax indices) is not implemented")


def scatter_min(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
    raise NotImplementedError("torch_scatter_shim.scatter_min (argmin/argmax indices) is not implemented")


def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    if out is not None:
        raise NotImplementedError("torch_scatter_shim.scatter does not support in-place `out` tensor")
    if reduce in ("sum", "add"):
        return scatter_add(src, index, dim=dim, dim_size=dim_size)
    mode = _REDUCE_MAP[reduce]
    dim = dim % src.ndim
    idx = index.long()
    if dim_size is None:
        dim_size = int(idx.max().item()) + 1 if idx.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    base = torch.zeros(shape, dtype=src.dtype, device=src.device)
    if src.numel() == 0 or dim_size == 0:
        return base + src.sum() * 0
    exp_idx = _expand_index(idx, src, dim)
    return base.scatter_reduce(dim, exp_idx, src, reduce=mode, include_self=False)
