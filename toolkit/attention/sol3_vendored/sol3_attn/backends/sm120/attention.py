"""Run the SM120 joint exact/representative kernel.

Vendored from sol3-attn 0.1.0 (Apache-2.0; see LICENSE and
THIRD_PARTY_NOTICES.md in the vendored root). The forward-only entry
uses fused_attention.packed_attention_walk, one launch over all heads
over the ids selection index built by prepare_ids (offsets_kernel +
compact_popc in _providers/sol3_compact). The protected prefix is one
dense call instead of a per-chunk loop.

The launch tuple and route constants come from the package's only SM120
profile; they are inherited starting points pending this model's own
measured pass, never inherited verdicts.
"""

import torch

from ...profiles import PROFILES
from ..workspace import Workspace, count_launch
from . import fused_attention as compact
from ._providers import sol3_kv_covariance
from .routing import DEFAULT_COVARIANCE, make_route


_PROFILE = PROFILES["fast"]
_FP8_JOINT_LAUNCH = (128, 4)
_WORKSPACE = Workspace("fast", __package__ + ".")
_REPORTED = set()


def _report_footprint(q, route, covariance, gamma):
    # One-time route footprint per shape: the resident route tensors are
    # the sol3-vs-stock peak-memory delta, so they must be attributable
    # at a glance (768p verdict, docs/kernel_opt/sol3/SOL3.md).
    key = (tuple(q.shape), q.device)
    if key in _REPORTED:
        return
    _REPORTED.add(key)
    from ._providers import h3_mu_route
    nbytes = sum(x.numel() * x.element_size() for x in route.values()
                 if torch.is_tensor(x))
    for val in h3_mu_route.CACHE.values():
        tensors = val if isinstance(val, tuple) else (val,)
        nbytes += sum(x.numel() * x.element_size() for x in tensors
                      if torch.is_tensor(x))
    if covariance is not None:
        nbytes += covariance.numel() * covariance.element_size()
    index_bytes = 0
    for cache_key, bufs in compact._IDS_CACHE.items():
        if cache_key[1] == q.shape[1] and cache_key[2] == q.device.index:
            index_bytes += sum(x.numel() * x.element_size() for x in bufs
                               if torch.is_tensor(x))
    nbytes += index_bytes
    print(f"  sol3 route footprint: {nbytes / 2**20:.1f} MiB resident "
          f"(shape {tuple(q.shape)}, cov_gamma={gamma}, "
          f"compaction index {index_bytes / 2**20:.1f} MiB)")


def forward(q, k, v, *, counters=None, config=None, prefix_tokens=0, dense=None, lse=None):
    q, k, v = (x.contiguous() for x in (q, k, v))
    if not 0 <= prefix_tokens < q.shape[1] or (prefix_tokens and dense is None):
        raise ValueError("A protected prefix requires the native dense-query callback")
    cfg = dict(config or {})
    gamma = float(cfg.pop("cov_gamma", DEFAULT_COVARIANCE))
    fp8 = bool(cfg.pop("fp8", False))
    if gamma not in (0.0, 0.25, 0.5, 1.0, 1.5):
        raise ValueError("Unsupported covariance coefficient")

    with _WORKSPACE.call(q, counters) as state:
        route = make_route(q, k, v, cfg, prefix_tokens)
        covariance = sol3_kv_covariance.global_covariance(k, v, prefix_tokens) if gamma else None
        if fp8:
            bk, warps = _FP8_JOINT_LAUNCH
        elif state.optimized:
            bk, warps = _PROFILE.joint_launch
        else:
            bk, warps = 128, 8
        out = compact.attention(
            q, k, v, route, prefix_tokens=prefix_tokens, dense=dense,
            bk=bk, warps=warps, fp8=fp8, covariance=covariance,
            cov_gamma=gamma, lse=lse, head_chunk=min(14, q.shape[2]),
        )
        _report_footprint(q, route, covariance, gamma)
        count_launch("joint_walk")
        return out, route


def release():
    return _WORKSPACE.release()
