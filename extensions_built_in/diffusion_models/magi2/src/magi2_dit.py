# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MAGI-2 preview DiT, vendored from the producer tree.

Source: ``vendor/magi2/inference/model/magi2_preview.py`` and
``vendor/magi2/inference/flash_mh_moe/route.py`` of the MAGI-2 ComfyUI-native
release (SandAI, Apache-2.0). The layer/attention/MoE/adapter MATH is kept
verbatim; what is deliberately absent:

* distributed infra (parallelism state, EP dispatch, Ulysses CP) -- this
  fork trains one model per device; ``ep_size``/``cp_size`` are fixed to 1,
  so every EP/CP branch that was identity at world-size 1 is gone.
* the Dynamo custom-op boundary + module registry used to make the producer's
  torch.compile graph stabbable; the producer's @torch.compile wrappers are
  dropped on import -- torch.compile is not a shipped optimization here
  (bookend only), and the wrapped functions keep their verbatim math.
* the MHC/RMSNorm Triton kernels -- the producer ships torch fallbacks for
  every one of them; the fallbacks ARE the math and are what we vendor.
  Triton variants are T3 optimizations, not correctness.
* env-var debug/profiling/dump toggles; fork behavior is config-selected.
* FA2/FA3 attention backends -- we take the producer's own
  ``MAGI2_ATTN_BACKEND=sdpa`` route (``_sdpa_varlen_with_sink``, verbatim):
  pure aten, and BSA/flash experiments land as a separate override later.

The expert weights stay PACKED as shipped: nvfp4 e2m1 codes in uint8
``[E, K, N/2]``, FP8-E4M3 block scales in uint8 ``[E, K/16, N]`` (one scale
per 16 inputs), one fp32 global scale per expert, ``E = num_heads *
num_experts = 12 * 256 = 3072`` per MoE layer (config
``num_experts=256, top_k=6``). ``moe_mlp.forward`` reaches the grouped expert
GEMM only through ``_expert_apply``, which runs the producer algorithm over
the packed rows -- a transient per-row dequant lives only inside its GEMM
group, so no dequantized bf16 experts exist as module state anywhere here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.models.v2._mixin import OstrisModelMixin

_CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# enums / activation
# ---------------------------------------------------------------------------


class MLPActivationType(Enum):
    """Enumeration of supported activation functions for MLP"""

    SWIGLU7 = "swiglu7"


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    # Special marker modality used ONLY at input to identify time tokens.
    # The model will remap TIME -> TEXT internally before passing to
    # ModalityDispatcher, so we do NOT need to increase num_modality or
    # change parameter shapes.
    TIME = 3


def swiglu7(
    x, alpha: float = 1.702, limit: float = 7.0, out_dtype: torch.dtype | None = None
):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    # Clamp the input values
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    # Note we add an extra bias of 1 to the linear layer (from GPT-OSS)
    return (out_glu * (x_linear + 1)).to(out_dtype)


def create_activation_func(activation_type: MLPActivationType) -> Callable:
    if activation_type is MLPActivationType.SWIGLU7:
        return swiglu7
    raise ValueError(f"Unknown activation type: {activation_type}")


# ---------------------------------------------------------------------------
# grouped linear helpers (producer _common, verbatim)
# ---------------------------------------------------------------------------


def _maybe_gather(
    input: torch.Tensor, gather_ids: torch.Tensor | None
) -> torch.Tensor:
    if gather_ids is None:
        return input
    gather_ids = gather_ids.to(input.device)
    if gather_ids.dim() == 1:
        return input.index_select(0, gather_ids)
    return torch.gather(input, 0, gather_ids)


def _expand_grouped_bias(bias: torch.Tensor, m_splits: list[int]) -> torch.Tensor:
    chunks = []
    for expert_idx, split in enumerate(m_splits):
        if split > 0:
            chunks.append(bias[expert_idx].expand(split, -1))
    return torch.cat(chunks, dim=0) if chunks else bias.new_empty((0, bias.size(-1)))


def _m_splits_from(
    cu_seqlens: torch.Tensor | None, m_splits: list[int] | torch.Tensor | None
) -> list[int]:
    if isinstance(m_splits, torch.Tensor):
        return [int(v) for v in m_splits.detach().cpu().tolist()]
    if m_splits is not None:
        return [int(v) for v in m_splits]
    if cu_seqlens is None:
        raise ValueError("m_splits or cu_seqlens is required for grouped linear")
    return [int(v) for v in torch.diff(cu_seqlens).detach().cpu().tolist()]


def _torch_grouped_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    m_splits: list[int],
    gather_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    ordered_input = _maybe_gather(input, gather_ids)
    chunks = list(torch.split(ordered_input, m_splits, dim=0))
    outputs = [
        F.linear(chunk, weight[i], None if bias is None else bias[i])
        for i, chunk in enumerate(chunks)
    ]
    return (
        torch.cat(outputs, dim=0)
        if outputs
        else ordered_input.new_empty((0, weight.size(1)))
    )


class GroupedLinearBase(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        num_patterns: int = 1,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.num_patterns = num_patterns
        self.weight = nn.Parameter(
            torch.empty(
                num_experts * out_features, in_features, device=device, dtype=dtype
            )
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(num_experts * out_features, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        input: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        m_splits: list[int] | None = None,
        gather_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = self.weight.view(self.num_experts, self.out_features, self.in_features)
        bias = (
            self.bias.view(self.num_experts, self.out_features)
            if self.bias is not None
            else None
        )
        if self.num_experts == 1:
            return F.linear(input, weight[0], None if bias is None else bias[0])
        m_splits = _m_splits_from(cu_seqlens, m_splits)
        return _torch_grouped_linear(input, weight, bias, m_splits, gather_ids)


class CustomGroupedLinear(GroupedLinearBase):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int,
        num_patterns: int,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            num_experts=num_experts,
            num_patterns=num_patterns,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        input: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | list[int] | None = None,
        gather_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(modality_dispatcher, ModalityDispatcher):
            m_splits = modality_dispatcher.group_size_cpu
            cu_seqlens = modality_dispatcher.cu_group_sizes
        elif isinstance(modality_dispatcher, torch.Tensor):
            m_splits = modality_dispatcher.tolist()
            cu_seqlens = None
        elif isinstance(modality_dispatcher, list):
            m_splits = modality_dispatcher
            cu_seqlens = None
        else:  # fall back to base linear which does not need split infos
            m_splits = None
            cu_seqlens = None

        return super().forward(
            input=input, cu_seqlens=cu_seqlens, m_splits=m_splits, gather_ids=gather_ids
        )


def create_linear(
    in_features: int,
    out_features: int,
    num_layers: int = 1,
    num_experts: int = 1,
    num_patterns: int = 1,
    bias: bool = True,
    device=None,
    dtype: torch.dtype | None = None,
) -> CustomGroupedLinear:
    # num_layers is the producer's init-scale bookkeeping only (the fork
    # assigns from the checkpoint; nothing here consumes it at construction)
    return CustomGroupedLinear(
        in_features=in_features,
        out_features=out_features,
        num_experts=num_experts,
        num_patterns=num_patterns,
        bias=bias,
        device=device,
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# norm
# ---------------------------------------------------------------------------


class MultiModalityRMSNorm(nn.Module):
    __constants__ = ("dim", "eps", "num_modality")
    dim: int
    eps: float
    num_modality: int

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: torch.device | None = None,
        num_modality: int = 1,
        num_patterns: int = 1,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.num_patterns = num_patterns
        self.out_dtype = out_dtype

        self.compute_dtype = torch.float32
        self.weight_bias = 1.0

        self.weight = torch.nn.Parameter(
            torch.zeros(
                num_patterns * dim * num_modality, device=device, dtype=torch.float32
            )
        )

    def forward(
        self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher | None = None
    ) -> torch.Tensor:
        target_dtype = self.out_dtype

        if self.num_modality > 1:
            assert modality_dispatcher is not None, (
                "modality_dispatcher is required for multi-modality RMSNorm"
            )
            return self.forward_multi_experts(x, modality_dispatcher, target_dtype)
        else:
            return self.forward_single_expert(x, target_dtype)

    def forward_multi_experts(
        self,
        x: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self._forward_multi_experts_torch_impl(
            x, modality_dispatcher, target_dtype
        )

    def _forward_multi_experts_torch_impl(
        self,
        x: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
        target_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        t, original_dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)

        weight_chunked = self.weight.chunk(self.num_modality, dim=-1)
        t_list = modality_dispatcher.dispatch(t)

        for i in range(self.num_modality):
            t_list[i] = t_list[i] * (
                weight_chunked[i].view(self.num_patterns, self.dim) + 1
            )

        t = modality_dispatcher.undispatch(*t_list)

        out_dtype = target_dtype if target_dtype is not None else original_dtype
        return t.to(out_dtype)

    def forward_single_expert(
        self, x: torch.Tensor, target_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return self._forward_single_expert_torch_impl(x, target_dtype)

    def _forward_single_expert_torch_impl(
        self, x: torch.Tensor, target_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        t, original_dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)

        out_dtype = target_dtype if target_dtype is not None else original_dtype

        return (t * (self.weight.view(self.num_patterns, self.dim) + 1)).to(out_dtype)


# ---------------------------------------------------------------------------
# modality dispatch
# ---------------------------------------------------------------------------


def seqlens2cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
    return F.pad(torch.cumsum(seqlens, dim=0), (1, 0))


class ModalityDispatcher:
    """A torch.compile-friendly ModalityDispatcher.

    Design choices:
    - dispatch() has no @torch._dynamo.disable(), so it can be traced by Dynamo
    - _permute()/_inv_permute() have no side effects
    """

    num_modalities: int

    permuted_modality_mapping: torch.Tensor
    modality_mapping: torch.Tensor
    permute_mapping: torch.Tensor
    inv_permute_mapping: torch.Tensor

    group_size: torch.Tensor
    cu_group_sizes: torch.Tensor
    expert_ranges: torch.Tensor

    @torch._dynamo.disable
    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int):
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities

        self.permute_mapping = torch.argsort(modality_mapping)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        self.permuted_modality_mapping = modality_mapping.index_select(
            0, self.permute_mapping
        )

        self.group_size = torch.bincount(
            self.permuted_modality_mapping, minlength=num_modalities
        ).to(torch.int32)
        group_size_cpu = [int(x) for x in self.group_size.to("cpu").tolist()]

        # Carrier tensor: shape encodes per-modality token counts.  Only the
        # shape is ever read, so it lives on meta and owns no storage.
        # mark_unbacked prevents Dynamo from unifying symbols when some
        # modalities have 0 tokens (e.g. total == video when text=0).
        self._size_carrier = torch.empty(group_size_cpu, device="meta")
        if not torch.compiler.is_compiling():
            for i in range(num_modalities):
                torch._dynamo.decorators.mark_unbacked(self._size_carrier, i)

        self.cu_group_sizes = seqlens2cu_seqlens(self.group_size)

        end_indices = torch.cumsum(self.group_size, dim=0)
        start_indices = torch.cat(
            [
                torch.zeros(1, dtype=end_indices.dtype, device=end_indices.device),
                end_indices[:-1],
            ],
            dim=0,
        )
        self.expert_ranges = (
            torch.stack([start_indices, end_indices], dim=1).to(torch.int32).cpu()
        )

    @property
    def group_size_cpu(self) -> list[int]:
        return [self._size_carrier.shape[i] for i in range(self.num_modalities)]

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(x, self.group_size_cpu, dim=0))

    def undispatch(self, *processed_groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(processed_groups, dim=0)

    def _permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.permute_mapping)

    def _inv_permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.inv_permute_mapping)


# ---------------------------------------------------------------------------
# rope (element-wise Fourier, producer ElementWiseFourierEmbed + helpers)
# ---------------------------------------------------------------------------


def freq_bands(
    num_bands: int,
    temperature: float = 10000.0,
    step: int = 2,
    device: torch.device | None = None,
) -> torch.Tensor:
    exp = (
        torch.arange(0, num_bands, step, dtype=torch.int64, device=device).to(
            torch.float32
        )
        / num_bands
    )
    bands = 1.0 / (temperature**exp)
    return bands


class ElementWiseFourierEmbed(nn.Module):
    def __init__(
        self,
        dim: int,
        max_res: int = 224,
        temperature: float = 10000.0,
        in_pixels: bool = True,
        linear_bands: bool = False,
        learnable: bool = False,
        device: torch.device = _CPU,
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            dim: output feature dimension, total number of channels, must be divisible by 6
            max_res: maximum pixel-frequency resolution (unused for inverse bands)
            temperature: temperature parameter for the inverse-frequency mode
            in_pixels: True -> use pixel frequency bands, False -> use inverse frequency bands
            linear_bands: whether the pixel frequency bands are linearly spaced
            learnable: whether to make the frequency bands a trainable parameter
        """
        super().__init__()
        self.dim = dim
        self.in_pixels = in_pixels
        self.learnable = learnable
        self.temperature = temperature
        self.max_res = max_res
        self.linear_bands = linear_bands
        self.device = device
        self.dtype = dtype
        # make the frequency bands a trainable parameter or register them as a buffer
        bands = self.get_default_bands()
        if self.learnable:
            self.bands = nn.Parameter(bands)
        else:
            self.register_buffer("bands", bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: [L,9], column order is (time, row, col, T, H, W, ref_T, ref_H, ref_W)
        Returns:
            emb: [L, dim] element-wise Fourier embedding
        """
        # use slicing instead of unbind + stack to reduce intermediate tensors
        coords_xyz = coords[:, :3]  # [L,3] -> (t, h, w)
        sizes = coords[:, 3:6]  # [L,3] -> (T, H, W)
        refs = coords[:, 6:9]  # [L,3] -> (ref_T, ref_H, ref_W)

        # compute the scaling factor
        scales = (refs - 1) / (sizes - 1)  # [L,3]

        # NOTE: for points where both ref and size are 1 the scale is fixed to 1; anything else errors out
        scales[(refs == 1) & (sizes == 1)] = 1
        assert not scales.isnan().any(), "scales has nan"
        assert not scales.isinf().any(), "scales has inf"

        # center alignment, only for the h, w dims, not for the t dim
        centers = (sizes - 1) / 2  # [L,3]
        centers[:, 0] = 0  # do not center the time dimension
        coords_xyz = coords_xyz - centers  # [L,3]

        # project onto the frequency bands in one shot: [L,3,B]
        proj = coords_xyz.unsqueeze(-1) * scales.unsqueeze(-1) * self.bands

        # compute sin & cos and concatenate
        sin_proj = proj.sin()  # [L,3,B]
        cos_proj = proj.cos()

        return torch.cat((sin_proj, cos_proj), dim=1).flatten(1)

    def reset_parameters(self):
        bands = self.get_default_bands()
        self.bands.copy_(bands)

    def get_default_bands(self):
        if self.in_pixels:
            raise NotImplementedError("in_pixels are not implemented yet")
        else:
            bands = freq_bands(
                self.dim // 8, temperature=self.temperature, step=1, device=self.device
            ).to(self.dtype)
        return bands


def rotate_half(x, interleaved=False):
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    else:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """
    x: (batch_size, seqlen, nheads, headdim)
    cos, sin: (seqlen, rotary_dim / 2) or (batch_size, seqlen, rotary_dim / 2)
    """
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    rep = (
        lambda t: torch.cat([t, t], dim=-1).unsqueeze(-2)
        if not interleaved
        else torch.stack((t, t), dim=-1).flatten(-2)
    )
    cos = rep(cos)
    sin = rep(sin)
    return torch.cat(
        [
            x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin,
            x[..., ro_dim:],
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# varlen attention (producer sdpa backend, verbatim maths)
# ---------------------------------------------------------------------------


@dataclass
class VarlenHandler:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


def _sdpa_varlen_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sink: torch.Tensor | None,
) -> torch.Tensor:
    """Attention with "sh" sinks on PyTorch's built-in FlashAttention kernel.

    Same maths as fa2_varlen_func_with_sink: the kernel returns the row
    log-sum-exp, and the sink (a per-head logit with a zero value) rescales
    the output by exp(lse - logaddexp(lse, lse_sink)) = sigmoid(lse - lse_sink).
    q, k, v: [total_tokens, heads, head_dim]; sink: [num_sink, heads] or None.
    Sequences are run one at a time (the aten op has no varlen interface).
    """
    num_heads, head_dim = q.shape[1], q.shape[2]
    scale = head_dim**-0.5
    if cu_seqlens_q is None:
        bounds_q = bounds_k = [0, q.shape[0]]
    else:
        bounds_q, bounds_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    lse_sink = (
        torch.logsumexp(sink.float(), dim=0).view(num_heads, 1)
        if sink is not None
        else None
    )
    out = torch.empty_like(q)
    for i in range(len(bounds_q) - 1):
        q_i = q[bounds_q[i] : bounds_q[i + 1]].transpose(0, 1).unsqueeze(0)
        k_i = k[bounds_k[i] : bounds_k[i + 1]].transpose(0, 1).unsqueeze(0)
        v_i = v[bounds_k[i] : bounds_k[i + 1]].transpose(0, 1).unsqueeze(0)
        result = torch.ops.aten._scaled_dot_product_flash_attention(
            q_i, k_i, v_i, 0.0, False, False, scale=scale
        )
        o, lse = result[0][0], result[1][0]  # [heads, len, dim], [heads, len]
        if lse_sink is not None:
            w = torch.sigmoid(lse.float() - lse_sink).unsqueeze(-1)
            o = (o.float() * w).to(q.dtype)
        out[bounds_q[i] : bounds_q[i + 1]] = o.transpose(0, 1)
    return out


# ---------------------------------------------------------------------------
# MHC streams (producer torch fallbacks, verbatim)
# ---------------------------------------------------------------------------

MHCTensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _sigmoid_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    sigmoid_scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return (
        sigmoid_scale * torch.sigmoid(alpha * matmul_scale * x + bias.unsqueeze(0))
    ).to(out_dtype)


def _sinkhorn_knopp(h: torch.Tensor, num_iters: int, eps: float) -> torch.Tensor:
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


def _sinkhorn_knopp_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    num_sk_iters: int,
    sk_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    h = alpha * matmul_scale * x.to(torch.float32) + bias.unsqueeze(0).to(torch.float32)
    return _sinkhorn_knopp(h, num_sk_iters, sk_eps).to(out_dtype)


def _apply_hpre(h_pre: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("tn,tnc->tc", h_pre, x)


def _hyper_connect(
    res: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    out_mstream = torch.einsum("tn,tc->tnc", h_post, out)
    mixed_res = torch.einsum("tij,tjc->tic", h_res, res)
    return mixed_res + out_mstream


class MHCHandler:
    """mHC helper: the producer's torch implementations of every transform.

    Triton forward kernels in the producer exist for these five ops only as
    speed; the einsum math below is what they compile to and what the
    checkpoint's numbers were trained against.
    """

    def __init__(
        self,
        n_stream: int,
        hidden_size: int,
        num_sk_iters: int = 20,
        sk_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.n = n_stream
        self.hidden_size = hidden_size
        self.num_sk_iters = num_sk_iters
        self.sk_eps = sk_eps
        self.dtype = dtype
        self.matmul_scale = 1.0 / math.sqrt(float(n_stream * hidden_size))

    def flatten_mstream(self, x: torch.Tensor) -> torch.Tensor:
        self._check_mstream_shape(x)
        return x.view(x.size(0), -1)

    def apply_norm_and_compute_h_(
        self,
        x: torch.Tensor,
        norm_fn: Callable[[torch.Tensor], torch.Tensor],
        phi_fused: torch.Tensor,
    ) -> MHCTensorTuple:
        self._check_flatten_mstream_shape(x)
        # use-site upcast (H3 convention): the h-fusion matmul computes in
        # the handler's fp32 regardless of a whole-model train-dtype cast,
        # matching the precision this checkpoint's numbers were trained at;
        # the parameter keeps its stored dtype.
        h_fused = torch.matmul(
            norm_fn(x).to(self.dtype), phi_fused.to(self.dtype))
        h_pre, h_post, h_res = torch.split(
            h_fused, [self.n, self.n, self.n * self.n], dim=-1
        )
        return h_pre, h_post, h_res.view(-1, self.n, self.n)

    def compute_and_apply_hpre(
        self,
        x: torch.Tensor,
        abh_pre: MHCTensorTuple,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        self._check_mstream_shape(x)
        alpha, bias, h_pre_ = abh_pre
        dtype = out_dtype or x.dtype
        h_pre = _sigmoid_affine(
            h_pre_,
            alpha,
            bias,
            self.matmul_scale,
            sigmoid_scale=1.0,
            out_dtype=dtype,
        )
        return _apply_hpre(h_pre, x)

    def compute_hpost_and_hres(
        self,
        abh_post: MHCTensorTuple,
        abh_res: MHCTensorTuple,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha_post, bias_post, h_post_ = abh_post
        alpha_res, bias_res, h_res_ = abh_res
        dtype = out_dtype or h_post_.dtype
        h_post = _sigmoid_affine(
            h_post_,
            alpha_post,
            bias_post,
            self.matmul_scale,
            sigmoid_scale=2.0,
            out_dtype=dtype,
        )
        h_res = _sinkhorn_knopp_affine(
            h_res_,
            alpha_res,
            bias_res,
            self.matmul_scale,
            self.num_sk_iters,
            self.sk_eps,
            dtype,
        )
        return h_post, h_res

    def apply_hpost_and_hres(
        self,
        res: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        self._check_mstream_shape(res)
        self._check_sstream_shape(out)
        return _hyper_connect(res, out, h_post, h_res)

    def _check_sstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 2 or x.size(-1) != self.hidden_size:
            raise ValueError(
                f"Expected single-stream shape (T, {self.hidden_size}), got {tuple(x.shape)}"
            )

    def _check_mstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 3 or x.size(1) != self.n or x.size(-1) != self.hidden_size:
            raise ValueError(
                f"Expected multi-stream shape (T, {self.n}, {self.hidden_size}), got {tuple(x.shape)}"
            )

    def _check_flatten_mstream_shape(self, x: torch.Tensor) -> None:
        expected = self.n * self.hidden_size
        if x.dim() != 2 or x.size(-1) != expected:
            raise ValueError(
                f"Expected flattened multi-stream shape (T, {expected}), got {tuple(x.shape)}"
            )


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------


@dataclass
class AttentionConfig:
    hidden_size: int
    num_heads_q: int
    num_heads_kv: int
    head_dim: int
    params_dtype: torch.dtype
    num_modality: int
    num_layers: int
    attn_softcap: float = -1.0
    sink_token_num: int = 1


class Attention(nn.Module):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(
            config.hidden_size, eps=1e-6, num_modality=config.num_modality
        )

        self.head_dim = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim

        self.gating_total_size = self.num_heads_q

        out_dim = self.q_size + self.kv_size * 2
        self.linear_g = create_linear(
            config.hidden_size,
            self.gating_total_size,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.linear_qkv = create_linear(
            config.hidden_size,
            out_dim,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )
        self.linear_proj = create_linear(
            self.q_size,
            config.hidden_size,
            bias=False,
            num_experts=config.num_modality,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.sinks = nn.Parameter(
            torch.empty(
                max(1, config.sink_token_num), config.num_heads_q, dtype=torch.float32
            )
        )

        self.q_norm = MultiModalityRMSNorm(
            config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32
        )
        self.k_norm = MultiModalityRMSNorm(
            config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        g = self.linear_g(x, modality_dispatcher=modality_dispatcher)
        qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)

        q = q.view(hidden_states.size(0), self.num_heads_q, self.head_dim).clone()
        k = k.view(hidden_states.size(0), self.num_heads_kv, self.head_dim).clone()
        v = v.view(hidden_states.size(0), self.num_heads_kv, self.head_dim)
        g = g.view(hidden_states.size(0), self.num_heads_q, 1).clone()

        q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher=modality_dispatcher)

        q = modality_dispatcher._inv_permute(q).unsqueeze(0)
        k = modality_dispatcher._inv_permute(k).unsqueeze(0)
        v = modality_dispatcher._inv_permute(v).unsqueeze(0)

        sin_emb, cos_emb = rope.tensor_split(2, -1)
        q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
        k = apply_rotary_emb_torch(k, cos_emb, sin_emb)

        # producer _flash_attn_with_sink_impl prelude (sdpa route): squeeze the
        # batch axis, cast to bf16, empty sinks -> None, softcap must be off
        q = q.squeeze(0).bfloat16()
        k = k.squeeze(0).bfloat16()
        v = v.squeeze(0).bfloat16()
        sinks = self.sinks
        if sinks is not None and sinks.numel() == 0:
            sinks = None
        if self.config.attn_softcap > 0:
            raise NotImplementedError(
                "the sdpa attention backend does not support attn_softcap"
            )
        out = _sdpa_varlen_with_sink(
            q,
            k,
            v,
            varlen_handler.cu_seqlens_q,
            varlen_handler.cu_seqlens_k,
            sinks,
        )

        out = modality_dispatcher._permute(out)
        out = out * torch.sigmoid(g)
        out = out.reshape(-1, self.q_size).to(torch.bfloat16)
        return self.linear_proj(out, modality_dispatcher=modality_dispatcher)


# ---------------------------------------------------------------------------
# MLP (dense path: modality-grouped up_gate/down)
# ---------------------------------------------------------------------------


@dataclass
class MLPConfig:
    hidden_size: int
    intermediate_size: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    num_modality: int = 1
    num_layers: int = 1
    gated_act: bool = False


class MLP(nn.Module):
    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(
            config.hidden_size, num_modality=config.num_modality
        )
        intermediate_size_up = (
            config.intermediate_size * 2
            if config.gated_act
            else config.intermediate_size
        )
        self.up_gate_proj = create_linear(
            config.hidden_size,
            intermediate_size_up,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.down_proj = create_linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.activation_func = create_activation_func(config.activation_type)

    def forward(
        self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher
    ) -> torch.Tensor:
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher)
        x = self.up_gate_proj(x, modality_dispatcher=modality_dispatcher)
        x = self.activation_func(x)
        x = self.down_proj(x, modality_dispatcher=modality_dispatcher)
        return x


# ---------------------------------------------------------------------------
# MoE routing (producer flash_mh_moe/route.py, torch implementations verbatim)
# ---------------------------------------------------------------------------

TopKScoreFunc = Literal["softmax", "sigmoid"]


def _compute_topk_probs_and_indices_torch_impl(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: TopKScoreFunc = "softmax",
    expert_bias: torch.Tensor | None = None,
    num_virtual_group: int = 1,
    topk_virtual_group: int = 0,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    use_score_matrix_for_topk_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, S, E = router_logits.shape
    K = top_k

    # -- Gating scores --

    match score_func:
        case "softmax":
            router_scores = F.softmax(router_logits, dim=-1)
        case "sigmoid":
            router_scores = F.sigmoid(router_logits)
        case _:
            raise ValueError(f"Unknown score_func: {score_func}")

    # -- Aux-free bias for topk selection (not for actual probs) --

    topk_scores = router_scores
    if expert_bias is not None:
        bias = expert_bias.view(H, 1, E)  # [H, E] -> [H, 1, E]
        topk_scores = topk_scores + bias

    # -- TopK per head per token (with optional virtual group filtering) --

    if num_virtual_group > 1:
        assert (
            topk_virtual_group > 0 and topk_virtual_group <= num_virtual_group
        ), f"topk_virtual_group ({topk_virtual_group}) must be in (0, num_virtual_group ({num_virtual_group})]"
        assert (
            E % num_virtual_group == 0
        ), f"num_experts ({E}) must be divisible by num_virtual_group ({num_virtual_group})"
        experts_per_group = E // num_virtual_group

        # Score each group by sum of its top-2 expert scores
        group_scores = (
            topk_scores.view(H, S, num_virtual_group, experts_per_group)
            .topk(min(2, experts_per_group), dim=-1)[0]
            .sum(dim=-1)
        )
        _, group_idx = torch.topk(
            group_scores,
            k=topk_virtual_group,
            dim=-1,
            sorted=False,
        )
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(-1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(H, S, num_virtual_group, experts_per_group)
            .reshape(H, S, E)
        )
        scores_for_choice = topk_scores.masked_fill(~score_mask.bool(), 0.0)
        _, topk_indices = torch.topk(scores_for_choice, k=K, dim=-1, sorted=False)
    else:
        _, topk_indices = torch.topk(topk_scores, K, dim=-1)  # [H, S, K]

    if use_score_matrix_for_topk_probs:
        # NOTE: the old global-score-matrix branch, kept for exact
        # reproduction; mathematically equivalent up to normalization set.
        global_routing_matrix = torch.zeros(
            H,
            S,
            E,
            device=topk_indices.device,
            dtype=torch.int32,
        ).scatter_(-1, topk_indices, 1)

        global_score_matrix = global_routing_matrix * router_scores

        if route_norm:
            global_score_matrix = F.normalize(
                global_score_matrix, p=1, dim=-1, eps=norm_eps
            )

        topk_probs = global_score_matrix.gather(-1, topk_indices)
    else:
        # NOTE: topk_indices are based on topk_scores (biased if expert_bias
        # is provided and might be affected by virtual group masking), and we
        # gather the final probs from router_scores (without bias or virtual
        # group masking), then normalize the gathered probs.
        topk_probs = router_scores.gather(-1, topk_indices)  # [H, S, K]

        if route_norm:
            topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)

    return (
        topk_probs,
        topk_indices,
    )


def compute_topk_probs_and_indices(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: TopKScoreFunc = "softmax",
    expert_bias: torch.Tensor | None = None,
    num_virtual_group: int = 1,
    topk_virtual_group: int = 0,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the top-k probabilities and indices from router logits.

    Args:
        router_logits: Tensor of shape [H, S, E], the router logits for each head, token, and expert.
        top_k: The number of top probabilities and indices to compute.
        score_func: The function to convert logits to scores, either "softmax" or "sigmoid".
        expert_bias: Optional tensor of shape [H, E] to be added to the router scores before top-k selection,
            for biasing certain experts.
        num_virtual_group: If >1, the experts are divided into this many virtual groups
            for a two-stage top-k selection (first select top-k virtual groups,
            then select top-k experts within those groups).
        topk_virtual_group: If num_virtual_group > 1,
            the number of top virtual groups to select before selecting top-k experts.
        route_norm: Whether to normalize the top-k probabilities to sum to 1.
        norm_eps: the epsilon used by route_norm.

    Returns:
        A tuple of (topk_probs, topk_indices), both [H, S, top_k].
    """
    return _compute_topk_probs_and_indices_torch_impl(
        router_logits=router_logits,
        top_k=top_k,
        score_func=score_func,
        expert_bias=expert_bias,
        num_virtual_group=num_virtual_group,
        topk_virtual_group=topk_virtual_group,
        route_norm=route_norm,
        norm_eps=norm_eps,
    )


def flash_mh_moe_global_sort(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Map per-head expert ids to global [0, H*E) and argsort into CSR format.

    Args:
        topk_probs (torch.Tensor): Routing probabilities with shape ``(H, S, K)``.
        topk_indices (torch.Tensor): Per-head expert indices in ``[0, E)`` with shape ``(H, S, K)``.
        num_experts (int): E, number of experts per head.

    Returns:
        gather_ids (torch.Tensor): Token indices to gather from ``[S]`` with shape ``(T,)`` (int32).
        probs_sorted (torch.Tensor): Routing probabilities sorted by expert with shape ``(T,)``.
        expert_offsets (torch.Tensor): CSR offsets with shape ``(H*E+1,)`` (long).
    """
    H, S, K = topk_indices.shape
    E = num_experts
    device = topk_indices.device

    head_offset = torch.arange(H, device=device).view(H, 1, 1) * E
    global_indices = topk_indices + head_offset

    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = (
        torch.arange(S, device=device).view(1, S, 1).expand(H, S, K).reshape(-1)
    )

    sorted_order = flat_indices.argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()

    expert_counts = torch.zeros(H * E, device=device, dtype=torch.long)
    expert_counts.scatter_add_(
        0,
        flat_indices[sorted_order],
        torch.ones_like(sorted_order, dtype=torch.long),
    )
    expert_offsets = torch.zeros(H * E + 1, device=device, dtype=torch.long)
    expert_offsets[1:] = expert_counts.cumsum(0)

    return gather_ids, probs_sorted, expert_offsets


# ---------------------------------------------------------------------------
# core multi-head MoE (producer class, EP/CP/dump removed; experts packed)
# ---------------------------------------------------------------------------


@dataclass
class CoreMultiHeadMoEConfig:
    hidden_size: int
    num_heads: int
    num_experts: int
    top_k: int
    expert_intermediate_size: int
    num_layers: int
    params_dtype: torch.dtype
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 1.0


_E2M1_VALUES = [0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
_E2M1_CACHE: dict = {}


def _e2m1_table(device) -> torch.Tensor:
    key = str(device)
    t = _E2M1_CACHE.get(key)
    if t is None:
        t = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
        _E2M1_CACHE[key] = t
    return t


def _nvfp4_dequant_row(codes: torch.Tensor, bscale: torch.Tensor,
                       scale: torch.Tensor) -> torch.Tensor:
    """One expert row's packed device-layout bytes -> bf16 [K, N], matching
    the producer contract bit-for-bit (nvfp4.py:198-204): e2m1 nibble
    values (high nibble = even N), times (e4m3 block scale x fp32 per-expert
    global scale) computed in fp32, with a single rounding to bf16 at the
    end. The result is TRANSIENT -- held only for this GEMM group and
    freed; no dequantized state persists on the module.

    Block scales are one E4M3 byte per 16 elements along K per output
    column; the two nibbles of a byte consume adjacent columns' scale
    bytes (2j, 2j+1), never one shared scale."""
    if codes.dtype is not torch.uint8 or bscale.dtype is not torch.uint8:
        raise ValueError("nvfp4 row dequant expects uint8 codes/bscale")
    if bool(((bscale == 0x7F) | (bscale == 0xFF)).any()):
        raise ValueError(
            "nvfp4 bscale byte 0x7F/0xFF (E4M3 NaN) reached compute -- "
            "tier/addressing fault, refusing to dequant")
    K, half = codes.shape
    n = half * 2
    if bscale.shape != (K // 16, n):
        raise ValueError(
            f"nvfp4 bscale shape {tuple(bscale.shape)} != {((K // 16, n))}")
    hi = (codes >> 4) & 0xF
    lo = codes & 0xF
    nib = torch.stack([hi, lo], dim=-1).reshape(K, n).long()
    vals = _e2m1_table(codes.device)[nib]                       # [K, N] fp32
    e4 = bscale.view(torch.float8_e4m3fn).to(torch.float32)     # [K/16, N]
    total = e4 * scale.to(torch.float32).reshape(())            # fp32
    w = (vals.view(K // 16, 16, n) * total.unsqueeze(1)).view(K, n)
    return w.to(torch.bfloat16)


def _swiglu7(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Producer activation (mh_moe_fwd.py:20-31): clamp(gate, max=7) *
    sigmoid(1.702 * clamp(gate, max=7)) * (clamp(up, -7, 7) + 1) -- the
    gate matrix is the swish side, up the +1 linear side (GPT-OSS form).
    Computed fp32; caller casts (producer casts the result to the down
    weight's bf16 before the second GEMM)."""
    g = gate.clamp(max=7.0)
    u = up.clamp(min=-7.0, max=7.0)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


# Per-step routing census collector. The training forward sets
# {"data": {}} before calling the transformer and each traced
# CoreMultiHeadMoE layer writes its active-row bitmap (1 bit per
# H*E rows) into it; Magi2Model.get_noise_prediction prints the
# accumulated dict as one JSON line per step (base64 bitmaps), which
# the runtool suite decodes to artifacts/routing_trace.jsonl. None
# outside a traced call (sampling passes and untraced forwards stay
# silent).
_ROUTE_COLLECTOR: dict = {"data": None}


class _ExpertLayerFn(torch.autograd.Function):
    """One autograd node per MoE layer's routed expert loop.

    The eager loop's graph would save every row's dequantized bf16
    operands (~22.5 MB/row) until backward, which no activation
    checkpointing can fix -- recompute rebuilds the whole segment before
    consuming it, so the saved operands exhaust the card's VRAM at
    realistic active-row counts. This node saves only the CSR triple and
    the inputs;
    backward re-runs ``CoreMultiHeadMoE._expert_row_math`` per active row
    (row bytes via the same tier supply, so the engine serves the
    re-pull) and differentiates the identical aten math against local
    leaves. Gradient agreement with autograd-through-the-loop is then
    structural, not claimed. Frozen packed experts make weight grads
    impossible by construction; grads flow to x_heads and the router probs
    only.

    On the kernel arm BOTH directions go through the
    grouped custom ops: forward = the grouped launches, backward = a full
    recompute through the same pure ops plus three grouped dgrad launches
    (W_down feeds grad_hidden, the swiglu backward runs eager on the
    recomputed pre-activations, W_gate/W_up feed the input grad through
    the grouped slot/reduce pair). Probability grads stay eager. Nothing
    expert-width persists between the calls; no weight grad exists by
    construction.

    Under ``torch.no_grad`` this behaves exactly as the bare arm
    (autograd disables the node), so no_grad passes are byte-identical
    to the un-nodded flow.
    """

    @staticmethod
    def forward(ctx, moe, x_heads, gather_ids, probs, expert_offsets,
                topk_indices):
        # the operand copies exist for THIS node's backward; with no
        # grad-bearing input there is no backward and no consumer, so the
        # sampling pass never pays expert-width retention (~2x T*NE fp32).
        # needs_input_grad is the signal: it reads True on BOTH non-reentrant
        # checkpoint passes (the discarded forward and the recompute) even
        # with grad recording off, so retention -- and the saved-tensor
        # width the checkpoint metadata check compares -- stay identical
        # between them; it reads False on the sampling arms, keeping their
        # width (all-None) equally identical.
        retain = any(ctx.needs_input_grad[1:5])
        y, operands = moe._expert_apply(x_heads, gather_ids, probs,
                                        expert_offsets,
                                        topk_indices=topk_indices,
                                        retain=retain)
        ctx.moe = moe
        # same width on every pass: the checkpoint compares saved-tensor
        # metadata elementwise between the forward and its recompute
        ctx.save_for_backward(x_heads, gather_ids, probs, expert_offsets,
                              *operands)
        # hse router ids, not a grad-bearing tensor: the kernel backward's
        # slot addressing needs them (topk_indices is an input, but its
        # grad is never taken -- int64 ids)
        ctx.topk_indices = topk_indices
        return y

    @staticmethod
    def backward(ctx, gy):
        moe = ctx.moe
        (x_heads, gather_ids, probs, expert_offsets, gate_pre, up_pre,
         out_rows) = ctx.saved_tensors
        topk_indices = ctx.topk_indices
        if moe.expert_apply_path == "kernel":
            # dgrad through the same grouped custom ops, recomputing the
            # forward: no mixed forward-kernel/
            # backward-loop path exists and nothing expert-width survives
            # the call
            grad_x, grad_p = moe._expert_backward_kernel(
                x_heads, gather_ids, probs, expert_offsets, topk_indices,
                gy, gate_pre, up_pre, out_rows)
            src = getattr(moe, "expert_source", None)
            if (getattr(moe, "experts_detached", False)
                    and src is not None
                    and getattr(src, "engine_enabled", False)):
                src.release_held(moe.expert_prefix)
            return (None, grad_x, None, grad_p, None, None)
        # LEGACY: loop-serving backward branch -- interim Python row loop
        # recompute-and-differentiate, reachable only through the
        # 'loop'/'legacy' expert_apply_path states; removed with the loop
        # machinery. _expert_backward_kernel is the kernel path.
        E, DH = moe.num_experts, moe.d_head
        S = x_heads.size(0)
        device = x_heads.device
        gy = gy.float()
        grad_x = torch.zeros(S, moe.num_heads, DH, dtype=torch.float32,
                             device=device)
        grad_p = torch.zeros(probs.shape, dtype=torch.float32,
                             device=device)
        # one host read of the CSR per layer, matching the forward loop
        offs = expert_offsets.tolist()
        active = [e for e in range(len(offs) - 1) if offs[e + 1] > offs[e]]
        # the autograd engine runs this callback under no_grad; the local
        # recompute-and-differentiate needs grad recording explicitly
        # re-enabled
        with torch.enable_grad():
            for e in active:
                head_id = e // E
                s0, s1 = offs[e], offs[e + 1]
                tok = gather_ids[s0:s1].long()
                wb = moe._row_bytes(e, device)
                x_leaf = x_heads[tok, head_id, :].float().detach() \
                    .requires_grad_(True)
                p_leaf = probs[s0:s1].float().detach().requires_grad_(True)
                y_e = moe._expert_row_math(x_leaf, wb, p_leaf)
                gx, gp = torch.autograd.grad(
                    y_e, (x_leaf, p_leaf), gy[tok, head_id, :])
                grad_x[:, head_id, :].index_add_(0, tok, gx)
                grad_p[s0:s1] = gp
        # the engine tier: release the hold the recompute forward of this
        # layer took, now that the row loop has consumed the staged slabs.
        # Keys on the module (the engine runs this backward on the original
        # node's ctx, not the recompute's), guarded like _row_bytes' supply
        # check so resident and engine-off modes are not touched.
        src = getattr(moe, "expert_source", None)
        if (getattr(moe, "experts_detached", False)
                and src is not None
                and getattr(src, "engine_enabled", False)):
            src.release_held(moe.expert_prefix)
        return (None, grad_x.to(x_heads.dtype), None,
                grad_p.to(probs.dtype), None, None)


class CoreMultiHeadMoE(nn.Module):
    """Token-hidden layout: x is [-1, num_heads * d_head]; the token's stream
    is VIEWED as num_heads slots of d_head, and each slot routes independently
    into its own pool of ``num_experts`` micro-MLPs (256 -> 1280 -> 256 in the
    preview config). All expert rows of all heads live in three packed tensors
    with a shared leading dimension flatten_num_experts = num_heads *
    num_experts -- the expert id IS a row index; the batched tensors are the
    table, no directory. No dequantized expert weight state ever persists:
    the loop dequantizes a single row transiently inside one GEMM group,
    and the grouped kernel arm consumes packed rows without bf16 experts
    on the module.
    """

    _EXPERT_PARAM_NAMES = ("W_gate", "W_up", "W_down")

    def __init__(self, config: CoreMultiHeadMoEConfig) -> None:
        super().__init__()
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.config = config
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.topk = config.top_k
        self.d_head = config.hidden_size // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.flatten_num_experts = self.num_heads * self.num_experts

        # the shipped checkpoint quantizes experts to nvfp4 and nothing else
        self.nvfp4_experts = True
        self.compute_dtype = config.params_dtype
        if config.params_dtype != torch.bfloat16:
            raise ValueError("nvfp4 experts expect bf16 expert compute")

        self.gate = nn.Parameter(
            torch.empty(
                self.flatten_num_experts, self.d_head, dtype=torch.float32
            )
        )
        for name, d_in, d_out in (
            ("W_gate", self.d_head, self.d_expert),
            ("W_up", self.d_head, self.d_expert),
            ("W_down", self.d_expert, self.d_head),
        ):
            # codes: [E, K, N/2] uint8 (two e2m1 4-bit values per byte, the
            # even element of a row in the HIGH nibble); block scales: [E,
            # K/16, N] uint8 holding fp8-E4M3 codes; global scale: [E] fp32.
            setattr(
                self,
                name,
                nn.Parameter(
                    torch.empty(self.flatten_num_experts, d_in, d_out // 2,
                                dtype=torch.uint8),
                    requires_grad=False,
                ),
            )
            # Block scales must never hold uninitialized values (0x7F / 0xFF
            # are E4M3 NaN); registered non-persistent like the producer,
            # which means the loader assigns them explicitly from the
            # checkpoint keys W_{gate,up,down}_bscale / _scale. Built on
            # meta, not zero-filled CPU: init_empty_weights does not
            # redirect register_buffer, so eager zeros here would pin
            # ~180 MiB/layer (6.5 GiB across the model) of host memory that
            # the loader then throws away; meta tensors cannot be read by
            # accident and the loader's still-meta scan is the guarantee
            # that none stay unassigned.
            self.register_buffer(
                f"{name}_bscale",
                torch.empty(self.flatten_num_experts, d_in // 16, d_out,
                            dtype=torch.uint8, device="meta"),
                persistent=False,
            )
            self.register_buffer(
                f"{name}_scale",
                torch.empty(self.flatten_num_experts, dtype=torch.float32,
                            device="meta"),
                persistent=False,
            )

        self.router = nn.Module()
        self.router.register_buffer(
            "expert_bias",
            torch.zeros(self.flatten_num_experts, dtype=torch.float32),
        )
        self.router.register_buffer(
            "expert_bias_ema",
            torch.zeros(self.flatten_num_experts, dtype=torch.float32),
        )
        self.experts_detached = False
        # set by the holder when the tier is active; None in resident mode
        # (consumers must fail loud on None, never assume disk access)
        self.expert_source = None
        # shared per-model int32 device error flag (set by Magi2Model at load)
        self.expert_error = None
        self._resident_kernel_table_cache = None
        # expert-apply path carrier: the holder reads model_kwargs
        # expert_kernel once (Magi2Model._load_transformer) and assigns this
        # on every module -- single source of truth for BOTH the forward
        # (_expert_apply) and the backward recompute (_ExpertLayerFn).
        # 'kernel' = grouped nvfp4 tl.dot_scaled arm; 'loop' =
        # interim Python row loop; 'legacy' = loop over the get_rows supply
        # (supply enforced at the holder read). The pre-load default is a
        # placeholder: a module running forward without the holder
        # assignment is a wiring bug.
        self.expert_apply_path = "loop"

    # -- expert storage lifecycle (producer primitives, kept for the
    #    offload tier: storage-free keeps Parameter objects and any
    #    references valid while the bytes leave the card) --

    def _expert_storage_tensors(self) -> list[torch.Tensor]:
        tensors = [getattr(self, name) for name in self._EXPERT_PARAM_NAMES]
        if self.nvfp4_experts:
            tensors += [
                getattr(self, f"{name}_bscale") for name in self._EXPERT_PARAM_NAMES
            ]
        return tensors

    def _require_attached(self, op: str) -> None:
        if getattr(self, "experts_detached", False):
            raise RuntimeError(
                f"magi2: {op} needs attached expert tensors; this tier is "
                "detached (offload mode). Fetch rows via self.expert_source."
            )

    @torch.no_grad()
    def release_expert_storage_(self) -> int:
        """Free the GPU memory behind the expert weights, keeping the tensors."""
        self._require_attached("release_expert_storage_")
        self._resident_kernel_table_cache = None
        freed = 0
        for tensor in self._expert_storage_tensors():
            storage = tensor.untyped_storage()
            freed += storage.nbytes()
            storage.resize_(0)
        return freed

    @torch.no_grad()
    def restore_expert_storage_(self) -> None:
        self._resident_kernel_table_cache = None
        for param in self._expert_storage_tensors():
            param.untyped_storage().resize_(param.numel() * param.element_size())
        if self.nvfp4_experts:
            for name in self._EXPERT_PARAM_NAMES:
                getattr(self, f"{name}_bscale").zero_()

    def expert_storage_released(self) -> bool:
        return self.W_gate.untyped_storage().nbytes() == 0

    @torch.no_grad()
    def detach_experts_(self) -> int:
        """Offload mode: physically drop the nine packed expert tensors so
        no module state holds their (unmaterialized) meta storage -- then a
        whole-model ``.to(device)`` cannot materialize 56.95 GiB of
        uninitialized memory.
        The offload tier (via the expert source) or the grouped kernels
        re-supply rows. Returns bytes freed. ``gate`` and the router biases stay:
        predicting a hit needs them resident."""
        self._resident_kernel_table_cache = None
        freed = 0
        for base in ("W_gate", "W_up", "W_down"):
            for suf in ("", "_bscale", "_scale"):
                name = f"{base}{suf}"
                t = getattr(self, name, None)
                if t is None:
                    continue
                freed += t.numel() * t.element_size()
                if name in self._parameters:
                    del self._parameters[name]
                elif name in self._buffers:
                    del self._buffers[name]
                setattr(self, name, None)
        self.experts_detached = True
        return freed

    # -- assignment from the checkpoint (device layout == file layout for
    #    this repack: magi2.experts = nvfp4-device-layout) --

    @torch.no_grad()
    def load_expert_nvfp4_(self, name: str, codes: torch.Tensor,
                           bscale: torch.Tensor, scale: torch.Tensor) -> None:
        """Copy device-layout expert tensors in, no re-quantization.

        Shapes must already match this module's buffers (they do for the
        comfy device-layout repack the fork loads).
        """
        param = getattr(self, name)
        if tuple(codes.shape) != tuple(param.shape):
            raise ValueError(
                f"{name}: expected codes {tuple(param.shape)}, got {tuple(codes.shape)}"
            )
        if tuple(bscale.shape) != tuple(getattr(self, f"{name}_bscale").shape):
            raise ValueError(f"{name}: bscale shape mismatch")
        param.copy_(codes)
        getattr(self, f"{name}_bscale").copy_(bscale)
        getattr(self, f"{name}_scale").copy_(
            scale.to(torch.float32).reshape(self.flatten_num_experts)
        )

    # -- forward --

    def _route(self, x_heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads = x_heads.size(1)
        gate = self.gate.view(num_heads, self.num_experts, self.d_head).float()
        router_logits = torch.einsum("shd,hed->hse", x_heads.float(), gate)
        expert_bias = self.router.expert_bias.view(num_heads, self.num_experts)
        topk_probs, topk_indices = compute_topk_probs_and_indices(
            router_logits=router_logits,
            top_k=self.topk,
            score_func=self.config.score_func,
            expert_bias=expert_bias,
            route_norm=self.config.route_norm,
        )
        topk_probs = topk_probs * self.config.route_scale
        return topk_probs, topk_indices

    def _row_bytes(self, row: int, device) -> dict:
        """The nine packed tensors of one expert row, keyed by buffer name.
        Supply order: tier row fault (offload mode), attached module tensors
        (resident mode).

        LEGACY: per-row supply consumed only by the interim row loop
        (callers: _expert_apply / _ExpertLayerFn.backward loop branches).
        Successor: the engine placement table addressed through
        _kernel_row_table by the grouped dot_scaled kernels; the kernel
        arm counts zero calls here (suite loop-absence metric). The
        deletion commit removes this function with the loop."""
        bases = ("W_gate", "W_up", "W_down")
        suffixes = ("", "_bscale", "_scale")
        if getattr(self, "experts_detached", False):
            prefix = getattr(self, "expert_prefix", None)
            if prefix is None:
                raise RuntimeError(
                    "magi2: detached MoE without expert_prefix (the holder "
                    "sets it at attach; consumers must not invent paths)")
            src = self.expert_source
            if src is None:
                raise RuntimeError(
                    "magi2: detached tier has no expert_source attached; "
                    "nothing addresses this row")
            rows = src.load_expert(prefix, row, device)
            # load_expert answers one-row units (leading dim 1); this
            # consumer wants the bare 2-D row like the attached path
            return {
                k: (v[0] if v.dim() == 3 and v.shape[0] == 1 else v)
                for k, v in rows.items()
            }
        return {f"{b}{x}": getattr(self, f"{b}{x}")[row]
                for b in bases for x in suffixes}

    def _expert_apply(
        self,
        x_heads: torch.Tensor,
        gather_ids: torch.Tensor,
        probs: torch.Tensor,
        expert_offsets: torch.Tensor,
        topk_indices: torch.Tensor = None,
        retain: bool = True,
    ) -> tuple:
        """Interim loop's producer algorithm over the packed rows this
        module owns: per active row a TRANSIENT row
        dequant (freed after the group), fp32 gate/up GEMMs, swiglu7 in
        fp32, bf16 hidden into the fp32 down GEMM, probability weighting
        (already route_scale-multiplied by the router), and an fp32
        scatter-add. These dtypes are this loop's internal choice, not
        the definition of the expert math; the numeric reference is the
        bit-exact decode authority in ``magi2_moe_kernels``.

        Called through ``_ExpertLayerFn`` so the dequantized operands are
        genuinely transient: the autograd node keeps no graph references
        into them (backward re-runs ``_expert_row_math`` per row and
        differentiates locally -- recompute, not retention).

        LEGACY: per-row interim loop, reachable only through the
        'loop'/'legacy' expert_apply_path states; removed with the loop
        machinery (_expert_apply_kernel is the kernel path).
        Persistent or whole-layer dequantized bf16 state is not held here;
        the packed tier bytes stay file-exact."""
        if self.expert_apply_path == "kernel":
            # the kernel arm dispatches to its own implementation below
            operands = self._expert_apply_kernel(
                x_heads, gather_ids, probs, expert_offsets, topk_indices,
                retain=retain)
            return operands[0], operands[1]
        E, DH = self.num_experts, self.d_head
        S = x_heads.size(0)
        device = x_heads.device
        # CSR reads are taken to host once per layer: per-row int() reads
        # would sync the device thousands of times per forward
        offs = expert_offsets.tolist()
        active = [e for e in range(len(offs) - 1) if offs[e + 1] > offs[e]]
        self._record_route_bitmap(offs, active)
        y = torch.zeros(S, self.num_heads, DH, dtype=torch.float32,
                        device=device)
        for e in active:
            head_id = e // E
            s0, s1 = offs[e], offs[e + 1]
            tok = gather_ids[s0:s1].long()
            p = probs[s0:s1].float()
            wb = self._row_bytes(e, device)
            x = x_heads[tok, head_id, :].float()
            y_e = self._expert_row_math(x, wb, p)
            y[:, head_id, :].index_add_(0, tok, y_e)
        # the loop branch recomputes its own row math in backward and keeps
        # nothing on the node
        return y.to(x_heads.dtype), (None, None, None)

    def _route_key(self):
        key = getattr(self, "expert_prefix", None)
        if not key:
            order = _ROUTE_COLLECTOR.setdefault("order", {})
            key = order.get(id(self))
            if key is None:
                key = f"moe_layer{len(order)}"
                order[id(self)] = key
        return key

    def _record_route_bitmap(self, offs, active):
        """Per-step routing census bitmap (one per layer per traced call);
        shared by both expert-apply arms so the census never diverges by
        path. No-op outside a traced call."""
        data = _ROUTE_COLLECTOR["data"]
        if data is None:
            return
        # active rows are already on host; one bitmap per layer per step
        bm = bytearray((len(offs) - 1 + 7) // 8)
        for e in active:
            bm[e >> 3] |= 1 << (e & 7)
        data[self._route_key()] = bytes(bm)

    def _record_route_offsets(self, expert_offsets):
        """Resident arm census: hand the CSR tensor to the off-thread
        writer so the training thread never reads offsets back to host."""
        data = _ROUTE_COLLECTOR["data"]
        if data is None:
            return
        data[self._route_key()] = expert_offsets

    def _expert_apply_kernel(self, x_heads, gather_ids, probs,
                             expert_offsets, topk_indices,
                             retain: bool = True):
        """Grouped nvfp4 expert path: activation quant + one grouped gate/up
        launch, hidden-operand quant + one grouped down launch, and a
        fixed-slot-order device-side reduction. The Python per-row loop
        never runs on this arm. Any kernel failure raises; there is no
        fallback.

        ``retain`` controls the backward's operand copies (pre-activations
        and the un-weighted down rows). The autograd node passes False
        when no input needs a grad, skipping the expert-width allocations
        and the kernel write branches entirely."""
        DH = self.d_head
        HE = self.flatten_num_experts
        NE = self.d_expert
        S = x_heads.size(0)
        device = x_heads.device
        T = gather_ids.shape[0]
        # _keep pins the delivered tensors across the launches (staged slabs
        # are additionally held by the source until release_layer). The
        # engine arm takes placement and rowmap straight from the CSR table
        # pass -- nothing about the active set is derived or synced here;
        # only the resident/attached arm still runs the host-side bookkeeping
        # (it has no engine to hand the work to).
        src = getattr(self, "expert_source", None)
        if (getattr(self, "experts_detached", False) and src is not None
                and getattr(src, "engine_enabled", False)):
            table, rowmap, n_staged, _keep = self._engine_kernel_supply(
                expert_offsets, device)
        else:
            table, rowmap, n_staged, _keep = self._host_kernel_supply(
                expert_offsets, device)
        q = torch.empty(T, DH // 2, dtype=torch.uint8, device=device)
        a_s = torch.empty(T, DH // 16, dtype=torch.uint8, device=device)
        hidden = torch.empty(T, NE, dtype=torch.bfloat16, device=device)
        # the backward reads these to skip a forward recompute; with
        # retain=False the ops take their no-write branches
        if retain:
            gate_pre = torch.empty(T, NE, dtype=torch.float32, device=device)
            up_pre = torch.empty(T, NE, dtype=torch.float32, device=device)
            out_rows = torch.empty(T, DH, dtype=torch.float32, device=device)
        else:
            gate_pre = up_pre = out_rows = None
        err = self.expert_error
        if err is None or err.device != device:
            err = torch.zeros(1, dtype=torch.int32, device=device)
        variant_gu = getattr(self, "expert_kernel_variant_gu",
                             getattr(self, "expert_kernel_variant",
                                     "default"))
        variant_down = getattr(self, "expert_kernel_variant_down",
                               getattr(self, "expert_kernel_variant",
                                       "default"))
        # each op receives the variant of the dispatch table it reads
        torch.ops.magi2.moe_act_quant(x_heads, gather_ids, expert_offsets,
                                      q, a_s, variant_gu)
        torch.ops.magi2.moe_gu_grouped(q, a_s, expert_offsets, table,
                                       rowmap, hidden, err, variant_gu,
                                       n_staged, gate_pre=gate_pre,
                                       up_pre=up_pre)
        qh = torch.empty(T, NE // 2, dtype=torch.uint8, device=device)
        h_s = torch.empty(T, NE // 16, dtype=torch.uint8, device=device)
        torch.ops.magi2.moe_down_act_quant(hidden, qh, h_s, variant_down)
        slot_out = torch.zeros(S, self.num_heads, self.topk, DH,
                               dtype=torch.float32, device=device)
        torch.ops.magi2.moe_down_grouped(qh, h_s, expert_offsets, table,
                                         rowmap, probs.float(), gather_ids,
                                         topk_indices, slot_out, err,
                                         variant_down, n_staged,
                                         rows_out=out_rows)
        y = torch.empty(S, self.num_heads, DH, dtype=torch.float32,
                        device=device)
        torch.ops.magi2.moe_down_reduce(slot_out, y)
        return y.to(x_heads.dtype), (gate_pre, up_pre, out_rows)

    def _expert_backward_kernel(self, x_heads, gather_ids, probs,
                                expert_offsets, topk_indices, gy, gate_pre,
                                up_pre, out_rows):
        """Grouped nvfp4 dgrad: three grouped dgrad
        launches -- W_down rows feed grad_hidden, the swiglu backward runs
        eager on the forward's saved pre-activations, and W_gate/W_up feed
        the input grad through the grouped slot/reduce pair (fixed-order
        reduction, no atomics). Router-probability grads stay eager (an aten
        contraction of the gathered output grad against the probability-free
        down rows). The pre-activations and rows come from the node: the
        expert forward that produced them is the pass that staged this
        layer's bytes, so the forward is not run a second time here. No
        weight grad exists by construction: the tier bytes are never touched
        by autograd. Any kernel failure raises; there is no fallback."""
        NH, DH = self.num_heads, self.d_head
        HE = self.flatten_num_experts
        NE = self.d_expert
        S = x_heads.size(0)
        T = gather_ids.shape[0]
        device = x_heads.device
        # The staged bytes arrive through the engine hold flow: the
        # checkpointing recompute of this layer's forward prefetched with
        # hold=True (same CSR table pass), and this backward consumes the
        # device tables it wrote; a missing held table raises through the
        # source's named refusal, it never fetches. The resident/attached
        # arm keeps the host-side derivation -- no engine exists on that
        # path.
        src = getattr(self, "expert_source", None)
        if (getattr(self, "experts_detached", False) and src is not None
                and getattr(src, "engine_enabled", False)):
            table, rowmap, n_staged, _keep = self._engine_kernel_supply(
                expert_offsets, device)
        else:
            table, rowmap, n_staged, _keep = self._host_kernel_supply(
                expert_offsets, device)
        variant_gu = getattr(self, "expert_kernel_variant_gu",
                             getattr(self, "expert_kernel_variant",
                                     "default"))
        variant_down = getattr(self, "expert_kernel_variant_down",
                               getattr(self, "expert_kernel_variant",
                                       "default"))
        err = self.expert_error
        if err is None or err.device != device:
            err = torch.zeros(1, dtype=torch.int32, device=device)
        gy = gy.float()

        def _quant(dense):
            kk = dense.shape[1]
            qq = torch.empty(T, kk // 2, dtype=torch.uint8, device=device)
            ss = torch.empty(T, kk // 16, dtype=torch.uint8, device=device)
            torch.ops.magi2.moe_down_act_quant(dense, qq, ss, variant_down)
            return qq, ss

        # gathered output grad, CSR row order (one aten index_select)
        rows_t = torch.arange(T, dtype=torch.long, device=device)
        e_of_row = torch.searchsorted(expert_offsets, rows_t, right=True) - 1
        tok_nh = gather_ids.long() * NH + e_of_row // (HE // NH)
        gy_g = gy.reshape(S * NH, DH).index_select(0, tok_nh)
        # router-probability grad: eager contraction against the
        # probability-free down rows (the loop's p-multiply grad, same
        # operands)
        grad_p = (gy_g * out_rows).sum(dim=1)
        # -- down dgrad: grad_hidden[t, e] = sum_d gy_g[t, d] W_down[e, d] --
        qg, gsf = _quant(gy_g)
        grad_h = torch.empty(T, NE, dtype=torch.float32, device=device)
        torch.ops.magi2.moe_down_dgrad(qg, gsf, expert_offsets, table,
                                       rowmap, grad_h, err, variant_down,
                                       n_staged)
        # -- swiglu backward + both gradient quants in one fused op (the
        # aten-differentiated expressions; no fp32 [T, NE] temporaries
        # between the dgrad launches) --
        q1 = torch.empty(T, NE // 2, dtype=torch.uint8, device=device)
        s1 = torch.empty(T, NE // 16, dtype=torch.uint8, device=device)
        q2 = torch.empty(T, NE // 2, dtype=torch.uint8, device=device)
        s2 = torch.empty(T, NE // 16, dtype=torch.uint8, device=device)
        torch.ops.magi2.moe_swiglu_bwd_quant(grad_h, gate_pre, up_pre,
                                             q1, s1, q2, s2, variant_down)
        slot_gx = torch.zeros(S, NH, self.topk, DH, dtype=torch.float32,
                              device=device)
        torch.ops.magi2.moe_gu_dgrad(q1, s1, q2, s2, expert_offsets, table,
                                     rowmap, gather_ids, topk_indices,
                                     slot_gx, err, variant_gu, n_staged)
        grad_x = torch.empty(S, NH, DH, dtype=torch.float32, device=device)
        torch.ops.magi2.moe_down_reduce(slot_gx, grad_x)
        return grad_x.to(x_heads.dtype), grad_p.to(probs.dtype)

    def _engine_kernel_supply(self, expert_offsets, device):
        """Kernel addressing on the sanctioned engine arm: the CSR table
        pass wrote placement and rowmap on device inside the fault, so
        Python reads nothing back and syncs nowhere -- it hands the
        engine-built tensors to the launches and pins the delivered slabs.
        Returns ``(table, rowmap, n_staged, keep)``; raises when the layer
        was not staged through the table pass. The blob layout stages one
        slot key (no nine-entry device table exists), so it keeps the
        host-side derivation like the resident arm."""
        src = self.expert_source
        if src is None:
            raise RuntimeError(
                "magi2: detached tier has no expert_source attached; "
                "nothing addresses this layer for the kernel arm")
        if src.layout == "blob":
            return self._host_kernel_supply(expert_offsets, device)
        table, rowmap, n_staged, keep = src.kernel_tables(self.expert_prefix,
                                                          device)
        self._record_route_bitmap_engine(src)
        return table, rowmap, n_staged, keep

    def _record_route_bitmap_engine(self, src) -> None:
        """Per-step routing census on the engine arm, read from the
        engine's CSR record (this arm has no host active list, and the
        census must not create one). No-op outside a traced call."""
        data = _ROUTE_COLLECTOR["data"]
        if data is None:
            return
        he = self.flatten_num_experts
        bm = bytearray((he + 7) // 8)
        for e in src.engine_csr_rows(self.expert_prefix):
            bm[e >> 3] |= 1 << (e & 7)
        data[self.expert_prefix] = bytes(bm)

    def _resident_kernel_supply(self, device, expert_offsets=None):
        """Resident/attached arm: full-expert placement table built once
        from the attached tensors; the kernel skips zero-token experts from
        the CSR offsets, so no per-layer active-row host read is needed."""
        if expert_offsets is not None:
            self._record_route_offsets(expert_offsets)
        E = self.flatten_num_experts
        cached = self._resident_kernel_table_cache
        if cached is not None and cached[0].device == device:
            table, rowmap, keep = cached
            return table, rowmap, E, keep
        bases = ("W_gate", "W_up", "W_down")
        suffixes = ("", "_bscale", "_scale")
        fields = []
        for b in bases:
            for x in suffixes:
                name = f"{b}{x}"
                t = getattr(self, name)
                if t is None or not t.is_cuda:
                    raise RuntimeError(
                        "magi2: resident kernel arm needs attached "
                        f"device tensor {name}; it is absent")
                fields.append((name, t, (t.numel() // t.shape[0])
                               * t.element_size()))
        ent = []
        for r in range(E):
            for _name, t, row_bytes in fields:
                ent += [t.data_ptr() + r * row_bytes, row_bytes]
        table = torch.tensor(ent, dtype=torch.int64,
                             device=device).reshape(E * len(fields), 2)
        rowmap = torch.arange(E, dtype=torch.int32, device=device)
        keep = [t for _name, t, _rb in fields]
        self._resident_kernel_table_cache = (table, rowmap, keep)
        return table, rowmap, E, keep

    def _host_kernel_supply(self, expert_offsets, device):
        """Kernel addressing for the non-engine arms. Resident/attached
        tensors use the cached full-expert table; the detached blob arm
        still derives its host table from the CSR until the descriptor
        table path replaces it. Returns ``(table, rowmap, n_staged, keep)``."""
        if not getattr(self, "experts_detached", False):
            return self._resident_kernel_supply(device, expert_offsets)
        HE = self.flatten_num_experts
        offs = expert_offsets.tolist()
        active = [e for e in range(len(offs) - 1) if offs[e + 1] > offs[e]]
        self._record_route_bitmap(offs, active)
        table, _keep = self._kernel_row_table(active, device)
        rowmap = torch.full((HE,), -1, dtype=torch.int32, device=device)
        if active:
            rowmap[torch.tensor(active, dtype=torch.long,
                                device=device)] = torch.arange(
                len(active), dtype=torch.int32, device=device)
        return table, rowmap, len(active), _keep

    def _kernel_row_table(self, active, device):
        """The (row, field) -> (address, length) table the grouped kernels
        address: engine placement (via the expert source) when detached,
        derived stride arithmetic over the attached module tensors in
        resident mode. Field order matches expert_field_names()
        (gate, up, down x codes, bscale, scale)."""
        bases = ("W_gate", "W_up", "W_down")
        suffixes = ("", "_bscale", "_scale")
        if getattr(self, "experts_detached", False):
            src = self.expert_source
            if src is None:
                raise RuntimeError(
                    "magi2: detached tier has no expert_source attached; "
                    "nothing addresses this layer for the kernel arm")
            table, _rows_n, _names, keep = src.layer_row_table(
                self.expert_prefix, active, device)
            return table, keep
        ent: list[int] = []
        keep: list[torch.Tensor] = []
        for r in active:
            for b in bases:
                for x in suffixes:
                    t = getattr(self, f"{b}{x}")
                    if t is None or not t.is_cuda:
                        raise RuntimeError(
                            "magi2: resident kernel arm needs attached "
                            f"device tensor {b}{x}; it is absent")
                    row_bytes = (t.numel() // t.shape[0]) * t.element_size()
                    ent += [t.data_ptr() + r * row_bytes, row_bytes]
                    keep.append(t)
        if not ent:
            return (torch.zeros((0, 2), dtype=torch.int64, device=device),
                    keep)
        return (torch.tensor(ent, dtype=torch.int64,
                             device=device).reshape(len(active) * 9, 2),
                keep)

    def _expert_row_math(
        self,
        x: torch.Tensor,
        wb: dict,
        p: torch.Tensor,
    ) -> torch.Tensor:
        """One active row's compute group -- the interim loop's row
        computation, used by the forward loop and (recomputed per row)
        by ``_ExpertLayerFn.backward``.

        LEGACY: row math of the interim loop only, reachable through the
        'loop'/'legacy' expert_apply_path states; removed with the loop.
        Independent test reference implementations are not this marker's
        scope. ``x`` [m, d_head] float, ``wb`` the
        nine packed tensors, ``p`` [m] row probabilities. Dequants feed the
        GEMMs as constants; fp32 gate/up GEMMs, swiglu7 fp32, bf16 hidden
        into the fp32 down GEMM, probability weighting. Returns y_e
        [m, d_head] fp32 (weighted, not yet scattered)."""
        wg = _nvfp4_dequant_row(wb["W_gate"], wb["W_gate_bscale"],
                                wb["W_gate_scale"])
        wu = _nvfp4_dequant_row(wb["W_up"], wb["W_up_bscale"],
                                wb["W_up_scale"])
        gate_acc = x @ wg.float()
        up_acc = x @ wu.float()
        hidden = _swiglu7(gate_acc, up_acc).to(torch.bfloat16)
        wd = _nvfp4_dequant_row(wb["W_down"], wb["W_down_bscale"],
                                wb["W_down_scale"])
        y_e = hidden.float() @ wd.float()           # [m, DH] fp32
        return y_e * p[:, None]


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_heads = x.view(-1, self.num_heads, self.d_head)
        topk_probs, topk_indices = self._route(x_heads)
        gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(
            topk_probs=topk_probs,
            topk_indices=topk_indices,
            num_experts=self.num_experts,
        )
        # engine path (model_kwargs expert_engine): stage the layer's
        # deduplicated active set with ONE batched fault before the row
        # loop; load_expert hits these slabs. Bytes are per-layer
        # staging, dropped at the loop boundary -- not residency.
        src = self.expert_source
        engine = (getattr(self, "experts_detached", False)
                  and src is not None
                  and getattr(src, "engine_enabled", False))
        in_backward = False
        if engine:
            # a forward at graph-task id >= 0 is the checkpointing recompute
            # running inside the backward pass; hold its staged rows so this
            # layer's _ExpertLayerFn.backward consumes them from the slabs
            # instead of re-faulting every row from disk. The initial
            # forward and the no_grad arms run at id -1 and keep the
            # release-at-loop-boundary flow. The router's CSR pair is handed
            # to the engine directly: the active-row set is derived in C++
            # (ei_fault_from_csr) and no host sync precedes the fault here.
            in_backward = torch._C._current_graph_task_id() != -1
            src.prefetch_layer_csr(self.expert_prefix, gather_ids,
                                   expert_offsets, x_heads.device,
                                   hold=in_backward,
                                   lease=(self.expert_apply_path == "kernel"))
        out = _ExpertLayerFn.apply(self, x_heads, gather_ids, probs,
                                   expert_offsets, topk_indices)
        if engine and not in_backward:
            src.release_layer(self.expert_prefix)
        return out.reshape(-1, self.num_heads * self.d_head)


# ---------------------------------------------------------------------------
# MoE layer (routed + shared + modality-specific-shared)
# ---------------------------------------------------------------------------


@dataclass
class MoEConfig:
    num_experts: int
    top_k: int
    score_func: str
    route_norm: bool
    route_scale: float
    moe_layers: list[int]
    expert_intermediate_size: int
    shared_expert_intermediate_size: int
    modality_specific_expert_intermediate_size: int
    num_heads: int
    split_merge_intermediate_size: int | None = None


@dataclass
class MultiHeadMoELayerConfig:
    hidden_size: int
    num_modality: int
    num_layers: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    shared_expert_intermediate_sizes: int
    modality_specific_expert_intermediate_sizes: int
    shared_expert_params_dtype: torch.dtype
    split_merge_intermediate_size: int | None
    moe_config: MoEConfig


class MultiHeadMoELayer(nn.Module):
    def __init__(self, config: MultiHeadMoELayerConfig) -> None:
        super().__init__()
        self.config = config
        moe_hidden_size = config.split_merge_intermediate_size or config.hidden_size
        self.moe_mlp = CoreMultiHeadMoE(
            CoreMultiHeadMoEConfig(
                hidden_size=moe_hidden_size,
                num_heads=config.moe_config.num_heads,
                num_experts=config.moe_config.num_experts,
                top_k=config.moe_config.top_k,
                expert_intermediate_size=config.moe_config.expert_intermediate_size,
                num_layers=config.num_layers,
                params_dtype=config.params_dtype,
                score_func=config.moe_config.score_func,
                route_norm=config.moe_config.route_norm,
                route_scale=config.moe_config.route_scale,
            )
        )
        self.is_swiglu = config.activation_type in [MLPActivationType.SWIGLU7]
        self.activation_func = create_activation_func(config.activation_type)
        self.shared_expert_fc1, self.shared_expert_fc2 = (
            self._create_shared_expert_pair(
                config, config.shared_expert_intermediate_sizes, num_modality=1
            )
        )
        (
            self.modality_specific_shared_expert_fc1,
            self.modality_specific_shared_expert_fc2,
        ) = self._create_shared_expert_pair(
            config,
            config.modality_specific_expert_intermediate_sizes,
            num_modality=config.num_modality,
        )
        self.pre_norm = MultiModalityRMSNorm(
            config.hidden_size, num_modality=config.num_modality
        )
        mid = config.split_merge_intermediate_size or config.hidden_size
        self.split_linear = create_linear(
            config.hidden_size,
            mid,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            bias=False,
        )
        self.merge_linear = create_linear(
            mid,
            config.hidden_size,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            bias=False,
        )

    @staticmethod
    def _create_shared_expert_pair(
        config: MultiHeadMoELayerConfig, intermediate_size: int, num_modality: int = 1
    ) -> tuple[nn.Module, nn.Module]:
        factor = 2 if config.activation_type in [MLPActivationType.SWIGLU7] else 1
        fc1 = create_linear(
            config.hidden_size,
            intermediate_size * factor,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        fc2 = create_linear(
            intermediate_size,
            config.hidden_size,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        return fc1, fc2

    def _shared_expert_forward(
        self, norm_output: torch.Tensor, modality_dispatcher: ModalityDispatcher
    ) -> torch.Tensor:
        x1 = self.shared_expert_fc1(norm_output)
        x2 = self.modality_specific_shared_expert_fc1(
            norm_output, modality_dispatcher=modality_dispatcher
        )
        x = torch.concat([x1, x2], dim=-1)
        x = self.activation_func(x)
        x1, x2 = x.split(
            [
                self.config.shared_expert_intermediate_sizes,
                self.config.modality_specific_expert_intermediate_sizes,
            ],
            dim=-1,
        )
        x1 = self.shared_expert_fc2(x1)
        x2 = self.modality_specific_shared_expert_fc2(
            x2.contiguous(), modality_dispatcher=modality_dispatcher
        )
        return x1 + x2

    def forward(
        self, hidden_states: torch.Tensor, modality_dispatcher: ModalityDispatcher
    ) -> torch.Tensor:
        norm_output = self.pre_norm(
            hidden_states, modality_dispatcher=modality_dispatcher
        )
        moe_input = self.split_linear(norm_output)
        moe_out = self.moe_mlp(moe_input)
        moe_out = self.merge_linear(moe_out)
        return moe_out + self._shared_expert_forward(norm_output, modality_dispatcher)


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------


@dataclass
class AdapterConfig:
    hidden_size: int
    num_attention_heads: int
    text_in_channels: int
    video_in_channels: int
    audio_in_channels: int
    virtual_width_factor: int = 1


class PreAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.video_embedder = nn.Linear(
            config.video_in_channels, self.adapter_dim, bias=True, dtype=torch.float32
        )
        self.text_embedder = nn.Linear(
            config.text_in_channels, self.adapter_dim, bias=True, dtype=torch.float32
        )
        self.audio_embedder = nn.Linear(
            config.audio_in_channels, self.adapter_dim, bias=True, dtype=torch.float32
        )
        self.rope = ElementWiseFourierEmbed(
            config.hidden_size // config.num_attention_heads,
            in_pixels=False,
            learnable=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        video_idx: torch.Tensor,
        audio_idx: torch.Tensor,
        text_idx: torch.Tensor,
        time_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rope = self.rope(coords_mapping)
        output_x = torch.zeros(
            x.shape[0], self.adapter_dim, device=x.device, dtype=torch.float32
        )
        # embedder inputs follow the embedder's current weight dtype (the
        # trainer casts all float params to the train dtype at setup); a
        # no-op while the shipped fp32 mix is intact. Results join the fp32
        # buffer with the PostAdapter idiom (output .to(fp32)) so the block
        # input and the time-token write keep the shipped dtype.
        if text_idx.numel() > 0:
            output_x.index_copy_(
                0,
                text_idx,
                self.text_embedder(
                    x.index_select(0, text_idx)[:, : self.config.text_in_channels]
                    .to(self.text_embedder.weight.dtype)
                ).to(output_x.dtype),
            )
        if audio_idx.numel() > 0:
            output_x.index_copy_(
                0,
                audio_idx,
                self.audio_embedder(
                    x.index_select(0, audio_idx)[:, : self.config.audio_in_channels]
                    .to(self.audio_embedder.weight.dtype)
                ).to(output_x.dtype),
            )
        if video_idx.numel() > 0:
            output_x.index_copy_(
                0,
                video_idx,
                self.video_embedder(
                    x.index_select(0, video_idx)[:, : self.config.video_in_channels]
                    .to(self.video_embedder.weight.dtype)
                ).to(output_x.dtype),
            )
        return output_x, rope


class PostAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(
            self.adapter_dim, config.video_in_channels, bias=False, dtype=torch.float32
        )
        self.final_linear_audio = nn.Linear(
            self.adapter_dim, config.audio_in_channels, bias=False, dtype=torch.float32
        )
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(
        self, x: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor
    ) -> torch.Tensor:
        x_out = torch.zeros(
            x.shape[0], self.final_out_dim, device=x.device, dtype=torch.float32
        )
        if video_idx.numel() > 0:
            x_video = self.final_norm_video(
                x.index_select(0, video_idx).to(self.final_norm_video.weight.dtype)
            )
            x_video = self.final_linear_video(x_video).to(torch.float32)
            x_out[:, : self.config.video_in_channels].index_copy_(0, video_idx, x_video)
        if audio_idx.numel() > 0:
            x_audio = self.final_norm_audio(
                x.index_select(0, audio_idx).to(self.final_norm_audio.weight.dtype)
            )
            x_audio = self.final_linear_audio(x_audio).to(torch.float32)
            x_out[:, : self.config.audio_in_channels].index_copy_(0, audio_idx, x_audio)
        return x_out


# ---------------------------------------------------------------------------
# transformer layer / block / model
# ---------------------------------------------------------------------------


@dataclass
class MHCConfig:
    enable: bool = True
    num_stream: int = 4
    alpha_init: float = 0.01


@dataclass
class AttnGatingConfig:
    enable: bool = True


@dataclass
class AttnSinksConfig:
    enable: bool = True
    sink_token_num: int = 1


@dataclass
class ArchConfig:
    """Fields of the release ``configs/magi2_preview.json`` arch_config.

    ``from_dict`` performs the producer config's post-validation derivations
    (num_heads_q = hidden//head_dim, num_heads_kv = num_query_groups)."""

    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_query_groups: int = 24
    intermediate_factor: int = 4
    activation_type: str = "swiglu7"
    layer_activation_types: dict = field(default_factory=dict)
    params_dtype: str = "bfloat16"
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    attn_softcap: float = -1.0
    mm_layers: list = field(default_factory=lambda: [0, 1, 38, 39])
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    attn_gating: AttnGatingConfig = field(default_factory=AttnGatingConfig)
    attn_sinks: AttnSinksConfig = field(default_factory=AttnSinksConfig)
    moe_config: MoEConfig | None = None
    num_heads_q: int = 0
    num_heads_kv: int = 0

    @classmethod
    def from_dict(cls, arch_config: dict) -> ArchConfig:
        a = dict(arch_config)
        a["mhc_config"] = MHCConfig(**a["mhc_config"])
        a["attn_gating"] = AttnGatingConfig(**a["attn_gating"])
        a["attn_sinks"] = AttnSinksConfig(**a["attn_sinks"])
        a["moe_config"] = MoEConfig(**a["moe_config"])
        obj = cls(**a)
        obj.num_heads_q = obj.hidden_size // obj.head_dim
        obj.num_heads_kv = obj.num_query_groups
        return obj

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.params_dtype)


def _initialize_magi2_skip_load_weights(module: nn.Module) -> None:
    # producer init for SKIP_LOAD_MODEL runs (verbatim): deterministic
    # fill of every parameter the real checkpoint will overwrite anyway
    with torch.no_grad():
        for name, submodule in module.named_modules():
            if isinstance(submodule, CustomGroupedLinear):
                if name.endswith(".split_linear"):
                    submodule.weight.fill_(1e-3)
                else:
                    submodule.weight.zero_()
                if submodule.bias is not None:
                    submodule.bias.zero_()
            elif isinstance(submodule, MultiModalityRMSNorm):
                submodule.weight.zero_()
            elif isinstance(submodule, Attention):
                submodule.sinks.zero_()
            elif isinstance(submodule, CoreMultiHeadMoE):
                nn.init.normal_(submodule.gate, mean=0.0, std=0.02)
                submodule.W_gate.zero_()
                submodule.W_up.zero_()
                submodule.W_down.zero_()
                submodule.router.expert_bias.zero_()
                submodule.router.expert_bias_ema.zero_()
            elif isinstance(submodule, TransformerLayer):
                for param_name, parameter in submodule.named_parameters(recurse=False):
                    if param_name.startswith(("mhc_bias_", "mhc_phi_fused_")):
                        parameter.zero_()


class TransformerLayer(nn.Module):
    def __init__(self, model_config: ArchConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = 3 if layer_idx in model_config.mm_layers else 1
        self.config_mhc = model_config.mhc_config
        self.attention = Attention(
            AttentionConfig(
                hidden_size=model_config.hidden_size,
                num_heads_q=model_config.num_heads_q,
                num_heads_kv=model_config.num_heads_kv,
                head_dim=model_config.head_dim,
                params_dtype=model_config.torch_dtype,
                num_modality=num_modality,
                num_layers=model_config.num_layers,
                attn_softcap=model_config.attn_softcap,
                sink_token_num=model_config.attn_sinks.sink_token_num,
            )
        )
        activation_type = MLPActivationType(
            model_config.layer_activation_types.get(
                layer_idx, model_config.activation_type
            )
        )
        gated_act = activation_type in [MLPActivationType.SWIGLU7]
        if layer_idx in model_config.moe_config.moe_layers:
            moe_cfg = model_config.moe_config
            self.mlp = MultiHeadMoELayer(
                MultiHeadMoELayerConfig(
                    hidden_size=model_config.hidden_size,
                    num_modality=3,
                    num_layers=model_config.num_layers,
                    activation_type=activation_type,
                    params_dtype=model_config.torch_dtype,
                    shared_expert_intermediate_sizes=moe_cfg.shared_expert_intermediate_size,
                    modality_specific_expert_intermediate_sizes=moe_cfg.modality_specific_expert_intermediate_size,
                    shared_expert_params_dtype=torch.bfloat16,
                    split_merge_intermediate_size=moe_cfg.split_merge_intermediate_size,
                    moe_config=moe_cfg,
                )
            )
        else:
            intermediate_size = (
                int(model_config.hidden_size * model_config.intermediate_factor * 2 / 3)
                // 128
                * 128
                if gated_act
                else int(model_config.hidden_size * model_config.intermediate_factor)
            )
            self.mlp = MLP(
                MLPConfig(
                    hidden_size=model_config.hidden_size,
                    intermediate_size=intermediate_size,
                    activation_type=activation_type,
                    params_dtype=model_config.torch_dtype,
                    num_modality=num_modality,
                    num_layers=model_config.num_layers,
                    gated_act=gated_act,
                )
            )
        self._init_mhc(model_config, num_modality)

    def _init_mhc(self, model_config: ArchConfig, num_modality: int) -> None:
        n = self.config_mhc.num_stream
        c = model_config.hidden_size
        dtype = torch.float32
        self.mhc_alpha_pre_attn = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_alpha_post_attn = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_alpha_res_attn = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_alpha_pre_mlp = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_alpha_post_mlp = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_alpha_res_mlp = nn.Parameter(
            torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype)
        )
        self.mhc_bias_pre_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_pre_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_res_attn = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_bias_res_mlp = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_phi_fused_attn = nn.Parameter(
            torch.empty(n * c, n + n + (n * n), dtype=dtype)
        )
        self.mhc_phi_fused_mlp = nn.Parameter(
            torch.empty(n * c, n + n + (n * n), dtype=dtype)
        )
        self.mhc_norm = MultiModalityRMSNorm(
            c * n, num_modality=num_modality, out_dtype=dtype
        )
        self.mhc_handler = MHCHandler(
            n_stream=n, hidden_size=c, num_sk_iters=20, sk_eps=1e-12, dtype=dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        n = self.config_mhc.num_stream
        s = hidden_states.reshape(hidden_states.shape[0], n, -1)
        assert s.is_contiguous()

        h_post_attn_, h_res_attn_, attn_in = self._forward_mhc_pre_attn(
            s, modality_dispatcher
        )
        attn_out = self.attention(
            attn_in, rope, varlen_handler, modality_dispatcher
        )

        s_, h_post_mlp_, h_res_mlp_, mlp_in = self._forward_mhc_attn_to_mlp(
            s, attn_out, h_post_attn_, h_res_attn_, modality_dispatcher
        )
        mlp_out = self.mlp(mlp_in, modality_dispatcher)

        s = self._forward_mhc_post_mlp(s_, mlp_out, h_post_mlp_, h_res_mlp_)
        return s.reshape(s.shape[0], -1)

    def _forward_mhc_pre_attn(
        self, s: torch.Tensor, modality_dispatcher: ModalityDispatcher
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_flat = self.mhc_handler.flatten_mstream(s)
        h_pre_attn_, h_post_attn_, h_res_attn_ = (
            self.mhc_handler.apply_norm_and_compute_h_(
                x=s_flat,
                norm_fn=partial(self.mhc_norm, modality_dispatcher=modality_dispatcher),
                phi_fused=self.mhc_phi_fused_attn,
            )
        )
        attn_in = self.mhc_handler.compute_and_apply_hpre(
            x=s,
            abh_pre=(self.mhc_alpha_pre_attn, self.mhc_bias_pre_attn, h_pre_attn_),
            out_dtype=s.dtype,
        )
        return h_post_attn_, h_res_attn_, attn_in

    def _forward_mhc_attn_to_mlp(
        self,
        s: torch.Tensor,
        attn_out: torch.Tensor,
        h_post_attn_: torch.Tensor,
        h_res_attn_: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_post_attn, h_res_attn = self.mhc_handler.compute_hpost_and_hres(
            abh_post=(self.mhc_alpha_post_attn, self.mhc_bias_post_attn, h_post_attn_),
            abh_res=(self.mhc_alpha_res_attn, self.mhc_bias_res_attn, h_res_attn_),
            out_dtype=s.dtype,
        )

        s_ = self.mhc_handler.apply_hpost_and_hres(
            res=s, out=attn_out, h_post=h_post_attn, h_res=h_res_attn
        )
        s_flat = self.mhc_handler.flatten_mstream(s_)
        h_pre_mlp_, h_post_mlp_, h_res_mlp_ = (
            self.mhc_handler.apply_norm_and_compute_h_(
                x=s_flat,
                norm_fn=partial(self.mhc_norm, modality_dispatcher=modality_dispatcher),
                phi_fused=self.mhc_phi_fused_mlp,
            )
        )
        mlp_in = self.mhc_handler.compute_and_apply_hpre(
            x=s_,
            abh_pre=(self.mhc_alpha_pre_mlp, self.mhc_bias_pre_mlp, h_pre_mlp_),
            out_dtype=s.dtype,
        )
        return s_, h_post_mlp_, h_res_mlp_, mlp_in

    def _forward_mhc_post_mlp(
        self,
        s_: torch.Tensor,
        mlp_out: torch.Tensor,
        h_post_mlp_: torch.Tensor,
        h_res_mlp_: torch.Tensor,
    ) -> torch.Tensor:
        h_post_mlp, h_res_mlp = self.mhc_handler.compute_hpost_and_hres(
            abh_post=(self.mhc_alpha_post_mlp, self.mhc_bias_post_mlp, h_post_mlp_),
            abh_res=(self.mhc_alpha_res_mlp, self.mhc_bias_res_mlp, h_res_mlp_),
            out_dtype=s_.dtype,
        )
        return self.mhc_handler.apply_hpost_and_hres(
            res=s_, out=mlp_out, h_post=h_post_mlp, h_res=h_res_mlp
        )


class TransformerBlock(nn.Module):
    def __init__(self, model_config: ArchConfig) -> None:
        super().__init__()
        # trainer contract: jobs/process/BaseSDTrainProcess.py:2900-2907
        # dispatches enable/disable_gradient_checkpointing on the model;
        # the flag lives here so the layer loop can branch per layer
        # (krea2 mmdit.py precedent, non-reentrant).
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [TransformerLayer(model_config, i) for i in range(model_config.num_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        x = modality_dispatcher._permute(x)
        for layer in self.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(
                    layer,
                    x,
                    rope,
                    varlen_handler,
                    modality_dispatcher,
                    use_reentrant=False,
                )
            else:
                x = layer(x, rope, varlen_handler, modality_dispatcher)
        x = modality_dispatcher._inv_permute(x)
        return x


# The release's arch_config (configs/magi2_preview.json) -- model identity,
# not a tunable: the checkpoint's 1587 keys and the byte budget are verified
# against exactly these numbers at load (T1 parity). split_merge_intermediate
# _size is absent from the release config (None), so MoE slots see the full
# 3072-wide stream viewed as 12 heads of 256.
MAGI2_PREVIEW_ARCH = {
    "num_layers": 40,
    "hidden_size": 3072,
    "head_dim": 128,
    "num_query_groups": 24,
    "intermediate_factor": 4,
    "activation_type": "swiglu7",
    "layer_activation_types": {},
    "params_dtype": "bfloat16",
    "video_in_channels": 48,
    "audio_in_channels": 64,
    "text_in_channels": 5120,
    "attn_softcap": -1.0,
    "mm_layers": [0, 1, 38, 39],
    "mhc_config": {"enable": True, "num_stream": 4, "alpha_init": 0.01},
    "attn_gating": {"enable": True},
    "attn_sinks": {"enable": True, "sink_token_num": 1},
    "moe_config": {
        "num_experts": 256,
        "top_k": 6,
        "score_func": "sigmoid",
        "route_norm": True,
        "route_scale": 4.9,
        "moe_layers": list(range(2, 38)),
        "expert_intermediate_size": 1280,
        "shared_expert_intermediate_size": 1280,
        "modality_specific_expert_intermediate_size": 1280,
        "num_heads": 12,
    },
}


class Magi2Transformer(nn.Module, OstrisModelMixin):
    """The 40-layer video+audio DiT, state_dict keys mirroring the comfy
    device-layout checkpoint exactly (block.layers.*, pre_adapter.*,
    post_adapter.*). Non-persistent expert bscale/scale buffers appear in
    the file too -- the fork's loader assigns them explicitly (T2).

    Mixed bf16/fp32/uint8 precision is the trained state (same policy as
    H3's transformer): ``aitk_cast_on_load=False`` keeps everything as
    shipped at load and only places the module; there is no
    ``aitk_is_quantized`` marker (no OstrisLinear modules -- see the
    holder's ``_transformer_pre_post_load``)."""

    aitk_cast_on_load = False

    def __init__(self, model_config: ArchConfig) -> None:
        super().__init__()
        if not model_config.mhc_config.enable:
            raise ValueError("magi2 expects mhc_config.enable=true.")
        if not model_config.attn_gating.enable:
            raise ValueError(
                "magi2 expects scalar attention gating to be enabled."
            )
        if not model_config.attn_sinks.enable:
            raise ValueError("magi2 expects sh-layout attention sinks.")
        self.config = model_config
        adapter_config = AdapterConfig(
            hidden_size=model_config.hidden_size,
            num_attention_heads=model_config.num_heads_q,
            text_in_channels=model_config.text_in_channels,
            video_in_channels=model_config.video_in_channels,
            audio_in_channels=model_config.audio_in_channels,
            virtual_width_factor=model_config.mhc_config.num_stream,
        )
        self.pre_adapter = PreAdapter(adapter_config)
        self.post_adapter = PostAdapter(adapter_config)
        self.block = TransformerBlock(model_config)

    # -- trainer contract (krea2/mageflow convention) -----------------------

    @property
    def device(self) -> torch.device:
        # offload mode leaves the packed expert parameters on meta storage;
        # the answer comes from genuinely resident parameters (the static
        # trunk), never from a meta ghost
        for p in self.parameters():
            if p.device.type != "meta":
                return p.device
        raise RuntimeError(
            "magi2: Magi2Transformer has no resident parameters to derive "
            "a device from")

    @property
    def dtype(self) -> torch.dtype:
        # working dtype of the block stack (the trunk the trainer casts);
        # read off the layers so the shipped fp32 adapters cannot report a
        # stale precision to the predict_noise dtype guard
        for p in self.block.layers[0].parameters():
            if p.device.type != "meta" and p.is_floating_point():
                return p.dtype
        raise RuntimeError(
            "magi2: Magi2Transformer block stack has no resident float "
            "parameters to derive a dtype from")

    def enable_gradient_checkpointing(self):
        self.block.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        self.block.gradient_checkpointing = False

    def initialize_for_skip_load(self) -> None:
        _initialize_magi2_skip_load_weights(self)

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time_mask = modality_mapping == Modality.TIME
        modality_mapping = modality_mapping.clone()
        modality_mapping[time_mask] = Modality.TEXT
        modality_dispatcher = ModalityDispatcher(modality_mapping, 3)
        video_idx = (modality_mapping == Modality.VIDEO).nonzero().flatten()
        audio_idx = (modality_mapping == Modality.AUDIO).nonzero().flatten()
        text_idx = (modality_mapping == Modality.TEXT).nonzero().flatten()
        time_idx = time_mask.nonzero().flatten()

        x, rope = self.pre_adapter(
            x, coords_mapping, video_idx, audio_idx, text_idx, time_idx
        )
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            x[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(x.dtype)

        x = self.block(
            x,
            rope,
            varlen_handler=varlen_handler,
            modality_dispatcher=modality_dispatcher,
        )
        return self.post_adapter(x, video_idx, audio_idx)
