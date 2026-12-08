"""MAGI-2 MoE expert kernels (kernel pass program).

Houses the single nvfp4 row-decode authority the grouped-GEMM cards reuse as
their operand loader (card T2), the tier-address int64 table's device-side
read pattern (the int->pointer probe no GEMM card may depend on unproven),
and the model-owned per-card dispatch config structure. Bit contract: this
module's decode reproduces ``magi2_dit._nvfp4_dequant_row`` bit-for-bit on
real checkpoint bytes -- high nibble = even column, one E4M3 block scale per
16 K-elements per output column with the two nibbles of a code byte
consuming ADJACENT columns' scale bytes (2j, 2j+1), never one shared scale;
products formed in fp32, a single rounding to bf16 at the end.

Packed-layout facts pinned by the T2 probe (2026-12-08, this build: torch
2.14.0+cu132, triton 3.8.0, sm_120): the checkpoint's code bytes are
N-packed [K, N/2] with the high nibble carrying column 2j; Triton
``tl.dot_scaled`` e2m1 operands are K-packed [K/2, N] and ``rhs_k_pack=False``
(N-packed rhs) plus mixed e4m3-times-e2m1 forms fail the MLIR pipeline on
this build. The operand path is therefore kernel-side gather/reassemble:
unpack the tier bytes under the contract above, repack into dot_scaled
operand bytes; values never leave e2m1 and no dequantized [E, K, N] tensor
is materialized anywhere. Byte-level elementwise decode (this module) is
where the nibble convention is observable and graded; the repack's
self-consistency is graded by the GEMM cards against the independent
``_scaled_mm`` oracle and the loop arm.

Rails (fork convention, toolkit/util/convrot_quant.py): deferred triton
import with print-once, kernels from _get_* factories with module caches,
launches behind torch.library.custom_op + register_fake, no triton.autotune,
hand-picked configs from the per-card dispatch table. Fail loud everywhere:
a missing dispatch entry or a corrupt block-scale byte raises; there is no
fallback path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from toolkit.print import print_acc

triton = None
tl = None
_triton_ok = None


def _triton_available() -> bool:
    global _triton_ok
    if _triton_ok is None:
        try:
            import triton  # noqa: F401
            import triton.language as tl  # noqa: F401

            _triton_ok = True
        except Exception:  # noqa: BLE001 - import probe; absence is the branch
            _triton_ok = False
            print_acc(
                "magi2: triton is not available; the expert decode/kernel "
                "arms are disabled and the kernel expert_apply path will "
                "refuse to run.")
    return _triton_ok


def _import_triton():
    """Deferred import; names also published at module scope so jit kernels
    resolve their free variables on every supported triton version (the
    convrot_quant.py:380-392 rationale)."""
    import triton as _triton
    import triton.language as _tl

    globals()["triton"] = _triton
    globals()["tl"] = _tl
    return _triton, _tl


# ---------------------------------------------------------------------------
# per-card dispatch config (model-owned; AGENTS.md "Per-GPU dispatch").
# Keyed by device capability; a workstation/spark pass adds entries, never
# reshapes shared code. dtype fields are named: the held precision program
# extends this structure without touching the call sites. Only the two
# implemented rungs exist: the bf16 decode (parameters' own dtype, the T2
# oracle) and the fp32 reference path (the loop's dtypes, lives in
# magi2_dit, not here).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DecodeCfg:
    block_k: int
    block_n: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True)
class CardConfig:
    # operand/reduction dtype fields: named seam, single implemented value
    # under this program (owner trim: bf16 rung only for the decode oracle)
    weight_operand_dtype: str
    activation_dtype: str
    accumulate_dtype: str
    decode: DecodeCfg


_CARD_CONFIGS: dict[tuple[int, int], CardConfig] = {
    (12, 0): CardConfig(  # sm_120: desktop 5090 / workstation 6000 Pro die
        weight_operand_dtype="bf16",
        activation_dtype="bf16",
        accumulate_dtype="fp32",
        decode=DecodeCfg(block_k=64, block_n=128, num_warps=4, num_stages=2),
    ),
}


def get_card_config(device) -> CardConfig:
    cap = torch.cuda.get_device_capability(device)
    cfg = _CARD_CONFIGS.get(tuple(cap))
    if cfg is None:
        raise RuntimeError(
            f"magi2: no expert-kernel dispatch entry for device capability "
            f"{cap}; add one to _CARD_CONFIGS -- the kernel path does not "
            "fall back to another card's tuning or to eager")
    return cfg


# ---------------------------------------------------------------------------
# nvfp4 row decode: the single arithmetic authority (bit-match of
# magi2_dit._nvfp4_dequant_row). Transient by contract: writes go to a
# caller-provided [K, N] bf16 buffer; nothing is retained here.
# ---------------------------------------------------------------------------

_decode_kernel_cache = {}


def _get_decode_kernel():
    key = "nvfp4_row_decode"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def nvfp4_row_decode_kernel(
        codes_ptr,   # u8 [K, N/2], high nibble = even column
        bscale_ptr,  # u8 [K/16, N], e4m3 block scales (non-negative)
        scale_ptr,   # fp32 [1] per-row global scale
        out_ptr,     # bf16 [K, N] caller scratch
        err_ptr,     # i32 [1] bad-bscale byte count (atomic-add)
        K, N,
        stride_ck, stride_bsk,
        BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)
        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        rn2 = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        kmask = rk < K
        nmask = rn2 < (N // 2)
        mask = kmask[:, None] & nmask[None, :]
        byt = tl.load(codes_ptr + rk[:, None] * stride_ck + rn2[None, :],
                      mask=mask, other=0)
        # high nibble = even column 2j, low nibble = odd column 2j+1
        codes = tl.interleave(byt >> 4, byt & 15)  # [BK, BN] column order
        m = (codes & 7).to(tl.float32)
        # arithmetic e2m1 magnitude [0, .5, 1, 1.5, 2, 3, 4, 6], exact
        mag = tl.where(m < 2, m * 0.5,
                       tl.exp2(tl.floor(m / 2) - 1) * (1 + (m % 2) * 0.5))
        v = tl.where((codes & 8) > 0, -mag, mag)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        # one e4m3 byte per 16 K-elements PER OUTPUT COLUMN: the scale row
        # follows the element's own k (rk // 16) -- a block spanning 16's
        # multiples must not share one scale row. Adjacent columns' bytes
        # feed the adjacent nibbles of a code byte -- never one shared
        # scale. BLOCK_K is validated as a multiple of 16 at launch.
        bs_bytes = tl.load(bscale_ptr + (rk[:, None] // 16) * stride_bsk
                           + rn[None, :],
                           mask=kmask[:, None] & (rn[None, :] < N), other=0)
        bad = tl.sum(((bs_bytes & 0x80) != 0).to(tl.int32)
                     + ((bs_bytes & 0x7F) == 0x7F).to(tl.int32))
        tl.atomic_add(err_ptr, bad)
        # u8 holding fp8-e4m3: bitcast then widen to fp32
        e4 = bs_bytes.to(tl.uint8, bitcast=True).to(
            tl.float8e4nv, bitcast=True).to(tl.float32)
        g = tl.load(scale_ptr)
        w = v * (e4 * g)                       # fp32 products, fp32 scale
        tl.store(out_ptr + rk[:, None] * N + rn[None, :],
                 w.to(out_ptr.dtype.element_ty),
                 mask=kmask[:, None] & (rn[None, :] < N))

    _decode_kernel_cache[key] = nvfp4_row_decode_kernel
    return nvfp4_row_decode_kernel


def _validate_row(codes, bscale, scale):
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    if codes.dtype is not torch.uint8 or bscale.dtype is not torch.uint8:
        raise ValueError("magi2 nvfp4 decode expects uint8 codes/bscale")
    if scale.dtype is not torch.float32 or scale.numel() != 1:
        raise ValueError("magi2 nvfp4 decode expects one fp32 global scale")
    if codes.dim() != 2:
        raise ValueError(f"magi2 nvfp4 decode expects a 2-D row, got {codes.dim()}D")
    K, half = codes.shape
    n = half * 2
    if bscale.shape != (K // 16, n):
        raise ValueError(f"magi2 nvfp4 bscale shape {tuple(bscale.shape)} != {(K // 16, n)}")
    if not codes.is_cuda:
        raise ValueError("magi2 nvfp4 decode runs on device bytes only")


@torch.library.custom_op("magi2::nvfp4_row_decode", mutates_args=("out", "err"))
def nvfp4_row_decode(codes: torch.Tensor, bscale: torch.Tensor,
                     scale: torch.Tensor, out: torch.Tensor,
                     err: torch.Tensor) -> None:
    """Decode one expert row's packed bytes into caller scratch ``out``
    (bf16 [K, N]); ``err`` (int32 [1]) counts refused block-scale bytes
    (0x7F/0xFF E4M3 NaN or any sign-bit-set byte -- NVFP4 block scales are
    non-negative by construction; a signed byte means tier/addressing
    corruption). The caller checks err and raises; nothing persists."""
    _validate_row(codes, bscale, scale)
    cfg = get_card_config(codes.device)
    K, half = codes.shape
    n = half * 2
    dk = cfg.decode
    if K % dk.block_k or n % dk.block_n:
        raise ValueError(
            f"magi2: row shape K={K} N={n} not divisible by the decode "
            f"blocks ({dk.block_k}, {dk.block_n}) -- no ragged-tile path "
            "exists; add a dispatch entry, do not pad silently")
    if dk.block_k % 16:
        raise ValueError(
            f"magi2: decode block_k {dk.block_k} is not a multiple of the "
            "16-element nvfp4 scale group -- a block must not straddle "
            "scale rows")
    grid = (-(-K // dk.block_k), -(-n // dk.block_n))
    kernel = _get_decode_kernel()
    kernel[grid](
        codes, bscale, scale, out, err, K, n,
        codes.stride(0), bscale.stride(0),
        BLOCK_K=dk.block_k, BLOCK_N=dk.block_n,
        num_warps=dk.num_warps, num_stages=dk.num_stages,
    )


@nvfp4_row_decode.register_fake
def _nvfp4_row_decode_fake(codes, bscale, scale, out, err):
    return None


def decode_row(codes, bscale, scale) -> torch.Tensor:
    """Grader/compare convenience: decode one row, refuse loudly. Scratch
    dies at the call boundary (transient-only rule)."""
    out = torch.empty((codes.shape[0], codes.shape[1] * 2),
                      dtype=torch.bfloat16, device=codes.device)
    err = torch.zeros(1, dtype=torch.int32, device=codes.device)
    torch.ops.magi2.nvfp4_row_decode(codes, bscale, scale, out, err)
    if int(err.item()) > 0:
        raise ValueError(
            "magi2: nvfp4 bscale byte 0x7F/0xFF (E4M3 NaN) or signed e4m3 "
            "reached compute -- tier/addressing fault, refusing to decode")
    return out


# ---------------------------------------------------------------------------
# tier-address probe: int64 table -> device address -> bytes. No fork
# precedent for in-kernel int->pointer addressing; it is legal on this
# toolchain (triton/language/semantic.py int_to_ptr) and lands HERE so the
# GEMM cards do not depend on an unproven pattern.
# ---------------------------------------------------------------------------

_table_probe_cache = {}


def _get_table_probe_kernel():
    key = "tier_table_probe"
    k = _table_probe_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def tier_table_probe_kernel(table_ptr, idx, out_ptr, n_bytes,
                                BLOCK: tl.constexpr):
        # table: int64 [n_entries, 2] = (device address, byte length)
        addr = tl.load(table_ptr + idx * 2)
        nbytes = tl.load(table_ptr + idx * 2 + 1)
        offs = tl.arange(0, BLOCK)
        m = offs < nbytes
        src = addr.to(tl.pointer_type(tl.uint8))
        b = tl.load(src + offs, mask=m, other=0)
        tl.store(out_ptr + offs, b, mask=m)

    _table_probe_cache[key] = tier_table_probe_kernel
    return tier_table_probe_kernel


def read_via_table(table: torch.Tensor, idx: int, n_bytes: int) -> torch.Tensor:
    """Read one table entry's bytes through device-side int->pointer
    addressing (the pattern the grouped GEMM operand loaders will use)."""
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    if table.dtype is not torch.int64 or table.dim() != 2 or table.shape[1] != 2:
        raise ValueError("magi2: tier table must be an int64 [n,2] device tensor")
    stored = int(table[idx, 1])
    if stored != n_bytes:
        raise ValueError(
            f"magi2: tier table entry {idx} length {stored} != requested "
            f"{n_bytes} -- derived lengths must match header arithmetic")
    out = torch.empty(n_bytes, dtype=torch.uint8, device=table.device)
    BLOCK = 1 << max(1, (n_bytes - 1).bit_length())
    kernel = _get_table_probe_kernel()
    kernel[(1,)](table, idx, out, n_bytes, BLOCK=BLOCK, num_warps=4)
    return out
