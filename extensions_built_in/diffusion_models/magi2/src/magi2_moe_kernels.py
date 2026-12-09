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


# ---------------------------------------------------------------------------
# grouped gate/up GEMM (kernel pass T4): ONE grouped launch per MoE layer
# computing natively on packed NVFP4 bytes through the tier address table.
# Both operands are e2m1 (the activation is quantized by the prep kernel
# below): mixed e4m3-times-e2m1 dot_scaled forms fail the MLIR pipeline on
# this build, so the activation operand format is not free-floating -- it is
# a named field of the per-card config with the probe-fastest value shipped.
# Weights never dequantize: bytes load -> nibble select (high = even column,
# the magi2 tier contract) -> k-repack (low = even k, the dot_scaled operand
# contract pinned by T2) -> MMA. Values leave e2m1 only inside tensor cores.
# Determinism: fixed tile->(expert, m-block, n-block) mapping, ordered
# accumulation; no atomics on data, none on the deferred err counter beyond
# a single relaxed add per block.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuCfg:
    block_t: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    activation_operand: str  # named field; shipped candidate "e2m1"


_CARD_CONFIGS_SLOTS = {}  # (capability, shape_class, variant) -> GuCfg


def get_gu_config(device, variant: str = "default") -> GuCfg:
    cap = tuple(torch.cuda.get_device_capability(device))
    cfg = _CARD_CONFIGS_SLOTS.get((cap, "gu", variant))
    if cfg is None:
        if variant != "default":
            raise RuntimeError(
                f"magi2: no gate/up dispatch entry for capability {cap} "
                f"variant {variant!r}; sweep candidates are added here, "
                "never guessed")
        raise RuntimeError(
            f"magi2: no gate/up dispatch entry for device capability {cap} "
            "-- add one; the kernel path does not fall back")
    return cfg


# sm_120 sweep ladder (probe-verified forms; a win locks nothing in -- the
# shipped pick is the owner's after the campaign record).
_CARD_CONFIGS_SLOTS[((12, 0), "gu", "default")] = GuCfg(
    block_t=64, block_n=128, block_k=64, num_warps=4, num_stages=3,
    activation_operand="e2m1")
_CARD_CONFIGS_SLOTS[((12, 0), "gu", "bkm128")] = GuCfg(
    block_t=64, block_n=128, block_k=128, num_warps=4, num_stages=3,
    activation_operand="e2m1")
_CARD_CONFIGS_SLOTS[((12, 0), "gu", "bm128")] = GuCfg(
    block_t=128, block_n=128, block_k=64, num_warps=4, num_stages=3,
    activation_operand="e2m1")
_CARD_CONFIGS_SLOTS[((12, 0), "gu", "bn64")] = GuCfg(
    block_t=64, block_n=64, block_k=64, num_warps=4, num_stages=3,
    activation_operand="e2m1")


def _get_act_quant_kernel():
    key = "act_quant"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def act_quant_kernel(
        x_ptr,        # bf16 [S, NH, D] activations
        offs_ptr,     # int64 [HE+1] CSR expert offsets (flattened rows)
        gid_ptr,      # int32 [T] gather ids (token rows, CSR order)
        q_ptr,        # u8 [T, K/2]   out: packed e2m1 (low nibble = even k)
        s_ptr,        # u8 [T, K/16]  out: e4m3 block scales
        K: tl.constexpr, NH: tl.constexpr, NPER: tl.constexpr, D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        e = tl.program_id(0)
        mb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        m0 = start + mb * BLOCK_T
        if m0 >= end:
            return
        # expert row id is head-major: head = e // num_experts_per_head
        head = e // NPER
        rows = m0 + tl.arange(0, BLOCK_T)
        rmask = rows < end
        tok = tl.load(gid_ptr + rows, mask=rmask, other=0).to(tl.int64)
        rk = tl.arange(0, K)
        x = tl.load(x_ptr + (tok * NH + head)[:, None] * D + rk[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(tl.reshape(x, (BLOCK_T, K // 16, 16))), axis=2)
        q = tl.clamp(amax / 6.0, 1e-12, 448.0)      # e2m1 max 6, e4m3 max 448
        sb = q.to(tl.float8e4nv)                     # RTNE, like the producer
        sv = tl.where(sb.to(tl.float32) > 0, sb.to(tl.float32), 1e-12)
        y = tl.reshape(x, (BLOCK_T, K // 16, 16)) / sv[:, :, None]
        y = tl.reshape(y, (BLOCK_T, K))
        ay = tl.abs(y)
        code = tl.where(ay <= 0.25, 0,
               tl.where(ay <= 0.75, 1,
               tl.where(ay <= 1.25, 2,
               tl.where(ay <= 1.75, 3,
               tl.where(ay <= 2.5, 4,
               tl.where(ay <= 3.5, 5,
               tl.where(ay <= 5.0, 6, 7)))))))       # e2m1 magnitude grid
        code = tl.where(y < 0, code | 8, code).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_T, K // 2, 2)))
        packed = lo | (hi << 4)                       # low nibble = even k
        tl.store(q_ptr + rows[:, None] * (K // 2)
                 + tl.arange(0, K // 2)[None, :], packed, mask=rmask[:, None])
        tl.store(s_ptr + rows[:, None] * (K // 16)
                 + tl.arange(0, K // 16)[None, :],
                 sb.to(tl.uint8, bitcast=True), mask=rmask[:, None])

    _decode_kernel_cache[key] = act_quant_kernel
    return act_quant_kernel


def _get_gu_kernel():
    key = "gu_grouped"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def gu_grouped_kernel(
        q_ptr,          # u8 [T, K/2] packed activations (low = even k)
        as_ptr,         # u8 [T, K/16] e4m3 activation block scales
        offs_ptr,       # int64 [E+1] CSR expert offsets
        table_ptr,      # i64 [n_staged*9, 2] engine placement (addr, len)
        rowmap_ptr,     # i32 [E] staged row index, -1 if not staged
        hidden_ptr,     # bf16 [T, NE] transient hidden operand (caller scratch)
        err_ptr,        # i32 [1] deferred bad-bscale count
        gp_ptr,         # fp32 [T, NE] gate pre-activations (WRITE_PRE only)
        up_ptr,         # fp32 [T, NE] up pre-activations (WRITE_PRE only)
        K: tl.constexpr, NE: tl.constexpr,   # 256, 1280
        BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        WRITE_PRE: tl.constexpr,
    ):
        e = tl.program_id(0)
        nb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        trow = tl.load(rowmap_ptr + e)
        if trow < 0:
            return
        base = trow * 9
        g_codes = tl.load(table_ptr + base * 2).to(tl.pointer_type(tl.uint8))
        g_bs = tl.load(table_ptr + base * 2 + 2).to(tl.pointer_type(tl.uint8))
        g_sc = tl.load(table_ptr + base * 2 + 4).to(tl.pointer_type(tl.float32))
        u_codes = tl.load(table_ptr + (base + 3) * 2).to(tl.pointer_type(tl.uint8))
        u_bs = tl.load(table_ptr + (base + 3) * 2 + 2).to(tl.pointer_type(tl.uint8))
        u_sc = tl.load(table_ptr + (base + 3) * 2 + 4).to(tl.pointer_type(tl.float32))
        n0 = nb * BLOCK_N
        rn2 = n0 // 2 + tl.arange(0, BLOCK_N // 2)   # byte columns
        rn = n0 + tl.arange(0, BLOCK_N)              # output columns
        re = tl.arange(0, BLOCK_K // 2) * 2          # even k
        ro = re + 1
        rg16 = tl.arange(0, BLOCK_K // 16)
        rkb = tl.arange(0, BLOCK_K // 2)
        g_gs = tl.load(g_sc)                         # fp32 row global scales
        u_gs = tl.load(u_sc)
        for m0 in range(start, end, BLOCK_T):
            rows = m0 + tl.arange(0, BLOCK_T)
            rmask = rows < end
            acc_g = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                a = tl.load(q_ptr + rows[:, None] * (K // 2)
                            + (k0 // 2 + rkb)[None, :],
                            mask=rmask[:, None], other=0)
                a_s = tl.load(as_ptr + rows[:, None] * (K // 16)
                              + (k0 // 16 + rg16)[None, :],
                              mask=rmask[:, None], other=0)
                # tier bytes [K, N/2], high nibble = even column: for the
                # even-k byte rows (eg) both column nibbles give w(2i, n);
                # og gives w(2i+1, n). Interleave along N within each row,
                # then k-repack for dot_scaled (low nibble = even k, T2).
                eg = tl.load(g_codes + (k0 + re)[:, None] * (NE // 2)
                             + rn2[None, :])
                og = tl.load(g_codes + (k0 + ro)[:, None] * (NE // 2)
                             + rn2[None, :])
                wg = tl.interleave(eg >> 4, eg & 15) \
                    | (tl.interleave(og >> 4, og & 15) << 4)
                eu = tl.load(u_codes + (k0 + re)[:, None] * (NE // 2)
                             + rn2[None, :])
                ou = tl.load(u_codes + (k0 + ro)[:, None] * (NE // 2)
                             + rn2[None, :])
                wu = tl.interleave(eu >> 4, eu & 15) \
                    | (tl.interleave(ou >> 4, ou & 15) << 4)
                # block scales are tier [K/16, N]: tile [BN, BK/16] with
                # stride N along the scale-group axis
                bg = tl.load(g_bs + rn[:, None]
                             + (k0 // 16 + rg16)[None, :] * NE)
                bu = tl.load(u_bs + rn[:, None]
                             + (k0 // 16 + rg16)[None, :] * NE)
                bad = tl.sum(((bg & 0x80) != 0).to(tl.int32)
                              + ((bu & 0x80) != 0).to(tl.int32)
                              + ((bg & 0x7F) == 0x7F).to(tl.int32)
                              + ((bu & 0x7F) == 0x7F).to(tl.int32))
                tl.atomic_add(err_ptr, bad)
                a_sf = a_s.to(tl.uint8, bitcast=True).to(
                    tl.float8e4nv, bitcast=True)
                acc_g = tl.dot_scaled(a, a_sf, "e2m1", wg,
                                      bg.to(tl.uint8, bitcast=True).to(
                                          tl.float8e4nv, bitcast=True),
                                      "e2m1", acc_g)
                acc_u = tl.dot_scaled(a, a_sf, "e2m1", wu,
                                      bu.to(tl.uint8, bitcast=True).to(
                                          tl.float8e4nv, bitcast=True),
                                      "e2m1", acc_u)
            gate = acc_g * g_gs
            up = acc_u * u_gs
            if WRITE_PRE:
                # swiglu backward needs both pre-activations (T6 recompute)
                tl.store(gp_ptr + rows[:, None] * NE + rn[None, :], gate,
                         mask=rmask[:, None])
                tl.store(up_ptr + rows[:, None] * NE + rn[None, :], up,
                         mask=rmask[:, None])
            gc = tl.minimum(gate, 7.0)
            uc = tl.clamp(up, -7.0, 7.0)
            h = gc * tl.sigmoid(1.702 * gc) * (uc + 1.0)   # swiglu7 in fp32
            tl.store(hidden_ptr + rows[:, None] * NE + rn[None, :],
                     h.to(hidden_ptr.dtype.element_ty), mask=rmask[:, None])

    _decode_kernel_cache[key] = gu_grouped_kernel
    return gu_grouped_kernel


# -- launchers (custom-op rails; fail loud, no fallback) -------------------

_host_launches = {"count": 0, "syncs": 0,
                  # saved-vs-launched accounting: one set = the three node
                  # products (gate_pre, up_pre, probability-free rows) written
                  # by a grad-enabled expert apply pass, and the sets read back
                  # by that layer's grad section. Declared ahead of the save
                  # path, so both read 0 until the saves exist.
                  "saves_produced": 0, "saves_consumed": 0}


def reset_host_counters():
    for k in _host_launches:
        _host_launches[k] = 0


def note_saves_produced(n: int = 1) -> None:
    _host_launches["saves_produced"] += n


def note_saves_consumed(n: int = 1) -> None:
    _host_launches["saves_consumed"] += n


def host_launch_stats():
    return {"launches": _host_launches["count"],
            "syncs": _host_launches["syncs"],
            "saves_produced": _host_launches["saves_produced"],
            "saves_consumed": _host_launches["saves_consumed"]}


def _check_err(err):
    _host_launches["syncs"] += 1
    if int(err.item()) > 0:
        raise ValueError(
            "magi2: nvfp4 block-scale byte 0x7F/0xFF (E4M3 NaN) or signed "
            "e4m3 reached the grouped loader -- tier/addressing fault, "
            "refusing results")


@torch.library.custom_op("magi2::moe_act_quant", mutates_args=("q", "scales"))
def moe_act_quant(x_heads: torch.Tensor, gather_ids: torch.Tensor,
                  expert_offsets: torch.Tensor, q: torch.Tensor,
                  scales: torch.Tensor, variant: str) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    import torch as _t
    K = q.shape[1] * 2
    H = x_heads.shape[1]
    D = x_heads.shape[2]
    if D != K or x_heads.dtype is not _t.bfloat16:
        raise ValueError("magi2 act_quant: bf16 [S,H,K] x and q [T,K/2] "
                         "shape/dtype contract violated")
    E = expert_offsets.numel() - 1
    if gather_ids.dtype is not torch.int32 or expert_offsets.dtype is not torch.long:
        raise ValueError("magi2 act_quant: CSR dtype contract violated "
                         "(int32 (T,) gather ids, long (E+1,) offsets)")
    cfg = get_gu_config(x_heads.device, variant)
    T = gather_ids.shape[0]
    kernel = _get_act_quant_kernel()
    grid = (E, -(-T // cfg.block_t))
    kernel[grid](x_heads, expert_offsets, gather_ids, q, scales,
                 K=K, NH=H, NPER=E // H, D=D, BLOCK_T=cfg.block_t,
                 num_warps=4, num_stages=2)
    _host_launches["count"] += 1


@moe_act_quant.register_fake
def _moe_act_quant_fake(x_heads, gather_ids, expert_offsets, q, scales,
                        variant):
    return None


@torch.library.custom_op("magi2::moe_gu_grouped",
                         mutates_args=("hidden", "err", "gate_pre", "up_pre"))
def moe_gu_grouped(q: torch.Tensor, a_scales: torch.Tensor,
                   expert_offsets: torch.Tensor, table: torch.Tensor,
                   rowmap: torch.Tensor, hidden: torch.Tensor,
                   err: torch.Tensor, variant: str,
                   n_staged: int, gate_pre: torch.Tensor | None = None,
                   up_pre: torch.Tensor | None = None) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, K_half = q.shape
    K = K_half * 2
    TT, NE = hidden.shape
    if T != TT or K != 256 or NE != 1280:
        raise ValueError(
            f"magi2 gu: unexpected geometry K={K} N={NE} (kernel pass T4 "
            "implements the preview expert shape only)")
    if table.dtype is not torch.int64 or table.shape[1] != 2:
        raise ValueError("magi2 gu: tier table must be int64 [n,2] device")
    if int(table.shape[0]) != 9 * n_staged:
        raise RuntimeError(
            f"magi2 gu: table entries {int(table.shape[0])} != 9 * staged "
            f"rows {n_staged} -- placement state corrupted, refusing")
    if int(rowmap.numel()) != int(expert_offsets.numel()) - 1:
        raise RuntimeError(
            "magi2 gu: rowmap width != expert count -- refusing")
    E = expert_offsets.numel() - 1
    cfg = get_gu_config(q.device, variant)
    if cfg.block_k % 16 or K % cfg.block_k:
        raise ValueError("magi2 gu: block_k must divide K and align the "
                         "16-element scale group")
    if cfg.block_n % 2 or NE % cfg.block_n:
        raise ValueError("magi2 gu: block_n must divide N in byte pairs")
    write_pre = gate_pre is not None or up_pre is not None
    if write_pre and not (gate_pre is not None and up_pre is not None):
        raise ValueError("magi2 gu: gate_pre and up_pre arrive together or "
                         "not at all -- the swiglu backward needs both")
    if write_pre and (gate_pre.shape != hidden.shape
                      or up_pre.shape != hidden.shape
                      or gate_pre.dtype is not torch.float32):
        raise ValueError("magi2 gu: pre-activation buffers must be fp32 "
                         "[T, NE] matching hidden")
    kernel = _get_gu_kernel()
    grid = (E, NE // cfg.block_n)
    dummy = hidden if not write_pre else gate_pre
    kernel[grid](q, a_scales, expert_offsets, table, rowmap, hidden, err,
                 dummy, dummy,
                 K=K, NE=NE, BLOCK_T=cfg.block_t, BLOCK_N=cfg.block_n,
                 BLOCK_K=cfg.block_k, WRITE_PRE=write_pre,
                 num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    _host_launches["count"] += 1


@moe_gu_grouped.register_fake
def _moe_gu_grouped_fake(q, a_scales, expert_offsets, table, rowmap, hidden,
                        err, variant, n_staged):
    return None


# ---------------------------------------------------------------------------
# grouped down GEMM + deterministic reduction (kernel pass T5): completes the
# kernel arm. Three launches per layer: hidden rows (CSR order) quantize to
# packed e2m1; one grouped dot_scaled over the W_down tier rows multiplies
# each row's already-route_scale-weighted probability and writes it to its
# (token, head, slot) cell; one reduce kernel sums each (token, head)'s six
# slots in fixed slot order (an unordered atomic scatter stays uncarded --
# fwd_deterministic is not negotiable). Slot is recovered deterministically
# from the router's per-head top-k ids: the unique id equal to the expert's
# local index. Accumulation dtype is a named config field (fp32 ships: the
# dtype the suite's gates were built on).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DownCfg:
    block_t: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    accumulate_dtype: str  # named field; "fp32" ships (gate-proven dtype)


_CARD_CONFIGS_SLOTS[((12, 0), "down", "default")] = DownCfg(
    block_t=64, block_n=128, block_k=64, num_warps=4, num_stages=3,
    accumulate_dtype="fp32")
_CARD_CONFIGS_SLOTS[((12, 0), "down", "bkm128")] = DownCfg(
    block_t=64, block_n=128, block_k=128, num_warps=4, num_stages=3,
    accumulate_dtype="fp32")
_CARD_CONFIGS_SLOTS[((12, 0), "down", "bt128")] = DownCfg(
    block_t=128, block_n=128, block_k=64, num_warps=4, num_stages=3,
    accumulate_dtype="fp32")
_CARD_CONFIGS_SLOTS[((12, 0), "down", "bn256")] = DownCfg(
    block_t=64, block_n=256, block_k=64, num_warps=4, num_stages=3,
    accumulate_dtype="fp32")


def get_down_config(device, variant: str = "default") -> DownCfg:
    cap = tuple(torch.cuda.get_device_capability(device))
    cfg = _CARD_CONFIGS_SLOTS.get((cap, "down", variant))
    if cfg is None:
        raise RuntimeError(
            f"magi2: no down dispatch entry for capability {cap} variant "
            f"{variant!r}; sweep candidates are added here, never guessed")
    return cfg


def _get_down_act_quant_kernel():
    key = "down_act_quant"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def down_act_quant_kernel(h_ptr, q_ptr, s_ptr, T,
                              K: tl.constexpr, BLOCK_T: tl.constexpr,
                              TILE: tl.constexpr):
        # K=1280 and K/16=80 are not powers of two: iterate 256-column
        # tiles (TILE/16 = 16 scale groups, a power of two) per program
        pid = tl.program_id(0)
        rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        rmask = rows < T
        rt = tl.arange(0, TILE)
        rg = tl.arange(0, TILE // 16)
        for k0 in range(0, K, TILE):
            h = tl.load(h_ptr + rows[:, None] * K + k0 + rt[None, :],
                        mask=rmask[:, None], other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(tl.reshape(h, (BLOCK_T, TILE // 16, 16))),
                          axis=2)
            q = tl.clamp(amax / 6.0, 1e-12, 448.0)
            sb = q.to(tl.float8e4nv)
            sv = tl.where(sb.to(tl.float32) > 0, sb.to(tl.float32), 1e-12)
            y = tl.reshape(
                tl.reshape(h, (BLOCK_T, TILE // 16, 16)) / sv[:, :, None],
                (BLOCK_T, TILE))
            ay = tl.abs(y)
            code = tl.where(ay <= 0.25, 0,
                   tl.where(ay <= 0.75, 1,
                   tl.where(ay <= 1.25, 2,
                   tl.where(ay <= 1.75, 3,
                   tl.where(ay <= 2.5, 4,
                   tl.where(ay <= 3.5, 5,
                   tl.where(ay <= 5.0, 6, 7)))))))
            code = tl.where(y < 0, code | 8, code).to(tl.uint8)
            lo, hi = tl.split(tl.reshape(code, (BLOCK_T, TILE // 2, 2)))
            tl.store(q_ptr + rows[:, None] * (K // 2)
                     + (k0 // 2 + tl.arange(0, TILE // 2))[None, :],
                     lo | (hi << 4), mask=rmask[:, None])
            tl.store(s_ptr + rows[:, None] * (K // 16)
                     + (k0 // 16 + rg)[None, :],
                     sb.to(tl.uint8, bitcast=True), mask=rmask[:, None])

    _decode_kernel_cache[key] = down_act_quant_kernel
    return down_act_quant_kernel


def _get_down_grouped_kernel():
    key = "down_grouped"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def down_grouped_kernel(
        qh_ptr,         # u8 [T, KH/2] packed hidden (low nibble = even k)
        hs_ptr,         # u8 [T, KH/16] e4m3 hidden block scales
        offs_ptr,       # int64 [HE+1]
        table_ptr,      # i64 [n_staged*9, 2] engine placement
        rowmap_ptr,     # i32 [HE]
        p_ptr,          # fp32 [T] CSR-order route_scale-weighted probs
        gid_ptr,        # int32 [T] token rows
        ti_ptr,         # int64 [NH, S, TOPK] router top-k ids (hse layout)
        slot_out_ptr,   # fp32 [S, NH, TOPK, NOUT] caller scratch
        err_ptr,        # i32 [1]
        rows_out_ptr,   # fp32 [T, NOUT] un-weighted rows (WRITE_ROWS only)
        S,
        KH: tl.constexpr, NPER: tl.constexpr, NH: tl.constexpr,
        TOPK: tl.constexpr, NOUT: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        WRITE_ROWS: tl.constexpr, STORE_SLOT: tl.constexpr,
    ):
        e = tl.program_id(0)
        nb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        trow = tl.load(rowmap_ptr + e)
        if trow < 0:
            return
        base = trow * 9
        d_codes = tl.load(table_ptr + (base + 6) * 2).to(
            tl.pointer_type(tl.uint8))
        d_bs = tl.load(table_ptr + (base + 6) * 2 + 2).to(
            tl.pointer_type(tl.uint8))
        d_sc = tl.load(table_ptr + (base + 6) * 2 + 4).to(
            tl.pointer_type(tl.float32))
        head = e // NPER
        el = e % NPER
        n0 = nb * BLOCK_N
        rn2 = n0 // 2 + tl.arange(0, BLOCK_N // 2)
        rn = n0 + tl.arange(0, BLOCK_N)
        re = tl.arange(0, BLOCK_K // 2) * 2
        ro = re + 1
        rg16 = tl.arange(0, BLOCK_K // 16)
        rkb = tl.arange(0, BLOCK_K // 2)
        rslot = tl.arange(0, 8)
        d_gs = tl.load(d_sc)
        for m0 in range(start, end, BLOCK_T):
            rows = m0 + tl.arange(0, BLOCK_T)
            rmask = rows < end
            acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, KH, BLOCK_K):
                a = tl.load(qh_ptr + rows[:, None] * (KH // 2)
                            + (k0 // 2 + rkb)[None, :],
                            mask=rmask[:, None], other=0)
                a_s = tl.load(hs_ptr + rows[:, None] * (KH // 16)
                              + (k0 // 16 + rg16)[None, :],
                              mask=rmask[:, None], other=0)
                ed = tl.load(d_codes + (k0 + re)[:, None] * (NOUT // 2)
                             + rn2[None, :])
                od = tl.load(d_codes + (k0 + ro)[:, None] * (NOUT // 2)
                             + rn2[None, :])
                wd = tl.interleave(ed >> 4, ed & 15) \
                    | (tl.interleave(od >> 4, od & 15) << 4)
                bd = tl.load(d_bs + rn[:, None]
                             + (k0 // 16 + rg16)[None, :] * NOUT)
                bad = tl.sum(((bd & 0x80) != 0).to(tl.int32)
                             + ((bd & 0x7F) == 0x7F).to(tl.int32))
                tl.atomic_add(err_ptr, bad)
                acc = tl.dot_scaled(
                    a, a_s.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1",
                    wd, bd.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1", acc)
            if WRITE_ROWS:
                # probability-free rows in CSR order: the grad-probability
                # path contracts these against the gathered output grad
                tl.store(rows_out_ptr + rows[:, None] * NOUT + rn[None, :],
                         acc * d_gs, mask=rmask[:, None])
            if STORE_SLOT:
                p = tl.load(p_ptr + rows, mask=rmask, other=0.0)
                out = acc * (d_gs * p)[:, None]
                tok = tl.load(gid_ptr + rows, mask=rmask,
                              other=0).to(tl.int64)
                ids = tl.load(ti_ptr + (head * S + tok)[:, None] * TOPK
                              + rslot[None, :],
                              mask=rmask[:, None] & (rslot[None, :] < TOPK),
                              other=-1)
                hit = ids == el
                slot = tl.sum(tl.where(hit, rslot[None, :], 0), axis=1)
                dup = tl.sum(hit.to(tl.int32), axis=1)
                # router ids must be unique per (token, head): exactly one
                # slot match, or the table is lying about the batch
                # (graded surface)
                tl.atomic_add(err_ptr,
                              tl.sum(tl.where((dup != 1) & rmask, 1, 0)))
                cell = (tok * NH + head)[:, None] * TOPK + slot[:, None]
                tl.store(slot_out_ptr + cell * NOUT + rn[None, :], out,
                         mask=rmask[:, None] & (dup[:, None] == 1))

    _decode_kernel_cache[key] = down_grouped_kernel
    return down_grouped_kernel


def _get_down_reduce_kernel():
    key = "down_reduce"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _, tl = _import_triton()

    @triton.jit
    def down_reduce_kernel(slot_ptr, y_ptr,
                           NH: tl.constexpr, TOPK: tl.constexpr,
                           NOUT: tl.constexpr):
        pid = tl.program_id(0)          # one program per (token, head)
        rn = tl.arange(0, NOUT)
        acc = tl.zeros((NOUT,), dtype=tl.float32)
        for s in range(TOPK):        # fixed slot order: deterministic
            acc += tl.load(slot_ptr + (pid * TOPK + s) * NOUT + rn)
        tl.store(y_ptr + pid * NOUT + rn, acc.to(y_ptr.dtype.element_ty))

    _decode_kernel_cache[key] = down_reduce_kernel
    return down_reduce_kernel


@torch.library.custom_op("magi2::moe_down_act_quant",
                         mutates_args=("q", "scales"))
def moe_down_act_quant(hidden: torch.Tensor, q: torch.Tensor,
                       scales: torch.Tensor, variant: str) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, KH = hidden.shape
    if q.shape != (T, KH // 2) or scales.shape != (T, KH // 16):
        raise ValueError("magi2 down_act_quant: q/scales shape contract "
                         "violated for hidden [T, KH]")
    cfg = get_down_config(hidden.device, variant)
    if KH % cfg.block_k or cfg.block_k % 16:
        raise ValueError("magi2 down_act_quant: block_k must divide KH "
                         "and align the 16-element scale group")
    kernel = _get_down_act_quant_kernel()
    kernel[(-(-T // cfg.block_t),)](hidden, q, scales, T, K=KH,
                                    BLOCK_T=cfg.block_t, TILE=256,
                                    num_warps=4, num_stages=2)
    _host_launches["count"] += 1


@moe_down_act_quant.register_fake
def _moe_down_act_quant_fake(hidden, q, scales, variant):
    return None


@torch.library.custom_op("magi2::moe_down_grouped",
                         mutates_args=("slot_out", "err", "rows_out"))
def moe_down_grouped(qh: torch.Tensor, h_scales: torch.Tensor,
                     expert_offsets: torch.Tensor, table: torch.Tensor,
                     rowmap: torch.Tensor, probs: torch.Tensor,
                     gather_ids: torch.Tensor, topk_indices: torch.Tensor,
                     slot_out: torch.Tensor | None, err: torch.Tensor,
                     variant: str, n_staged: int,
                     rows_out: torch.Tensor | None = None,
                     skip_slot: bool = False) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, KH_half = qh.shape
    KH = KH_half * 2
    if slot_out is None and not skip_slot:
        raise ValueError("magi2 down: slot_out required unless skip_slot")
    if slot_out is None and rows_out is None:
        raise ValueError("magi2 down: nothing to write -- refusing")
    if slot_out is not None:
        S, NH, TOPK, NOUT = slot_out.shape
    else:
        # rows-only mode (T6 backward recompute): the router hse layout
        # carries the addressing dimensions the kernel still needs
        NH, S, TOPK = topk_indices.shape
        NOUT = rows_out.shape[-1]
    if tuple(topk_indices.shape) != (NH, S, TOPK):
        raise ValueError(
            f"magi2 down: topk_indices must be the router hse layout "
            f"[NH, S, TOPK]={tuple(topk_indices.shape)} vs "
            f"[{NH}, {S}, {TOPK}] -- hse/sh orderings are not swappable")
    if KH != 1280 or NOUT != 256:
        raise ValueError(
            f"magi2 down: unexpected geometry KH={KH} NOUT={NOUT} (kernel "
            "pass T5 implements the preview expert shape only)")
    if table.dtype is not torch.int64 or table.shape[1] != 2:
        raise ValueError("magi2 down: tier table must be int64 [n,2] device")
    if int(table.shape[0]) != 9 * n_staged:
        raise RuntimeError(
            f"magi2 down: table entries {int(table.shape[0])} != 9 * staged "
            f"rows {n_staged} -- placement state corrupted, refusing")
    if int(rowmap.numel()) != int(expert_offsets.numel()) - 1:
        raise RuntimeError("magi2 down: rowmap width != expert count")
    if probs.dtype is not torch.float32 or probs.shape != (T,):
        raise ValueError("magi2 down: probs must be fp32 [T] (CSR order)")
    if rows_out is not None and (rows_out.shape != (T, NOUT)
                                 or rows_out.dtype is not torch.float32):
        raise ValueError("magi2 down: rows_out must be fp32 [T, NOUT]")
    cfg = get_down_config(qh.device, variant)
    if NOUT % cfg.block_n:
        raise ValueError("magi2 down: block_n must divide NOUT=256")
    kernel = _get_down_grouped_kernel()
    grid = (int(expert_offsets.numel()) - 1, NOUT // cfg.block_n)
    dummy = slot_out if slot_out is not None else rows_out
    kernel[grid](qh, h_scales, expert_offsets, table, rowmap, probs,
                 gather_ids, topk_indices, dummy, err,
                 rows_out if rows_out is not None else dummy, S,
                 KH=KH, NPER=(int(expert_offsets.numel()) - 1) // NH,
                 NH=NH, TOPK=TOPK, NOUT=NOUT,
                 BLOCK_T=cfg.block_t, BLOCK_N=cfg.block_n,
                 BLOCK_K=cfg.block_k,
                 WRITE_ROWS=rows_out is not None,
                 STORE_SLOT=not skip_slot,
                 num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    _host_launches["count"] += 1


@moe_down_grouped.register_fake
def _moe_down_grouped_fake(qh, h_scales, expert_offsets, table, rowmap,
                           probs, gather_ids, topk_indices, slot_out, err,
                           variant, n_staged, rows_out=None,
                           skip_slot=False):
    return None


@torch.library.custom_op("magi2::moe_down_reduce", mutates_args=("y",))
def moe_down_reduce(slot_out: torch.Tensor, y: torch.Tensor) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    S, NH, TOPK, NOUT = slot_out.shape
    if y.shape != (S, NH, NOUT):
        raise ValueError("magi2 down_reduce: y must be [S, NH, NOUT]")
    if y.dtype is not torch.float32:
        raise ValueError("magi2 down_reduce: reduction dtype fp32 ships "
                         "(the dtype the suite gates were built on)")
    kernel = _get_down_reduce_kernel()
    kernel[(S * NH,)](slot_out, y, NH=NH, TOPK=TOPK, NOUT=NOUT,
                      num_warps=4, num_stages=2)
    _host_launches["count"] += 1


@moe_down_reduce.register_fake
def _moe_down_reduce_fake(slot_out, y):
    return None


# ---------------------------------------------------------------------------
# grouped dgrad kernels (kernel pass T6): dgrad-only backward for LoRA
# training (owner ruling 2026-12-07: frozen packed experts, no wgrad). The
# tier's block scales run along the FORWARD contraction, so a gradient
# contracted along the forward's free dimension cannot receive them as
# dot_scaled contraction scales; the kernels instead decode the packed
# nibbles in registers, fold (e4m3 block scale x fp32 global scale), and
# REQUANTIZE along the new contraction (TransformerEngine's nvfp4 backward
# method). Same e2m1/e4m3 vocabulary as the forward -- no new dtype, no
# dequantized operand ever leaves the registers, and nothing survives the
# call. Requant error touches gradients only; the suite RECORDS the
# loop-vs-kernel grad diff (cross-arm bar), the campaign judges training.
# ---------------------------------------------------------------------------


def _e2m1_encode(y):
    ay = tl.abs(y)
    code = tl.where(ay <= 0.25, 0,
           tl.where(ay <= 0.75, 1,
           tl.where(ay <= 1.25, 2,
           tl.where(ay <= 1.75, 3,
           tl.where(ay <= 2.5, 4,
           tl.where(ay <= 3.5, 5,
           tl.where(ay <= 5.0, 6, 7)))))))
    return tl.where(y < 0, code | 8, code).to(tl.uint8)


def _e2m1_decode_nib(b):
    # tier byte [row, j]: high nibble = even column, low = odd column
    hi = (b >> 4) & 15
    lo = b & 15
    mh = tl.where(hi < 8, hi, hi - 8)
    vh = tl.where(mh == 0, 0.0, tl.where(mh == 1, 0.5, tl.where(
        mh == 2, 1.0, tl.where(mh == 3, 1.5, tl.where(
            mh == 4, 2.0, tl.where(mh == 5, 3.0, tl.where(
                mh == 6, 4.0, 6.0)))))))
    vh = tl.where(hi >= 8, -vh, vh)
    ml = tl.where(lo < 8, lo, lo - 8)
    vl = tl.where(ml == 0, 0.0, tl.where(ml == 1, 0.5, tl.where(
        ml == 2, 1.0, tl.where(ml == 3, 1.5, tl.where(
            ml == 4, 2.0, tl.where(ml == 5, 3.0, tl.where(
                ml == 6, 4.0, 6.0)))))))
    vl = tl.where(lo >= 8, -vl, vl)
    return tl.interleave(vh, vl)


def _dgrad_rhs(codes_ptr, bs_ptr, gs, rk, c0,
               W: tl.constexpr, BLOCK_R: tl.constexpr,
               BLOCK_K: tl.constexpr):
    # one weight tile decoded, scaled, and requantized along the new
    # contraction: returns dot_scaled rhs bytes [BLOCK_K/2, BLOCK_R]
    # (low nibble = even contraction), e4m3 scales [BLOCK_R, BLOCK_K/16],
    # and the poisoned-bscale count for the err channel
    rkb = tl.arange(0, BLOCK_K // 2)
    db = tl.load(codes_ptr + rk[:, None] * (W // 2)
                 + (c0 // 2 + rkb)[None, :])
    vals = _e2m1_decode_nib(db)
    bb = tl.load(bs_ptr + (rk[:, None] // 16) * W
                 + (c0 + tl.arange(0, BLOCK_K))[None, :])
    bad = tl.sum(((bb & 0x80) != 0).to(tl.int32)
                 + ((bb & 0x7F) == 0x7F).to(tl.int32))
    bs = bb.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    vw = vals * bs * gs
    am = tl.max(tl.abs(tl.reshape(vw, (BLOCK_R, BLOCK_K // 16, 16))),
                axis=2)
    q = tl.clamp(am / 6.0, 1e-12, 448.0)
    sb = q.to(tl.float8e4nv)
    sv = tl.where(sb.to(tl.float32) > 0, sb.to(tl.float32), 1e-12)
    y = tl.reshape(tl.reshape(vw, (BLOCK_R, BLOCK_K // 16, 16))
                   / sv[:, :, None], (BLOCK_R, BLOCK_K))
    pk = _e2m1_encode(y)
    lo, hi = tl.split(tl.reshape(pk, (BLOCK_R, BLOCK_K // 2, 2)))
    return tl.trans(lo | (hi << 4)), sb, bad


_dgrad_helpers_ready = False


def _ensure_dgrad_helpers():
    """The shared dgrad helpers are plain defs until triton is imported:
    module-level @triton.jit would decorate with the deferred None binding
    (see _import_triton). Idempotent."""
    global _dgrad_helpers_ready
    if _dgrad_helpers_ready:
        return
    _, _tl = _import_triton()
    g = globals()
    g["_e2m1_encode"] = triton.jit(g["_e2m1_encode"])
    g["_e2m1_decode_nib"] = triton.jit(g["_e2m1_decode_nib"])
    g["_dgrad_rhs"] = triton.jit(g["_dgrad_rhs"])
    _dgrad_helpers_ready = True


def _get_down_dgrad_kernel():
    key = "down_dgrad"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _ensure_dgrad_helpers()
    _, tl = _import_triton()

    @triton.jit
    def down_dgrad_kernel(
        gq_ptr,         # u8 [T, NOUT/2] packed quantized grad rows (d pairs)
        gs_ptr,         # u8 [T, NOUT/16] e4m3 grad block scales
        offs_ptr,       # int64 [HE+1]
        table_ptr,      # i64 [n_staged*9, 2]
        rowmap_ptr,     # i32 [HE]
        out_ptr,        # fp32 [T, KH] grad_hidden
        err_ptr,        # i32 [1]
        KH: tl.constexpr, NOUT: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        rb = tl.program_id(1)              # tile of the free dim (tier rows)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        trow = tl.load(rowmap_ptr + e)
        if trow < 0:
            return
        base = (trow * 9 + 6) * 2          # W_down codes/bscale/scale
        d_codes = tl.load(table_ptr + base).to(tl.pointer_type(tl.uint8))
        d_bs = tl.load(table_ptr + base + 2).to(tl.pointer_type(tl.uint8))
        d_sc = tl.load(table_ptr + base + 4).to(tl.pointer_type(tl.float32))
        re = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        rkb = tl.arange(0, BLOCK_K // 2)
        rg16 = tl.arange(0, BLOCK_K // 16)
        d_gs = tl.load(d_sc)
        for m0 in range(start, end, BLOCK_T):
            rows = m0 + tl.arange(0, BLOCK_T)
            rmask = rows < end
            acc = tl.zeros((BLOCK_T, BLOCK_R), dtype=tl.float32)
            for c0 in range(0, NOUT, BLOCK_K):
                rhs, sb, bad = _dgrad_rhs(d_codes, d_bs, d_gs, re, c0,
                                          W=NOUT, BLOCK_R=BLOCK_R,
                                          BLOCK_K=BLOCK_K)
                tl.atomic_add(err_ptr, bad)
                a = tl.load(gq_ptr + rows[:, None] * (NOUT // 2)
                            + (c0 // 2 + rkb)[None, :],
                            mask=rmask[:, None], other=0)
                a_s = tl.load(gs_ptr + rows[:, None] * (NOUT // 16)
                              + (c0 // 16 + rg16)[None, :],
                              mask=rmask[:, None], other=0)
                acc = tl.dot_scaled(
                    a, a_s.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1",
                    rhs, sb.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1", acc)
            tl.store(out_ptr + rows[:, None] * KH + re[None, :], acc,
                     mask=rmask[:, None])

    _decode_kernel_cache[key] = down_dgrad_kernel
    return down_dgrad_kernel


def _get_gu_dgrad_kernel():
    key = "gu_dgrad"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _ensure_dgrad_helpers()
    _, tl = _import_triton()

    @triton.jit
    def gu_dgrad_kernel(
        gq1_ptr,        # u8 [T, NE/2] packed quantized grad_gate rows
        gs1_ptr,        # u8 [T, NE/16] e4m3 scales
        gq2_ptr,        # u8 [T, NE/2] packed quantized grad_up rows
        gs2_ptr,        # u8 [T, NE/16] e4m3 scales
        offs_ptr,       # int64 [HE+1]
        table_ptr,      # i64 [n_staged*9, 2]
        rowmap_ptr,     # i32 [HE]
        gid_ptr,        # int32 [T] token rows
        ti_ptr,         # int64 [NH, S, TOPK] router top-k ids (hse layout)
        slot_ptr,       # fp32 [S, NH, TOPK, KD] caller scratch
        err_ptr,        # i32 [1]
        S,
        NE: tl.constexpr, KD: tl.constexpr, NPER: tl.constexpr,
        NH: tl.constexpr, TOPK: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        rb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        trow = tl.load(rowmap_ptr + e)
        if trow < 0:
            return
        base = trow * 9 * 2
        g_codes = tl.load(table_ptr + base).to(tl.pointer_type(tl.uint8))
        g_bs = tl.load(table_ptr + base + 2).to(tl.pointer_type(tl.uint8))
        g_sc = tl.load(table_ptr + base + 4).to(tl.pointer_type(tl.float32))
        u_codes = tl.load(table_ptr + (trow * 9 + 3) * 2).to(
            tl.pointer_type(tl.uint8))
        u_bs = tl.load(table_ptr + (trow * 9 + 3) * 2 + 2).to(
            tl.pointer_type(tl.uint8))
        u_sc = tl.load(table_ptr + (trow * 9 + 3) * 2 + 4).to(
            tl.pointer_type(tl.float32))
        head = e // NPER
        el = e % NPER
        rk = rb * BLOCK_R + tl.arange(0, BLOCK_R)   # free dim (tier rows)
        rkb = tl.arange(0, BLOCK_K // 2)
        rg16 = tl.arange(0, BLOCK_K // 16)
        rslot = tl.arange(0, 8)
        g_gs = tl.load(g_sc)
        u_gs = tl.load(u_sc)
        for m0 in range(start, end, BLOCK_T):
            rows = m0 + tl.arange(0, BLOCK_T)
            rmask = rows < end
            acc = tl.zeros((BLOCK_T, BLOCK_R), dtype=tl.float32)
            for c0 in range(0, NE, BLOCK_K):
                rhs_g, sb_g, bad_g = _dgrad_rhs(g_codes, g_bs, g_gs, rk, c0,
                                                W=NE, BLOCK_R=BLOCK_R,
                                                BLOCK_K=BLOCK_K)
                rhs_u, sb_u, bad_u = _dgrad_rhs(u_codes, u_bs, u_gs, rk, c0,
                                                W=NE, BLOCK_R=BLOCK_R,
                                                BLOCK_K=BLOCK_K)
                tl.atomic_add(err_ptr, bad_g + bad_u)
                a1 = tl.load(gq1_ptr + rows[:, None] * (NE // 2)
                             + (c0 // 2 + rkb)[None, :],
                             mask=rmask[:, None], other=0)
                s1 = tl.load(gs1_ptr + rows[:, None] * (NE // 16)
                             + (c0 // 16 + rg16)[None, :],
                             mask=rmask[:, None], other=0)
                acc = tl.dot_scaled(
                    a1, s1.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1",
                    rhs_g, sb_g.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1", acc)
                a2 = tl.load(gq2_ptr + rows[:, None] * (NE // 2)
                             + (c0 // 2 + rkb)[None, :],
                             mask=rmask[:, None], other=0)
                s2 = tl.load(gs2_ptr + rows[:, None] * (NE // 16)
                             + (c0 // 16 + rg16)[None, :],
                             mask=rmask[:, None], other=0)
                acc = tl.dot_scaled(
                    a2, s2.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1",
                    rhs_u, sb_u.to(tl.uint8, bitcast=True).to(
                        tl.float8e4nv, bitcast=True), "e2m1", acc)
            tok = tl.load(gid_ptr + rows, mask=rmask, other=0).to(tl.int64)
            ids = tl.load(ti_ptr + (head * S + tok)[:, None] * TOPK
                          + rslot[None, :],
                          mask=rmask[:, None] & (rslot[None, :] < TOPK),
                          other=-1)
            hit = ids == el
            slot = tl.sum(tl.where(hit, rslot[None, :], 0), axis=1)
            dup = tl.sum(hit.to(tl.int32), axis=1)
            tl.atomic_add(err_ptr, tl.sum(tl.where((dup != 1) & rmask,
                                                   1, 0)))
            cell = (tok * NH + head)[:, None] * TOPK + slot[:, None]
            tl.store(slot_ptr + cell * KD + rk[None, :], acc,
                     mask=rmask[:, None] & (dup[:, None] == 1))

    _decode_kernel_cache[key] = gu_dgrad_kernel
    return gu_dgrad_kernel


@torch.library.custom_op("magi2::moe_down_dgrad", mutates_args=("out", "err"))
def moe_down_dgrad(gq: torch.Tensor, g_scales: torch.Tensor,
                   expert_offsets: torch.Tensor, table: torch.Tensor,
                   rowmap: torch.Tensor, out: torch.Tensor,
                   err: torch.Tensor, variant: str,
                   n_staged: int) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, d_half = gq.shape
    NOUT = d_half * 2
    TT, KH = out.shape
    if T != TT or NOUT != 256 or KH != 1280:
        raise ValueError(
            f"magi2 down_dgrad: unexpected geometry contraction={NOUT} "
            "free=KH (kernel pass T6 implements the preview expert shape "
            "only)")
    if g_scales.shape != (T, NOUT // 16) or out.dtype is not torch.float32:
        raise ValueError("magi2 down_dgrad: g_scales [T, NOUT/16] u8 and "
                         "fp32 grad_out [T, KH] contract violated")
    if table.dtype is not torch.int64 or table.shape[1] != 2:
        raise ValueError("magi2 down_dgrad: tier table must be int64 [n,2]")
    if int(table.shape[0]) != 9 * n_staged:
        raise RuntimeError(
            f"magi2 down_dgrad: table entries {int(table.shape[0])} != 9 * "
            f"staged rows {n_staged} -- placement state corrupted, refusing")
    if int(rowmap.numel()) != int(expert_offsets.numel()) - 1:
        raise RuntimeError("magi2 down_dgrad: rowmap width != expert count")
    cfg = get_down_config(gq.device, variant)
    if cfg.block_k % 16 or NOUT % cfg.block_k:
        raise ValueError("magi2 down_dgrad: block_k must divide the 256-wide "
                         "contraction and align the 16-element scale group")
    if cfg.block_n % 16 or KH % cfg.block_n:
        raise ValueError("magi2 down_dgrad: block_n must tile the free dim "
                         "(tier rows) in scale-group units")
    kernel = _get_down_dgrad_kernel()
    grid = (int(expert_offsets.numel()) - 1, KH // cfg.block_n)
    kernel[grid](gq, g_scales, expert_offsets, table, rowmap, out, err,
                 KH=KH, NOUT=NOUT, BLOCK_T=cfg.block_t, BLOCK_R=cfg.block_n,
                 BLOCK_K=cfg.block_k,
                 num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    _host_launches["count"] += 1


@moe_down_dgrad.register_fake
def _moe_down_dgrad_fake(gq, g_scales, expert_offsets, table, rowmap, out,
                         err, variant, n_staged):
    return None


@torch.library.custom_op("magi2::moe_gu_dgrad", mutates_args=("slot_gx", "err"))
def moe_gu_dgrad(gq1: torch.Tensor, gs1: torch.Tensor,
                 gq2: torch.Tensor, gs2: torch.Tensor,
                 expert_offsets: torch.Tensor, table: torch.Tensor,
                 rowmap: torch.Tensor, gather_ids: torch.Tensor,
                 topk_indices: torch.Tensor, slot_gx: torch.Tensor,
                 err: torch.Tensor, variant: str,
                 n_staged: int) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, ne_half = gq1.shape
    NE = ne_half * 2
    S, NH, TOPK, KD = slot_gx.shape
    if NE != 1280 or KD != 256:
        raise ValueError(
            f"magi2 gu_dgrad: unexpected geometry contraction={NE} free=KD"
            f"={KD} (kernel pass T6 implements the preview expert shape "
            "only)")
    if tuple(topk_indices.shape) != (NH, S, TOPK):
        raise ValueError(
            f"magi2 gu_dgrad: topk_indices must be the router hse layout "
            f"[NH, S, TOPK]={tuple(topk_indices.shape)} vs "
            f"[{NH}, {S}, {TOPK}]")
    if (gs1.shape != (T, NE // 16) or gq2.shape != gq1.shape
            or gs2.shape != gs1.shape):
        raise ValueError("magi2 gu_dgrad: grad operand shape contract "
                         "violated")
    if gather_ids.dtype is not torch.int32:
        raise ValueError("magi2 gu_dgrad: int32 gather ids contract violated")
    if table.dtype is not torch.int64 or table.shape[1] != 2:
        raise ValueError("magi2 gu_dgrad: tier table must be int64 [n,2]")
    if int(table.shape[0]) != 9 * n_staged:
        raise RuntimeError(
            f"magi2 gu_dgrad: table entries {int(table.shape[0])} != 9 * "
            f"staged rows {n_staged} -- placement state corrupted, refusing")
    if int(rowmap.numel()) != int(expert_offsets.numel()) - 1:
        raise RuntimeError("magi2 gu_dgrad: rowmap width != expert count")
    cfg = get_gu_config(gq1.device, variant)
    if cfg.block_k % 16 or NE % cfg.block_k:
        raise ValueError("magi2 gu_dgrad: block_k must divide the "
                         "1280-wide contraction")
    if cfg.block_n % 16 or KD % cfg.block_n:
        raise ValueError("magi2 gu_dgrad: block_n must tile the free dim")
    kernel = _get_gu_dgrad_kernel()
    grid = (int(expert_offsets.numel()) - 1, KD // cfg.block_n)
    kernel[grid](gq1, gs1, gq2, gs2, expert_offsets, table, rowmap,
                 gather_ids, topk_indices, slot_gx, err, S,
                 NE=NE, KD=KD, NPER=(int(expert_offsets.numel()) - 1) // NH,
                 NH=NH, TOPK=TOPK,
                 BLOCK_T=cfg.block_t, BLOCK_R=cfg.block_n,
                 BLOCK_K=cfg.block_k,
                 num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    _host_launches["count"] += 1


@moe_gu_dgrad.register_fake
def _moe_gu_dgrad_fake(gq1, gs1, gq2, gs2, expert_offsets, table, rowmap,
                       gather_ids, topk_indices, slot_gx, err, variant,
                       n_staged):
    return None


# ---------------------------------------------------------------------------
# fused swiglu backward + grad quant (kernel pass T6): the eager chain of
# fp32 [T, 1280] temporaries (grad_h x pre-activation intermediates x2
# branches, then two quant passes) held ~10 GB of live fp32 per step and
# pushed the graded step from the loop's 18.7 GiB to 28.9 GiB on the 32 GB
# desktop. One tile-loop kernel reads grad_hidden and the recomputed
# pre-activations and writes both quantized gradient operands directly --
# same elementwise math, same e2m1/e4m3 grid as down_act_quant, nothing
# wide ever materializes.
# ---------------------------------------------------------------------------


def _get_swiglu_bwd_kernel():
    key = "swiglu_bwd_quant"
    k = _decode_kernel_cache.get(key)
    if k is not None:
        return k
    _ensure_dgrad_helpers()
    _, tl = _import_triton()

    @triton.jit
    def swiglu_bwd_quant_kernel(gh_ptr, gate_ptr, up_ptr,
                                q1_ptr, s1_ptr, q2_ptr, s2_ptr, T,
                                K: tl.constexpr, BLOCK_T: tl.constexpr,
                                TILE: tl.constexpr):
        # K = d_expert = 1280; 256-column tiles (16 scale groups each)
        pid = tl.program_id(0)
        rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        rmask = rows < T
        rt = tl.arange(0, TILE)
        rg = tl.arange(0, TILE // 16)
        for k0 in range(0, K, TILE):
            off = rows[:, None] * K + k0 + rt[None, :]
            gh = tl.load(gh_ptr + off, mask=rmask[:, None],
                         other=0.0).to(tl.float32)
            gate = tl.load(gate_ptr + off, mask=rmask[:, None],
                           other=0.0)
            up = tl.load(up_ptr + off, mask=rmask[:, None], other=0.0)
            gc = tl.minimum(gate, 7.0)
            uc = tl.clamp(up, -7.0, 7.0)
            sig = tl.sigmoid(1.702 * gc)
            d_gate = (gh * (uc + 1.0) * sig
                      * (1.0 + 1.702 * gc * (1.0 - sig))
                      * (gate <= 7.0))
            d_up = gh * gc * sig * ((up >= -7.0) & (up <= 7.0))
            for two in tl.static_range(2):
                y0 = d_gate if two == 0 else d_up
                qp = q1_ptr if two == 0 else q2_ptr
                sp = s1_ptr if two == 0 else s2_ptr
                am = tl.max(tl.abs(tl.reshape(y0, (BLOCK_T, TILE // 16,
                                                   16))), axis=2)
                qv = tl.clamp(am / 6.0, 1e-12, 448.0)
                sb = qv.to(tl.float8e4nv)
                sv = tl.where(sb.to(tl.float32) > 0, sb.to(tl.float32),
                              1e-12)
                y = tl.reshape(tl.reshape(y0, (BLOCK_T, TILE // 16, 16))
                               / sv[:, :, None], (BLOCK_T, TILE))
                pk = _e2m1_encode(y)
                lo, hi = tl.split(tl.reshape(pk, (BLOCK_T, TILE // 2, 2)))
                tl.store(qp + rows[:, None] * (K // 2)
                         + (k0 // 2 + tl.arange(0, TILE // 2))[None, :],
                         lo | (hi << 4), mask=rmask[:, None])
                tl.store(sp + rows[:, None] * (K // 16)
                         + (k0 // 16 + rg)[None, :],
                         sb.to(tl.uint8, bitcast=True), mask=rmask[:, None])

    _decode_kernel_cache[key] = swiglu_bwd_quant_kernel
    return swiglu_bwd_quant_kernel


@torch.library.custom_op("magi2::moe_swiglu_bwd_quant",
                         mutates_args=("q_gate", "s_gate", "q_up", "s_up"))
def moe_swiglu_bwd_quant(grad_h: torch.Tensor, gate_pre: torch.Tensor,
                         up_pre: torch.Tensor, q_gate: torch.Tensor,
                         s_gate: torch.Tensor, q_up: torch.Tensor,
                         s_up: torch.Tensor, variant: str) -> None:
    if not _triton_available():
        raise RuntimeError("magi2: triton unavailable, expert kernel arms refuse")
    T, K = grad_h.shape
    if K != 1280:
        raise ValueError(
            f"magi2 swiglu_bwd_quant: d_expert 1280 expected, got {K}")
    if (gate_pre.shape != grad_h.shape or up_pre.shape != grad_h.shape
            or q_gate.shape != (T, K // 2) or s_gate.shape != (T, K // 16)
            or q_up.shape != q_gate.shape or s_up.shape != s_gate.shape):
        raise ValueError("magi2 swiglu_bwd_quant: operand shape contract "
                         "violated (fp32 [T,K] sources, packed [T,K/2]/"
                         "[T,K/16] outputs)")
    cfg = get_down_config(grad_h.device, variant)
    kernel = _get_swiglu_bwd_kernel()
    kernel[(-(-T // cfg.block_t),)](grad_h, gate_pre, up_pre,
                                    q_gate, s_gate, q_up, s_up, T,
                                    K=K, BLOCK_T=cfg.block_t, TILE=256,
                                    num_warps=4, num_stages=2)
    _host_launches["count"] += 1


@moe_swiglu_bwd_quant.register_fake
def _moe_swiglu_bwd_quant_fake(grad_h, gate_pre, up_pre, q_gate, s_gate,
                               q_up, s_up, variant):
    return None
