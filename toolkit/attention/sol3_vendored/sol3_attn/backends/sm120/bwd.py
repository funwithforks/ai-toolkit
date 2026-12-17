"""Backward kernels for the SM120 sol3 walk (exact + representative + covariance).

The forward is a softmax over a virtual token set: exact tokens (walk
bitmaps) plus, per non-full key block j, remaining_j virtual tokens at
score q.kc_j*SCALE + log2(remaining) with value vm_j; the covariance arm
adds gamma*D^-0.5*q@C after normalization. The route (flags/bits/kc/vm
and the selection statistics) is treated as a constant, per the package
contract; kc/vm are block means so their gradients scatter to member
tokens divided by the block's live count, matching pool_qkv.

Numerics mirror the forward where the softmax is involved: log2-domain
scores, SCALE with the log2(e) factor, dot operands rounded to bf16
like the forward, probabilities taken from the saved LSE (no running
max/sum is tracked). Masked loads of q/dO/lse/delta at prefix and
out-of-range rows return zeros, which makes every accumulation
self-zeroing there: the prefix query rows are handled by the dense SDPA
branch outside the autograd Function.

Grids mirror packed_attention_walk: (n, b*h).
"""
import math
import os
import torch
import triton
import triton.language as tl

from . import fused_attention as compact


@triton.jit
def _dq_flush(q, dO_t, lse, delta, K, V, ids, valid, dq, b, h, bh,
              T: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
              KST: tl.constexpr, VST: tl.constexpr, rowok):
    # dq contribution of one BK-wide exact chunk: mirrors the forward
    # _exact_flush chunk (same gather, same score form), replacing the
    # online-softmax update with the ds machinery.
    ds = tl.arange(0, D)
    kbase = (b * T + ids[:, None]).to(tl.int64) * KST + h * D
    vbase = (b * T + ids[:, None]).to(tl.int64) * VST + h * D
    k = tl.load(K + kbase + ds[None, :], valid[:, None], 0.)
    v = tl.load(V + vbase + ds[None, :], valid[:, None], 0.)
    score = tl.dot(q, tl.trans(k)) * SCALE
    score = tl.where(valid[None, :] & rowok[:, None], score, -float('inf'))
    p = tl.exp2(score - lse[:, None])
    dp = tl.dot(dO_t, tl.trans(v))
    dS = p * (dp - delta[:, None])
    # softmax gradient in the exp2 domain: d/ds2 = ln2 * d/ds, and
    # ds2/dq = k * SCALE, so the constant is ln2 * SCALE = d^-0.5.
    dq += tl.dot(dS.to(tl.bfloat16), k) * (SCALE * 0.6931471805599453)
    return dq


@triton.jit
def dq_walk(Q, dO, O_SM, K, V, KC, VM, F, BITS, LSE, DELTA, DQ, COV,
            IDS, COUNT, IDST,
            T: tl.constexpr, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
            PREFIX: tl.constexpr, SCALE: tl.constexpr,
            BK: tl.constexpr = 64, BQ: tl.constexpr = 64,
            GAMMA: tl.constexpr = 0.,
            QST: tl.constexpr = 0, KST: tl.constexpr = 0, VST: tl.constexpr = 0,
            DST: tl.constexpr = 0):
    # dL/dq for every row (prefix rows attend densely, video rows
    # through the sparse arms - the forward's split, mirrored); also
    # writes DELTA = rowsum(dO*O_SM) for the dkdv pass (launched first
    # on the same stream), O_SM being the softmax-only output: the arm
    # must not enter the delta.
    qtile, bh = tl.program_id(0), tl.program_id(1)
    qi = qtile // (64 // BQ)
    b, h = bh // H, bh % H
    rows = qtile * BQ + tl.arange(0, BQ)
    in_rows = rows < T
    ds = tl.arange(0, D)
    q = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :],
                in_rows[:, None], 0)
    dO_t = tl.load(dO + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                   in_rows[:, None], 0)
    o = tl.load(O_SM + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                in_rows[:, None], 0).to(tl.float32)
    delta = tl.sum(dO_t.to(tl.float32) * o, 1)
    tl.store(DELTA + (b * T + rows).to(tl.int64) * H + h, delta, in_rows)
    lse = tl.load(LSE + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)

    dq = tl.zeros((BQ, D), tl.float32)
    vmask = rows >= PREFIX
    if (qtile + 1) * BQ > PREFIX:
      # representative gradients (video rows): same score form as the
      # forward rep pass
      for start in range(0, N, 64):
          js = start + tl.arange(0, 64)
          f = tl.load(F + (bh * N + qi) * N + js, js < N, -1)
          length = tl.minimum(64, tl.maximum(T - js * 64, 0))
          remaining = tl.where(f == -1, 0, length - tl.maximum(f, 0))
          kc = tl.load(KC + (bh * N + js[:, None]) * D + ds[None, :], (js < N)[:, None], 0)
          vm = tl.load(VM + (bh * N + js[:, None]) * D + ds[None, :], (js < N)[:, None], 0)
          score = tl.dot(q, tl.trans(kc)) * SCALE + tl.log2(tl.maximum(remaining, 1).to(tl.float32))[None, :]
          score = tl.where(((js < N) & (remaining > 0))[None, :] & vmask[:, None],
                           score, -float('inf'))
          p = tl.exp2(score - lse[:, None])
          dp = tl.dot(dO_t, tl.trans(vm))
          dS = p * (dp - delta[:, None])
          dq += tl.dot(dS.to(tl.bfloat16), kc) * (SCALE * 0.6931471805599453)
    idx = tl.arange(0, BK)
    if (qtile + 1) * BQ > PREFIX:
      # exact gradients over the ids selection (video rows): the rows
      # read here are the same index the forward consumed
      # (re-prepared from the saved flags/bits), so every chunk's
      # gather and score form matches a forward chunk exactly.
      total = tl.load(COUNT + bh * N + qi)
      for start in range(0, total, BK):
          pos = start + idx
          ids = tl.load(IDS + (bh * N + qi).to(tl.int64) * IDST + pos,
                        pos < total, 0)
          dq = _dq_flush(q, dO_t, lse, delta, K, V, ids, pos < total, dq,
                         b, h, bh, T, D, SCALE, KST, VST, vmask)
    if qtile * BQ < PREFIX:
        # prefix rows: dense gradient against every token
        pmask = rows < PREFIX
        for start in range(0, T, BK):
            pos = start + idx
            dq = _dq_flush(q, dO_t, lse, delta, K, V, pos, pos < T, dq,
                           b, h, bh, T, D, SCALE, KST, VST, pmask)
    if GAMMA != 0.:
        cd = tl.arange(0, D)
        cov = tl.load(COV + bh * D * D + ds[:, None] * D + cd[None, :])
        dq += tl.dot(dO_t, tl.trans(cov)) * (D ** -.5) * GAMMA * vmask[:, None]
    tl.store(DQ + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
             dq, (rows < T)[:, None])  # prefix rows accumulate as zeros


@triton.jit
def dkdv_keyblock(Q, dO, K, V, F, BITS, LSE, DELTA, DK, DV, DC,
                  T: tl.constexpr, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                  PREFIX: tl.constexpr, SINK_BLOCKS: tl.constexpr, SCALE: tl.constexpr,
                  BQ: tl.constexpr = 64, GAMMA: tl.constexpr = 0.,
                  QST: tl.constexpr = 0, KST: tl.constexpr = 0, VST: tl.constexpr = 0,
                  DST: tl.constexpr = 0):
    # dL/dk, dL/dv for one key block: the exact-token contributions,
    # iterating query blocks with the route flag checked BEFORE the
    # q/dO tile loads. The representative gradients moved to dkdv_rep
    # (dot-tiled); this kernel initializes dk/dv, that one adds.
    j, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    toks = j * 64 + tl.arange(0, 64)
    live = toks < T
    ds = tl.arange(0, D)
    kbase = (b * T + toks[:, None]).to(tl.int64) * KST + h * D
    vbase = (b * T + toks[:, None]).to(tl.int64) * VST + h * D
    k_t = tl.load(K + kbase + ds[None, :], live[:, None], 0.)
    v_t = tl.load(V + vbase + ds[None, :], live[:, None], 0.)
    length = tl.minimum(64, tl.maximum(T - j * 64, 0))
    n_live = length.to(tl.float32)

    dk = tl.zeros((64, D), tl.float32)
    dv = tl.zeros((64, D), tl.float32)

    for qi in range(0, N):
        rows = qi * 64 + tl.arange(0, 64)
        in_rows = rows < T
        if qi * 64 < PREFIX:
            # prefix query rows attend this key block densely
            q_t = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :],
                          in_rows[:, None], 0)
            dO_t = tl.load(dO + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                           in_rows[:, None], 0)
            lse = tl.load(LSE + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
            delta = tl.load(DELTA + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
            # transposed formulation (flash-attention bwd convention):
            # the score tile is kept key-major so every accumulating dot
            # consumes loaded operands only - no computed-tile transposes
            # (each of those costs a shared-memory round-trip).
            score_t = tl.dot(k_t, tl.trans(q_t)) * SCALE
            score_t = tl.where(live[:, None] & (rows < PREFIX)[None, :],
                               score_t, -float('inf'))
            p_t = tl.exp2(score_t - lse[None, :])
            dp_t = tl.dot(v_t, tl.trans(dO_t))
            dS_t = p_t * (dp_t - delta[None, :])
            dv += tl.dot(p_t.to(tl.bfloat16), dO_t)
            dk += tl.dot(dS_t.to(tl.bfloat16), q_t) * (SCALE * 0.6931471805599453)
        if (qi + 1) * 64 > PREFIX:
            f = tl.load(F + (bh * N + qi) * N + j)
            # exact contribution for video rows (-1 = whole block;
            # >0 = bits-selected)
            if f != 0:
                if f == -1:
                    sel = live
                elif f > 0:
                    bits_word = tl.load(BITS + (bh * N + qi) * N + j)
                    ts = tl.arange(0, 64)
                    sel = (((bits_word >> ts.to(tl.uint64)) & 1) != 0) & live
                else:
                    sel = tl.zeros((64,), tl.int1)
                if tl.sum(sel.to(tl.int32), 0) > 0:
                    q_t = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :],
                                  in_rows[:, None], 0)
                    dO_t = tl.load(dO + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                                   in_rows[:, None], 0)
                    lse = tl.load(LSE + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
                    delta = tl.load(DELTA + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
                    score_t = tl.dot(k_t, tl.trans(q_t)) * SCALE
                    score_t = tl.where(sel[:, None] & (rows >= PREFIX)[None, :],
                                       score_t, -float('inf'))
                    p_t = tl.exp2(score_t - lse[None, :])
                    dp_t = tl.dot(v_t, tl.trans(dO_t))
                    dS_t = p_t * (dp_t - delta[None, :])
                    dv += tl.dot(p_t.to(tl.bfloat16), dO_t)
                    dk += tl.dot(dS_t.to(tl.bfloat16), q_t) * (SCALE * 0.6931471805599453)

    if GAMMA != 0.:
        # C = (1/T) sum_{j>=sink} (k_j - kbar_j)^T v_j (fp32 partials,
        # bf16 result); dL/dv_t = (k_t-kbar_j)@dC/T, dL/dk_t = (dC@v_t -
        # dC@vbar_j)/T. Blocks below the sink contribute nothing to C and
        # therefore receive no covariance gradient. The covariance kernel
        # centers over the live rows of each block, so recompute those
        # means from the loaded tiles.
        if j >= SINK_BLOCKS:
            cd = tl.arange(0, D)
            dC = tl.load(DC + bh * D * D + ds[:, None] * D + cd[None, :])
            km = tl.sum(k_t.to(tl.float32), 0) / n_live
            vm_live = tl.sum(v_t.to(tl.float32), 0) / n_live
            khat = (k_t.to(tl.float32) - km[None, :]).to(tl.bfloat16)
            # dC carries the gamma*D^-0.5 factor from cov_grad_partials and
            # arrives bf16 (a full fp32 (128,128) tile exceeds the 99 KB
            # SM120 shared-memory budget alongside the other tiles).
            dv += tl.dot(khat, dC).to(tl.float32) / T
            dk += (tl.dot(v_t, tl.trans(dC)).to(tl.float32)
                   - tl.sum(dC.to(tl.float32) * vm_live[None, :], 1)[None, :]) / T
    tl.store(DK + (b * T + toks[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
             dk, live[:, None])
    tl.store(DV + (b * T + toks[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
             dv, live[:, None])


@triton.jit
def dkdv_rep(Q, dO, KC, VM, F, LSE, DELTA, DK, DV,
             T: tl.constexpr, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
             PREFIX: tl.constexpr, SCALE: tl.constexpr,
             NJT: tl.constexpr = 64,
             QST: tl.constexpr = 0, DST: tl.constexpr = 0):
    # Representative gradients, dot-tiled: the rep arm is dense in
    # (query block, key block) pairs, so it runs as 64-key-block tiles
    # (four dots per query-block iteration) instead of per-pair scalar
    # vector math. dkc/dvm accumulate per key block and scatter to the
    # member tokens divided by the live count, matching pool_qkv, on
    # top of the dk/dv the exact kernel wrote (same stream, ordered).
    jt, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    js = jt * NJT + tl.arange(0, NJT)
    in_j = js < N
    ds = tl.arange(0, D)
    kc = tl.load(KC + (bh * N + js[:, None]) * D + ds[None, :], in_j[:, None], 0.)
    vm = tl.load(VM + (bh * N + js[:, None]) * D + ds[None, :], in_j[:, None], 0.)
    length = tl.minimum(64, tl.maximum(T - js * 64, 0))
    dkc = tl.zeros((NJT, D), tl.float32)
    dvm = tl.zeros((NJT, D), tl.float32)
    for qi in range(0, N):
        if (qi + 1) * 64 > PREFIX:
            # representative arm: video rows only (prefix rows have no
            # rep mass; their lse/delta are dense-stream values)
            rows = qi * 64 + tl.arange(0, 64)
            in_rows = rows < T
            q_t = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :],
                          in_rows[:, None], 0)
            dO_t = tl.load(dO + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                           in_rows[:, None], 0)
            lse = tl.load(LSE + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
            delta = tl.load(DELTA + (b * T + rows).to(tl.int64) * H + h, in_rows, 0.)
            f = tl.load(F + (bh * N + qi) * N + js, in_j, -1)
            remaining = tl.where(f == -1, 0, length - tl.maximum(f, 0))
            active = in_j & (remaining > 0)
            if tl.sum(active.to(tl.int32), 0) > 0:
                score_t = tl.dot(kc, tl.trans(q_t)) * SCALE \
                    + tl.log2(tl.maximum(remaining, 1).to(tl.float32))[:, None]
                score_t = tl.where(active[:, None] & (rows >= PREFIX)[None, :],
                                   score_t, -float('inf'))
                p_t = tl.exp2(score_t - lse[None, :])
                dp_t = tl.dot(vm, tl.trans(dO_t))
                dS_t = p_t * (dp_t - delta[None, :])
                dvm += tl.dot(p_t.to(tl.bfloat16), dO_t)
                dkc += tl.dot(dS_t.to(tl.bfloat16), q_t) * (SCALE * 0.6931471805599453)
    # scatter: key block js[jj] receives the constant row dkc[jj]/n_live
    # on each of its live token rows (kc/vm are block means).
    ts = tl.arange(0, 64)
    for jj in range(0, NJT):
        blk = jt * NJT + jj
        if blk < N:
            n_live = tl.minimum(64, tl.maximum(T - blk * 64, 0)).to(tl.float32)
            toks = blk * 64 + ts
            live = toks < T
            row = (b * T + toks[:, None]).to(tl.int64) * DST + h * D
            dkc_j = tl.sum(tl.where((tl.arange(0, NJT) == jj)[:, None], dkc, 0.), 0)
            dvm_j = tl.sum(tl.where((tl.arange(0, NJT) == jj)[:, None], dvm, 0.), 0)
            tl.store(DK + row + ds[None, :],
                     tl.load(DK + row + ds[None, :], live[:, None], 0.).to(tl.float32)
                     + dkc_j[None, :] / n_live, live[:, None])
            tl.store(DV + row + ds[None, :],
                     tl.load(DV + row + ds[None, :], live[:, None], 0.).to(tl.float32)
                     + dvm_j[None, :] / n_live, live[:, None])


@triton.jit
def cov_grad_partials(Q, dO, P, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                      PREFIX: tl.constexpr, BLOCKS: tl.constexpr, SPLITS: tl.constexpr,
                      QST: tl.constexpr, DST: tl.constexpr, GAMMA: tl.constexpr):
    # dC_partial = gamma*D^-0.5 * sum_{q blocks in split} q^T dO (video rows)
    split, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    ds = tl.arange(0, D)
    acc = tl.zeros((D, D), tl.float32)
    for i0 in range(0, BLOCKS):
        qi = split * BLOCKS + i0
        if qi * 64 < T and (qi + 1) * 64 > PREFIX:
            rows = qi * 64 + tl.arange(0, 64)
            in_rows = (rows >= PREFIX) & (rows < T)
            q_t = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :],
                          in_rows[:, None], 0)
            dO_t = tl.load(dO + (b * T + rows[:, None]).to(tl.int64) * DST + h * D + ds[None, :],
                           in_rows[:, None], 0)
            acc += tl.dot(tl.trans(q_t), dO_t)
    dest = ((bh * SPLITS + split) * D + ds[:, None]) * D + ds[None, :]
    tl.store(P + dest, acc * ((D ** -.5) * GAMMA))


@triton.jit
def cov_grad_reduce(P, OUT, D: tl.constexpr, SPLITS: tl.constexpr, SS: tl.constexpr,
                    BLOCK: tl.constexpr = 256):
    tile, bh = tl.program_id(0), tl.program_id(1)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    sp = tl.arange(0, SS)
    val = tl.load(P + ((bh * SPLITS + sp[:, None]) * D * D + x[None, :]).to(tl.int64),
                  (sp < SPLITS)[:, None] & (x < D * D)[None, :], 0)
    tl.store(OUT + bh * D * D + x, tl.sum(val, 0), x < D * D)


# backward kernels iterate independent loads followed by dependent
# dots; num_stages pipelines them at the cost of one extra tile
# buffer in shared memory. A/B knob per the kernel-flag convention.
_STAGES = int(os.environ.get("SOL3_BWD_STAGES", "2"))
_DKDV_WARPS = int(os.environ.get("SOL3_DKDV_WARPS", "8"))
_DQ_WARPS = int(os.environ.get("SOL3_DQ_WARPS", "8"))

_CACHE = {}


def _scratch(bh, splits, d, device):
    key = (bh, splits, d, device)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = (torch.empty((bh, splits, d, d), device=device, dtype=torch.float32),
                       torch.empty((bh, d, d), device=device, dtype=torch.float32),
                       torch.empty((bh, d, d), device=device, dtype=torch.bfloat16))
    return _CACHE[key]


def backward(dO, q, k, v, out, route, lse, covariance, *, gamma, prefix,
             bk=128, warps=None, dkdv_warps=None):
    """Return (dq, dk, dv) bf16 for the walk forward.

    route: dict from make_route (flags/bits/kc/vm); lse the forward's
    WRITE_LSE tensor (b,T,h) fp32; out the forward's STORE_SM softmax-only
    output (video rows, without the additive covariance arm — the
    p*(dp-delta) cancellation identity requires delta=rowsum(dO*O) over
    the softmax mixture alone); covariance the (b*h,D,D) tensor or None
    when gamma == 0.
    """
    b, t, h, d = q.shape
    n = triton.cdiv(t, 64)
    s = d ** -0.5 * math.log2(math.e)
    if not dO.is_contiguous():
        dO = dO.contiguous()
    delta = torch.empty((b, t, h), device=q.device, dtype=torch.float32)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    # the ids index is rebuilt from the saved flags/bits (deterministic;
    # the two compaction launches cost well under a millisecond), so the
    # dq exact pass iterates rows instead of walking key-block bitmaps.
    ids, count = compact.prepare_ids(q, route, compact=True)
    dq_walk[(n, b * h)](q, dO, out, k, v, route['kc'], route['vm'],
                        route['flags'], route['bits'], lse, delta, dq,
                        covariance if covariance is not None else q,
                        ids, count, ids.stride(1),
                        t, n, h, d, prefix, s, BK=bk, GAMMA=float(gamma),
                        QST=q.stride(1), KST=k.stride(1), VST=v.stride(1),
                        DST=q.stride(1),
                        num_warps=warps or _DQ_WARPS, num_stages=_STAGES)
    if gamma:
        splits = triton.cdiv(n, 16)
        parts, dc, dc_bf = _scratch(b * h, splits, d, q.device)
        cov_grad_partials[(splits, b * h)](q, dO, parts, t, h, d, prefix,
                                           triton.cdiv(n, splits), splits,
                                           q.stride(1), q.stride(1), float(gamma),
                                           num_warps=8, num_stages=1)
        cov_grad_reduce[(triton.cdiv(d * d, 256), b * h)](parts, dc, d, splits,
                                                          triton.next_power_of_2(splits),
                                                          num_warps=4)
        dc_bf.copy_(dc)
    else:
        dc_bf = q
    dkdv_keyblock[(n, b * h)](q, dO, k, v, route['flags'],
                              route['bits'], lse, delta, dk, dv, dc_bf,
                              t, n, h, d, prefix, (prefix + 63) // 64, s,
                              GAMMA=float(gamma) if gamma else 0.,
                              QST=q.stride(1), KST=k.stride(1), VST=v.stride(1),
                              DST=q.stride(1), num_warps=dkdv_warps or _DKDV_WARPS,
                              num_stages=_STAGES)
    # representative pass adds onto the exact kernel's dk/dv (stream-
    # ordered, no atomics): dense (query-block, key-block-tile) dots.
    dkdv_rep[(triton.cdiv(n, 64), b * h)](q, dO, route['kc'], route['vm'],
                                          route['flags'], lse, delta, dk, dv,
                                          t, n, h, d, prefix, s,
                                          QST=q.stride(1), DST=q.stride(1),
                                          num_warps=8, num_stages=_STAGES)
    return dq, dk, dv
