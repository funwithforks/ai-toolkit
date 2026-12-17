"""Joint representative/exact online softmax over the ids selection index.

Vendored from sol3-attn 0.1.0 (Apache-2.0; see LICENSE and
THIRD_PARTY_NOTICES.md in the vendored root). The exact pass reads the
compaction index built by prepare_ids (offsets_kernel + compact_popc
from _providers/sol3_compact): a strided ids-row read, one indexed
K/V gather and one dot pair per BK tokens, O(1) bookkeeping per
attended chunk (key-block-major, rank-ascending order).
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _exact_flush(q, q8, K, V, qs, vs, ids, valid, m, l, acc, b, h, bh,
                 T: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                 KST: tl.constexpr, VST: tl.constexpr,
                 HEAD_MAJOR: tl.constexpr, FP8: tl.constexpr, rowok):
    # verbatim body of the ids path's exact-pass chunk (fused_attention
    # upstream): one BK-wide dot pair over the given token indices.
    ds = tl.arange(0, D)
    if HEAD_MAJOR:
        kbase = (bh * T + ids[:, None]).to(tl.int64) * D
        vbase = (bh * T + ids[:, None]).to(tl.int64) * D
    else:
        kbase = (b * T + ids[:, None]).to(tl.int64) * KST + h * D
        vbase = (b * T + ids[:, None]).to(tl.int64) * VST + h * D
    k = tl.load(K + kbase + ds[None, :], valid[:, None], 0.)
    v = tl.load(V + vbase + ds[None, :], valid[:, None], 0.)
    if FP8:
        score = tl.dot(q8, tl.trans(k)) * qs[:, None] * SCALE
    else:
        score = tl.dot(q, tl.trans(k)) * SCALE
    # rowok gates whole query rows out of this stream (the dense prefix
    # stream and the sparse stream run over disjoint rows in shared
    # tiles); gated rows merge as p=0, leaving their state untouched.
    score = tl.where(valid[None, :] & rowok[:, None], score, -float('inf'))
    mm = tl.maximum(m, tl.max(score, 1))
    safe = tl.where(mm == -float('inf'), 0., mm)
    alpha = tl.exp2(m - safe)
    p = tl.exp2(score - safe[:, None])
    if FP8:
        delta = tl.dot((p * 448.).to(tl.float8e4nv), v) * (vs[None, :] / 448.)
    else:
        delta = tl.dot(p.to(tl.bfloat16), v)
    acc = acc * alpha[:, None] + delta
    l = l * alpha + tl.sum(p, 1)
    m = mm
    return m, l, acc


@triton.jit
def packed_attention_walk(Q, K, V, KC, VM, F, BITS, O, KS, VS, COV, LSE, OSM,
                          IDS, COUNT, IDST, HSTART,
                          T: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
                          D: tl.constexpr, PREFIX: tl.constexpr, SCALE: tl.constexpr,
                          BK: tl.constexpr = 64, HEAD_MAJOR: tl.constexpr = False,
                          FP8: tl.constexpr = False, BQ: tl.constexpr = 64,
                          GAMMA: tl.constexpr = 0., QST: tl.constexpr = 0,
                          KST: tl.constexpr = 0, VST: tl.constexpr = 0,
                          OST: tl.constexpr = 0, WRITE_LSE: tl.constexpr = False,
                          STORE_SM: tl.constexpr = False,
                          DENSE_PREFIX: tl.constexpr = False):
    # grid (n, b*h): one program per (query-block, batch*head). The exact
    # pass merges each key-block's selected tokens (rank-ascending) after
    # the pending carry; when the carry reaches BK tokens, one dot fires
    # with exactly the chunk the ids path would have read. A block adds
    # at most 64 tokens and the carry holds fewer than BK, so a block
    # spans at most one flush and the remainder stays under BK.
    qtile, bh = tl.program_id(0), tl.program_id(1)
    # DENSE_PREFIX (training): prefix rows are computed HERE, each of
    # them attending every token as a dense generated-id stream, while
    # the sparse representative+exact arms run gated to the video rows.
    # Without it (inference) prefix tiles return early and the caller
    # fills those rows through its own dense callback.
    if (qtile + 1) * BQ <= PREFIX and not DENSE_PREFIX:
        return
    qi = qtile // (64 // BQ)
    b, h = bh // H, bh % H + HSTART
    rows = qtile * BQ + tl.arange(0, BQ)
    ds = tl.arange(0, D)
    q = tl.load(Q + (b * T + rows[:, None]).to(tl.int64) * QST + h * D + ds[None, :], (rows < T)[:, None], 0)
    if FP8:
        ks_s = tl.load(KS + bh * D + ds)
        vs_s = tl.load(VS + bh * D + ds)
        scaled_q = q.to(tl.float32) * ks_s[None, :]
        qs_s = tl.maximum(tl.max(tl.abs(scaled_q), 1) / 448., 1.e-12)
        q8 = (scaled_q / qs_s[:, None]).to(tl.float8e4nv)
    else:
        qs_s = q
        vs_s = q
        q8 = q
    m = tl.full((BQ,), -float('inf'), tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    if DENSE_PREFIX:
        vmask = rows >= PREFIX
    else:
        vmask = tl.full((BQ,), 1, tl.int1)
    idx = tl.arange(0, BK)
    # representative and sparse arms: video rows only (a fully-prefix
    # tile skips both and runs just the dense stream below).
    if (qtile + 1) * BQ > PREFIX:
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
          mm = tl.maximum(m, tl.max(score, 1))
          safe = tl.where(mm == -float('inf'), 0., mm)
          alpha = tl.exp2(m - safe)
          p = tl.exp2(score - safe[:, None])
          acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vm)
          l = l * alpha + tl.sum(p, 1)
          m = mm
      # exact pass over the selection: compaction happened in
      # prepare_ids' two launches, so the hot loop is a strided row read
      # + one indexed gather + one dot pair per BK tokens - O(1)
      # bookkeeping per chunk (key-block-major, rank-ascending).
      total = tl.load(COUNT + bh * N + qi)
      for start in range(0, total, BK):
          pos = start + idx
          ids = tl.load(IDS + (bh * N + qi).to(tl.int64) * IDST + pos,
                        pos < total, 0)
          m, l, acc = _exact_flush(q, q8, K, V, qs_s, vs_s, ids, pos < total,
                                   m, l, acc, b, h, bh, T, D, SCALE, KST, VST,
                                   HEAD_MAJOR, FP8, vmask)
    if DENSE_PREFIX and qtile * BQ < PREFIX:
        # prefix rows: the full token range as generated ids - the same
        # gather+dot chunk form the sparse stream uses.
        pmask = rows < PREFIX
        for start in range(0, T, BK):
            pos = start + idx
            m, l, acc = _exact_flush(q, q8, K, V, qs_s, vs_s, pos, pos < T,
                                     m, l, acc, b, h, bh, T, D, SCALE, KST,
                                     VST, HEAD_MAJOR, FP8, pmask)
    # covariance correction: additive on the finished softmax output
    # (out = acc/l + gamma * D^-0.5 * q@C). Upstream applied this between
    # the representative and exact passes, where the exact pass's rescaling
    # weighted it by the representative mass fraction (measured 0.53x at a
    # production route); the correction's defined semantics is additive.
    result_sm = acc / l[:, None]
    if DENSE_PREFIX:
        smask = rows < T
    else:
        smask = (rows < T) & (rows >= PREFIX)
    if STORE_SM:
        # softmax-only output for the training path: the backward's
        # delta = rowsum(dO * softmax_out) cancellation identity holds
        # only for the p-weighted mixture, so it must not see the arm.
        # Subtracting the arm from the bf16 result later would be pure
        # cancellation noise once the arm dominates.
        tl.store(OSM + (b * T + rows[:, None]).to(tl.int64) * OST + h * D + ds[None, :],
                 result_sm, smask[:, None])
    if GAMMA != 0.:
        cd = tl.arange(0, D)
        cov = tl.load(COV + bh * D * D + ds[:, None] * D + cd[None, :])
        acc += l[:, None] * (tl.dot(q, cov) * (D ** -.5) * GAMMA) * vmask[:, None]
        result = acc / l[:, None]
    else:
        result = result_sm
    tl.store(O + (b * T + rows[:, None]).to(tl.int64) * OST + h * D + ds[None, :], result,
             smask[:, None])
    if WRITE_LSE:
        # log2-domain, matching the exp2 softmax above; the backward
        # kernels turn any score s into p = exp2(s - lse).
        tl.store(LSE + (b * T + rows).to(tl.int64) * H + h, m + tl.log2(l), smask)


_IDS_CACHE = {}


def prepare_ids(q, route, *, compact=False):
    """The vendored compaction launches, run verbatim from
    _providers/sol3_compact (offsets_kernel + compact_popc), hoisting
    selection compaction out of the attention hot path. Buffers live in
    a bounded per-shape cache here: the provider's own CACHE is
    single-slot and clears on every shape change, which would
    reallocate hundreds of MiB each time resolution buckets alternate.
    Shared per shape like the route buffers; consumers are stream-
    ordered against the launches that fill them."""
    from ._providers.sol3_compact import offsets_kernel, compact_popc
    b, t, h, d = q.shape
    n = triton.cdiv(t, 64)
    ids_dtype = torch.uint16 if t <= 65535 else torch.int32
    if not compact:
        key = (b * h, t, q.device.index, "full", ids_dtype)
        bufs = _IDS_CACHE.get(key)
        if bufs is None:
            if len(_IDS_CACHE) > 3:
                _IDS_CACHE.clear()
            bufs = (torch.empty((b * h, n, n), device=q.device, dtype=torch.int32),
                    torch.empty((b * h, n), device=q.device, dtype=torch.int32),
                    torch.empty((b * h, n, t), device=q.device, dtype=ids_dtype))
            _IDS_CACHE[key] = bufs
        off, count, ids = bufs
        offsets_kernel[(n, b * h)](route['flags'], off, count, t, n,
                                   triton.next_power_of_2(n), num_warps=4)
        compact_popc[(n, b * h, triton.cdiv(n, 16))](route['flags'], route['bits'],
                                                     off, ids, t, n, 16,
                                                     ids.stride(1),
                                                     ids_dtype == torch.uint16,
                                                     num_warps=4)
        return ids, count

    key = (b * h, t, q.device.index, "compact", ids_dtype)
    bufs = _IDS_CACHE.get(key)
    if bufs is None:
        if len(_IDS_CACHE) > 3:
            _IDS_CACHE.clear()
        bufs = [torch.empty((b * h, n, n), device=q.device, dtype=torch.int32),
                torch.empty((b * h, n), device=q.device, dtype=torch.int32),
                None, 0]
        _IDS_CACHE[key] = bufs
    off, count, ids, capacity = bufs
    offsets_kernel[(n, b * h)](route['flags'], off, count, t, n,
                               triton.next_power_of_2(n), num_warps=4)
    bound = max(int(count.max().item()), 1)
    if ids is None or bound > capacity:
        capacity = min(t, ((bound + 1023) // 1024) * 1024)
        if capacity < bound:
            capacity = bound
        ids = torch.empty((b * h, n, capacity), device=q.device,
                          dtype=ids_dtype)
        bufs[2], bufs[3] = ids, capacity
    compact_popc[(n, b * h, triton.cdiv(n, 16))](route['flags'], route['bits'],
                                                 off, ids, t, n, 16,
                                                 ids.stride(1),
                                                 ids_dtype == torch.uint16,
                                                 num_warps=4)
    return ids, count


def attention(q,k,v,route,*,prefix_tokens=0,dense=None,bk=64,head_major=False,warps=4,fp8=False,stages=1,covariance=None,cov_gamma=0.,lse=None,head_chunk=0):
    b,t,h,d=q.shape;n=triton.cdiv(t,64)
    out=torch.empty_like(q)
    original_k,original_v=k,v
    if prefix_tokens and dense is None:
        raise RuntimeError('Selected common dense backend required')
    if head_chunk and head_chunk < h and (fp8 or not head_major):
        for start in range(0, h, head_chunk):
            end = min(h, start + head_chunk)
            ch = end - start
            part = {key: route[key][start:end] for key in ('kc','vm','flags','bits')}
            ids, count = prepare_ids(q[:, :, :ch], part, compact=True)
            if fp8:
                kk,vv,kss,vss = quantized_kv(k,v,start,end)
                hm = True
            else:
                kk,vv,kss,vss = k,v,q,q
                hm = False
            cov = covariance[start:end] if covariance is not None else q
            packed_attention_walk[(n, b * ch)](
                q,kk,vv,part['kc'],part['vm'],part['flags'],part['bits'],
                out,kss,vss,cov,out if lse is None else lse,q,
                ids,count,ids.stride(1),start,
                t,n,h,d,prefix_tokens,d**-.5*math.log2(math.e),bk,hm,fp8,
                GAMMA=float(cov_gamma),
                QST=q.stride(1),KST=kk.stride(1),VST=vv.stride(1),OST=out.stride(1),
                WRITE_LSE=lse is not None,
                num_warps=warps,num_stages=stages)
        if prefix_tokens:
            out[:,:prefix_tokens]=dense(q[:,:prefix_tokens],original_k,original_v)
        return out
    ks=vs=q
    if fp8:
        k,v,ks,vs=quantized_kv(k,v);head_major=True
    elif head_major:
        k=k.permute(0,2,1,3).contiguous();v=v.permute(0,2,1,3).contiguous()
    ids, count = prepare_ids(q, route, compact=True)
    packed_attention_walk[(n,b*h)](q,k,v,route['kc'],route['vm'],route['flags'],route['bits'],out,ks,vs,covariance if covariance is not None else q,out if lse is None else lse,q,
                              ids,count,ids.stride(1),0,
                              t,n,h,d,prefix_tokens,d**-.5*math.log2(math.e),bk,head_major,fp8,GAMMA=float(cov_gamma),
                              QST=q.stride(1),KST=k.stride(1),VST=v.stride(1),OST=out.stride(1),
                              WRITE_LSE=lse is not None,
                              num_warps=warps,num_stages=stages)
    if prefix_tokens:
        out[:,:prefix_tokens]=dense(q[:,:prefix_tokens],original_k,original_v)
    return out

@triton.jit
def channel_partial(K,V,PK,PV,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,NT:tl.constexpr,HSTART,HC:tl.constexpr,BT:tl.constexpr=256):
    tile,bh=tl.program_id(0),tl.program_id(1)
    ts=tile*BT+tl.arange(0,BT);ds=tl.arange(0,D)
    b=bh//HC;hl=HSTART+bh%HC
    ix=((b*T+ts[:,None]).to(tl.int64)*H+hl)*D+ds[None,:]
    k=tl.load(K+ix,(ts<T)[:,None],0).to(tl.float32)
    v=tl.load(V+ix,(ts<T)[:,None],0).to(tl.float32)
    tl.store(PK+(bh*NT+tile)*D+ds,tl.max(tl.abs(k),0))
    tl.store(PV+(bh*NT+tile)*D+ds,tl.max(tl.abs(v),0))
@triton.jit
def channel_scale(PK,PV,KS,VS,NT:tl.constexpr,ND:tl.constexpr,D:tl.constexpr,BD:tl.constexpr=32):
    bh,dt=tl.program_id(0),tl.program_id(1)
    ts=tl.arange(0,ND);ds=dt*BD+tl.arange(0,BD)
    ix=(bh*NT+ts[:,None])*D+ds[None,:]
    k=tl.load(PK+ix,(ts<NT)[:,None]&(ds<D)[None,:],0.)
    v=tl.load(PV+ix,(ts<NT)[:,None]&(ds<D)[None,:],0.)
    tl.store(KS+bh*D+ds,tl.maximum(tl.max(k,0)/448.,1.e-12),ds<D)
    tl.store(VS+bh*D+ds,tl.maximum(tl.max(v,0)/448.,1.e-12),ds<D)
@triton.jit
def quantize_channels(K,V,KS,VS,K8,V8,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,HSTART,HC:tl.constexpr,BT:tl.constexpr=128):
    tile,bh=tl.program_id(0),tl.program_id(1)
    ts=tile*BT+tl.arange(0,BT);ds=tl.arange(0,D)
    b=bh//HC;hl=HSTART+bh%HC
    ix=((b*T+ts[:,None]).to(tl.int64)*H+hl)*D+ds[None,:]
    k=tl.load(K+ix,(ts<T)[:,None],0).to(tl.float32);v=tl.load(V+ix,(ts<T)[:,None],0).to(tl.float32)
    ks=tl.load(KS+bh*D+ds);vs=tl.load(VS+bh*D+ds)
    dst=(bh*T+ts[:,None]).to(tl.int64)*D+ds[None,:]
    tl.store(K8+dst,(k/ks[None,:]).to(tl.float8e4nv),(ts<T)[:,None])
    tl.store(V8+dst,(v/vs[None,:]).to(tl.float8e4nv),(ts<T)[:,None])

def quantized_kv(k,v,start=0,end=None):
    b,t,h,d=k.shape
    if end is None:end=h
    ch=end-start;nt=triton.cdiv(t,256)
    pk=torch.empty((b*ch,nt,d),device=k.device,dtype=torch.float32);pv=torch.empty_like(pk)
    ks=torch.empty((b*ch,d),device=k.device,dtype=torch.float32);vs=torch.empty_like(ks)
    k8=torch.empty((b*ch,t,d),device=k.device,dtype=torch.float8_e4m3fn);v8=torch.empty_like(k8)
    channel_partial[(nt,b*ch)](k,v,pk,pv,t,h,d,nt,start,ch,num_warps=8)
    channel_scale[(b*ch,triton.cdiv(d,32))](pk,pv,ks,vs,nt,triton.next_power_of_2(nt),d,num_warps=4)
    quantize_channels[(triton.cdiv(t,128),b*ch)](k,v,ks,vs,k8,v8,t,h,d,start,ch,num_warps=4)
    return k8,v8,ks,vs
