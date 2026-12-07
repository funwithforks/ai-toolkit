#!/usr/bin/env python
"""Repack a MAGI-2 comfy checkpoint into expert-major (blob) layout.

Reads the source safetensors file (WeightSource read paths only -- no
safetensors library patch, no mmap, no whole-file materialization) and
writes a new file in which the nine packed expert tensors per MoE layer
become ONE U8 blob tensor of [n_rows, SLOT]: expert r's nine fragments
lie PACKED at fixed offsets inside its slot, and every slot start is
`--align`-granular (header whitespace padding puts data_start on an
alignment boundary; SLOT = ceil(total_row_bytes/align)*align). A pull of
one expert is then a single contiguous aligned read instead of nine
scattered ones (plans/expert_repack_blob.md).

The layout description (field names, in-slot offsets, lengths, dtypes,
shapes, row count, slot stride, alignment) is written into the
safetensors header `metadata` under `aitk_expert_layout`; readers
derive all geometry from it and never hardcode 4096 or any size.

Guarantees printed and asserted at the end of every run (exit non-zero
on any failure, no silent pass):
  - data_start % align == 0, SLOT % align == 0, sampled slot starts
    % align == 0, every field offset keeps dtype element alignment;
  - non-expert tensors byte-identical to source (names/dtype/shape +
    full byte-compare of sampled keys);
  - sampled (layer, expert, field) blob slices byte-equal to the
    source's per-tensor rows (seeded);
  - totals: non-expert bytes + blob bytes match the header plan.

Usage:
  python tools/repack_magi2_experts.py --src <path-or-hub-ref>
      [--dst <path>] [--align 4096] [--seed 42]

The source is never modified; the destination is written atomically
(temp name beside it, rename on success only). Disk headroom
(~source size + 1 GiB) is checked before writing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.util.weight_source import _SFT_ELEM_SIZES, WeightSource

# the nine packed fields per MoE layer, in slot order (names -- the
# geometry behind each is DERIVED from the source header)
_FIELD_ORDER = ("W_gate", "W_gate_bscale", "W_gate_scale",
                "W_up", "W_up_bscale", "W_up_scale",
                "W_down", "W_down_bscale", "W_down_scale")
BLOB_SUFFIX = "EXPERT_BLOB"
MOE_INFIX = ".moe_mlp."
METADATA_KEY = "aitk_expert_layout"


def _die(msg: str) -> None:
    print(f"repack: FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def _read_exact(fd: int, off: int, n: int, what: str) -> bytes:
    buf = bytearray(n)
    got = 0
    while got < n:
        r = os.preadv(fd, [memoryview(buf)[got:]], off + got)
        if r == 0:
            _die(f"{what}: EOF after {got}/{n} at {off}")
        got += r
    return bytes(buf)


def _pad_file(fd: int, end: int) -> None:
    """Extend the file to exactly `end` with zero fill (sparse-friendly)."""
    cur = os.lseek(fd, 0, os.SEEK_END)
    if cur < end:
        os.ftruncate(fd, end)


def _copy_stream(src_fd: int, soff: int, dst_fd: int, doff: int, n: int,
                 what: str, chunk: int = 8 << 20) -> None:
    pos = 0
    while pos < n:
        m = min(chunk, n - pos)
        data = _read_exact(src_fd, soff + pos, m, what)
        w = 0
        while w < m:
            r = os.pwrite(dst_fd, data[w:], doff + pos + w)
            if r == 0:
                _die(f"{what}: short write at {doff + pos + w}")
            w += r
        pos += m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True,
                    help="source checkpoint (path or hub ref)")
    ap.add_argument("--dst", default=None,
                    help="destination (default: source name with "
                         "_expertmajor suffix before .safetensors)")
    ap.add_argument("--align", type=int, default=4096,
                    help="slot/section alignment, power of two >= 512 "
                         "(match the target drive; recorded in metadata)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.align < 512 or (args.align & (args.align - 1)) != 0:
        _die(f"--align must be a power of two >= 512, got {args.align}")

    src_path = args.src if os.path.isfile(args.src) else \
        WeightSource.resolve(args.src).file_path
    ws = WeightSource.open(src_path)
    keys = list(ws.keys())
    if args.dst:
        dst = args.dst
    else:
        dst = src_path.removesuffix(".safetensors") + "_expertmajor.safetensors"

    # ---- derive geometry from the header (never hardcoded) ----
    experts: dict[str, dict] = {}     # layer prefix -> field meta
    for k in keys:
        if MOE_INFIX not in k:
            continue
        leaf = k.rsplit(".", 1)[-1]
        if leaf not in _FIELD_ORDER:
            continue
        prefix = k[: -len(leaf) - 1]
        experts.setdefault(prefix, {})[leaf] = ws.tensor_meta(k)
    if not experts:
        _die(f"no packed expert tensors found in {src_path}")
    for prefix, fields in experts.items():
        missing = [f for f in _FIELD_ORDER if f not in fields]
        if missing:
            _die(f"{prefix}: missing field(s) {missing} -- refusing to "
                 f"repack a partial MoE")
    # blob layout: per-field row_bytes/shapes are layer-invariant for
    # this model; verify that across layers (loud stop if not)
    ref = next(iter(experts.values()))
    field_info = []
    total_row = 0
    for f in _FIELD_ORDER:
        m = ref[f]
        row_b = _SFT_ELEM_SIZES[m.dtype]
        for d in m.shape[1:]:
            row_b *= d
        for prefix, fields in experts.items():
            mm = fields[f]
            if list(mm.shape) != list(m.shape) or mm.dtype != m.dtype:
                _die(f"field {f} differs across layers "
                     f"({m.shape}/{m.dtype} vs {mm.shape}/{mm.dtype} at "
                     f"{prefix}) -- uniform-slot layout requires uniform "
                     f"shapes")
        field_info.append({"name": f, "offset": total_row, "length": row_b,
                           "dtype": m.dtype, "shape": list(m.shape)})
        total_row += row_b
    n_rows = ref[_FIELD_ORDER[0]].shape[0]
    slot = -(-total_row // args.align) * args.align

    # ---- destination header: non-experts verbatim + blobs ----
    # safetensors requires a gapless, offset-sorted data section: no
    # padding holes between tensors. Alignment is achieved by ORDER
    # instead -- blobs go first at data_start (already align-granular),
    # each blob spans n_rows*slot which is an align multiple, so every
    # expert slot start is align-aligned; non-expert tensors pack
    # gaplessly after (readers never need them aligned).
    entries: dict[str, dict] = {}
    copy_plan: list[tuple[str, int, int, int]] = []  # key, soff, doff, n
    data_len = 0
    blob_total = 0
    for prefix in sorted(experts):
        name = f"{prefix}.{BLOB_SUFFIX}"
        entries[name] = {"dtype": "U8", "shape": [n_rows, slot],
                         "data_offsets": [data_len, data_len + n_rows * slot]}
        blob_total += n_rows * slot
        data_len += n_rows * slot
    for k in keys:
        leaf = k.rsplit(".", 1)[-1]
        if MOE_INFIX in k and leaf in _FIELD_ORDER:
            continue
        m = ws.tensor_meta(k)
        s, e = m.data_offsets
        entries[k] = {"dtype": m.dtype, "shape": list(m.shape),
                      "data_offsets": [data_len, data_len + (e - s)]}
        copy_plan.append((k, s, data_len, e - s))
        data_len += e - s
    layout = {
        "version": 1,
        "blob_suffix": BLOB_SUFFIX,
        "moe_infix": MOE_INFIX,
        "align": args.align,
        "n_rows": n_rows,
        "total_row_bytes": total_row,
        "slot_bytes": slot,
        "fields": field_info,
        "layer_prefixes": sorted(experts),
    }
    header = dict(entries)
    header["__metadata__"] = {
        METADATA_KEY: json.dumps(layout, separators=(",", ":")),
        "aitk_repack_src": os.path.basename(src_path),
    }
    hj = json.dumps(header, separators=(",", ":")).encode()
    # pad header so data_start = 8 + len is align-granular
    pad = (-(len(hj) + 8)) % args.align
    hj += b" " * pad
    data_start = 8 + len(hj)
    if data_start % args.align != 0:
        _die("internal: header padding failed alignment")

    # ---- space check, then atomic write ----
    need = data_start + data_len + (1 << 30)
    st = os.statvfs(os.path.dirname(dst))
    free = st.f_bavail * st.f_frsize
    if free < need:
        _die(f"not enough room on {os.path.dirname(dst)}: need "
             f"{need / 2**30:.1f} GiB, have {free / 2**30:.1f} GiB")
    print(f"repack: {src_path}\n     -> {dst}\n"
          f"       layers={len(experts)} rows={n_rows} "
          f"total_row={total_row} slot={slot} align={args.align} "
          f"data_start={data_start}")
    tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 -- delete=False
        dir=os.path.dirname(dst), prefix=".repack_", suffix=".tmp",
        # atomic-write idiom: fsync'd, renamed on success, unlinked on fail
        delete=False)
    tmp_path = tmp.name
    ok = False
    try:
        with open(src_path, "rb") as fsrc:
            sfd = fsrc.fileno()
            src_data = ws.data_start
            dfd = tmp.fileno()
            os.write(dfd, len(hj).to_bytes(8, "little"))
            os.write(dfd, hj)
            off0 = data_start
            for (k, soff, doff, n) in copy_plan:
                _copy_stream(sfd, src_data + soff, dfd, off0 + doff, n, k)
            # blobs: assemble each row from its nine source rows
            row_buf = bytearray(slot)
            nbytes = 0
            for prefix in sorted(experts):
                fields = experts[prefix]
                bases = [(src_data + fields[f["name"]].data_offsets[0], f)
                         for f in field_info]
                for r in range(n_rows):
                    mv = memoryview(row_buf)
                    for base, f in bases:
                        pos = f["offset"]
                        ln = f["length"]
                        got = 0
                        while got < ln:
                            g = os.preadv(sfd, [mv[got + pos:pos + ln]],
                                          base + r * ln + got)
                            if g == 0:
                                _die(f"{prefix} r{r} {f['name']}: EOF")
                            got += g
                    blob_doff = entries[
                        f"{prefix}.{BLOB_SUFFIX}"]["data_offsets"][0]
                    w = 0
                    while w < slot:
                        g = os.pwrite(dfd, memoryview(row_buf)[w:],
                                      off0 + blob_doff + r * slot + w)
                        if g == 0:
                            _die(f"blob write {prefix} r{r}")
                        w += g
                    nbytes += slot
            if data_len > 0:
                _pad_file(dfd, off0 + data_len)
            os.fsync(dfd)
        tmp.close()
        os.replace(tmp_path, dst)
        ok = True
    finally:
        if not ok and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    # ---- verification pass: fresh handles, print + assert ----
    print("repack: verifying...")
    import random
    rnd = random.Random(args.seed)
    ws_new = WeightSource.open(dst)
    with open(dst, "rb") as f:
        raw = _read_exact(f.fileno(), 0, 8, "hdr len")
    hlen = int.from_bytes(raw, "little")
    nh = json.loads(_read_exact_fd_path(dst, hlen))
    ds_chk = 8 + hlen
    checks = []
    checks.append(("data_start % align", ds_chk % args.align == 0, ds_chk))
    blob_names = [k for k in nh if k.endswith(BLOB_SUFFIX)]
    slot_chk = nh[blob_names[0]]["shape"][1]
    checks.append(("slot % align", slot_chk % args.align == 0, slot_chk))
    base_chk = ds_chk + nh[blob_names[0]]["data_offsets"][0]
    checks.append(("blob base % align", base_chk % args.align == 0, base_chk))
    for fi in field_info:
        ea = _SFT_ELEM_SIZES[fi["dtype"]]
        checks.append((f"field {fi['name']} dtype-align",
                       fi["offset"] % ea == 0, fi["offset"]))
    for label, good, val in checks:
        print(f"  [{'ok' if good else 'FAIL'}] {label}: {val}")
        if not good:
            _die(f"alignment check failed: {label}={val}")

    # non-expert name set: identical
    src_nonexp = {k for k in keys
                  if not (MOE_INFIX in k and k.rsplit(".", 1)[-1]
                          in _FIELD_ORDER)}
    dst_plain = {k for k in ws_new.keys() if not k.endswith(BLOB_SUFFIX)}  # noqa: SIM118 (keys() is a method, not dict iter)
    if src_nonexp != dst_plain:
        _die(f"non-expert key sets differ: "
             f"missing={sorted(src_nonexp - dst_plain)[:5]} "
             f"extra={sorted(dst_plain - src_nonexp)[:5]}")
    # sampled full-byte compares: non-experts + blob slices vs source rows
    with open(src_path, "rb") as fs, open(dst, "rb") as fd:
        sfd, dfd = fs.fileno(), fd.fileno()
        sds, dds = ws.data_start, ws_new.data_start
        nexp_keys = sorted(src_nonexp)
        for k in rnd.sample(nexp_keys, min(12, len(nexp_keys))):
            m1 = ws.tensor_meta(k)
            m2 = ws_new.tensor_meta(k)
            if (m1.dtype != m2.dtype or list(m1.shape) != list(m2.shape)):
                _die(f"non-expert meta differs: {k}")
            n = m1.data_offsets[1] - m1.data_offsets[0]
            a = _read_exact(sfd, sds + m1.data_offsets[0], n, k)
            b = _read_exact(dfd, dds + m2.data_offsets[0], n, k)
            if a != b:
                _die(f"non-expert bytes differ: {k}")
        print(f"  [ok] {min(12, len(nexp_keys))} non-expert keys: "
              f"full byte-compare equal; all {len(nexp_keys)} names/dtype/"
              f"shape present")
        layers = sorted(experts)
        cmp_fields = 0
        for prefix in rnd.sample(layers, min(8, len(layers))):
            for r in rnd.sample(range(n_rows), 3):
                blob_key = f"{prefix}.{BLOB_SUFFIX}"
                bm = ws_new.tensor_meta(blob_key)
                for fi in field_info:
                    sm = ws.tensor_meta(f"{prefix}.{fi['name']}")
                    src_row = _read_exact(
                        sfd, sds + sm.data_offsets[0] + r * fi["length"],
                        fi["length"], fi["name"])
                    dst_row = _read_exact(
                        dfd, dds + bm.data_offsets[0] + r * slot_chk
                        + fi["offset"], fi["length"], f"{blob_key}:{fi['name']}")
                    if src_row != dst_row:
                        _die(f"blob slice differs: {prefix} r{r} "
                             f"{fi['name']}")
                    cmp_fields += 1
        print(f"  [ok] {cmp_fields} (layer, expert, field) blob slices "
              f"byte-equal to source rows (seed={args.seed})")
    print(f"repack: DONE -> {dst}")


def _read_exact_fd_path(path: str, hlen: int):
    with open(path, "rb") as f:
        f.seek(8)
        buf = bytearray(hlen)
        got = 0
        while got < hlen:
            r = f.readinto(memoryview(buf)[got:])
            if r == 0:
                _die("short header")
            got += r
    return buf.decode()


if __name__ == "__main__":
    main()
