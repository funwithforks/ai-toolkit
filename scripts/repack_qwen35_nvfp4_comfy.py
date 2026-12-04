#!/usr/bin/env python
"""Repack an HF compressed-tensors nvfp4 Qwen3.5 text tower into ONE
ComfyUI-format safetensors tagged {"format": "nvfp4"}.

The output is consumed exclusively by the toolkit's comfy-quant importer
nvfp4 branch (toolkit/util/comfy_quant_import.py:446-462). Each quantized
linear becomes exactly the field set that branch pops:

    <prefix>.weight           uint8  [out, in // 2]  packed e2m1 pairs,
        high-nibble-first (comfy_kitchen storage; the importer normalizes with
        swap_nvfp4_nibbles, comfy_quant_import.py:458, to the toolkit's
        low-nibble-first decode, nvfp4_quant.py:19)
    <prefix>.weight_scale     uint8  [out, in // 16] e4m3 block scales in the
        swizzled cuBLAS 128x4 tile layout the importer unswizzles
        (comfy_quant_import.py:451-455). Stored as the uint8 byte view of the
        fp8 values: the importer .view()s them to float8_e4m3fn, and
        toolkit/util/streaming_safetensors.py writes the dtype tags its table
        knows.
    <prefix>.weight_scale_2   float32 [1]             fp32 per-tensor second
        scale, read by the importer as a scalar; the exporter writes it
        0-dim (comfy_quant_export.py:77-79) but StWriter's byte path is
        t.view(uint8), which raises on 0-dim tensors, so this file carries
        the 1-element form the importer's reshape(1) consumes identically
        (nvfp4_quant.py:116).
    <prefix>.pre_quant_scale  shipped dtype [in]      optional AWQ input scale,
        passed through as shipped
    <prefix>.bias             shipped dtype [out]     optional, as shipped
    <prefix>.comfy_quant      uint8                    JSON marker from
        toolkit.util.comfy_quant_export.comfy_quant_marker, {"format": "nvfp4"}

Streaming contract: every byte movement goes through the fork's streaming
machinery — reads via WeightSource (header keys() + per-key get()), writes via
StWriter (append one tensor at a time). Peak RSS is the largest single tensor
of the pass, never the file size.

Drops performed here, each with its fork-code reason:

    <prefix>.input_global_scale   (compressed-tensors static input scale)
        The nvfp4 forward dequantizes the weight and runs a full-precision
        matmul on raw activations (Nvfp4Quantizer.forward,
        toolkit/util/nvfp4_quant.py:168-174; module docstring :9-15 —
        activations are never fp4), so a static input calibration scale has no
        consumer. The importer branch itself drops <prefix>.input_scale
        (comfy_quant_import.py:487).

    lm_head., mtp., model.visual., visual.   (Qwen35TextOnlyEncoder._DROPPED,
        toolkit/models/v2/text_encoders/qwen35.py:57)
        The text-only class drops these families in
        convert_state_dict_on_load (qwen35.py:82-93); the repack mirrors that
        so the single file carries only the language tower.

Input key layout: source keys already carry the release naming
(model.language_model....) that Qwen35TextOnlyEncoder strips on load
(_PREFIXES, qwen35.py:56), so kept tensors are written under their source
names and are asserted name-exact against the release text_encoder
model.safetensors.index.json (key names only; the index is passed as a local
path — this script performs no network access).

Usage (local paths only; the hub repo id is never embedded here):

    python scripts/repack_qwen35_nvfp4_comfy.py \
        --src /path/to/source/model.safetensors \
        --out /path/to/out/qwen35_27b_nvfp4_comfy.safetensors \
        --release-index /path/to/text_encoder/model.safetensors.index.json

    --dev-layers N   development pass: write only layers 0..N-1 plus their
                     quantized groups, for envelope checks.
    --dev-zero-packed  development pass: zero-fill the packed fp4 field. The
                     production path writes the packed field as the nibble swap
                     of the source bytes (the source packs the even element in
                     the low nibble; the ComfyUI file is high-nibble-first, see
                     conform_packed) and validate_dequant_equality validates
                     that byte order against the real importer load. The
                     zero-filled dev pass skips that equality gate and
                     exercises every other transform plus the full marker/
                     shape/coverage validation with values that carry no weight.
"""

import argparse
import json
import os
import re
import resource
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.util.comfy_quant_export import comfy_quant_marker
from toolkit.util.convrot_quant import BLOCK
from toolkit.util.nvfp4_quant import swap_nvfp4_nibbles, swizzle_nvfp4_scales
from toolkit.util.streaming_safetensors import StWriter
from toolkit.util.weight_source import WeightSource

# ComfyUI quantized-checkpoint tag for a file whose quantized modules are
# nvfp4 marker groups (comfy_quant_export.py:84 emits the per-module marker;
# the file-level tag is the safetensors metadata "format").
FILE_FORMAT_TAG = "nvfp4"
MARKER_CONF = {"format": "nvfp4"}

# Source-side compressed-tensors field set of the nvfp4-pack-quantized family
# (derived from the source file's own header — the sole authority for
# source-side names/dtypes).
S_PACKED = ".weight_packed"
S_SCALE = ".weight_scale"
S_SCALE2 = ".weight_global_scale"
S_INPUT_SCALE = ".input_global_scale"
# Optional per-linear companions the importer also pops, passed through as-is.
S_PASS_THROUGH = (".bias", ".pre_quant_scale")
# A quantized prefix must carry exactly this 4-field set (+ optional above).
Q_REQUIRED = (S_PACKED, S_SCALE, S_SCALE2, S_INPUT_SCALE)
# Any other suffix under a quantized prefix is an unknown family: fail loudly.
Q_ALLOWED = frozenset(Q_REQUIRED + S_PASS_THROUGH)

# Mirror of Qwen35TextOnlyEncoder._DROPPED (toolkit/models/v2/text_encoders/
# qwen35.py:57). Mirrored as a literal so the script imports no fork load code.
DROPPED_PREFIXES = ("lm_head.", "mtp.", "model.visual.", "visual.")


def _pad(n, m):
    return -(-n // m) * m


def resolve_source_file(src):
    """Local file, or the model.safetensors of a local HF-style directory."""
    if os.path.isfile(src):
        return src
    if os.path.isdir(src):
        index = os.path.join(src, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, "r") as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
            if len(files) > 1:
                raise SystemExit(
                    f"src {src}: {len(files)} shards are not supported; this "
                    "repack takes the single-file compressed-tensors export "
                    "(model.safetensors). Refusing rather than accumulating "
                    "shard dicts in RAM."
                )
            return os.path.join(src, files[0])
        single = os.path.join(src, "model.safetensors")
        if os.path.isfile(single):
            return single
    raise SystemExit(f"src {src!r}: no safetensors weights found (local paths only)")


def classify(keys):
    """Split source keys into quantized groups / plain / dropped families.

    Returns (groups, plain, drop_counts) where groups maps a module prefix to
    its source field dict {suffix: key}. Unknown suffixes under a quantized
    prefix raise (no silent skip)."""
    groups = {}
    for k in keys:
        if k.endswith(S_PACKED):
            groups.setdefault(k[: -len(S_PACKED)], {})
    # every key that sits under a quantized prefix belongs to that group
    consumed = set()
    for prefix, grp in groups.items():
        head = prefix + "."
        members = [k for k in keys if k.startswith(head)]
        for k in members:
            suffix = k[len(prefix):]
            if suffix not in Q_ALLOWED:
                raise SystemExit(
                    f"unknown source family under quantized prefix {prefix!r}: "
                    f"key {k!r} (suffix {suffix!r}); refusing rather than "
                    "silently skipping"
                )
            grp[suffix] = k
            consumed.add(k)
        missing = [s for s in Q_REQUIRED if s not in grp]
        if missing:
            raise SystemExit(
                f"quantized prefix {prefix!r} lacks required source fields "
                f"{missing}; the 4-field quadruple is the format's contract"
            )
    plain, dropped = [], {p: 0 for p in DROPPED_PREFIXES}
    for k in keys:
        if k in consumed:
            continue
        hit = next((p for p in DROPPED_PREFIXES if k.startswith(p)), None)
        if hit:
            dropped[hit] += 1
        else:
            plain.append(k)
    # static input scales drop per group (their fork-code reason is in the
    # module docstring); counted separately from the _DROPPED families.
    input_scale_drops = sum(1 for g in groups.values() if S_INPUT_SCALE in g)
    dropped[S_INPUT_SCALE] = input_scale_drops
    return groups, sorted(plain), dropped


def _dev_keep(items, dev_layers):
    keep = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

    def in_dev(key):
        m = keep.match(key)
        return bool(m) and int(m.group(1)) < dev_layers

    if isinstance(items, dict):
        return {p: g for p, g in items.items() if in_dev(p)}
    if isinstance(items, set):
        return {k for k in items if in_dev(k)}
    return [k for k in items if in_dev(k)]


def dev_filter(groups, plain, dev_layers):
    """Restrict to layers 0..dev_layers-1; globals (embed/norm/etc.) excluded
    so the smoke pass stays in the small-tensor envelope the gate measures."""
    return _dev_keep(groups, dev_layers), _dev_keep(plain, dev_layers)


def assert_group_shapes(meta, prefix, fields):
    """Header-level shape asserts for one quantized group, per the importer's
    field contract (comfy_quant_import.py:446-462 + Nvfp4Quantizer.attach_,
    nvfp4_quant.py:100-124). Raises SystemExit on any violation."""
    def entry(key):
        dtype, shape = meta[key]
        return dtype, list(shape)

    p_dtype, p_shape = entry(fields[S_PACKED])
    s_dtype, s_shape = entry(fields[S_SCALE])
    t_dtype, t_shape = entry(fields[S_SCALE2])
    if p_dtype != "U8" or len(p_shape) != 2:
        raise SystemExit(f"{prefix}: weight_packed must be U8 [out, in//2], "
                         f"got {p_dtype} {p_shape}")
    out, half_in = p_shape
    in_features = half_in * 2
    if in_features % BLOCK != 0:
        raise SystemExit(
            f"{prefix}: in_features={in_features} not divisible by {BLOCK}; "
            "Nvfp4Quantizer.can_quantize (nvfp4_quant.py:85-94) would refuse "
            "this module at import"
        )
    if out % 128 != 0:
        raise SystemExit(
            f"{prefix}: out={out} not 128-aligned; the swizzled scale tile "
            "layout (unswizzle_nvfp4_scales, nvfp4_quant.py:44-53) pads rows "
            "to 128 and this repack writes the tile-aligned (out, cols) form "
            "the consumer files use — an unaligned out needs the padded form "
            "decided explicitly, not silently"
        )
    cols = in_features // BLOCK
    if cols % 4 != 0:
        raise SystemExit(
            f"{prefix}: scale cols={cols} not 4-aligned; the swizzle tile "
            "layout pads cols to 4 — needs an explicit padded-shape decision"
        )
    if s_dtype != "F8_E4M3" or s_shape != [out, cols]:
        raise SystemExit(
            f"{prefix}: weight_scale must be F8_E4M3 [out, in//16] = "
            f"[{out}, {cols}], got {s_dtype} {s_shape}"
        )
    if t_dtype != "F32" or t_shape != [1]:
        raise SystemExit(
            f"{prefix}: weight_global_scale must be F32 [1], "
            f"got {t_dtype} {t_shape}"
        )
    ins = fields.get(S_INPUT_SCALE)
    if ins is not None:
        i_dtype, i_shape = entry(ins)
        if i_dtype != "F32" or i_shape != [1]:
            raise SystemExit(
                f"{prefix}: input_global_scale must be F32 [1], "
                f"got {i_dtype} {i_shape}"
            )
    return out, in_features


def conform_packed(packed, prefix, zero_packed):
    """Produce the output <prefix>.weight bytes (high-nibble-first per the
    importer's storage expectation, comfy_quant_import.py:448-450, 458).

    The source format packs the even element 2j into the LOW nibble of each
    byte and the odd element 2j+1 into the HIGH nibble: the producing code
    writes ``packed = indices[:, 0] | (indices[:, 1] << 4)``
    (compressed-tensors compressors/nvfp4/helpers.py) -- which is the
    toolkit's decode order (nvfp4_quant.py:19; dequantize_nvfp4 reads the low
    nibble as the even column, convrot_quant.py:343). The ComfyUI file the
    importer consumes is high-nibble-first
    (toolkit/util/comfy_quant_import.py:448-458): it normalises with
    swap_nvfp4_nibbles on read. So the byte stored here is the nibble swap of
    the source byte -- a single involution, validated element-for-element
    against the real importer load by validate_dequant_equality below.
    --dev-zero-packed keeps the zero-filled dev path for writer/validation
    envelope checks that carry no weight values."""
    if zero_packed:
        return torch.zeros_like(packed)
    return swap_nvfp4_nibbles(packed)


def release_expectation(release_index_path):
    """Key names from the release text_encoder index minus the _DROPPED
    families. The index lists names only (sanctioned); total_size is not
    used."""
    with open(release_index_path, "r") as f:
        wm = json.load(f)["weight_map"]
    return {k for k in wm if not k.startswith(DROPPED_PREFIXES)}


def assert_release_match(groups, plain, expected):
    """Name-exact verdict of the repacked set against the release index.
    Each quantized prefix represents its <prefix>.weight linear; plain keys
    carry their own names."""
    produced = {p + ".weight" for p in groups} | set(plain)
    missing = sorted(expected - produced)
    extra = sorted(produced - expected)
    if missing or extra:
        for k in missing[:10]:
            print(f"  MISSING vs release index: {k}")
        for k in extra[:10]:
            print(f"  EXTRA vs release index:   {k}")
        raise SystemExit(
            f"release-index match failed: {len(missing)} missing, {len(extra)} "
            "extra key names (no silent skip)"
        )
    return len(expected)


def source_meta(file_path):
    """Per-key (dtype tag, shape) from the safetensors header — metadata
    reads only, no tensor data. Same dtype tags as the header JSON."""
    from safetensors import safe_open

    meta = {}
    with safe_open(file_path, framework="pt") as sf:
        for k in sf.keys():  # noqa: SIM118 -- safe_open exposes keys(), not __iter__
            s = sf.get_slice(k)
            meta[k] = (s.get_dtype(), list(s.get_shape()))
    return meta


def repack(src_file, out_path, groups, plain, zero_packed):
    """Stream source -> output one tensor at a time (WeightSource read,
    StWriter append). Deterministic: groups and plain keys iterate sorted."""
    ws = WeightSource.open(src_file)
    n_written = 0
    with StWriter(out_path, metadata={"format": FILE_FORMAT_TAG}) as w:
        for prefix in sorted(groups):
            fields = groups[prefix]
            packed = ws.get(fields[S_PACKED], "cpu")
            w.add(prefix + ".weight", conform_packed(packed, prefix, zero_packed))
            scale = ws.get(fields[S_SCALE], "cpu")  # F8_E4M3 (out, cols) row-major
            out_cols = scale.shape[1]
            swizzled = swizzle_nvfp4_scales(scale)
            w.add(prefix + ".weight_scale",
                  swizzled.view(torch.uint8).reshape(scale.shape[0], out_cols))
            pts = ws.get(fields[S_SCALE2], "cpu")  # F32 [1]
            # F32 [1] kept 1-element: StWriter's byte path is t.view(uint8)
            # (streaming_safetensors.py:65), which raises on 0-dim tensors;
            # the importer normalizes pts with reshape(1) before reading it
            # (nvfp4_quant.py:116), so [1] and the exporter's 0-dim [] are
            # consumed identically.
            w.add(prefix + ".weight_scale_2", pts.reshape(1))
            for suffix in S_PASS_THROUGH:
                if suffix in fields:
                    w.add(prefix + suffix, ws.get(fields[suffix], "cpu"))
            w.add(prefix + ".comfy_quant", comfy_quant_marker(MARKER_CONF))
            n_written += 4 + sum(1 for s in S_PASS_THROUGH if s in fields)
        for key in plain:
            w.add(key, ws.get(key, "cpu"))
            n_written += 1
    return n_written


def validate_written(out_path, groups, plain, expected_release_names):
    """Reopen the written file and walk it against the importer's expected
    field set (the coverage check of the card): marker groups via
    WeightSource.keys(), dtypes/shapes via safetensors metadata, marker JSON
    via per-key WeightSource.get. No fork load code beyond metadata reads."""
    from safetensors import safe_open

    ws = WeightSource.open(out_path)
    keys = set(ws.keys())
    with safe_open(out_path, framework="pt") as sf:
        meta = {}
        for k in sf.keys():  # noqa: SIM118 -- safe_open exposes keys(), not __iter__
            s = sf.get_slice(k)
            meta[k] = (s.get_dtype(), list(s.get_shape()))
        file_format = sf.metadata().get("format") if sf.metadata() else None

    if file_format != FILE_FORMAT_TAG:
        raise SystemExit(f"written file metadata format={file_format!r}, "
                         f"expected {FILE_FORMAT_TAG!r}")

    marker_keys = sorted(k for k in keys if k.endswith(".comfy_quant"))
    if len(marker_keys) != len(groups):
        raise SystemExit(
            f"marker coverage: {len(marker_keys)} markers for {len(groups)} "
            "source quantized groups"
        )
    ws_read = WeightSource.open(out_path)
    for prefix in sorted(groups):
        required = {
            prefix + ".weight": ("U8", None),
            prefix + ".weight_scale": ("U8", None),
            prefix + ".weight_scale_2": ("F32", [1]),
            prefix + ".comfy_quant": ("U8", None),
        }
        for k, (dtype, shape) in required.items():
            if k not in keys:
                raise SystemExit(f"marker group {prefix}: missing field {k}")
            got_dtype, got_shape = meta[k]
            if got_dtype != dtype:
                raise SystemExit(f"{k}: dtype {got_dtype}, expected {dtype}")
            if shape and got_shape != shape:
                raise SystemExit(f"{k}: shape {got_shape}, expected {shape}")
        out, half = meta[prefix + ".weight"][1]
        in_features = half * 2
        want_scale_shape = [_pad(out, 128), _pad(in_features // BLOCK, 4)]
        if meta[prefix + ".weight_scale"][1] != want_scale_shape:
            raise SystemExit(
                f"{prefix}.weight_scale shape {meta[prefix + '.weight_scale'][1]} "
                f"!= swizzled tile shape {want_scale_shape} "
                "(unswizzle_nvfp4_scales, nvfp4_quant.py:44-53)"
            )
        if in_features % BLOCK != 0:
            raise SystemExit(f"{prefix}: in_features {in_features} not divisible by {BLOCK}")
        if prefix + ".pre_quant_scale" in keys and \
                meta[prefix + ".pre_quant_scale"][1] != [in_features]:
            raise SystemExit(f"{prefix}.pre_quant_scale must be [in]")
        if prefix + ".bias" in keys and meta[prefix + ".bias"][1] != [out]:
            raise SystemExit(f"{prefix}.bias must be [out]")
        # no stray keys under a marker prefix beyond the contract fields
        allowed = {prefix + s for s in
                   (".weight", ".weight_scale", ".weight_scale_2",
                    ".comfy_quant", ".bias", ".pre_quant_scale")}
        stray = [k for k in keys if k.startswith(prefix + ".") and k not in allowed]
        if stray:
            raise SystemExit(f"stray keys under marker prefix {prefix}: {sorted(stray)[:5]}")
        # marker JSON must be exactly the nvfp4 tag the importer dispatches on
        blob = ws_read.get(prefix + ".comfy_quant", "cpu")
        conf = json.loads(bytes(blob.tolist()).decode("utf-8"))
        if conf != MARKER_CONF:
            raise SystemExit(f"{prefix}.comfy_quant decodes to {conf}, "
                             f"expected {MARKER_CONF}")
    produced = {p + ".weight" for p in groups} | set(plain)
    if produced != expected_release_names:
        raise SystemExit(
            "written key set diverges from the release-index expectation: "
            f"{len(produced ^ expected_release_names)} names differ"
        )
    return len(marker_keys), len(keys)


def _ensure_linear_tree(root, dotted, out_features, in_features):
    """Build nested nn.Module containers under root so
    root.get_submodule(dotted) resolves to a fresh meta nn.Linear -- the module
    shape import_comfy_quantized_layers attaches onto. Its own weight is never
    read (the importer deletes it and attaches nv4 buffers from the file)."""
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        child = getattr(parent, p, None)
        if child is None:
            child = torch.nn.Module()
            setattr(parent, p, child)
        parent = child
    setattr(parent, parts[-1],
            torch.nn.Linear(in_features, out_features, bias=False, device="meta"))


def validate_dequant_equality(src_file, out_path, groups, n_samples=12):
    """Contract Gate A: the packed byte order is validated by dequant equality,
    not by shape alone. For linears sampled across the first/middle/last
    decoder blocks, dequantising the raw source bytes with the toolkit decode
    must equal loading the written file through the REAL fork importer
    (comfy_quant_import nvfp4 branch, which swaps nibbles and unswizzles the
    scales) onto a matching nn.Linear and dequantising that. A wrong packed
    nibble order or a wrong scale swizzle diverges element for element. The
    importer is imported here so the module still loads with no fork load code."""
    from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
    from toolkit.util.convrot_quant import dequantize_nvfp4
    from toolkit.util.nvfp4_quant import Nvfp4Quantizer

    src = WeightSource.open(src_file)
    out = WeightSource.open(out_path)
    lay_re = re.compile(r"\.layers\.(\d+)\.")

    def _lkey(p):
        m = lay_re.search(p)
        return (int(m.group(1)) if m else -1, p)

    ordered = sorted(groups, key=_lkey)
    if not ordered:
        return 0, 0.0
    step = max(1, len(ordered) // (n_samples - 1)) if n_samples > 1 else 1
    picks = ordered[::step]
    if ordered[-1] not in picks:
        picks.append(ordered[-1])

    worst = 0.0
    for prefix in picks:
        f = groups[prefix]
        out_f, half_in = src.get(f[S_PACKED], "cpu").shape
        in_f = half_in * 2

        # source reference: raw source bytes attached directly and dequantised
        m_src = torch.nn.Linear(in_f, out_f, bias=False)
        Nvfp4Quantizer.attach_(
            m_src,
            packed=src.get(f[S_PACKED], "cpu"),
            scales=src.get(f[S_SCALE], "cpu"),
            pts=src.get(f[S_SCALE2], "cpu"),
        )
        w_src = dequantize_nvfp4(
            m_src.nv4_qdata, m_src.nv4_scales.view(torch.float8_e4m3fn),
            m_src.nv4_pts.view(torch.float32).reshape(()), out_f, in_f, torch.float32)

        # target: written file fields loaded through the real importer
        root = torch.nn.Module()
        _ensure_linear_tree(root, prefix, out_f, in_f)
        import_comfy_quantized_layers(root, {
            prefix + ".weight": out.get(prefix + ".weight", "cpu"),
            prefix + ".weight_scale": out.get(prefix + ".weight_scale", "cpu"),
            prefix + ".weight_scale_2": out.get(prefix + ".weight_scale_2", "cpu"),
            prefix + ".comfy_quant": out.get(prefix + ".comfy_quant", "cpu"),
        }, orig_dtype=torch.float32)
        m_tgt = root.get_submodule(prefix)
        w_tgt = dequantize_nvfp4(
            m_tgt.nv4_qdata, m_tgt.nv4_scales.view(torch.float8_e4m3fn),
            m_tgt.nv4_pts.view(torch.float32).reshape(()), out_f, in_f, torch.float32)

        if not torch.equal(m_src.nv4_qdata, m_tgt.nv4_qdata):
            raise SystemExit(
                f"{prefix}: dequant-equality packed mismatch -- the nibble order "
                "written is not the order the importer undoes")
        d = (w_src - w_tgt).abs().max().item()
        worst = max(worst, d)
        if not torch.allclose(w_src, w_tgt, rtol=1e-6, atol=1e-6):
            raise SystemExit(
                f"{prefix}: dequant-equality weight mismatch (max abs diff {d}) "
                "-- source-dequant vs import-dequant diverge")
    return len(picks), worst


def print_peak_rss():
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"peak RSS: {kb / 1024:.1f} MB")
    return kb / 1024


def main():
    ap = argparse.ArgumentParser(
        description="Streaming repack of a compressed-tensors nvfp4 Qwen3.5 "
        "text tower into one ComfyUI-format safetensors tagged "
        '{"format": "nvfp4"} (local paths only, no network).')
    ap.add_argument("--src", required=True,
                    help="source model.safetensors or local HF-style dir")
    ap.add_argument("--out", required=True, help="output .safetensors path")
    ap.add_argument("--release-index", required=True,
                    help="local path to the release text_encoder "
                         "model.safetensors.index.json (key names only)")
    ap.add_argument("--dev-layers", type=int, default=0,
                    help="dev pass: only layers 0..N-1 (0 = full tower)")
    ap.add_argument("--dev-zero-packed", action="store_true",
                    help="dev pass: zero-fill packed fp4 and skip the "
                         "dequant-equality gate (see module docstring; the "
                         "production path writes the source-nibble swap and "
                         "validates it against the importer load)")
    args = ap.parse_args()

    src_file = resolve_source_file(args.src)
    ws = WeightSource.open(src_file)
    keys = ws.keys()
    meta = source_meta(src_file)

    groups, plain, dropped = classify(keys)
    expected_all = release_expectation(args.release_index)

    if args.dev_layers:
        groups, plain = dev_filter(groups, plain, args.dev_layers)
        expected_all = _dev_keep(expected_all, args.dev_layers)
        print(f"DEV pass: layers 0..{args.dev_layers - 1}, "
              f"packed zero-filled={args.dev_zero_packed}")

    for prefix, fields in groups.items():
        assert_group_shapes(meta, prefix, fields)

    n_expected = assert_release_match(groups, plain, expected_all)

    print(f"source: {src_file}")
    print(f"source keys: {len(keys)}")
    print(f"quantized groups (4-field quadruple): {len(groups)}")
    print(f"plain kept tensors: {len(plain)}")
    for fam, n in sorted(dropped.items()):
        print(f"dropped {fam}: {n}")
    print(f"release-index kept names: {n_expected}")
    print("release-index match: PASS (names exact, per-family counts above)")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    n_written = repack(src_file, args.out, groups, plain, args.dev_zero_packed)
    n_markers, n_out_keys = validate_written(args.out, groups, plain, expected_all)
    print(f"written tensors: {n_written} (file keys {n_out_keys}, "
          f"markers {n_markers}, marker coverage walk: PASS)")

    if args.dev_zero_packed:
        print("dequant-equality (gate A): SKIPPED (--dev-zero-packed carries no weight)")
    else:
        n_eq, worst_eq = validate_dequant_equality(src_file, args.out, groups)
        print(f"dequant-equality (gate A): PASS on {n_eq} sampled linears "
              f"(max |source - import| = {worst_eq:.3e})")

    print_peak_rss()
    return 0


if __name__ == "__main__":
    sys.exit(main())
