"""flux2_vae_probe_runner: VAE-only phase-1 encode/decode harness.

mode=encode rides the real phase-1 cache pass (build_datasets, the model's
registry VAE load, dataset.cache_latents_all_latents) with the selected
compute precision arm, then copies the produced cache tensors into the
record and measures decode roundtrip quality and encode memory/time.
mode=compare reads two encode records' cache artifacts and reports latent
diffs.

Fixture identifiers are positional indices; no source file names are
written to records or logs.
"""

import argparse
import json
import math
import os
import sys
import time


def _load_with_meta(path):
    from safetensors import safe_open

    tensors, meta = {}, {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def _ordered_items(ds):
    return sorted(
        ds.file_list,
        key=lambda item: os.path.relpath(item.path, ds.dataset_path),
    )


def _rm_caches(datasets):
    n = 0
    for ds in datasets:
        for item in _ordered_items(ds):
            p = item.get_latent_path(recalculate=True)
            if os.path.exists(p):
                os.remove(p)
                n += 1
    print(f"fixt cold reset: deleted={n}", flush=True)
    return n


def _plain(val):
    while isinstance(val, (tuple, list)) and val:
        val = val[0]
    return val


def _canon_image(x):
    if x.dim() == 3:
        return x.unsqueeze(0)
    if x.dim() == 4:
        return x
    if x.dim() == 5 and x.shape[2] == 1:
        return x[:, :, 0]
    return None


def _db_float(orig, dec):
    import torch

    o, d = orig.float(), dec.float()
    if o.shape != d.shape:
        raise ValueError(f"shape mismatch {tuple(o.shape)} vs {tuple(d.shape)}")
    rms = (o - d).pow(2).mean().sqrt().item()
    return 999.0 if rms <= 0 else round(20.0 * math.log10(2.0 / rms), 1)


def _write_concat(orig, dec, path):
    import torch
    from PIL import Image

    o = ((orig.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0]
    d = ((dec.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0]
    canvas = torch.cat([o.permute(1, 2, 0), d.permute(1, 2, 0)], dim=1)
    Image.fromarray(canvas.numpy(), mode="RGB").save(path)


def _encode(args):
    import contextlib

    import torch
    import yaml

    sys.path.insert(0, os.getcwd())
    from toolkit.accelerator import get_accelerator
    from toolkit.basic import flush
    from toolkit.config_modules import ModelConfig
    from toolkit.data_loader import build_datasets
    from toolkit.util.get_model import get_model_class
    import extensions_built_in.diffusion_models  # registers model classes

    arm = args.arm
    if arm not in ("fp32", "bf16", "fp16"):
        print(f"probe arm refused: {arm!r}", flush=True)
        return 1

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    proc = cfg["config"]["process"][0]
    train = proc["train"]
    if "dtype" not in train:
        print("fixt unexplained diff: base template sets no train.dtype", flush=True)
        return 1

    mc = ModelConfig(**proc["model"])
    ModelClass = get_model_class(mc)
    device = get_accelerator().device
    dtype_str = str(train["dtype"])
    model = ModelClass(device=device, model_config=mc, dtype=dtype_str)
    print(f"probe arm={arm} model={ModelClass.__name__}", flush=True)

    raw = [dict(d) for d in proc["datasets"]]
    for d in raw:
        d["cache_latents"] = False
        d["cache_latents_to_disk"] = True
        d["cache_text_embeddings"] = False
    datasets, _ = build_datasets(
        raw,
        batch_size=int(train.get("batch_size", 1)),
        sd=model,
        defer_caching=True,
    )

    model.load_vae()
    _rm_caches(datasets)

    torch.manual_seed(20261029)
    print("fixt rng pinned: seed=20261029", flush=True)

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated() if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    if arm == "bf16":
        os.environ["FLUX2_VAE_ENC_FP32"] = "1"
        amp = torch.autocast("cuda", dtype=torch.bfloat16)
    elif arm == "fp32":
        os.environ["FLUX2_VAE_ENC_FP32"] = "1"
        amp = contextlib.nullcontext()
    else:
        os.environ.pop("FLUX2_VAE_ENC_FP32", None)
        amp = contextlib.nullcontext()
    t0 = time.perf_counter()
    with amp:
        for ds in datasets:
            if ds.is_caching_latents:
                ds.cache_latents_all_latents()
    if cuda:
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() if cuda else 0
    peak_reserved = torch.cuda.max_memory_reserved() if cuda else 0

    cache_dir = os.path.join(args.artifacts, "cache")
    manifest = {}
    fixtures = []
    for i, ds in enumerate(datasets):
        for j, item in enumerate(_ordered_items(ds)):
            p = item.get_latent_path(recalculate=True)
            key = f"ds{i}/item_{j:04d}.safetensors"
            if not os.path.exists(p):
                print(
                    f"fixt unexplained diff: no cache file for ds{i}/item_{j:04d}",
                    flush=True,
                )
                continue
            blob = open(p, "rb").read()
            dst = os.path.join(cache_dir, key)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(blob)
            tensors, meta = _load_with_meta(dst)
            manifest[key] = {
                "bytes": len(blob),
                "keys": sorted(tensors),
                "shapes": {k: list(v.shape) for k, v in tensors.items()},
                "dtypes": {k: str(v.dtype) for k, v in tensors.items()},
                "meta": {
                    k: meta.get(k)
                    for k in ("num_frames", "latent_space_version")
                },
            }
            fixtures.append((i, j, key))

    with open(os.path.join(args.artifacts, "cache_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("fixt encode pass complete", flush=True)

    concat_dir = os.path.join(args.artifacts, "concat")
    os.makedirs(concat_dir, exist_ok=True)
    rows = []
    dbs = []
    concats = 0
    fp32_ok = 0
    nonfinite = 0
    unexplained = 0
    total = len(manifest)
    decode_wall = None
    decode_peak = None
    decode_base = None
    decode_reserved = None

    if args.skip_roundtrip:
        fp32_ok = sum(
            1
            for row in manifest.values()
            if row["dtypes"].get("latent") == "torch.float32"
        )
        print("fixt roundtrip skipped", flush=True)
    else:
        if args.decode_arm == "fp32":
            os.environ["FLUX2_VAE_DEC_FP32"] = "1"
        else:
            os.environ.pop("FLUX2_VAE_DEC_FP32", None)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        decode_base = torch.cuda.memory_allocated() if cuda else 0
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t_dec = time.perf_counter()
        with torch.no_grad():
            for i, ds in enumerate(datasets):
                ds.dataset_config.load_image_when_caching_latents = True
                for j, item in enumerate(_ordered_items(ds)):
                    key = f"ds{i}/item_{j:04d}.safetensors"
                    if key not in manifest:
                        continue
                    artifact = os.path.join(cache_dir, key)
                    state, _ = _load_with_meta(artifact)
                    latent = state.get("latent")
                    if latent is None:
                        print(
                            f"fixt unexplained diff: no latent tensor for ds{i}/item_{j:04d}",
                            flush=True,
                        )
                        unexplained += 1
                        continue
                    if str(latent.dtype) == "torch.float32":
                        fp32_ok += 1
                    if not torch.isfinite(latent).all():
                        nonfinite += 1
                        print(
                            f"fixt unexplained diff: nonfinite latent for ds{i}/item_{j:04d}",
                            flush=True,
                        )
                    if latent.dim() == 3:
                        latent = latent.unsqueeze(0)
                    latent = latent.to(device)
                    dec = _plain(model.decode_latents(model._to_train_layout(latent)))
                    dec = _canon_image(dec.detach().float().cpu())
                    item.load_and_process_image(ds.transform, only_load_latents=False)
                    orig = item.tensor
                    orig = (
                        _canon_image(orig.detach().float().cpu())
                        if orig is not None
                        else None
                    )
                    if dec is None or orig is None or tuple(dec.shape) != tuple(orig.shape):
                        print(
                            f"fixt unexplained diff: decode shape mismatch for ds{i}/item_{j:04d}",
                            flush=True,
                        )
                        unexplained += 1
                        del latent, dec, orig
                        flush(garbage_collect=False)
                        continue
                    try:
                        db = _db_float(orig, dec)
                    except ValueError as e:
                        print(
                            f"fixt unexplained diff: roundtrip shape for ds{i}/item_{j:04d}: {e}",
                            flush=True,
                        )
                        unexplained += 1
                        del latent, dec, orig
                        flush(garbage_collect=False)
                        continue
                    dbs.append(db)
                    _write_concat(
                        orig,
                        dec,
                        os.path.join(
                            concat_dir, f"item_{i}_{j:04d}_orig_vs_decoded.png"
                        ),
                    )
                    concats += 1
                    rows.append(
                        {
                            "item": key,
                            "latent_shape": list(state["latent"].shape),
                            "latent_dtype": str(state["latent"].dtype),
                            "roundtrip_db": db,
                        }
                    )
                    del latent, dec, orig
                    flush(garbage_collect=False)
        if cuda:
            torch.cuda.synchronize()
        decode_wall = time.perf_counter() - t_dec
        decode_peak = torch.cuda.max_memory_allocated() if cuda else 0
        decode_reserved = torch.cuda.max_memory_reserved() if cuda else 0

    print(f"fixt latent dtype float32: {fp32_ok}/{total}", flush=True)
    if dbs:
        print(f"fixt roundtrip dB min {min(dbs)}", flush=True)
    if not args.skip_roundtrip:
        print(f"fixt concat written: {concats}", flush=True)
        print(
            "fixt decode stats: "
            f"wall_s={decode_wall:.3f} "
            f"peak_alloc_mb={decode_peak / 2**20:.1f} "
            f"peak_delta_mb={max(0, decode_peak - decode_base) / 2**20:.1f} "
            f"peak_reserved_mb={decode_reserved / 2**20:.1f}",
            flush=True,
        )
    print(
        "fixt encode stats: "
        f"wall_s={wall_s:.3f} "
        f"peak_alloc_mb={peak_alloc / 2**20:.1f} "
        f"peak_delta_mb={max(0, peak_alloc - base_alloc) / 2**20:.1f} "
        f"peak_reserved_mb={peak_reserved / 2**20:.1f}",
        flush=True,
    )
    if unexplained:
        print(
            f"fixt unexplained diff: {unexplained} fixture processing errors",
            flush=True,
        )

    out = {
        "mode": "encode",
        "arm": arm,
        "fixt_items": total,
        "encode_wall_s": round(wall_s, 3),
        "encode_peak_cuda_mb": round(peak_alloc / 2**20, 1),
        "encode_peak_delta_mb": round(
            max(0, peak_alloc - base_alloc) / 2**20, 1
        ),
        "encode_peak_reserved_mb": round(peak_reserved / 2**20, 1),
        "decode_wall_s": round(decode_wall, 3) if decode_wall is not None else None,
        "decode_peak_cuda_mb": (
            round(decode_peak / 2**20, 1) if decode_peak is not None else None
        ),
        "decode_peak_delta_mb": (
            round(max(0, decode_peak - decode_base) / 2**20, 1)
            if decode_peak is not None
            else None
        ),
        "decode_peak_reserved_mb": (
            round(decode_reserved / 2**20, 1)
            if decode_reserved is not None
            else None
        ),
        "roundtrip_db_min": min(dbs) if dbs else None,
        "fixt_nonfinite": nonfinite,
        "concats": concats,
        "latent_dtype_fp32": f"{fp32_ok}/{total}",
        "rows": rows,
    }
    with open(os.path.join(args.artifacts, "fixt.json"), "w") as f:
        json.dump(out, f, indent=1)

    model.vae = None
    flush(garbage_collect=False)
    if concats == 0 and total > 0 and not args.skip_roundtrip:
        print("fixt unexplained diff: no concat artifacts written", flush=True)
        return 1
    return 1 if unexplained else 0


def _compare(args):
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, os.getcwd())
    from tools.runtool.runner import get_runs_root

    runs_root = get_runs_root()
    rows = {}
    for tag in ("a", "b"):
        rid = getattr(args, f"run_{tag}")
        if not rid:
            print(f"compare refused: missing --run-{tag}", flush=True)
            return 1
        root = os.path.join(runs_root, rid)
        if not os.path.exists(os.path.join(root, "manifest.json")):
            print(f"compare refused: no record {rid!r}", flush=True)
            return 1
        with open(os.path.join(root, "manifest.json")) as f:
            man = json.load(f)
        if man.get("suite") != "flux2_vae_probe":
            print(f"compare refused: {tag} suite is not flux2_vae_probe", flush=True)
            return 1
        if (man.get("params") or {}).get("mode") != "encode":
            print(f"compare refused: {tag} is not mode=encode", flush=True)
            return 1
        with open(os.path.join(root, "artifacts", "cache_manifest.json")) as f:
            manifest = json.load(f)
        rows[tag] = (
            rid,
            (man.get("params") or {}).get("dataset"),
            manifest,
            os.path.join(root, "artifacts", "cache"),
        )

    (ida, dsa, ma, ca), (idb, dsb, mb, cb) = rows["a"], rows["b"]
    if dsa == dsb:
        print(
            "compare refused: both records share one dataset key; "
            "use separate tool dataset copies per arm",
            flush=True,
        )
        return 1

    unexplained = 0
    for k in sorted(set(ma) - set(mb)) + sorted(set(mb) - set(ma)):
        print(f"fixt unexplained diff: cache file present in only one arm: {k}", flush=True)
        unexplained += 1

    tot = 0.0
    n = 0
    max_diff = 0.0
    nonfinite = 0
    ref_absmax = 0.0
    per_key = {}
    for key in sorted(set(ma) & set(mb)):
        ra, rb = ma[key], mb[key]
        if ra["shapes"] != rb["shapes"] or ra["dtypes"] != rb["dtypes"]:
            print(
                f"fixt unexplained diff: shape/dtype mismatch {key}: "
                f"{ra['shapes']}/{ra['dtypes']} vs {rb['shapes']}/{rb['dtypes']}",
                flush=True,
            )
            unexplained += 1
            continue
        ta = load_file(os.path.join(ca, key), device="cpu")
        tb = load_file(os.path.join(cb, key), device="cpu")
        for k in sorted(set(ta) & set(tb)):
            a, b = ta[k].float(), tb[k].float()
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                nonfinite += 1
                print(
                    f"fixt unexplained diff: nonfinite values in {key}:{k}",
                    flush=True,
                )
            d = (a - b).abs()
            kmax = d.max().item() if d.numel() else 0.0
            kmean = d.mean().item() if d.numel() else 0.0
            per_key[f"{key}:{k}"] = {"max": kmax, "mean": kmean}
            tot += kmean
            n += 1
            max_diff = max(max_diff, kmax)
            ref_absmax = max(ref_absmax, a.abs().max().item() if a.numel() else 0.0)

    mean_diff = tot / n if n else 0.0
    rel = max_diff / ref_absmax if ref_absmax > 0 else 0.0
    print(
        f"fixt diff: max={max_diff:.6g} mean={mean_diff:.6g} rel={rel:.6g}",
        flush=True,
    )

    pixel_max = 0.0
    pixel_sum = 0.0
    pixel_n = 0
    pixel_items = 0
    concat_a = os.path.join(runs_root, ida, "artifacts", "concat")
    concat_b = os.path.join(runs_root, idb, "artifacts", "concat")
    if os.path.isdir(concat_a) and os.path.isdir(concat_b):
        import numpy as np
        from PIL import Image

        names_a = sorted(
            n for n in os.listdir(concat_a) if n.endswith("_orig_vs_decoded.png")
        )
        names_b = set(os.listdir(concat_b))
        for name in names_a:
            if name not in names_b:
                print(
                    f"fixt unexplained diff: concat present in only one arm: {name}",
                    flush=True,
                )
                unexplained += 1
                continue
            ia = np.asarray(Image.open(os.path.join(concat_a, name)).convert("RGB"), dtype=np.float32)
            ib = np.asarray(Image.open(os.path.join(concat_b, name)).convert("RGB"), dtype=np.float32)
            if ia.shape != ib.shape:
                print(
                    f"fixt unexplained diff: concat shape mismatch {name}: {ia.shape} vs {ib.shape}",
                    flush=True,
                )
                unexplained += 1
                continue
            half = ia.shape[1] // 2
            da, db = ia[:, half:], ib[:, half:]
            d = np.abs(da - db)
            pixel_max = max(pixel_max, float(d.max()))
            pixel_sum += float(d.sum())
            pixel_n += int(d.size)
            pixel_items += 1
    pixel_mean = pixel_sum / pixel_n if pixel_n else 0.0
    if pixel_mean > 0:
        pixel_psnr = 10.0 * math.log10((255.0 * 255.0) / (pixel_mean * pixel_mean))
    else:
        pixel_psnr = 999.0 if pixel_items else None
    if pixel_items:
        print(
            f"fixt pixel diff: max={pixel_max:.6g} mean={pixel_mean:.6g} psnr={pixel_psnr:.4g}",
            flush=True,
        )

    out = {
        "mode": "compare",
        "run_a": ida,
        "run_b": idb,
        "fixt_items": len(set(ma) & set(mb)),
        "fixt_diff_max": round(max_diff, 8),
        "fixt_diff_mean": round(mean_diff, 10),
        "fixt_diff_max_rel": round(rel, 10),
        "fixt_pixel_diff_max": round(pixel_max, 4),
        "fixt_pixel_diff_mean": round(pixel_mean, 6),
        "fixt_pixel_psnr_db": round(pixel_psnr, 3) if pixel_psnr is not None else None,
        "fixt_pixel_items": pixel_items,
        "fixt_nonfinite": nonfinite,
        "rows": per_key,
    }
    with open(os.path.join(args.artifacts, "compare.json"), "w") as f:
        json.dump(out, f, indent=1)
    return 1 if unexplained else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=("encode", "compare"))
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--arm", default="fp32")
    ap.add_argument("--decode-arm", default="fp32", choices=("fp32", "fp16"))
    ap.add_argument("--run-a", default=None)
    ap.add_argument("--run-b", default=None)
    ap.add_argument("--skip-roundtrip", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.artifacts, exist_ok=True)
    if args.mode == "encode":
        return _encode(args)
    return _compare(args)


if __name__ == "__main__":
    sys.exit(main())
