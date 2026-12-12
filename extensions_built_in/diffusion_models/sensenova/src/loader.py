"""SenseNova U1.6 door registration and one-pass streaming load.

The shipped Comfy-Org file carries both Qwen3-8B-class stacks in one
physical checkpoint: generation rides ``fm_modules.*`` plus the
``_mot_gen`` copy of ``language_model.model.*``, understanding rides
``language_model.model.*`` without ``_mot_gen`` plus
``vision_model.embeddings.*``. The pure key functions below split the
file's key space exactly like the vendor loader; ``load_halves`` opens
the file once and streams every tensor of both module trees straight onto
its target device (peak host ram: the largest tensor, never the file).
``.comfy_quant`` markers ride the standard door import module-at-a-time.

File resolution goes through the shared comfy door on the component
classes' tables (``transformer.py``, ``prefix_encoder.py``): local-first,
downloaded into the comfy layout under MODELS_PATH only when absent.
"""

import torch

COMFY_REPO = "Comfy-Org/SenseNova-U1"
VENDOR_REPO = "sensenova/SenseNova-U1.6-8B-MoT"
# the one registered candidate: the int8 ConvRot repack is the shipped
# trainable identity. The bf16 twin is deliberately unregistered (a
# quantize-none run must never rank it first) and stays reachable only
# through the <component>_path override
INT8_FILE = "checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors"

# ComfyUI runtime hints, not weights (the batched door drops them too)
_RUNTIME_HINT_SUFFIX = ".comfy_attention.config"


def generation_key(key: str):
    """Vendor file key -> SenseNovaTransformer module key. None when the key
    belongs to the understanding half or is a runtime hint."""
    if key.endswith(_RUNTIME_HINT_SUFFIX):
        return None
    if key.startswith("fm_modules."):
        key = key[len("fm_modules."):]
        key = key.replace("vision_model_mot_gen.embeddings.", "patch_embed.", 1)
        return key.replace("fm_head.", "head.", 1)
    if key.startswith("language_model.model.") and "_mot_gen" in key:
        return key[len("language_model.model."):].replace("_mot_gen", "")
    return None


def prefix_key(key: str):
    """Vendor file key -> SenseNovaPrefixEncoder module key. None when the key
    belongs to the generation half, is an unused lm_head, or is a runtime hint."""
    if key.endswith(_RUNTIME_HINT_SUFFIX):
        return None
    if key.startswith("vision_model.embeddings."):
        return key.replace("vision_model.embeddings.", "vision_model.", 1)
    if key.startswith("language_model.model.") and "_mot_gen" not in key:
        return key
    return None


def _plans(source):
    """One pass of the file's key list -> (transformer plan, prefix plan):
    module key -> (source, file key) per half. Nothing is read beyond the
    header key list."""
    t_plan, p_plan = {}, {}
    for file_key in source.keys():  # noqa: SIM118 -- WeightSource header API, not a dict
        mapped = generation_key(file_key)
        if mapped is not None:
            t_plan[mapped] = (source, file_key)
            continue
        mapped = prefix_key(file_key)
        if mapped is not None:
            p_plan[mapped] = (source, file_key)
    return t_plan, p_plan


def _shape_view(plan):
    """Header-only {module key: tensor layout} view for the config sniff:
    params_from_state_dict reads .shape only, so no tensor is faulted."""
    return {
        mod_key: source.tensor_meta(file_key)
        for mod_key, (source, file_key) in plan.items()
    }


def resolve_checkpoint_path(
    name_or_path: str = COMFY_REPO,
    *,
    qtype=None,
    override_path=None,
    hf_token=None,
    status_fn=None,
):
    """Resolve the both-halves file through the component door tables.

    ``override_path`` (the ``<component>_path`` model_kwargs convention)
    short-circuits the search -- the only route to the unregistered bf16
    twin. Raises when nothing is registered for the request."""
    from .transformer import SenseNovaTransformer as _RegisteredTransformer

    path = _RegisteredTransformer.resolve_comfy_weights(
        name_or_path,
        qtype=qtype,
        override_path=override_path,
        hf_token=hf_token,
        status_fn=status_fn,
        component="transformer",
    )
    if path is None:
        raise ValueError(
            f"no registered comfy file for {name_or_path!r}: SenseNova loads "
            f"{COMFY_REPO} or {VENDOR_REPO} (int8 ConvRot repack), or an "
            "explicit transformer_path override"
        )
    return path


def _stream_half(module, plan, device, name, orig_dtype):
    """Stream one half's plan into a built module and apply the mixed-file
    post load when the half landed pre-quantized."""
    from toolkit.util.mixed_precision import attach_per_op_casting, pin_stored_fp32
    from toolkit.util.weight_stream import plain_stream_load

    num_quantized = plain_stream_load(
        module, plan, device, name, orig_dtype=orig_dtype
    )
    if num_quantized:
        attach_per_op_casting(module)
        pin_stored_fp32(module)
        module.aitk_is_quantized = True
    return num_quantized


def load_component(component, path, device, *, orig_dtype=torch.bfloat16):
    """Stream one half of the both-halves file into a freshly built meta
    shell (``component`` is the door role: "transformer" or
    "text_encoder"). Each phase touches only its half's keys; quantize/
    offload placement policy (``aitk_post_load``) belongs to the holder."""
    from toolkit.basic import flush
    from toolkit.util.weight_source import WeightSource

    from .prefix_encoder import SenseNovaPrefixEncoder as _RegisteredPrefixEncoder
    from .transformer import SenseNovaTransformer as _RegisteredTransformer

    if component == "transformer":
        cls, pick, name = _RegisteredTransformer, 0, "SenseNovaTransformer"
    elif component == "text_encoder":
        cls, pick, name = _RegisteredPrefixEncoder, 1, "SenseNovaPrefixEncoder"
    else:
        raise ValueError(
            f'unknown SenseNova component {component!r}; expected "transformer" '
            'or "text_encoder"'
        )
    source = WeightSource.open(str(path))
    plan = _plans(source)[pick]
    module = cls.aitk_from_config(
        cls.aitk_config_from_state_dict(_shape_view(plan))
    )
    _stream_half(module, plan, device, name, orig_dtype)
    del plan
    flush()
    return module


def load_halves(path, transformer_device, prefix_device, *, orig_dtype=torch.bfloat16):
    """Stream both halves from one opened file into freshly built meta shells.

    Returns ``(transformer, prefix_encoder, quantized_transformer,
    quantized_prefix)``; a half that lands pre-quantized gets the
    mixed-file post load (per-op input casting, stored-fp32 pinned) and
    ``aitk_is_quantized``. This streams as-shipped onto the given devices;
    quantize/offload placement policy (``aitk_post_load``) belongs to the
    holder. Unfilled module params raise (the stream rail's meta scan is the
    strict-load stand-in); unmapped file keys are dropped per the key
    functions' documented exclusions."""
    from toolkit.basic import flush
    from toolkit.util.weight_source import WeightSource

    from .prefix_encoder import SenseNovaPrefixEncoder as _RegisteredPrefixEncoder
    from .transformer import SenseNovaTransformer as _RegisteredTransformer

    source = WeightSource.open(str(path))
    t_plan, p_plan = _plans(source)

    transformer = _RegisteredTransformer.aitk_from_config(
        _RegisteredTransformer.aitk_config_from_state_dict(_shape_view(t_plan))
    )
    prefix_encoder = _RegisteredPrefixEncoder.aitk_from_config(
        _RegisteredPrefixEncoder.aitk_config_from_state_dict(_shape_view(p_plan))
    )

    n_t = _stream_half(
        transformer, t_plan, transformer_device, "SenseNovaTransformer", orig_dtype
    )
    n_p = _stream_half(
        prefix_encoder, p_plan, prefix_device, "SenseNovaPrefixEncoder", orig_dtype
    )
    del t_plan, p_plan
    flush()
    return transformer, prefix_encoder, n_t, n_p


def load_tokenizer():
    """Qwen2 tokenizer from the vendor repo (tokenizer files bypass the comfy
    door; local-first cache like every hub fetch, validated for completeness)."""
    from transformers import Qwen2Tokenizer

    from toolkit.models.v2._mixin import OstrisModelMixin

    return OstrisModelMixin._local_first(
        Qwen2Tokenizer.from_pretrained,
        VENDOR_REPO,
        validate=OstrisModelMixin._tokenizer_complete,
    )
