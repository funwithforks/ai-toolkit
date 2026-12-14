import torch
import torch.nn.functional as F
from transformers import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLTextModel,
)

from .._mixin import OstrisTransformersMixin


def patch_qwen_vl_patch_embed(model) -> int:
    """Qwen-VL's vision patch_embed is a Conv3d whose kernel == stride, i.e. a plain
    linear projection of each flattened patch. bf16 Conv3d has no fast cuDNN kernel and
    falls back to a slow, GPU-underutilizing path. Swap it for the equivalent F.linear
    (a GEMM). The weight is read lazily so this survives later .to(device)/dtype moves.
    Returns the number of patch_embed modules patched."""
    patched = 0
    for module in model.modules():
        proj = getattr(module, "proj", None)
        if isinstance(proj, torch.nn.Conv3d) and tuple(proj.kernel_size) == tuple(
            proj.stride
        ):

            def fast_forward(hidden_states, _proj=proj):
                w = _proj.weight.reshape(_proj.weight.shape[0], -1)
                x = hidden_states.view(-1, w.shape[1]).to(w.dtype)
                return F.linear(x, w, _proj.bias)

            module.forward = fast_forward
            patched += 1
    return patched


class Qwen3VLTextEncoder(Qwen3VLForConditionalGeneration, OstrisTransformersMixin):
    """Qwen3-VL conditioning stack (krea2, mageflow, nucleus_image, ideogram4,
    minimax_h3, ...). Loads from a checkpoint's text_encoder/ subfolder or a
    raw Qwen repo (pass subfolder=\"\" for the latter)."""

    aitk_subfolder = "text_encoder"
    aitk_processor_subfolder = "processor"

    # comfy repacks of this encoder, keyed by source repo: the krea2 file
    # is a text-tower repack (fp8-scaled), the H3 file is the 32B nvfp4/awq
    # one. A job only sees the candidates of the repo its name_or_path
    # points at (or its model's comfy_repo default).
    aitk_comfy_repo = "Comfy-Org/Krea-2"
    aitk_comfy_weight_names = {
        "Comfy-Org/Krea-2": [
            "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        ],
        "Comfy-Org/MiniMax-H3": [
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        ],
        # MiniMax-H3-Image: the same 32B Qwen3-VL, int8 convrot repack (the
        # image arch ships this variant only; the image edit labels and the
        # 4096-token prompt cap live in the conditioning, not the encoder)
        "Comfy-Org/MiniMax-H3-Image": [
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        ],
        # FastH3 repack carries the same 32B encoder files at the same
        # repo-relative paths (mirrored from MiniMax-H3)
        "FastVideo/FastVideo-FastH3-Comfy": [
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        ],
    }

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        """Comfy repacks of this encoder are text-tower-only files. The fp8
        repack keys sit at ``model.layers.*`` (Qwen3VLTextModel layout) while
        this class nests the decoder at ``model.language_model.layers.*`` —
        remap that prefix. The int8 convrot repacks are already stored in the
        nested layout and only need the tied lm_head below. Hub-repo files
        carry neither layout marker and pass through untouched."""
        has_flat = any(k.startswith("model.layers.") for k in state_dict)
        has_nested = any(k.startswith("model.language_model.layers.") for k in state_dict)
        if not has_flat and not has_nested:
            return state_dict
        if has_flat:
            converted = {}
            for key, value in state_dict.items():
                if key.startswith("model.visual."):
                    # the visual tower rides along in this repack; it is dropped
                    # after load (drop_vision_tower), its prefix already matches
                    converted[key] = value
                elif key.startswith("model."):
                    key = "model.language_model." + key[len("model."):]
                converted[key] = value
            state_dict = converted
        # comfy files drop the tied lm_head; strict load wants the key. When
        # the embedding table is quantized, tie the whole quantized group
        # (weight + scale + marker) instead and let the comfy-quant import
        # build the head like any other quantized linear.
        embed = state_dict.get("model.language_model.embed_tokens.weight")
        if embed is not None and "lm_head.weight" not in state_dict:
            if embed.is_floating_point():
                state_dict["lm_head.weight"] = embed
            else:
                for suffix in ("weight", "weight_scale", "comfy_quant"):
                    src = state_dict.get(f"model.language_model.embed_tokens.{suffix}")
                    if src is not None:
                        state_dict[f"lm_head.{suffix}"] = src
        return state_dict

    @classmethod
    def get_transformer_block_names(cls):
        return ["model.language_model.layers"]

    def drop_vision_tower(self):
        """Text-only conditioning: the vision tower is dead weight — drop it to
        free VRAM and skip loading its (bf16-slow) Conv3d patch_embed."""
        if getattr(self.model, "visual", None) is not None:
            self.model.visual = None
        return self

    def patch_vision_patch_embed(self) -> int:
        """Keep the vision tower (reference images ride into the embeddings)
        but swap its Conv3d patch_embed for an equivalent GEMM."""
        return patch_qwen_vl_patch_embed(self)


class Qwen3VLModelEncoder(Qwen3VLModel, OstrisTransformersMixin):
    """The inner Qwen3-VL base model (what AutoModel resolves): its
    last_hidden_state is the instruction feature boogu_image / ideogram4
    consume."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    # comfy repacks keyed by source repo: the Ideogram 4.6 package ships the
    # stock 8B instruction encoder it conditions on, bf16 and int8 convrot
    aitk_comfy_weight_names = {
        "ideogram-ai/Ideogram-4.6-dev-Comfy": [
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "text_encoders/qwen3vl_8b_bf16.safetensors",
        ],
    }

    @classmethod
    def get_transformer_block_names(cls):
        return ["language_model.layers"]

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        # this class is the inner Qwen3VLModel: submodules are visual +
        # language_model{embed_tokens, layers, norm}; consumers read
        # language_model hidden states and there is no lm_head. Comfy
        # repacks built from the conditional wrapper ship the language
        # stack under model.{embed_tokens,layers,norm}, the vision tower
        # under model.visual, and an lm_head this class cannot attach
        # (verified on the shipped Ideogram 4.6 text encoder header).
        # Re-key that wrapper layout; inner-layout files pass untouched.
        if not any(k.startswith("model.layers.") for k in state_dict):
            return state_dict
        out = {}
        for k, v in state_dict.items():
            if k.startswith("lm_head.") or k == "lm_head":
                continue
            if k.startswith("model.visual."):
                out[k[len("model."):]] = v
            elif k.startswith("model."):
                out["language_model." + k[len("model."):]] = v
            else:
                out[k] = v
        return out

    def drop_vision_tower(self):
        if getattr(self, "visual", None) is not None:
            self.visual = None
        return self

    def patch_vision_patch_embed(self) -> int:
        return patch_qwen_vl_patch_embed(self)


class Qwen3VLTextOnlyEncoder(Qwen3VLTextModel, OstrisTransformersMixin):
    """The Qwen3-VL text tower alone (prx_pixel)."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    @classmethod
    def get_transformer_block_names(cls):
        return ["layers"]
