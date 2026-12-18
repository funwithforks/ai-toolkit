"""MAGI-2 phase-1/2 holder: video+audio flow-matching model on the fork's
phased-loading contract.

Video latents resolve through the registry's existing ``wan_2.2_vae`` id
(the 48-channel Wan2.2 TI2V vae) so every model declaring it shares one
cache namespace; clip audio encodes through the second identity
(``audio_vae_id``) into the clip-tied sidecar. The text encoder is the
release's Qwen3.5-27B tower (64 layers, hidden 5120) loaded as a
62-layer truncated stack -- ``hidden_states[-3]`` of the producer is the
output of layer 62, taken pre-final-norm -- from the local-only nvfp4
comfy repack, attached as shipped (no quantization code runs). The
transformer is the 40-layer MoE DiT (T1-vendored arch, T2 loader): the
~9.95 GiB static portion streams as-shipped onto the compute device
first, and the 56.95 GiB packed-nvfp4 expert tier is either resident
(workstation) or row-addressed from disk via ``src/magi2_experts.py``
(model_kwargs ``expert_offload``, the 32 GB desktop); a resident load
that cannot fit the detected card refuses loud with the byte math.

The TE weights are a named exception to the comfy-door rule: the nvfp4
repack of this 27B tower is hosted by no repo (it predates nvfp4
popularity and is regenerable with
``scripts/repack_qwen35_nvfp4_comfy.py`` from the ``Qwen3.5-27B-NVFP4``
source), so it resolves as ``MODELS_PATH/text_encoders/<file>`` directly
and the config/tokenizer as ``MODELS_PATH/text_encoder/``. A missing file
fails loud with the regeneration command, never a silent hub download of
something else.
"""

import atexit
import base64
import json
import os
import queue
import sys
import threading
import time
from functools import partial
from typing import TYPE_CHECKING

import torch

from toolkit.basic import flush
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.samplers.custom_flowunipc_sampler import (
    FlowUniPCMultistepScheduler,
)

from .src import packing
from .src.magi2_caption import normalize_prompt
from .src.magi2_sampler import Magi2PreviewSampler

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

_ROUTE_QUEUE = None
_ROUTE_THREAD = None
_ROUTE_LOCK = threading.Lock()


def _route_writer_loop(q):
    while True:
        item = q.get()
        if item is None:
            return
        call, items, layers = item
        encoded = {}
        for k, v in layers.items():
            if not isinstance(v, (bytes, bytearray)):
                if torch.cuda.is_available() and v.is_cuda:
                    torch.cuda.synchronize(v.device)
                offs = v.tolist()
                bm = bytearray((len(offs) - 1 + 7) // 8)
                for e in range(len(offs) - 1):
                    if offs[e + 1] > offs[e]:
                        bm[e >> 3] |= 1 << (e & 7)
                v = bytes(bm)
            encoded[k] = base64.b64encode(v).decode()
        payload = json.dumps({
            "call": call,
            "items": items,
            "layers": encoded,
        }, separators=(",", ":"))
        sys.stdout.write("magi2 route " + payload + "\n")
        sys.stdout.flush()


def _enqueue_route_record(call, items, layers):
    global _ROUTE_QUEUE, _ROUTE_THREAD
    with _ROUTE_LOCK:
        if _ROUTE_QUEUE is None:
            _ROUTE_QUEUE = queue.SimpleQueue()
        if _ROUTE_THREAD is None:
            _ROUTE_THREAD = threading.Thread(
                target=_route_writer_loop, args=(_ROUTE_QUEUE,),
                name="magi2-route-writer", daemon=True)
            _ROUTE_THREAD.start()
        q = _ROUTE_QUEUE
    q.put((call, items, layers))


def _drain_route_writer():
    global _ROUTE_THREAD
    with _ROUTE_LOCK:
        q = _ROUTE_QUEUE
        t = _ROUTE_THREAD
        _ROUTE_THREAD = None
    if q is not None and t is not None and t.is_alive():
        q.put(None)
        t.join(timeout=5.0)


atexit.register(_drain_route_writer)

# CJK isolation pre-tokenizer, the release trainer's exact ranges
# (vendor qwen35.py:237-246): these codepoints split as single characters
# before the stock pre-tokenizer runs.
_CJK_RANGES = [
    (0x1100, 0x11FF),      # Hangul Jamo
    (0x2E80, 0xA4CF),      # CJK radicals / symbols / main ideographs / Yi
    (0xA840, 0xD7AF),      # Hangul Syllables + others
    (0xF900, 0xFAFF),      # CJK Compatibility Ideographs
    (0xFE30, 0xFE4F),      # CJK Compatibility Forms
    (0xFF65, 0xFFDC),      # Halfwidth Katakana
    (0x20000, 0x2FFFF),    # CJK Extension planes
]


def _cjk_pattern() -> str:
    parts = []
    for start, end in _CJK_RANGES:
        parts.append(f"{chr(start)}-{chr(end)}")
    return "([" + "".join(parts) + "])"


_CJK_PRETOKENIZER_PATTERN = _cjk_pattern()


def magi2_save_video_function(
    self, image, count=0, max_count=0, **kwargs
):
    """Save one staged sample dict ({video, fps, audio, audio_sample_rate,
    output_path}) as mp4: PyAV libx264 at the fractional frame rate, the
    waveform through soundfile, then a system-ffmpeg mux
    (``-c:v copy -c:a aac``, replace-then-remove). A failed mux raises;
    without audio the video saves alone.

    Based on the MAGI-2 preview release writer chain (Apache-2.0,
    Copyright (c) 2026 SandAI)."""
    from fractions import Fraction

    import av
    import numpy as np

    image["output_path"] = self.get_image_path(count, max_count)
    os.makedirs(os.path.dirname(image["output_path"]), exist_ok=True)
    frames = image["video"]
    if torch.is_tensor(frames):
        frames = frames.cpu().numpy()
    else:
        frames = np.asarray(frames)
    fps = float(image["fps"])
    audio = image.get("audio", None)
    audio_sample_rate = image.get("audio_sample_rate", None)

    container = av.open(image["output_path"], mode="w")
    try:
        stream = container.add_stream(
            "libx264", rate=Fraction(fps).limit_denominator(1024))
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        for frame_array in frames:
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frame_array), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    if audio is None:
        flush()
        return

    import subprocess

    import soundfile as sf

    if torch.is_tensor(audio):
        samples = audio.detach().cpu().float().numpy()
    else:
        samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[0] != 2:
        raise ValueError(
            f"magi2: expected stereo (2, samples) audio, got "
            f"{tuple(samples.shape)}")
    if audio_sample_rate is None:
        raise ValueError("magi2: audio_sample_rate is required with audio")
    rate = int(audio_sample_rate)
    wav_path = image["output_path"] + ".wav"
    sf.write(wav_path, samples.T, rate)  # soundfile wants (samples, 2)
    muxed_path = image["output_path"] + ".av.mp4"
    r = subprocess.run(
        ["ffmpeg", "-i", image["output_path"], "-i", wav_path,
         "-map", "0:v:0", "-map", "1:a:0",
         "-c:v", "copy", "-c:a", "aac",
         "-y", muxed_path, "-loglevel", "error"],
        capture_output=True, text=True, check=False)
    ok = r.returncode == 0
    if ok:
        os.replace(muxed_path, image["output_path"])
    for leftover in (wav_path, muxed_path):
        if os.path.exists(leftover):
            os.remove(leftover)
    if not ok:
        # loud, per the producer's own failure line plus the raising rule:
        # a sample whose audio track could not be muxed is a failed save
        raise RuntimeError(
            f"magi2: ffmpeg audio mux failed rc={r.returncode}: "
            f"{r.stderr[:300]}")
    flush()


def blank_log_image_function(self, *args, **kwargs):
    # wandb logging of mp4s with audio is not wired
    return


class Magi2Model(PhasedLoadMixin, BaseModel):
    arch = "magi2"
    display_name = "MAGI-2"
    # video side: the fork's registered 48-ch Wan2.2 TI2V vae (shared id)
    vae_id = "wan_2.2_vae"
    # audio side: Stable Audio Open, loaded in its own phase-1 pass
    audio_vae_id = "stable_audio_open"
    # flow-schedule shift: seeds the train scheduler and the sample
    # schedule (model_kwargs ``sample_shift`` overrides the sample side).
    # The MAGI-2 preview release ships 7.0.
    sigma_shift = 7.0
    # denoise runs with the transformer alone; decode loads one vae at a
    # time in decode_staged_samples
    staged_sampling = True

    def __init__(
        self,
        device,
        model_config,
        dtype="bf16",
        custom_pipeline=None,
        noise_scheduler=None,
        **kwargs,
    ):
        super().__init__(
            device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs
        )
        self.is_flow_matching = True
        self.is_transformer = True
        # the LoRA container whitelist (lora_special.py walks named_modules and
        # matches class names); the H3 pattern -- without this, create LoRA
        # for U-Net finds zero modules
        self.target_lora_modules = ["Magi2Transformer"]
        self.audio_vae = None

    # -- dataset geometry ----------------------------------------------------

    def get_bucket_divisibility(self):
        # Wan2.2 TI2V 48-ch VAE spatial compression (H, W divide by this)
        return packing.LATENT_SPATIAL

    def get_frame_count_snapper(self):
        # auto_frame_count: snap dataset clips down to the VAE's 4n+1 grid
        return packing.align_num_frames_down

    def get_model_has_grad(self):
        # base weights are frozen; trainable grads live on the LoRA network
        return False

    def get_te_has_grad(self):
        return False

    # -- audio side ----------------------------------------------------------

    @torch.no_grad()
    def encode_audio(self, audio_data_list):
        """[{"waveform": (C, samples), "sample_rate": int, "num_frames": int},
        ...] -> packed audio rows (B, 2*frames, 64) fp32.

        The MAGI-2 preview producer's math step by step: resample to
        44.1 kHz, mono -> stereo (extra channels dropped), then
        Fourier-resample the window to ``num_frames * 2 * 2048`` samples --
        the 512/441 encoder-grid alignment (3528 native samples per frame at
        12.5 fps -> 4096 = two latent rows at the encoder's 2048-sample
        hop). Encode through the audio vae (posterior mean) and transpose to
        row-major. What this returns is the bytes the sidecar stores, so no
        rounding happens here."""
        import torchaudio
        from scipy.signal import resample

        audio_vae = self.audio_vae
        if audio_vae is None:
            raise RuntimeError(
                "magi2: encode_audio needs the audio vae resident; the "
                "phase-1 audio gate owns its load and release"
            )
        if audio_vae.device == torch.device("cpu"):
            audio_vae.to(self.device_torch)

        rows_list = []
        for audio_data in audio_data_list:
            num_frames = int(audio_data["num_frames"])
            if num_frames < 1 or (num_frames - 1) % packing.LATENT_TEMPORAL != 0:
                raise ValueError(
                    f"num_frames={num_frames} is not on the 4n+1 grid; the "
                    "frame-count snapper should have produced a valid count"
                )
            waveform = audio_data["waveform"].to(torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.shape[0] == 1:
                waveform = waveform.repeat(2, 1)
            elif waveform.shape[0] > 2:
                waveform = waveform[:2]
            sample_rate = int(audio_data["sample_rate"])
            if sample_rate != packing.AUDIO_SAMPLE_RATE:
                waveform = torchaudio.functional.resample(
                    waveform, sample_rate, packing.AUDIO_SAMPLE_RATE
                )
            target_samples = packing.audio_row_count(num_frames) * packing.AUDIO_HOP
            if waveform.shape[-1] != target_samples:
                # Fourier resample to the encoder grid (identity ratio skips
                # the FFT round trip)
                waveform = torch.from_numpy(
                    resample(waveform.numpy(), target_samples, axis=-1)
                )
            z = audio_vae.encode(waveform.unsqueeze(0).to(audio_vae.device))
            rows = z.squeeze(0).transpose(0, 1)  # (L, 64)
            if rows.shape[0] != packing.audio_row_count(num_frames):
                raise RuntimeError(
                    f"audio rows {rows.shape[0]} != 2*frames "
                    f"{packing.audio_row_count(num_frames)} after encode"
                )
            rows_list.append(rows)

        max_len = max(r.shape[0] for r in rows_list)
        padded = [
            torch.nn.functional.pad(r, (0, 0, 0, max_len - r.shape[0]))
            for r in rows_list
        ]
        return torch.stack(padded).to(self.device_torch)

    def decode_audio_latents(self, rows: torch.Tensor) -> torch.Tensor:
        """DiT audio rows (B, L, 64) fp32 -> real-time stereo waveform
        (B, 2, L*1764) fp32 at 44.1 kHz.

        The member ``StableAudioOpenVAE.decode`` returns the stretched-time
        domain (L*2048 samples, the inverse of the 512/441 stretch that
        ``encode_audio`` feeds the encoder), so the waveform is
        Fourier-resampled by 441/512 to L*1764 samples = L/25 s. The audio
        vae must be resident; ``decode_staged_samples`` owns its load."""
        if self.audio_vae is None:
            raise RuntimeError(
                "magi2: decode_audio_latents needs the audio vae resident; "
                "the staged decode phase owns its load and release")
        import numpy as np
        from scipy.signal import resample

        latents = rows.to(self.audio_vae.device, torch.float32)
        if latents.dim() != 3 or latents.shape[-1] != packing.AUDIO_LATENT_CHANNELS:
            raise ValueError(
                f"magi2: expected audio rows (B, L, "
                f"{packing.AUDIO_LATENT_CHANNELS}), got {tuple(latents.shape)}")
        wave = self.audio_vae.decode(latents.transpose(1, 2))  # (B, 2, L*2048)
        target = round(wave.shape[-1] * 441 / 512)
        if target != wave.shape[-1]:
            wave = torch.from_numpy(
                np.asarray(resample(wave.cpu().numpy(), target, axis=-1))
            ).float()
        return wave

    @property
    def audio_sample_rate(self) -> int:
        return packing.AUDIO_SAMPLE_RATE

    # -- text encoder (phase 2) ----------------------------------------------

    # local-only nvfp4 comfy repack (see module docstring exception)
    _TE_WEIGHTS_FILE = "qwen35_27b_nvfp4_comfy.safetensors"
    _TE_CONFIG_DIR = "text_encoder"
    # producer reads hidden_states[-3] of the 64-layer stack: the output of
    # layer 62, before the final norm. Truncating the stack and Identity-ing
    # the norm makes last_hidden_state that exact tensor.
    TE_KEEP_LAYERS = 62
    TE_TRIMMED_LAYERS = 2   # layers 62 and 63 of the shipped 64 are not built
    # tokenizer hard cap (producer contract)
    TE_MAX_TEXT_LENGTH = 7000
    TE_SPACE_VERSION = "magi2-v1-l62-7000-md-cjk1"

    @property
    def text_embedding_space_version(self):
        # arch + layer pick + truncation + caption normalization + CJK wrap;
        # any change re-keys every caption and fixed-prompt cache
        return self.TE_SPACE_VERSION

    def _resolve_te_files(self):
        from toolkit.paths import MODELS_PATH

        weights = os.path.join(MODELS_PATH, "text_encoders", self._TE_WEIGHTS_FILE)
        config_dir = os.path.join(MODELS_PATH, self._TE_CONFIG_DIR)
        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"magi2: text encoder weights not found at {weights}. This "
                "nvfp4 repack is held locally by design; regenerate it with "
                "scripts/repack_qwen35_nvfp4_comfy.py from the "
                "Qwen3.5-27B-NVFP4 source checkpoint"
            )
        if not os.path.isdir(config_dir):
            raise FileNotFoundError(
                f"magi2: text encoder config/tokenizer root not found at "
                f"{config_dir} (release text_encoder/ folder under MODELS_PATH)"
            )
        return weights, config_dir

    def _load_text_encoder(self):
        if getattr(self.model_config, "quantize_te", False):
            raise ValueError(
                "magi2: the text encoder ships as nvfp4 and loads as-shipped; "
                "quantize_te has no batched source to requantize from"
            )
        from accelerate import init_empty_weights
        from tokenizers import Regex, pre_tokenizers
        from transformers import AutoConfig, AutoTokenizer

        from toolkit.models.v2.text_encoders.qwen35 import (
            Qwen35TextOnlyEncoder,
        )
        from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
        from toolkit.util.ostris_quant import OstrisLinear
        from toolkit.util.weight_source import WeightSource

        weights, config_dir = self._resolve_te_files()
        self.print_and_status_update(f"Loading MAGI-2 text encoder from {weights}")

        config = AutoConfig.from_pretrained(config_dir)
        text_config = getattr(config, "text_config", config)
        if text_config.model_type != "qwen3_5_text":
            raise ValueError(
                f"magi2: expected a qwen3_5_text tower, got "
                f"{text_config.model_type!r} from {config_dir}"
            )
        with init_empty_weights():
            text_encoder = Qwen35TextOnlyEncoder(text_config)
        if len(text_encoder.layers) != self.TE_KEEP_LAYERS + self.TE_TRIMMED_LAYERS:
            raise ValueError(
                f"magi2: producer layer pick (output of layer "
                f"{self.TE_KEEP_LAYERS}) assumes a 64-layer stack, the "
                f"config declares {len(text_encoder.layers)}"
            )
        # truncate BEFORE the assign: the trimmed layers' keys are skipped
        text_encoder.layers = torch.nn.ModuleList(
            list(text_encoder.layers[: self.TE_KEEP_LAYERS])
        )
        text_encoder.norm = torch.nn.Identity()

        # as-shipped streaming: file straight onto the te device (no cpu
        # copy of a 16 GB file), quantized modules attached per marker group
        te_dev = torch.device(self.te_device_torch)
        if te_dev.type == "cuda" and te_dev.index is None:
            te_dev = torch.device("cuda", torch.cuda.current_device())
        state = WeightSource.open(weights).materialize(te_dev)
        all_keys = list(state.keys())
        trimmed_keys = [
            k for k in all_keys
            if f".layers.{self.TE_KEEP_LAYERS}." in k
            or f".layers.{self.TE_KEEP_LAYERS + 1}." in k
            or k == "model.language_model.norm.weight"
        ]
        for k in trimmed_keys:
            state.pop(k)

        def key_map(prefix: str) -> str:
            if prefix.startswith("model.language_model."):
                return prefix[len("model.language_model."):]
            return prefix

        num_quantized = 0
        unexpected_keys: list = []
        marker_prefixes = [
            k[: -len(".comfy_quant")]
            for k in all_keys
            if k.endswith(".comfy_quant")
        ]
        leftover = {}
        for prefix in marker_prefixes:
            if any(prefix.startswith(f"model.language_model.layers.{i}.")
                   for i in range(self.TE_KEEP_LAYERS,
                                  self.TE_KEEP_LAYERS + self.TE_TRIMMED_LAYERS)):
                continue
            group = {
                k: state.pop(k)
                for k in all_keys
                if k == f"{prefix}.comfy_quant" or k.startswith(f"{prefix}.")
            }
            rest, n = import_comfy_quantized_layers(
                text_encoder,
                group,
                orig_dtype=self.te_torch_dtype,
                key_map=key_map,
            )
            num_quantized += n
            leftover.update(rest)
        for name, tensor in leftover.items():
            res = text_encoder.load_state_dict(
                {key_map(name): tensor}, assign=True, strict=False
            )
            unexpected_keys += list(res.unexpected_keys)
        for k in all_keys:
            if k not in state:
                continue
            tensor = state.pop(k)
            res = text_encoder.load_state_dict(
                {key_map(k): tensor}, assign=True, strict=False
            )
            unexpected_keys += list(res.unexpected_keys)
        del state, leftover
        self.print_and_status_update(
            f" - attached {num_quantized} pre-quantized nvfp4 layers "
            f"({len(trimmed_keys)} keys of the trimmed top "
            f"{self.TE_TRIMMED_LAYERS} layers dropped)"
        )

        quantized_keys = set()
        for name, m in text_encoder.named_modules():
            if isinstance(m, OstrisLinear):
                quantized_keys.add(f"{name}.weight")
        still_meta = [
            name
            for name, p in text_encoder.named_parameters()
            if p.device.type == "meta"
        ] + [
            name
            for name, b in text_encoder.named_buffers()
            if b is not None and b.device.type == "meta"
        ]
        bad_missing = [k for k in still_meta if k not in quantized_keys]
        if bad_missing or unexpected_keys:
            raise ValueError(
                f"magi2 text encoder load mismatch: missing {bad_missing[:8]}, "
                f"unexpected {unexpected_keys[:8]}"
            )
        # parameters are already resident (per-key assign); this relocates the
        # computed non-persistent buffers (rotary inv_freq) that init_empty_
        # weights left on cpu
        text_encoder.to(te_dev)

        tokenizer = AutoTokenizer.from_pretrained(
            config_dir, padding_side="right"
        )
        # the release trainer's CJK isolation wrap, injected after load
        cjk_split = pre_tokenizers.Split(
            pattern=Regex(_CJK_PRETOKENIZER_PATTERN),
            behavior="isolated",
        )
        original_pre_tokenizer = tokenizer.backend_tokenizer.pre_tokenizer
        tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [cjk_split, original_pre_tokenizer]
        )
        return tokenizer, text_encoder, {}

    def _text_encoder_pre_post_load(self, text_encoder):
        from toolkit.util.ostris_quant import OstrisLinear

        if any(isinstance(m, OstrisLinear) for m in text_encoder.modules()):
            # already nvfp4 as shipped; aitk_post_load keeps the mixed backends
            text_encoder.aitk_is_quantized = True

    @torch.no_grad()
    def get_prompt_embeds(self, prompt, control_images=None):
        """prompt(s) -> AdvancedPromptEmbeds(text_embeds=[rows, 5120] bf16 per
        prompt). The producer's encode() path, one prompt at a time so no
        padding row ever exists: JSON caption -> compact markdown,
        tokenize (right padding side, truncation at
        TE_MAX_TEXT_LENGTH, no chat template), forward the 62-layer truncated
        tower with the tokenizer's own attention mask, take last_hidden_state
        (== producer hidden_states[-3]). An empty caption is the true
        zero-length unconditional of the trainer's CFG dropout, not a
        tokenized empty string. What is returned is what the caches store:
        bf16, the encoder's shipped precision, unrounded."""
        from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds

        if control_images is not None:
            raise NotImplementedError(
                "magi2: text conditioning only; control images are not "
                "supported on this path"
            )
        if isinstance(prompt, str):
            prompt = [prompt]
        elif prompt is None or (
            isinstance(prompt, (list, tuple)) and len(prompt) == 0
        ):
            prompt = [""]
        if self.text_encoder.device == torch.device("cpu"):
            self.text_encoder.to(self.device_torch)
        self.text_encoder.eval()

        hidden = self.text_encoder.config.hidden_size
        embeds = []
        for one in prompt:
            text = normalize_prompt(one)
            if not text.strip():
                # producer CFG dropout convention: zeros(0, 5120), len 0
                embeds.append(
                    torch.zeros(0, hidden, dtype=torch.bfloat16,
                                device=self.device_torch)
                )
                continue
            inputs = self.tokenizer(
                [text],
                return_tensors="pt",
                padding="longest",
                max_length=self.TE_MAX_TEXT_LENGTH,
                truncation=True,
            ).to(self.device_torch)
            outputs = self.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                output_hidden_states=False,
                return_dict=True,
            )
            rows = outputs.last_hidden_state[0]
            if rows.shape[-1] != hidden:
                raise RuntimeError(
                    f"magi2: unexpected embed width {tuple(rows.shape)}"
                )
            embeds.append(rows.to(torch.bfloat16))
        return AdvancedPromptEmbeds(text_embeds=embeds)

    # -- training forward ------------------------------------------------------

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,   # [1, 48, T, h, w], trainer-noised x_t
        timestep: torch.Tensor,             # [1] on the 0..1000 flowmatch grid
        text_embeddings,                    # AdvancedPromptEmbeds, [St, 5120] per item
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        """Packed single-sample forward for the trainer, in the model's own
        coordinate/modality/time layout.

        Conventions (producer ``train/batch.py``, fork-derived and validated
        against the live trainer, not producer authority): x_t is
        ``(1-sigma)x0 + sigma*noise`` with a SHARED sigma for both streams,
        and the model output IS the velocity ``noise - x0`` -- the same
        orientation as the trainer's flow target (``SDTrainer.py:1142-1144``),
        so no sign flip here and no ``get_loss_target`` on this class.
        The video stream arrives already noised by the trainer
        (``BaseSDTrainProcess.py:1726`` + ``add_noise``); the audio x0
        (cached sidecar rows, or live-encoded) is noised here with the
        per-step shared audio noise riding the latents DTO so every pass
        of a step sees one soundtrack (H3 idiom). Silent/no-audio items
        carry no audio rows and return the plain video tensor; datasets
        with ``do_audio`` truly set are a data-side concern
        (``_remove_file_items`` / do_audio:false), never gated here.
        B > 1 (multi-segment varlen packing) is a later card and raises."""
        from toolkit.dto import DTO

        if latent_model_input.shape[0] != 1:
            raise NotImplementedError(
                "magi2: packed multi-segment varlen training (B>1) is a "
                "later card; run batch_size 1")
        device = self.device_torch
        tr = self.model
        cfg = tr.post_adapter.config
        sigma = timestep.reshape(-1)[:1].to(device, torch.float32) / 1000.0

        video_t = latent_model_input[0].to(device, torch.float32)
        if video_t.shape[0] != cfg.video_in_channels:
            raise ValueError(
                f"magi2: expected {cfg.video_in_channels}-channel video "
                f"latents, got shape {tuple(video_t.shape)}")
        _, T, h, w = video_t.shape

        embeds = text_embeddings.text_embeds
        txt = embeds[0] if isinstance(embeds, list) else embeds
        txt = txt.to(device, torch.float32)
        if txt.dim() != 2 or (txt.shape[0] > 0
                              and txt.shape[1] != cfg.text_in_channels):
            raise ValueError(
                f"magi2: expected text rows [St, {cfg.text_in_channels}], "
                f"got shape {tuple(txt.shape)}")

        # -- audio stream (shared-noise idiom from H3) ----------------------
        raw_audio = None
        audio_noise = None
        num_frames = getattr(batch, "num_frames", None) if batch is not None else None
        do_audio = (
            batch is not None
            and getattr(batch, "dataset_config", None) is not None
            and batch.dataset_config.do_audio
            and int(num_frames or 1) > 1  # images never pick up a soundtrack
        )
        if do_audio:
            expected = packing.audio_row_count(int(num_frames))
            if batch.audio_latents is not None:
                raw_audio = batch.audio_latents
            elif batch.audio_data is not None:
                raw_audio = self.encode_audio(batch.audio_data)
            else:
                raise RuntimeError(
                    "magi2: a do_audio item reached training with neither "
                    "cached audio latents nor waveform data; the phase-1 "
                    "audio pass owns the cache and the live-encode fallback")
            raw_audio = raw_audio.to(device, torch.float32)
            if raw_audio.dim() == 2:
                raw_audio = raw_audio.unsqueeze(0)
            if raw_audio.shape[1] > expected:
                raw_audio = raw_audio[:, :expected]
            elif raw_audio.shape[1] < expected:
                raw_audio = torch.nn.functional.pad(
                    raw_audio, (0, 0, 0, expected - raw_audio.shape[1]))
            audio_noise = (
                batch.latents.get("audio_noise")
                if isinstance(batch.latents, DTO) else None)
            if (audio_noise is not None
                    and tuple(audio_noise.shape) == tuple(raw_audio.shape)):
                audio_noise = audio_noise.to(device, torch.float32)
            else:
                audio_noise = torch.randn_like(raw_audio)
                if isinstance(batch.latents, DTO):
                    # rides the latents DTO so on-the-fly encodes are not
                    # repeated per pass of the step
                    batch.latents = DTO(
                        batch.latents, audio=raw_audio, audio_noise=audio_noise)
            sa = sigma.view(-1, 1, 1)
            audio_t = (1.0 - sa) * raw_audio + sa * audio_noise
        else:
            audio_t = None

        (x, coords, mapping, vh, tts), (Sv, Sa, _St) = packing.build_stream_inputs(
            video_t,
            None if audio_t is None else audio_t[0],
            txt,
            sigma,
            video_channels=cfg.video_in_channels,
            audio_channels=cfg.audio_in_channels,
            text_channels=cfg.text_in_channels,
            time_channel_dim=packing.TIME_CHANNEL_DIM,
        )

        # per-step routing census: capture the layers' active-row bitmaps
        # as they are routed (no re-run) and print one JSON line.
        # The grad-enabled guard keeps sampling passes and grader arms
        # silent; call == optimizer step while gradient_accumulation is 1.
        from .src.magi2_dit import _ROUTE_COLLECTOR
        trace = torch.is_grad_enabled()
        _ROUTE_COLLECTOR["data"] = {} if trace else None
        src = getattr(self, "_expert_source", None)
        try:
            if trace and src is not None:
                # the engine records the per-fault active set (routing
                # census) only while armed; faults pay nothing otherwise
                src.set_census(True)
            out = tr(x, coords, mapping, vh, tts)  # [S, max(video,audio)] fp32 velocity
        finally:
            if src is not None:
                src.set_census(False)
            layers = _ROUTE_COLLECTOR["data"]
            _ROUTE_COLLECTOR["data"] = None
        err = getattr(self, "_expert_error", None)
        if err is not None:
            from .src.magi2_moe_kernels import _check_err
            _check_err(err)
            err.zero_()
        if trace and layers is not None and src is not None:
            census = src.drain_census()
            if census:
                from .src.magi2_dit import CoreMultiHeadMoE
                he = next((m.flatten_num_experts for m in self.model.modules()
                           if isinstance(m, CoreMultiHeadMoE)), None)
                for prefix, rows in census.items():
                    if he is None:
                        break
                    bm = bytearray((he + 7) // 8)
                    for e in rows:
                        if 0 <= e < he:
                            bm[e >> 3] |= 1 << (e & 7)
                    layers[prefix] = bytes(bm)
        if trace and layers is not None:
            self._route_call = getattr(self, "_route_call", 0) + 1
            _enqueue_route_record(
                self._route_call,
                [getattr(fi, "path", None)
                 for fi in (batch.file_items if batch is not None else [])],
                layers)


        video_pred = (
            out[:Sv, :cfg.video_in_channels]
            .reshape(T, h, w, cfg.video_in_channels)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
        )
        if audio_t is None:
            return video_pred
        audio_pred = out[Sv:Sv + Sa, :cfg.audio_in_channels]
        audio_target = (audio_noise - raw_audio).detach()
        return DTO(
            video_pred,
            audio=audio_pred,
            audio_target=audio_target,
            audio_sigma=sigma,
        )

    # -- transformer (phase 3) -----------------------------------------------------

    # comfy device-layout repack, resolved through the normal chain: the
    # model_kwargs transformer_path override, else the hub-style ref via
    # WeightSource.resolve (MODELS_PATH search, then the configured mirror).
    _DIT_REPO = "colinb83/MAGI-2-preview-NVFP4"
    _DIT_FILE = "comfyui/diffusion_models/magi2_preview_nvfp4_comfy.safetensors"

    def _resolve_transformer_file(self):
        override = self.model_config.model_kwargs.get("transformer_path")
        if override:
            if not os.path.isfile(override):
                raise FileNotFoundError(
                    "magi2: model_kwargs transformer_path does not exist: "
                    f"{override}")
            return override
        from toolkit.util.weight_source import WeightSource

        ref = f"{self._DIT_REPO}/{self._DIT_FILE}"
        self.print_and_status_update(
            f"magi2: resolving transformer weights via {ref}; first use "
            "downloads the ~67 GB comfy repack into MODELS_PATH/diffusion_"
            "models through the configured mirror")
        ws = WeightSource.resolve(ref, "diffusion_models",
                                  token=os.getenv("HF_TOKEN"))
        return ws.file_path

    def _load_transformer(self):
        """As-shipped stream, static-first.

        Every non-expert tensor (attention, shared experts, router gate and
        biases, MHC, norms, adapters -- ~9.95 GiB) streams file->GPU one key
        at a time through WeightSource. The expert tier (~56.95 GiB packed
        nvfp4 rows) is either resident (workstation) or addressed from disk
        by row (model_kwargs expert_offload=true, the 32 GB desktop): in
        offload mode the nine packed tensors per MoE layer are dropped from
        module state and fetched row-wise from the disk tier through
        Magi2ExpertSource (the grouped kernels replace that loop). No dequantized expert tensor is ever
        module state in either mode; quantize requests are refused (the
        shipped mixed precision IS the trained state)."""
        if self.model_config.quantize:
            raise ValueError(
                "magi2: the transformer ships as-shipped bf16/fp32/uint8 "
                "(nvfp4 experts, frozen) and has no batched source to "
                "requantize from; config quantize is not supported here")
        from accelerate import init_empty_weights

        from .src.magi2_dit import (
            MAGI2_PREVIEW_ARCH,
            ArchConfig,
            CoreMultiHeadMoE,
            Magi2Transformer,
        )
        from .src.magi2_experts import Magi2ExpertSource, is_expert_key

        dit_path = self._resolve_transformer_file()
        self.print_and_status_update(f"Loading MAGI-2 transformer from {dit_path}")
        source = Magi2ExpertSource(dit_path)
        expert_offload = bool(
            self.model_config.model_kwargs.get("expert_offload", False))
        source.refuse_if_no_fit(self.device_torch, want_resident=not expert_offload)
        # tier read path: model_kwargs channel; the engine is the shipped
        # default. The sequential get_rows loop stays available via
        # expert_engine=false.
        use_engine = bool(
            self.model_config.model_kwargs.get("expert_engine", True))
        source.engine_enabled = use_engine
        self.print_and_status_update(
            f" - expert tier path: "
            f"{'engine (expert_io)' if use_engine else 'legacy get_rows loop'}"
            f" (model_kwargs expert_engine={str(use_engine).lower()}); "
            f"file layout={source.layout} "
            f"({'aitk_expert_layout metadata present' if source.layout == 'blob' else 'no layout metadata, nine tensors per layer'})")
        # holder reference to the tier source: set for every engine arm so
        # the routing-trace census arm and release_expert_pools reach it
        # (set_census no-ops when the engine was never created)
        self._expert_source = source if use_engine else None
        # expert-apply path: model_kwargs channel only -- no env A/B hatch.
        # One read here is the single source of truth; it is carried to
        # every CoreMultiHeadMoE as expert_apply_path and governs BOTH the
        # forward (_expert_apply) and the backward recompute
        # (_ExpertLayerFn.backward). Unknown values raise; they never fall
        # through to a default. Shipped default: the grouped nvfp4 kernel
        # path; 'loop' and 'legacy' are explicit opt-ins.
        expert_kernel = str(
            self.model_config.model_kwargs.get("expert_kernel", "kernel"))
        if expert_kernel not in ("kernel", "loop", "legacy"):
            raise ValueError(
                f"magi2: model_kwargs expert_kernel={expert_kernel!r} is not "
                "one of 'kernel', 'loop', 'legacy' -- refusing to guess an "
                "expert-apply path")
        if expert_kernel == "legacy":
            if not expert_offload:
                raise ValueError(
                    "magi2: expert_kernel='legacy' names the get_rows "
                    "supply, which only exists in offload mode "
                    "(expert_offload=false loads every expert tensor; the "
                    "attached tensors serve the loop) -- refusing to "
                    "silently downgrade to 'loop'")
            if ("expert_engine" in self.model_config.model_kwargs
                    and use_engine):
                raise ValueError(
                    "magi2: expert_kernel='legacy' (get_rows supply) "
                    "conflicts with an explicit expert_engine=true -- "
                    "refusing to arbitrate two channels over one choice")
            source.engine_enabled = False
        if expert_kernel == "kernel" and expert_offload \
                and not source.engine_enabled:
            raise ValueError(
                "magi2: expert_kernel='kernel' needs a supply the tier "
                "address table can address: engine-staged (expert_engine) "
                "or attached resident tensors (expert_offload=false) -- "
                "refusing to silently run the loop")
        debug_max_active_raw = self.model_config.model_kwargs.get(
            "expert_debug_max_active", 0)
        debug_max_active = int(debug_max_active_raw or 0)
        if debug_max_active < 0:
            raise ValueError(
                "magi2: expert_debug_max_active must be >= 0 "
                f"(got {debug_max_active_raw!r})")
        if debug_max_active and not (expert_offload
                                     and expert_kernel == "kernel"
                                     and source.engine_enabled):
            raise ValueError(
                "magi2: expert_debug_max_active requires the offload engine "
                "kernel path (expert_offload=true, expert_engine=true, "
                "expert_kernel='kernel')")
        source.debug_max_active = debug_max_active
        if debug_max_active:
            self.print_and_status_update(
                f" - expert debug probe: capping active experts to "
                f"{debug_max_active}/layer (model_kwargs "
                "expert_debug_max_active)")
        if expert_offload and expert_kernel == "kernel" \
                and source.engine_enabled:
            source.register_engine_keys()
        _path_reason = {
            "kernel": "grouped nvfp4 tl.dot_scaled kernels",
            "loop": "interim Python row loop",
            "legacy": "row-by-row WeightSource.get_rows supply, engine off",
        }[expert_kernel]
        # LEGACY: the 'loop' and 'legacy' selector states; removed with the
        # loop machinery they dispatch to -- no switch branch survives into
        # deleted code. 'kernel' is the surviving path.
        # sweep variant: a named entry of the model-owned dispatch table;
        # unknown names refuse at load, never at first launch and never by
        # falling back to another card's tuning.
        # Per-op channels: expert_kernel_variant sets both tables to one
        # name (only the intersection is valid); expert_kernel_variant_gu /
        # _down narrow one axis' tuning, so a gu-only or down-only candidate
        # is reachable. A per-op key and the shared key both present with
        # different names refuses at load; agreement, or the shared key
        # absent, is not ambiguous.
        def _kv(key):
            v = self.model_config.model_kwargs.get(key)
            if v is None or str(v) == "":
                return None
            v = str(v)
            # an implicit "default" from the shared channel (the suite
            # switch always writes it) is the unset state; the conflict
            # rule governs explicit choices only
            return None if (key == "expert_kernel_variant"
                            and v == "default") else v

        _v_shared = _kv("expert_kernel_variant")
        _v_gu = _kv("expert_kernel_variant_gu")
        _v_down = _kv("expert_kernel_variant_down")

        def _resolve_variant(shared, per_op, per_op_key):
            if (per_op is not None and shared is not None
                    and per_op != shared):
                raise ValueError(
                    f"magi2: expert_kernel_variant={shared!r} conflicts "
                    f"with {per_op_key}={per_op}; set one channel or "
                    "make them agree -- refusing to guess which tunes this "
                    "axis")
            chosen = per_op if per_op is not None else shared
            return "default" if chosen is None else chosen

        expert_variant_gu = _resolve_variant(_v_shared, _v_gu,
                                              "expert_kernel_variant_gu")
        expert_variant_down = _resolve_variant(_v_shared, _v_down,
                                               "expert_kernel_variant_down")
        # shared display value (what a single-channel sweep set)
        expert_variant = (_v_shared if _v_shared is not None
                          else (expert_variant_gu
                                if expert_variant_gu == expert_variant_down
                                else f"gu={expert_variant_gu},"
                                     f"down={expert_variant_down}"))
        _variant_note = ""
        if expert_kernel == "kernel":
            from .src.magi2_moe_kernels import get_down_config, get_gu_config
            get_gu_config(self.device_torch, expert_variant_gu)
            get_down_config(self.device_torch, expert_variant_down)
            if (_v_shared is not None or _v_gu is not None
                    or _v_down is not None):
                _variant_note = (
                    f", expert_kernel_variant_gu={expert_variant_gu!r}"
                    f", expert_kernel_variant_down={expert_variant_down!r}")
        self.print_and_status_update(
            f" - expert apply path: {expert_kernel} "
            f"(model_kwargs expert_kernel={expert_kernel!r}"
            + _variant_note
            + f") -- {_path_reason}")

        with init_empty_weights():
            transformer = Magi2Transformer(
                ArchConfig.from_dict(dict(MAGI2_PREVIEW_ARCH)))

        dev = torch.device(self.device_torch)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        file_keys = set(source._ws.keys())
        consumed: set[str] = set()

        def _module_of(dotted: str):
            parts = dotted.split(".")
            m = transformer
            for p in parts[:-1]:
                m = getattr(m, p) if not p.isdigit() else m[int(p)]
            return m, parts[-1]

        def _assign(dotted: str, tensor: torch.Tensor):
            m, leaf = _module_of(dotted)
            expected = (m._parameters.get(leaf)
                        if leaf in getattr(m, "_parameters", {})
                        else m._buffers.get(leaf))
            if expected is None:
                raise KeyError(f"magi2: no module slot for checkpoint key {dotted}")
            if tuple(expected.shape) != tuple(tensor.shape) or \
                    expected.dtype != tensor.dtype:
                raise ValueError(
                    f"magi2: checkpoint/arch mismatch at {dotted}: "
                    f"file {tuple(tensor.shape)} {tensor.dtype} vs arch "
                    f"{tuple(expected.shape)} {expected.dtype}")
            if leaf in getattr(m, "_parameters", {}):
                m._parameters[leaf] = torch.nn.Parameter(
                    tensor, requires_grad=expected.requires_grad)
            else:
                m._buffers[leaf] = tensor

        resident_experts = 0
        # static-first: every non-expert tensor is faulted and assigned
        # before the first expert byte is read, so the resident mode reaches
        # "model runnable minus experts" earliest and the offload mode never
        # touches the tier at all
        named_all = list(transformer.named_parameters()) + \
            list(transformer.named_buffers())
        for dotted, t in sorted(named_all, key=lambda nt: is_expert_key(nt[0])):
            if dotted in consumed:
                continue
            if expert_offload and is_expert_key(dotted):
                # tier-addressed: the offload read path (source/layer
                # staging) owns these bytes; per-name file keys are not
                # required to exist (expert-major blobs hold the rows)
                continue
            if dotted not in file_keys:
                raise FileNotFoundError(
                    f"magi2: model tensor {dotted!r} has no key in "
                    f"{os.path.basename(dit_path)}")
            _assign(dotted, source._ws.get(dotted, dev))
            consumed.add(dotted)
            resident_experts += int(is_expert_key(dotted))

        freed = 0
        if expert_offload:
            for name, moe in transformer.named_modules():
                if isinstance(moe, CoreMultiHeadMoE):
                    freed += moe.detach_experts_()
                    moe.expert_source = source
                    # the module path IS the checkpoint key prefix; the
                    # tier row reads key off it
                    moe.expert_prefix = name
            moe_count = sum(1 for m in transformer.modules()
                            if isinstance(m, CoreMultiHeadMoE))
            self.print_and_status_update(
                f" - transformer static resident: {len(consumed)} tensors "
                f"{source.static_bytes / 2**30:.2f} GiB; expert tier "
                f"addressed from disk: {moe_count} MoE layers, "
                f"{len(source.expert_keys())} tensors "
                f"{source.expert_bytes / 2**30:.2f} GiB row-fetchable")
        else:
            self.print_and_status_update(
                f" - transformer resident: {len(consumed)} tensors "
                f"{(source.static_bytes + source.expert_bytes) / 2**30:.2f} "
                f"GiB ({resident_experts} expert tensors)")

        # the selector reaches both call sites (forward _expert_apply and
        # the _ExpertLayerFn.backward recompute) through this one attribute;
        # the module-level default 'loop' is only a pre-load placeholder --
        # a module that reaches forward without this assignment is a wiring
        # bug, so the loop arms are the only states that exist at all
        self._expert_error = torch.zeros(1, dtype=torch.int32, device=dev)
        for _name, _moe in transformer.named_modules():
            if isinstance(_moe, CoreMultiHeadMoE):
                _moe.expert_apply_path = expert_kernel
                _moe.expert_kernel_variant = expert_variant
                _moe.expert_kernel_variant_gu = expert_variant_gu
                _moe.expert_kernel_variant_down = expert_variant_down
                _moe.expert_error = self._expert_error

        # strict-load stand-in: nothing of the file left unassigned and
        # nothing of the arch left on meta
        leftover = file_keys - consumed
        if expert_offload:
            leftover -= set(source.expert_keys())
        if leftover:
            raise RuntimeError(
                f"magi2: {len(leftover)} checkpoint keys never assigned, "
                f"e.g. {sorted(leftover)[:5]}")
        still_meta = [n for n, p in transformer.named_parameters()
                      if p is not None and p.device.type == "meta"] + \
            [n for n, b in transformer.named_buffers()
             if b is not None and b.device.type == "meta"]
        if still_meta:
            raise RuntimeError(
                f"magi2: {len(still_meta)} tensors never materialized, "
                f"e.g. {still_meta[:5]}")
        # expert residency pools (model_kwargs channel, same style as the
        # expert_offload/expert_engine/expert_kernel selectors): GB float
        # budgets + an optional JSON resident-row list, armed once at
        # phase-3 load. 0 on both budgets leaves the tier off. Pools address
        # tier rows through the engine, so they need offload mode AND the
        # engine path; with no list the pools fill sticky-on-use.
        gpu_gb = float(self.model_config.model_kwargs.get("expert_gpu_gb", 0)
                       or 0)
        cpu_gb = float(self.model_config.model_kwargs.get("expert_cpu_gb", 0)
                       or 0)
        if gpu_gb > 0 or cpu_gb > 0:
            if not expert_offload:
                raise ValueError(
                    "magi2: expert_gpu_gb/expert_cpu_gb pool tier rows; "
                    "resident mode (expert_offload=false) already holds "
                    "every expert on the card -- set the budgets to 0")
            if not source.engine_enabled:
                raise ValueError(
                    "magi2: expert pools need the engine path "
                    "(expert_engine=true) -- residency lives in the engine")
            # rows stick by use (sticky-on-use fill); an explicit
            # expert_residency_list pre-loads first (the future epoch pass),
            # and anything the pools still hold free fills from faults
            rows_by_prefix = {}
            list_path = self.model_config.model_kwargs.get(
                "expert_residency_list")
            if list_path:
                rows_by_prefix = self._read_residency_list(list_path)
            if source.setup_pools(gpu_gb, cpu_gb, self.device_torch):
                if rows_by_prefix:
                    self._populate_expert_pools(source, rows_by_prefix)
                self.print_and_status_update(
                    f" - expert pools armed: gpu {gpu_gb:g} GB / cpu "
                    f"{cpu_gb:g} GB budgets, sticky-on-use fill"
                    + (f" after pre-load ({len(rows_by_prefix)} layers)"
                       if rows_by_prefix else ""))
        return transformer

    @staticmethod
    def _read_residency_list(path):
        """Load the resident-row list JSON: {moe_prefix: {"gpu": [rows],
        "cpu": [rows]}}, the artifact the future epoch pass writes. Shapes
        are validated loudly; row values themselves are range- and
        budget-checked by Magi2ExpertSource.add_pool_rows."""
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"magi2: expert_residency_list {path!r} does not exist")
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            raise ValueError(
                f"magi2: expert_residency_list {path!r} must be a non-empty "
                "object mapping moe prefix -> tiers")
        out = {}
        for prefix, tiers in data.items():
            if not isinstance(prefix, str) or not isinstance(tiers, dict):
                raise ValueError(
                    f"magi2: expert_residency_list entry {prefix!r} is not "
                    "a prefix -> {{'gpu': rows, 'cpu': rows}} mapping")
            unknown = set(tiers) - {"gpu", "cpu"}
            if unknown:
                raise ValueError(
                    f"magi2: expert_residency_list entry {prefix!r} has "
                    f"unknown tiers {sorted(unknown)} (expected gpu/cpu)")
            rows = {}
            for tier, rr in tiers.items():
                if not isinstance(rr, list) or not all(
                        isinstance(x, int) for x in rr):
                    raise ValueError(
                        f"magi2: expert_residency_list entry {prefix!r} "
                        f"tier {tier!r} must be a list of ints")
                rows[tier] = list(rr)
            if not rows.get("gpu") and not rows.get("cpu"):
                raise ValueError(
                    f"magi2: expert_residency_list entry {prefix!r} is "
                    "empty; every prefix must carry at least one row")
            out[prefix] = rows
        return out

    def _populate_expert_pools(self, source, rows_by_prefix) -> None:
        """Admit the listed rows to the pools (fill reads each row from the
        fd exactly once). Over-budget rows, unknown prefixes, and rows in
        both tiers all refuse loudly inside add_pool_rows."""
        t0 = time.time()
        n_gpu = n_cpu = 0
        for prefix, tiers in rows_by_prefix.items():
            n_gpu += source.add_pool_rows(prefix, tiers.get("gpu", []), 1)
            n_cpu += source.add_pool_rows(prefix, tiers.get("cpu", []), 2)
        self.print_and_status_update(
            f" - expert pools populated: {n_gpu} gpu-tier rows, {n_cpu} "
            f"cpu-tier rows across {len(rows_by_prefix)} layers in "
            f"{time.time() - t0:.1f}s")

    def release_expert_pools(self) -> None:
        """Drop the expert residency pools (drain staging references, clear
        engine marks, release arenas). Called at the transformer's release
        point; a no-op when the tier was never armed."""
        src = getattr(self, "_expert_source", None)
        if src is None:
            return
        src.drain()
        self._expert_source = None

    def _transformer_pre_post_load(self, transformer):
        # placement runs with no quantize request possible: config quantize is
        # refused in _load_transformer, so aitk_post_load reaches plain
        # device placement with no dtype cast. Keep the shipped fp32 stats,
        # scales, routers, norms and adapters fp32 through later module-level
        # dtype casts.
        from toolkit.util.mixed_precision import pin_stored_fp32
        pin_stored_fp32(transformer)

    @classmethod
    def get_train_scheduler(cls):
        # flow matching (x_t = (1-sigma)x0 + sigma*noise); the training
        # distribution follows config timestep_type in the train loop, and
        # the sample schedule reads the same shift (model_kwargs
        # ``sample_shift`` overrides it).
        from toolkit.samplers.custom_flowmatch_sampler import (
            CustomFlowMatchEulerDiscreteScheduler,
        )

        return CustomFlowMatchEulerDiscreteScheduler(shift=cls.sigma_shift)

    def _build_pipeline(self):
        return Magi2Pipeline(self)

    def get_generation_pipeline(self):
        return self.pipeline if self.pipeline is not None else Magi2Pipeline(self)

    @staticmethod
    def _embed_rows(embeds) -> torch.Tensor:
        """AdvancedPromptEmbeds -> the [St, 5120] rows of its single prompt
        (zero-length rows are the true unconditional)."""
        te = getattr(embeds, "text_embeds", embeds)
        rows = te[0] if isinstance(te, (list, tuple)) else te
        if not isinstance(rows, torch.Tensor) or rows.dim() != 2:
            raise ValueError(
                f"magi2: expected prompt embed rows [St, 5120], got "
                f"{type(rows).__name__}")
        return rows

    def generate_single_image(
        self,
        pipeline,
        gen_config,
        conditional_embeds,
        unconditional_embeds,
        generator,
        extra,
    ):
        """Run one staged sample: joint video+audio denoise, returning the
        latents payload dict; ``decode_staged_samples`` produces the media
        later. Text-to-video(+audio) only; control conditioning raises."""
        for attr in ("ctrl_img", "ctrl_latent", "ctrl_video", "ctrl_mask",
                     "ctrl_depth", "ctrl_line", "ctrl_pose"):
            if getattr(gen_config, attr, None) is not None:
                raise NotImplementedError(
                    f"magi2: staged samples are text-to-video(+audio) only; "
                    f"{attr} conditioning is not implemented")

        sc = self.get_bucket_divisibility()
        gen_config.width = max(sc, int(gen_config.width // sc * sc))
        gen_config.height = max(sc, int(gen_config.height // sc * sc))

        is_video = int(gen_config.num_frames or 1) > 1
        if is_video:
            gen_config.num_frames = packing.align_num_frames_down(
                int(gen_config.num_frames))
            gen_config.fps = packing.VIDEO_FPS
            gen_config.save_image = partial(magi2_save_video_function, gen_config)
            gen_config.log_image = partial(blank_log_image_function, gen_config)
            gen_config.output_ext = "mp4"

        with_audio = bool(self.model_config.model_kwargs.get("sample_audio", True)) \
            and is_video

        return pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_frames=int(gen_config.num_frames),
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            with_audio=with_audio,
            decode=False,
        )

    def decode_staged_samples(self, staged_samples):
        """Decode the staged payloads, one vae at a time: the video vae
        decodes every payload and is freed before the audio vae loads;
        both are gone before the files are written. Frees go through
        MemoryManager."""
        from PIL import Image

        from toolkit.memory_management import MemoryManager

        own_video = self.vae is None
        if own_video:
            self.print_and_status_update(
                "magi2: loading video VAE to decode staged samples")
            self.load_vae()
        frames = []
        for _gc, _i, payload in staged_samples:
            video = self.vae.decode_latents(payload["video_latents"])
            video = ((video.float().clamp(-1, 1) + 1.0) * 127.5).round().to(
                torch.uint8)
            frames.append(video[0].permute(1, 2, 3, 0).cpu())  # (F, H, W, C)
        if own_video:
            MemoryManager.free(self.vae)
            self.vae = None
            MemoryManager.release_cached_memory()
            flush()

        waves = [None] * len(staged_samples)
        if any(p.get("with_audio") and p.get("audio_latents") is not None
               for _gc, _i, p in staged_samples):
            own_audio = self.audio_vae is None
            if own_audio:
                self.print_and_status_update(
                    "magi2: loading audio VAE to decode staged samples")
                self.load_audio_vae()
            for j, (_gc, _i, payload) in enumerate(staged_samples):
                if payload.get("with_audio") and payload["audio_latents"] is not None:
                    # decode_audio_latents returns (B, 2, samples); the writer
                    # wants the per-item stereo pair (2, samples)
                    waves[j] = self.decode_audio_latents(
                        payload["audio_latents"].float())[0].cpu()
            if own_audio:
                self.release_audio_vae()

        for j, (gen_config, idx, payload) in enumerate(staged_samples):
            if not payload["is_video"]:
                img = Image.fromarray(frames[j][0].numpy())
            else:
                img = {
                    "video": frames[j],
                    "fps": packing.VIDEO_FPS,
                    "audio": waves[j],
                    "audio_sample_rate": packing.AUDIO_SAMPLE_RATE,
                    "output_path": None,
                }
            gen_config.save_image_atomic(img, idx)
            gen_config.log_image(img, idx)
            self._after_sample_image(idx, len(staged_samples))
            flush()


class Magi2Pipeline:
    """Sample pipeline: initial-latent draws (video, then audio), a shared
    shift schedule on two ``FlowUniPCMultistepScheduler`` instances, and
    the joint video+audio denoise through ``Magi2PreviewSampler``.
    Latents stay fp32 through the loop; the DiT keeps its shipped
    precision mix."""

    def __init__(self, model):
        self.model = model

    @property
    def device(self):
        return self.model.device_torch

    def to(self, *args, **kwargs):
        return self

    def set_progress_bar_config(self, **kwargs):
        pass

    @torch.no_grad()
    def __call__(
        self,
        conditional_embeds,
        unconditional_embeds,
        height,
        width,
        num_frames,
        num_inference_steps,
        guidance_scale,
        latents=None,
        generator=None,
        with_audio=True,
        decode=False,
    ):
        model = self.model
        if decode:
            raise NotImplementedError(
                "magi2: sampling is staged (staged_sampling=True) - decode "
                "runs in decode_staged_samples with one vae at a time")
        tr = model.model
        if tr is None:
            raise RuntimeError(
                "magi2: the pipeline needs the phase-3 transformer resident")
        if tr.device == torch.device("cpu"):
            # load-forcing branch, printed reason (load-gate rule)
            model.print_and_status_update(
                "magi2: moving transformer to GPU for sampling")
            tr.to(model.device_torch)
        if not num_inference_steps or int(num_inference_steps) < 1:
            raise ValueError(
                "magi2: sample steps must be a positive count "
                "(shipped preview value: 100)")

        from diffusers.utils.torch_utils import randn_tensor

        dev = model.device_torch
        mkw = model.model_config.model_kwargs
        # video CFG comes from the sample config; audio CFG from model_kwargs
        shift = float(mkw.get("sample_shift", model.sigma_shift))
        video_scale = float(guidance_scale)
        audio_scale = float(mkw.get("audio_guidance_scale", 7.0))

        sc = packing.LATENT_SPATIAL
        h_lat, w_lat = int(height) // sc, int(width) // sc
        frames = packing.align_num_frames_down(int(num_frames))
        T = 1 + (frames - 1) // packing.LATENT_TEMPORAL
        is_video = int(num_frames) > 1

        if latents is not None:
            video = latents.to(dev, torch.float32)
        else:
            # draw order follows the producer release: video first, then
            # the audio rows
            video = randn_tensor(
                (1, packing.LATENT_CHANNELS, T, h_lat, w_lat),
                generator=generator, device=dev, dtype=torch.float32)
        audio = None
        if with_audio and is_video:
            L = packing.audio_row_count(frames)
            audio = randn_tensor(
                (1, L, packing.AUDIO_LATENT_CHANNELS),
                generator=generator, device=dev, dtype=torch.float32)

        txt_cond = model._embed_rows(conditional_embeds)
        txt_uncond = model._embed_rows(unconditional_embeds)
        text_ch = tr.post_adapter.config.text_in_channels
        for name, rows in (("cond", txt_cond), ("uncond", txt_uncond)):
            if rows.shape[-1] != text_ch and rows.shape[0] > 0:
                raise ValueError(
                    f"magi2: {name} text rows [St, {text_ch}] expected, "
                    f"got {tuple(rows.shape)}")

        video_scheduler = FlowUniPCMultistepScheduler()
        audio_scheduler = FlowUniPCMultistepScheduler()
        video_scheduler.set_timesteps(int(num_inference_steps), device=dev,
                                      shift=shift)
        audio_scheduler.set_timesteps(int(num_inference_steps), device=dev,
                                      shift=shift)
        t_list = video_scheduler.timesteps

        sampler = Magi2PreviewSampler(tr, packing, packing.TIME_CHANNEL_DIM)
        total = len(t_list)
        last = [time.perf_counter()]

        def _cb(step_idx, _n):
            now = time.perf_counter()
            print(f"magi2 sample step {step_idx + 1}/{total} "
                  f"t={int(t_list[step_idx])} last_s={now - last[0]:.2f}")
            last[0] = now

        sampler.step_callback = _cb
        print(f"magi2 sample start steps={total} shift={shift:.2f} "
              f"video_cfg={video_scale:.2f} "
              f"audio_cfg={audio_scale if audio is not None else 0.0:.2f} "
              f"size={int(height)}x{int(width)} frames={frames}")
        t0 = time.perf_counter()
        video, audio = sampler.sample(
            video, audio, txt_cond, txt_uncond,
            video_scale, audio_scale,
            video_scheduler, audio_scheduler, t_list,
        )
        v_finite = bool(torch.isfinite(video).all())
        a_finite = True if audio is None else bool(torch.isfinite(audio).all())
        print(f"magi2 sample done steps={total} "
              f"video={tuple(video.shape)} video_finite={int(v_finite)} "
              f"v_std={float(video.std()):.4f} "
              f"audio={'' if audio is None else tuple(audio.shape)} "
              f"audio_finite={int(a_finite)} "
              + (f"a_std={float(audio.std()):.4f} " if audio is not None else "")
              + f"total_s={time.perf_counter() - t0:.1f}")
        if not v_finite or not a_finite:
            raise RuntimeError(
                "magi2: denoise produced non-finite latents (aborted before "
                "decode)")

        return {
            "video_latents": video,
            "audio_latents": audio,
            "is_video": is_video,
            "with_audio": bool(with_audio and is_video and audio is not None),
        }
