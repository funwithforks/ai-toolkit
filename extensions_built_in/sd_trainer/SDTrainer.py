import os
import hashlib
import random
from collections import OrderedDict
from typing import Union, Literal, List, Optional

import numpy as np
from diffusers import T2IAdapter, AutoencoderTiny, ControlNetModel

import torch.functional as F
from torch.utils.data import DataLoader, ConcatDataset

from toolkit import train_tools
from toolkit.basic import value_map, adain, get_mean_std
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.config_modules import GenerateImageConfig
from toolkit.data_loader import get_dataloader_datasets
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO, FileItemDTO
from toolkit.dataloader_mixins import (
    BLANK_CAPTION_TEXT, dop_prior_fallback_text, dop_class_side_prompt,
)  # caption-slot contract home -- see toolkit/dataloader_mixins module header
from toolkit.dto import DTO
from toolkit.guidance import get_targeted_guidance_loss, get_guidance_loss, GuidanceType
from toolkit.image_utils import show_tensors, show_latents
from toolkit.ip_adapter import IPAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.memory_management import sync_grad_transfers
from toolkit.print import print_acc
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork
from toolkit.train_tools import get_torch_dtype, apply_snr_weight, add_all_snr_to_noise_scheduler, \
    apply_learnable_snr_gos, LearnableSNRGamma
import gc
import torch
from jobs.process import BaseSDTrainProcess
from torchvision import transforms
from diffusers import EMAModel
import math
from toolkit.train_tools import precondition_model_outputs_flow_match
from toolkit.ragged import is_ragged
from toolkit.models.diffusion_feature_extraction import DiffusionFeatureExtractor, load_dfe
from toolkit.util.losses import wavelet_loss, stepped_loss
import torch.nn.functional as F
from toolkit.unloader import unload_text_encoder
from PIL import Image
from torchvision.transforms import functional as TF
from toolkit.basic import flush, get_quick_signature_string


adapter_transforms = transforms.Compose([
    transforms.ToTensor(),
])


class SDTrainer(BaseSDTrainProcess):

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super().__init__(process_id, job, config, **kwargs)
        self.assistant_adapter: Union['T2IAdapter', 'ControlNetModel', None]
        self.do_prior_prediction = False
        self.do_long_prompts = False
        self.do_guided_loss = False
        self.taesd: Optional[AutoencoderTiny] = None

        self._clip_image_embeds_unconditional: Union[List[str], None] = None
        self.negative_prompt_pool: Union[List[str], None] = None
        self.batch_negative_prompt: Union[List[str], None] = None

        self.is_bfloat = self.train_config.dtype == "bfloat16" or self.train_config.dtype == "bf16"

        self.do_grad_scale = True
        if self.is_fine_tuning and self.is_bfloat:
            self.do_grad_scale = False
        if self.adapter_config is not None:
            if self.adapter_config.train:
                self.do_grad_scale = False

        # if self.train_config.dtype in ["fp16", "float16"]:
        #     # patch the scaler to allow fp16 training
        #     org_unscale_grads = self.scaler._unscale_grads_
        #     def _unscale_grads_replacer(optimizer, inv_scale, found_inf, allow_fp16):
        #         return org_unscale_grads(optimizer, inv_scale, found_inf, True)
        #     self.scaler._unscale_grads_ = _unscale_grads_replacer

        self.cached_blank_embeds: Optional[PromptEmbeds] = None
        self.diff_output_preservation_embeds: Optional[PromptEmbeds] = None
        # fallback class-only embeds for when the text encoder is unloaded and
        # per item DOP embeds were not cached to disk
        self.cached_dop_class_embeds: Optional[PromptEmbeds] = None
        self._dop_pending: list = []
        self._rose_accum_has_reg = False
        self._rose_accum_has_main = False
        
        self.dfe: Optional[DiffusionFeatureExtractor] = None
        self.unconditional_embeds = None
        
        if self.train_config.diff_output_preservation:
            # DOP identity comes from the captions, NOT from a required config
            # trigger word (owner contract 2026-10-27): inline
            # [trigger:X class:Y] tokens supply the pair per caption; a
            # dataset/global trigger_word (when set) supplies it for captions
            # without inline tokens. Items carrying neither already alias their
            # normal embed for the class pass (the existing
            # "trigger-not-in-caption" path), so nothing here needs a trigger.
            if self.network_config is None:
                raise ValueError("diff_output_preservation requires a network to be set")
            if self.train_config.train_text_encoder:
                raise ValueError("diff_output_preservation is not supported with train_text_encoder")
        
        if self.train_config.blank_prompt_preservation:
            if self.network_config is None:
                raise ValueError("blank_prompt_preservation requires a network to be set")
        
        if self.train_config.blank_prompt_preservation or self.train_config.diff_output_preservation:
            # always do a prior prediction when doing output preservation
            self.do_prior_prediction = True
        
        # store the loss target for a batch so we can use it in a loss
        self._guidance_loss_target_batch: float = 0.0
        if isinstance(self.train_config.guidance_loss_target, (int, float)):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target)
        elif isinstance(self.train_config.guidance_loss_target, list):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target[0])
        else:
            raise ValueError(f"Unknown guidance loss target type {type(self.train_config.guidance_loss_target)}")


    def before_model_load(self):
        pass

    def get_batch_target_size(self, batch: 'DataLoaderBatchDTO'):
        # (width, height) of the bucket the batch was cropped to; what the noisy
        # latents will be, so reference sizing can match it
        item = batch.file_items[0]
        width = getattr(item, 'crop_width', None)
        height = getattr(item, 'crop_height', None)
        if width is None or height is None:
            return None
        return (width, height)

    def get_blank_control_image(self):
        # noise instead of a black image so the fallback does not read as a
        # meaningful (solid black) reference
        control_image = torch.rand((1, 3, 224, 224), device=self.sd.device_torch, dtype=self.sd.torch_dtype)
        if self.sd.has_multiple_control_images:
            control_image = [control_image]
        return control_image

    def encode_static_prompt(self, prompt, **kwargs):
        # static embeds (blank/trigger/uncond/DOP class) are always plain text.
        # Some models (edit models) cannot encode a prompt without control images
        # and raise, only then fall back to a blank control image. Real errors
        # surface on the fallback call.
        try:
            return self.sd.encode_prompt(prompt, **kwargs)
        except Exception:
            return self.sd.encode_prompt(prompt, control_images=self.get_blank_control_image(), **kwargs)

    # ------------------------------------------------------------------
    # fixed prompt embed cache (blank/trigger/unconditional/DOP/sample
    # prompts). Same idea as dataset caption caching: encode once, reuse on
    # every later run of the same model + prompts, and skip the text encoder
    # phase entirely when nothing else needs it live.
    # ------------------------------------------------------------------
    def _load_negative_prompt_pool(self):
        # the negative prompt pool is read before deciding on the encoder:
        # pool negatives are strings, not dataset files, and are encoded
        # live during training
        if self.train_config.negative_prompt is not None:
            if os.path.exists(self.train_config.negative_prompt):
                with open(self.train_config.negative_prompt, 'r') as f:
                    self.negative_prompt_pool = f.readlines()
                    # remove empty
                    self.negative_prompt_pool = [x.strip() for x in self.negative_prompt_pool if x.strip() != ""]
            else:
                # single prompt
                self.negative_prompt_pool = [self.train_config.negative_prompt]

    def _compute_live_text_encoder_needed(self):
        # features that still use the text encoder during training, even when
        # everything cacheable is cached:
        #  - negative prompt pool: random negatives are encoded per step
        #  - prompt dropout: only applied at live encode time. Until cached
        #    embedding variants exist, runs with it enabled keep the encoder
        #    resident so live encoding is available.
        return (
            self.negative_prompt_pool is not None
            and (self.train_config.do_cfg or self.train_config.do_random_cfg)
        ) or self.train_config.prompt_dropout_prob > 0

    def _sample_embeds_cacheable(self):
        # whether sample-prompt embeds can be persisted for later runs: only
        # under the caching regime (unload_text_encoder or dataset embed
        # caching). Control images no longer disqualify a sample -- their
        # identity (paths + content signatures + target size) rides in the
        # cache flags via _sample_ctrl_flags, the same primitive the dataset
        # embed keys use, so a changed control lands on a fresh cache file.
        if self.sample_config is None:
            return True
        return (
            self.train_config.unload_text_encoder or self.is_caching_text_embeddings
        )

    def post_process_generate_image_config_list(self, generate_image_config_list):
        # the model gets the last word on the round's configs. A model that
        # samples conditioned staged rounds from dataset-side cached latents
        # declares supports_dataset_first_frame_conditioning and owns the
        # matching (its producer runs on the process's datasets); every other
        # model's list passes through the base hook untouched.
        generate_image_config_list = super().post_process_generate_image_config_list(
            generate_image_config_list
        )
        if getattr(self.sd, "supports_dataset_first_frame_conditioning", False):
            self.sd.attach_dataset_first_frame_latents(
                generate_image_config_list, self.datasets
            )
        return generate_image_config_list

    def _sample_ctrl_flags(self, gen_img_config):
        # control identity for one sample's embed cache flags: the resolved
        # ctrl paths, their content signatures, and the target size the refs
        # are sized against. Must be computed identically by the gate
        # (_fixed_embed_targets) and the writer (cache_sample_prompts) -- both
        # autoparse the same GenerateImageConfig shape.
        if not getattr(self.sd, 'encode_control_in_text_embeddings', False):
            return {}
        paths = [
            getattr(gen_img_config, a, None)
            for a in ('ctrl_img', 'ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3')
        ]
        paths = [p for p in paths if p is not None]
        if not paths:
            return {}
        from toolkit.dataloader_mixins import _signature_hash

        sigs = [get_quick_signature_string(str(p)) for p in paths]
        flags = {'ctrl': '|'.join(str(p) for p in paths)}
        if all(s is not None for s in sigs):
            flags['ctrl_sig'] = ','.join(str(_signature_hash(s)) for s in sigs)
        flags['target_size'] = f"{gen_img_config.width}x{gen_img_config.height}"
        return flags

    def _uses_negative_embeds(self):
        # per-arch negative rule: an arch whose sampler discards negative
        # embeds (uses_negative_prompt_embeds False, ideogram4's
        # image-only-uncond CFG) caches and fetches none. The fixed
        # 'unconditional' embed additionally stays for the do_guidance_loss
        # training pass, which consumes it regardless of sampling.
        if getattr(self.sd, 'uses_negative_prompt_embeds', True):
            return True
        return bool(getattr(self.train_config, 'do_guidance_loss', False))

    def _fixed_embed_targets(self):
        # (kind, text, flags) for every fixed-prompt embed this run needs,
        # matching exactly what cache_pre_train_text_embeddings encodes.
        # Returns None when something is not cacheable (sample prompts whose
        # embeds are encoded with control images through the text encoder).
        targets = []
        if not getattr(self.sd, 'is_llm', False) and self._uses_negative_embeds():
            targets.append((
                'unconditional',
                self.train_config.unconditional_prompt,
                {'long_prompts': self.do_long_prompts},
            ))
        if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
            # texts come from the caption-slot contract home (module header
            # of toolkit/dataloader_mixins), not from local literals
            targets.append(('blank', BLANK_CAPTION_TEXT, {}))
            # no 'trigger' kind: a trigger word never belongs in any dropout
            # slot (owner contract 2026-10-27) -- see the dropout swap in
            # train_single_accumulation
            if self.train_config.diff_output_preservation:
                targets.append((
                    'dop_class',
                    dop_prior_fallback_text(
                        self.train_config.diff_output_preservation_class),
                    {},
                ))
            if (
                not self.train_config.disable_sampling
                and self.sample_config is not None
                and len(self.sample_config.prompts) > 0
            ):
                for i in range(len(self.sample_config.prompts)):
                    item = self.sample_config.samples[i]
                    prompt = self.sample_config.prompts[i]
                    if self.trigger_word is not None:
                        prompt = self.sd.inject_trigger_into_prompt(
                            prompt, self.trigger_word, add_if_not_present=False
                        )
                    # autoparse exactly as cache_sample_prompts does, ctrl
                    # fields seeded -- an explicit or inline control image
                    # changes what the prompt encodes to, so it must be part
                    # of the target identity (via the flags), never invisible
                    gen_img_config = GenerateImageConfig(
                        prompt=prompt,
                        negative_prompt=item.neg,
                        output_path='placeholder.jpg',
                        ctrl_img=item.ctrl_img,
                        ctrl_img_1=item.ctrl_img_1,
                        ctrl_img_2=item.ctrl_img_2,
                        ctrl_img_3=item.ctrl_img_3,
                    )
                    ctrl_flags = self._sample_ctrl_flags(gen_img_config)
                    targets.append((f'sample_pos_{i}', gen_img_config.prompt, ctrl_flags))
                    if getattr(self.sd, 'uses_negative_prompt_embeds', True):
                        targets.append((f'sample_neg_{i}', gen_img_config.negative_prompt, ctrl_flags))
        return targets

    def _fixed_embed_cache_path(self, kind, text, flags, for_write=False):
        model_id = f"{self.sd.arch}|{self.sd.model_config.name_or_path}"
        space_version = getattr(self.sd, 'text_embedding_space_version', 0)
        # One copy per unique prompt: a sample embed depends only on the text
        # (plus model/space/flags), never on the sample index, so the filename
        # digests the base kind. The full kind (with index) stays the
        # positional load key, so the same prompt generated at several
        # resolutions maps every index to the same file.
        digest_kind = kind
        if kind.startswith('sample_pos_') or kind.startswith('sample_neg_'):
            digest_kind = kind.rsplit('_', 1)[0]
        flag_str = '|'.join(f'{k}={v}' for k, v in sorted(flags.items()))
        digest = hashlib.md5(
            f"{digest_kind}|{model_id}|{space_version}|{text}|{flag_str}".encode()
        ).hexdigest()[:16]
        filename = f"{kind}_{digest}.safetensors"
        # Shared cache, keyed by model: what a prompt encodes to does not
        # depend on which job asks, so a new job must NOT have to load the
        # (huge) text encoder just to re-encode prompts another job already
        # cached. The digest already covers model/space/prompt/flags, so one
        # namespace per model is collision-safe.
        shared_dir = os.path.join(
            self.training_folder,
            '.prompt_embed_cache',
            hashlib.md5(f"{model_id}|{space_version}".encode()).hexdigest()[:12],
        )
        shared = os.path.join(shared_dir, filename)
        if for_write:
            return shared
        legacy = os.path.join(self.save_root, '.prompt_embed_cache', filename)
        if not os.path.exists(shared) and os.path.exists(legacy):
            return legacy
        return shared

    def _save_fixed_embed(self, kind, text, flags, embeds):
        try:
            path = self._fixed_embed_cache_path(kind, text, flags, for_write=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            embeds.detach().to('cpu').save(path)
        except Exception as e:
            print_acc(f" - could not cache {kind} prompt embeds: {e}")

    def _fixed_embed_valid(self, kind, text, flags):
        # present + accepted by the model's cache-format check (stale
        # formats re-encode through the TE phase, overwriting the file)
        path = self._fixed_embed_cache_path(kind, text, flags)
        if not os.path.exists(path):
            return False
        return self.sd.embed_file_valid(path)

    def fixed_embeds_cached(self):
        targets = self._fixed_embed_targets()
        if targets is None:
            return False
        missing = [
            kind
            for kind, text, flags in targets
            if not self._fixed_embed_valid(kind, text, flags)
        ]
        if missing:
            # say why the text encoder is being loaded: every branch that
            # forces the load prints its reason
            print_acc(
                f" - text encoder needed: fixed prompt embeds not cached: "
                f"{sorted(set(missing))}"
            )
        return not missing

    def needs_text_encoder_load(self):
        # the training process asks before the text encoder phase; False skips
        # loading it entirely (everything cached, nothing encodes live)
        if not getattr(self.sd, 'has_text_encoder', True):
            # the arch declares no neural text encoder (an llm whose loss
            # consumes token ids from the cached artifact): phase 2 has
            # nothing to load and nothing to cache
            print_acc("Skipping text encoder load - the arch declares no text encoder")
            return False
        for dataset in (self._dataset_objs or []) + (self._dataset_reg_objs or []):
            if not dataset.text_embedding_complete():
                return True
        if self.train_config.train_text_encoder:
            return True
        if self.embed_config is not None:
            return True
        if self._validation_embeds_pending():
            # validation prompt embeds cache in phase 2 like every other
            # embedding; a missing or stale cache file loads the encoder for
            # the re-encode. Paired clause on the VAE gate:
            # BaseSDTrainProcess vae_load_needed / _validation_latents_pending
            return True
        if not (self.train_config.unload_text_encoder or self.is_caching_text_embeddings):
            # captions are encoded live every epoch
            return True
        self._load_negative_prompt_pool()
        if self._compute_live_text_encoder_needed():
            return True
        if not self.fixed_embeds_cached():
            return True
        return False

    def _load_fixed_embeds_from_cache(self):
        print_acc("Loading fixed prompt embeddings from cache")
        sample_cache = {}
        loaded_by_path = {}  # one object per unique embed file, however many indices map to it
        for kind, text, flags in self._fixed_embed_targets():
            path = self._fixed_embed_cache_path(kind, text, flags)
            if path in loaded_by_path:
                embeds = loaded_by_path[path]
            else:
                embeds = PromptEmbeds.load(path)
                loaded_by_path[path] = embeds
            if kind == 'unconditional':
                self.unconditional_embeds = embeds.to(
                    self.device_torch, dtype=self.sd.torch_dtype
                ).detach()
            elif kind == 'blank':
                self.cached_blank_embeds = embeds
            elif kind == 'dop_class':
                self.cached_dop_class_embeds = embeds
                self.diff_output_preservation_embeds = embeds
            elif kind.startswith('sample_pos_'):
                sample_cache.setdefault(int(kind.rsplit('_', 1)[1]), {})['conditional'] = embeds
            elif kind.startswith('sample_neg_'):
                sample_cache.setdefault(int(kind.rsplit('_', 1)[1]), {})['unconditional'] = embeds
        if sample_cache:
            self.sd.sample_prompts_cache = [sample_cache[i] for i in sorted(sample_cache)]
    
    def cache_sample_prompts(self):
        if self.train_config.disable_sampling:
            return
        if self.sample_config is not None and self.sample_config.samples is not None and len(self.sample_config.samples) > 0:
            # cache all the samples
            self.sd.sample_prompts_cache = []
            sample_folder = os.path.join(self.save_root, 'samples')
            output_path = os.path.join(sample_folder, 'test.jpg')
            # only persist the plain-text embeds when a later run could reuse
            # them (same guard as _fixed_embed_targets)
            embeds_cacheable = (
                (self.train_config.unload_text_encoder or self.is_caching_text_embeddings)
                and self._sample_embeds_cacheable()
            )
            for i in range(len(self.sample_config.prompts)):
                sample_item = self.sample_config.samples[i]
                prompt = self.sample_config.prompts[i]
                want_neg = getattr(self.sd, 'uses_negative_prompt_embeds', True)
                
                if self.trigger_word is not None:
                    prompt = self.sd.inject_trigger_into_prompt(
                        prompt, self.trigger_word, add_if_not_present=False
                    )

                # needed so we can autoparse the prompt to handle flags
                gen_img_config = GenerateImageConfig(
                    prompt=prompt, # it will autoparse the prompt
                    negative_prompt=sample_item.neg,
                    output_path=output_path,
                    ctrl_img=sample_item.ctrl_img,
                    ctrl_img_1=sample_item.ctrl_img_1,
                    ctrl_img_2=sample_item.ctrl_img_2,
                    ctrl_img_3=sample_item.ctrl_img_3,
                )
                
                has_control_images = False
                if gen_img_config.ctrl_img is not None or gen_img_config.ctrl_img_1 is not None or gen_img_config.ctrl_img_2 is not None or gen_img_config.ctrl_img_3 is not None:
                    has_control_images = True
                # see if we need to encode the control images
                if self.sd.encode_control_in_text_embeddings and has_control_images:
                    ctrl_flags = self._sample_ctrl_flags(gen_img_config)
                    pos_cached = embeds_cacheable and self._fixed_embed_valid(
                        f'sample_pos_{i}', gen_img_config.prompt, ctrl_flags)
                    neg_cached = (
                        want_neg and embeds_cacheable
                        and self._fixed_embed_valid(
                            f'sample_neg_{i}', gen_img_config.negative_prompt,
                            ctrl_flags)
                    )

                    if pos_cached and (neg_cached or not want_neg):
                        # the embeds this run needs are cached under the
                        # control-keyed flags: no ctrl decode, no encoder pass
                        # (the negative is skipped entirely when the arch's
                        # sampler discards it)
                        positive = PromptEmbeds.load(self._fixed_embed_cache_path(
                            f'sample_pos_{i}', gen_img_config.prompt, ctrl_flags))
                        negative = PromptEmbeds.load(self._fixed_embed_cache_path(
                            f'sample_neg_{i}', gen_img_config.negative_prompt,
                            ctrl_flags)) if want_neg else None
                    else:
                        self.sd.prepare_sample_prompt_context(gen_img_config)

                        video_exts = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']

                        def _is_ctrl_video(pth):
                            return os.path.splitext(str(pth))[1].lower() in video_exts

                        ctrl_img_list = []

                        if gen_img_config.ctrl_img is not None and _is_ctrl_video(gen_img_config.ctrl_img):
                            # control VIDEO: pass the path through; models with
                            # supports_video_control_images handle it in get_prompt_embeds
                            ctrl_img_list.append(str(gen_img_config.ctrl_img))
                        elif gen_img_config.ctrl_img is not None:
                            ctrl_img = Image.open(gen_img_config.ctrl_img).convert("RGB")
                            # convert to 0 to 1 tensor
                            ctrl_img = (
                                TF.to_tensor(ctrl_img)
                                .unsqueeze(0)
                                .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            )
                            ctrl_img_list.append(ctrl_img)

                        if gen_img_config.ctrl_img_1 is not None and _is_ctrl_video(gen_img_config.ctrl_img_1):
                            # control VIDEO: pass the path through; models with
                            # supports_video_control_images handle it in get_prompt_embeds
                            ctrl_img_list.append(str(gen_img_config.ctrl_img_1))
                        elif gen_img_config.ctrl_img_1 is not None:
                            ctrl_img_1 = Image.open(gen_img_config.ctrl_img_1).convert("RGB")
                            # convert to 0 to 1 tensor
                            ctrl_img_1 = (
                                TF.to_tensor(ctrl_img_1)
                                .unsqueeze(0)
                                .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            )
                            ctrl_img_list.append(ctrl_img_1)
                        if gen_img_config.ctrl_img_2 is not None and _is_ctrl_video(gen_img_config.ctrl_img_2):
                            # control VIDEO: pass the path through; models with
                            # supports_video_control_images handle it in get_prompt_embeds
                            ctrl_img_list.append(str(gen_img_config.ctrl_img_2))
                        elif gen_img_config.ctrl_img_2 is not None:
                            ctrl_img_2 = Image.open(gen_img_config.ctrl_img_2).convert("RGB")
                            # convert to 0 to 1 tensor
                            ctrl_img_2 = (
                                TF.to_tensor(ctrl_img_2)
                                .unsqueeze(0)
                                .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            )
                            ctrl_img_list.append(ctrl_img_2)
                        if gen_img_config.ctrl_img_3 is not None and _is_ctrl_video(gen_img_config.ctrl_img_3):
                            # control VIDEO: pass the path through; models with
                            # supports_video_control_images handle it in get_prompt_embeds
                            ctrl_img_list.append(str(gen_img_config.ctrl_img_3))
                        elif gen_img_config.ctrl_img_3 is not None:
                            ctrl_img_3 = Image.open(gen_img_config.ctrl_img_3).convert("RGB")
                            # convert to 0 to 1 tensor
                            ctrl_img_3 = (
                                TF.to_tensor(ctrl_img_3)
                                .unsqueeze(0)
                                .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            )
                            ctrl_img_list.append(ctrl_img_3)

                        if self.sd.has_multiple_control_images:
                            ctrl_img = ctrl_img_list
                        else:
                            ctrl_img = ctrl_img_list[0] if len(ctrl_img_list) > 0 else None


                        target_size = (gen_img_config.width, gen_img_config.height)
                        positive = self.sd.encode_prompt(
                            gen_img_config.prompt,
                            control_images=ctrl_img,
                            target_size=target_size,
                        ).to('cpu')
                        negative = (
                            self.sd.encode_prompt(
                                gen_img_config.negative_prompt,
                                control_images=ctrl_img,
                                target_size=target_size,
                            ).to('cpu')
                            if want_neg
                            else None
                        )
                        if embeds_cacheable:
                            self._save_fixed_embed(
                                f'sample_pos_{i}', gen_img_config.prompt, ctrl_flags, positive)
                            if want_neg:
                                self._save_fixed_embed(
                                    f'sample_neg_{i}', gen_img_config.negative_prompt,
                                    ctrl_flags, negative)
                else:
                    positive = self.sd.encode_prompt(gen_img_config.prompt).to('cpu')
                    negative = (
                        self.sd.encode_prompt(gen_img_config.negative_prompt).to('cpu')
                        if want_neg
                        else None
                    )
                    # plain-text sample embeds are cacheable for later runs
                    if embeds_cacheable:
                        self._save_fixed_embed(
                            f'sample_pos_{i}', gen_img_config.prompt, {}, positive)
                        if want_neg:
                            self._save_fixed_embed(
                                f'sample_neg_{i}', gen_img_config.negative_prompt, {},
                                negative)
                
                self.sd.sample_prompts_cache.append({
                    'conditional': positive,
                    'unconditional': negative
                })
        

    def before_dataset_load(self):
        self.assistant_adapter = None
        # get adapter assistant if one is set
        if self.train_config.adapter_assist_name_or_path is not None:
            adapter_path = self.train_config.adapter_assist_name_or_path

            if self.train_config.adapter_assist_type == "t2i":
                # dont name this adapter since we are not training it
                self.assistant_adapter = T2IAdapter.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch)
            elif self.train_config.adapter_assist_type == "control_net":
                self.assistant_adapter = ControlNetModel.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))
            else:
                raise ValueError(f"Unknown adapter assist type {self.train_config.adapter_assist_type}")

            self.assistant_adapter.eval()
            self.assistant_adapter.requires_grad_(False)
            flush()
        if self.train_config.train_turbo and self.train_config.show_turbo_outputs:
            if self.model_config.is_xl:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesdxl",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            else:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            self.taesd.to(dtype=get_torch_dtype(self.train_config.dtype), device=self.device_torch)
            self.taesd.eval()
            self.taesd.requires_grad_(False)

    def cache_pre_train_text_embeddings(self):
        # Runs during the text encoder load phase while the encoder is
        # resident: encode every fixed prompt the training loop needs, then
        # free the encoder when nothing else uses it.

        self._load_negative_prompt_pool()
        self.live_text_encoder_needed = self._compute_live_text_encoder_needed()

        if self.sd.text_encoder is None:
            # Two ways a with-TE arch lands here with the encoder absent:
            # the arch declares no text encoder (the flags genuinely do not
            # apply to it -- refused as before), or a prior caching pass
            # legitimately unloaded it and every embed this run needs is
            # cached (needs_text_encoder_load returned False for exactly
            # that state). The first refuses; the second serves from cache.
            if not getattr(self.sd, 'has_text_encoder', True):
                if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
                    raise ValueError(
                        f"{type(self.sd).__name__} has no text encoder: "
                        "unload_text_encoder and text-embedding caching do not apply to it."
                    )
            self._load_fixed_embeds_from_cache()
            return

        # cache unconditional embeds (blank prompt); text-generating models have no text encoder
        if not getattr(self.sd, 'is_llm', False):
            with torch.no_grad():
                self.unconditional_embeds = self.encode_static_prompt(
                    [self.train_config.unconditional_prompt],
                    long_prompts=self.do_long_prompts,
                ).to(
                    self.device_torch,
                    dtype=self.sd.torch_dtype
                ).detach()
                if self._uses_negative_embeds():
                    self._save_fixed_embed(
                        'unconditional', self.train_config.unconditional_prompt,
                        {'long_prompts': self.do_long_prompts}, self.unconditional_embeds,
                    )

        # handle unload text encoder
        if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
            print_acc("Caching fixed prompt embeddings")
            with torch.no_grad():
                if self.train_config.train_text_encoder:
                    raise ValueError("Cannot unload text encoder if training text encoder")
                # cache embeddings
                self.sd.text_encoder_to(self.device_torch)
                self.cached_blank_embeds = self.encode_static_prompt(BLANK_CAPTION_TEXT)
                self._save_fixed_embed('blank', BLANK_CAPTION_TEXT, {}, self.cached_blank_embeds)
                if self.train_config.diff_output_preservation:
                    dop_class_text = dop_prior_fallback_text(
                        self.train_config.diff_output_preservation_class)
                    self.cached_dop_class_embeds = self.encode_static_prompt(dop_class_text)
                    self.diff_output_preservation_embeds = self.cached_dop_class_embeds
                    self._save_fixed_embed(
                        'dop_class', dop_class_text,
                        {}, self.cached_dop_class_embeds)
                
                self.cache_sample_prompts()

                # unload the text encoder
                if self.is_caching_text_embeddings and self.live_text_encoder_needed:
                    print_acc("\n***** KEEPING TEXT ENCODER LOADED *****")
                    print_acc("The current config encodes prompts during training")
                    print_acc("(negative prompt pool and/or prompt dropout), so the")
                    print_acc("text encoder stays resident.")
                    print_acc("************************************")
                    print_acc("")
                elif self.is_caching_text_embeddings:
                    print_acc("\n***** UNLOADING TEXT ENCODER *****")
                    print_acc("Embeddings cached to disk. We dont need the text encoder anymore")
                    print_acc("***********************************")
                    print_acc("")
                    unload_text_encoder(self.sd)
                else:
                    print_acc("\n***** UNLOADING TEXT ENCODER *****")
                    print_acc("This will train only with a blank prompt or trigger word, if set")
                    print_acc("If this is not what you want, remove the unload_text_encoder flag")
                    print_acc("***********************************")
                    print_acc("")
                    # todo once every model is tested to work, unload properly. Though, this will all be merged into one thing.
                    # keep legacy usage for now. 
                    self.sd.text_encoder_to("cpu")
                flush()

    def hook_before_train_loop(self):
        super().hook_before_train_loop()
        # fixed prompt embeddings (and the negative prompt pool) were prepared
        # during the text encoder load phase; see cache_pre_train_text_embeddings
        
        if self.train_config.do_prior_divergence:
            self.do_prior_prediction = True
        if getattr(self.sd, 'dopsd_self_ref', False):
            # D-OPSD: the teacher (prior) prediction is the training target
            self.do_prior_prediction = True
        # move vae to device if we did not cache latents
        if self.sd.vae is not None:
            if not self.is_latents_cached:
                self.sd.vae.eval()
                self.sd.vae.to(self.device_torch)
            else:
                # offload it. Already cached
                self.sd.vae.to('cpu')
                flush()
        if self.sd.noise_scheduler is not None:
            add_all_snr_to_noise_scheduler(self.sd.noise_scheduler, self.device_torch)
        if self.adapter is not None:
            self.adapter.to(self.device_torch)

            # check if we have regs and using adapter and caching clip embeddings
            has_reg = self.datasets_reg is not None and len(self.datasets_reg) > 0
            is_caching_clip_embeddings = self.datasets is not None and any([self.datasets[i].cache_clip_vision_to_disk for i in range(len(self.datasets))])

            if has_reg and is_caching_clip_embeddings:
                # we need a list of unconditional clip image embeds from other datasets to handle regs
                unconditional_clip_image_embeds = []
                datasets = get_dataloader_datasets(self.data_loader)
                for i in range(len(datasets)):
                    unconditional_clip_image_embeds += datasets[i].clip_vision_unconditional_cache

                if len(unconditional_clip_image_embeds) == 0:
                    raise ValueError("No unconditional clip image embeds found. This should not happen")

                self._clip_image_embeds_unconditional = unconditional_clip_image_embeds

        if self.train_config.blank_prompt_preservation and self.cached_blank_embeds is None:
            # make sure we have this if not unloading
            self.cached_blank_embeds = self.sd.encode_prompt("").to(
                self.device_torch,
                dtype=self.sd.torch_dtype
            ).detach()
        
        if self.train_config.diffusion_feature_extractor_path is not None:
            vae = self.sd.vae
            # if not (self.model_config.arch in ["flux"]) or self.sd.vae.__class__.__name__ == "AutoencoderPixelMixer":
            #     vae = self.sd.vae
            self.dfe = load_dfe(
                self.train_config.diffusion_feature_extractor_path, 
                vae=vae,
                sd=self.sd
            )
            self.dfe.to(self.device_torch)
            if hasattr(self.dfe, 'vision_encoder'):
                # must be set to train for gradient checkpointing to work
                self.dfe.vision_encoder.train()
                self.dfe.vision_encoder.gradient_checkpointing = True
            elif hasattr(self.dfe, 'model'):
                if hasattr(self.dfe.model, 'enable_gradient_checkpointing'): 
                    self.dfe.model.train()
                    self.dfe.model.enable_gradient_checkpointing()
                if hasattr(self.dfe.model, 'gradient_checkpointing_enable'): 
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing_enable()
                elif hasattr(self.dfe.model, 'gradient_checkpointing'):
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing = True
                else:
                    print_acc("Warning: Could not enable gradient checkpointing on diffusion feature extractor model.")
            else:
                self.dfe.eval()
                
            # enable gradient checkpointing on the vae
            if vae is not None and self.train_config.gradient_checkpointing:
                try:
                    vae.enable_gradient_checkpointing()
                    vae.train()
                except:
                    pass


    def process_output_for_turbo(self, pred, noisy_latents, timesteps, noise, batch):
        # to process turbo learning, we make one big step from our current timestep to the end
        # we then denoise the prediction on that remaining step and target our loss to our target latents
        # this currently only works on euler_a (that I know of). Would work on others, but needs to be coded to do so.
        # needs to be done on each item in batch as they may all have different timesteps
        batch_size = pred.shape[0]
        pred_chunks = torch.chunk(pred, batch_size, dim=0)
        noisy_latents_chunks = torch.chunk(noisy_latents, batch_size, dim=0)
        timesteps_chunks = torch.chunk(timesteps, batch_size, dim=0)
        latent_chunks = torch.chunk(batch.latents, batch_size, dim=0)
        noise_chunks = torch.chunk(noise, batch_size, dim=0)

        with torch.no_grad():
            # set the timesteps to 1000 so we can capture them to calculate the sigmas
            self.sd.noise_scheduler.set_timesteps(
                self.sd.noise_scheduler.config.num_train_timesteps,
                device=self.device_torch
            )
            train_timesteps = self.sd.noise_scheduler.timesteps.clone().detach()

            train_sigmas = self.sd.noise_scheduler.sigmas.clone().detach()

            # set the scheduler to one timestep, we build the step and sigmas for each item in batch for the partial step
            self.sd.noise_scheduler.set_timesteps(
                1,
                device=self.device_torch
            )

        denoised_pred_chunks = []
        target_pred_chunks = []

        for i in range(batch_size):
            pred_item = pred_chunks[i]
            noisy_latents_item = noisy_latents_chunks[i]
            timesteps_item = timesteps_chunks[i]
            latents_item = latent_chunks[i]
            noise_item = noise_chunks[i]
            with torch.no_grad():
                timestep_idx = [(train_timesteps == t).nonzero().item() for t in timesteps_item][0]
                single_step_timestep_schedule = [timesteps_item.squeeze().item()]
                # extract the sigma idx for our midpoint timestep
                sigmas = train_sigmas[timestep_idx:timestep_idx + 1].to(self.device_torch)

                end_sigma_idx = random.randint(timestep_idx, len(train_sigmas) - 1)
                end_sigma = train_sigmas[end_sigma_idx:end_sigma_idx + 1].to(self.device_torch)

                # add noise to our target

                # build the big sigma step. The to step will now be to 0 giving it a full remaining denoising half step
                # self.sd.noise_scheduler.sigmas = torch.cat([sigmas, torch.zeros_like(sigmas)]).detach()
                self.sd.noise_scheduler.sigmas = torch.cat([sigmas, end_sigma]).detach()
                # set our single timstep
                self.sd.noise_scheduler.timesteps = torch.from_numpy(
                    np.array(single_step_timestep_schedule, dtype=np.float32)
                ).to(device=self.device_torch)

                # set the step index to None so it will be recalculated on first step
                self.sd.noise_scheduler._step_index = None

            denoised_latent = self.sd.noise_scheduler.step(
                pred_item, timesteps_item, noisy_latents_item.detach(), return_dict=False
            )[0]

            residual_noise = (noise_item * end_sigma.flatten()).detach().to(self.device_torch, dtype=get_torch_dtype(
                self.train_config.dtype))
            # remove the residual noise from the denoised latents. Output should be a clean prediction (theoretically)
            denoised_latent = denoised_latent - residual_noise

            denoised_pred_chunks.append(denoised_latent)

        denoised_latents = torch.cat(denoised_pred_chunks, dim=0)
        # set the scheduler back to the original timesteps
        self.sd.noise_scheduler.set_timesteps(
            self.sd.noise_scheduler.config.num_train_timesteps,
            device=self.device_torch
        )

        output = denoised_latents / self.sd.vae.config['scaling_factor']
        output = self.sd.vae.decode(output).sample

        if self.train_config.show_turbo_outputs:
            # since we are completely denoising, we can show them here
            with torch.no_grad():
                show_tensors(output)

        # we return our big partial step denoised latents as our pred and our untouched latents as our target.
        # you can do mse against the two here  or run the denoised through the vae for pixel space loss against the
        # input tensor images.

        return output, batch.tensor.to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))

    # you can expand these in a child class to make customization easier
    def _calculate_loss_ragged(self, noise_pred, noise, noisy_latents, timesteps,
                               batch, mask_multiplier, prior_pred):
        """Per-sample loss for a ragged batch (no shared spatial shape).

        The stacked path reduces with ``loss.mean([1, 2, 3])`` -- a per-sample
        mean over each sample's own elements. Taking that mean per item and
        stacking yields the same (B,) vector by construction, and everything
        after the reduction (timestep weight, loss multiplier, snr weights,
        the batch mean) never touches a spatial axis, so it is reproduced here
        as-is. Verified equal to the stacked path on equal shapes.

        Deliberately a separate method: the shared path cannot drift, and
        anything that genuinely needs per-element math (masks, prior and
        preservation passes, turbo/t0/fft losses) is refused here rather than
        approximated per sample.
        """
        tc = self.train_config
        if not (is_ragged(noise_pred) and is_ragged(batch.latents)
                and is_ragged(noise)):
            raise NotImplementedError(
                "ragged loss needs ragged predictions, latents and noise "
                f"together (got pred={type(noise_pred).__name__}, "
                f"latents={type(batch.latents).__name__}, "
                f"noise={type(noise).__name__}). A mix means one stage stacked "
                "the batch -- refusing instead of relying on shapes happening "
                "to line up.")
        if noise_pred.shapes != batch.latents.shapes or noise.shapes != batch.latents.shapes:
            raise ValueError(
                "ragged loss: per-sample shapes must line up across pred, "
                f"noise and latents (got pred={noise_pred.shapes}, "
                f"noise={noise.shapes}, latents={batch.latents.shapes})")
        if prior_pred is not None:
            raise NotImplementedError(
                "prior loss (prior_reg / inverted_mask_prior) is not "
                "implemented for ragged batches")
        if getattr(self, 'assistant_adapter', None) is not None:
            raise NotImplementedError(
                "assistant adapters run the batch through one rectangle; not "
                "implemented for ragged batches")
        if tc.do_differential_guidance:
            raise NotImplementedError(
                "do_differential_guidance is not implemented for ragged batches")
        if getattr(batch, 'dopsd_prompt_embeds', None) is not None:
            raise NotImplementedError(
                "D-OPSD teacher passes are not implemented for ragged batches")
        # mask_multiplier arrives as the trainer's (B,1,1,1) tensor (ones when
        # the batch is unmasked -- real mask tensors are refused before here).
        # It is constant per sample, so multiplying the per-sample means is
        # EXACTLY the stacked path's pre-reduction per-element multiply.
        mask_mult = mask_multiplier
        if isinstance(mask_mult, torch.Tensor):
            if mask_mult.numel() == 1:
                mask_mult = float(mask_mult.reshape(-1)[0])
            elif mask_mult.numel() == len(noise_pred):
                mask_mult = mask_mult.reshape(-1)  # applied after stacking
            else:
                raise NotImplementedError(
                    "ragged loss: mask_multiplier carries more values than "
                    f"samples ({mask_mult.numel()} for {len(noise_pred)} "
                    "samples) -- that is a per-element mask, which has no "
                    "shared shape across a ragged batch")
        if tc.loss_type not in ('mse', 'mae'):
            raise NotImplementedError(
                f"ragged loss does not implement loss_type={tc.loss_type}")

        with torch.no_grad():
            # same target rule as the stacked path, in the same precedence
            if hasattr(self.sd, 'get_loss_target'):
                target = self.sd.get_loss_target(
                    noise=noise, batch=batch, timesteps=timesteps).detach()
            elif self.sd.is_flow_matching:
                target = (noise - batch.latents).detach()
            else:
                raise NotImplementedError(
                    "ragged loss supports a model-provided target or the "
                    "flow-match (noise - latents) target only")

        # per-sample mean == one row of the stacked path's mean([1, 2, 3])
        per_sample = []
        for pred_i, target_i in zip(noise_pred, target):
            if tc.loss_type == 'mae':
                per_sample.append(F.l1_loss(
                    pred_i.float(), target_i.float(), reduction='none').mean())
            else:
                per_sample.append(F.mse_loss(
                    pred_i.float(), target_i.float(), reduction='none').mean())
        loss = torch.stack(per_sample)
        # per-sample mask/reg weight (see normalization above the stack):
        # constant across each sample's elements, so applying it to the means
        # matches the stacked path's pre-reduction per-element multiply
        loss = loss * mask_mult

        # a timestep weight is constant across a sample's elements, so scaling
        # the per-sample mean is exactly what scaling the per-element loss did
        if self.sd.is_flow_matching and (
                tc.linear_timesteps or tc.linear_timesteps2
                or tc.timestep_type == 'weighted'):
            weight = self.sd.noise_scheduler.get_weights_for_timesteps(
                timesteps,
                v2=tc.linear_timesteps2,
                timestep_type=tc.timestep_type,
                x0_pred=self.sd.x0_pred,
            ).to(loss.device, dtype=loss.dtype)
            loss = loss * weight.detach()

        loss_multiplier = torch.tensor(
            batch.loss_multiplier_list).to(loss.device, dtype=loss.dtype)
        loss = loss * loss_multiplier

        if tc.learnable_snr_gos:
            loss = apply_learnable_snr_gos(loss, timesteps, self.snr_gos)
        elif tc.snr_gamma is not None and tc.snr_gamma > 0.000001:
            loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler,
                                    tc.snr_gamma, fixed=True)
        elif tc.min_snr_gamma is not None and tc.min_snr_gamma > 0.000001:
            loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler,
                                    tc.min_snr_gamma)

        return loss.mean()

    def calculate_loss(
            self,
            noise_pred: torch.Tensor,
            noise: torch.Tensor,
            noisy_latents: torch.Tensor,
            timesteps: torch.Tensor,
            batch: 'DataLoaderBatchDTO',
            mask_multiplier: Union[torch.Tensor, float] = 1.0,
            prior_pred: Union[torch.Tensor, None] = None,
            **kwargs
    ):
        if is_ragged(noise_pred) or is_ragged(batch.latents) or is_ragged(noise):
            return self._calculate_loss_ragged(
                noise_pred, noise, noisy_latents, timesteps, batch,
                mask_multiplier, prior_pred)

        loss_target = self.train_config.loss_target
        is_reg = any(batch.get_is_reg_list())
        additional_loss = 0.0

        prior_mask_multiplier = None
        target_mask_multiplier = None
        dtype = get_torch_dtype(self.train_config.dtype)

        # joint audio models return a DTO: video pred as the tensor, the audio
        # pred and its target riding as extras on each pass's own prediction.
        # Grab them before any math rebinds noise_pred to a plain tensor.
        audio_pred = noise_pred.get('audio') if isinstance(noise_pred, DTO) else None
        audio_target = noise_pred.get('audio_target') if isinstance(noise_pred, DTO) else None
        audio_sigma = noise_pred.get('audio_sigma') if isinstance(noise_pred, DTO) else None

        has_mask = batch.mask_tensor is not None

        with torch.no_grad():
            loss_multiplier = torch.tensor(batch.loss_multiplier_list).to(self.device_torch, dtype=torch.float32)

        if self.train_config.match_noise_norm:
            # match the norm of the noise
            noise_norm = torch.linalg.vector_norm(noise, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred_norm = torch.linalg.vector_norm(noise_pred, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred = noise_pred * (noise_norm / noise_pred_norm)

        if self.train_config.pred_scaler != 1.0:
            noise_pred = noise_pred * self.train_config.pred_scaler

        target = None
        dopsd_normal_target = None

        if self.train_config.target_noise_multiplier != 1.0:
            noise = noise * self.train_config.target_noise_multiplier

        if self.train_config.correct_pred_norm or (self.train_config.inverted_mask_prior and prior_pred is not None and has_mask):
            if self.train_config.correct_pred_norm and not is_reg:
                with torch.no_grad():
                    # this only works if doing a prior pred
                    if prior_pred is not None:
                        prior_mean = prior_pred.mean([2,3], keepdim=True)
                        prior_std = prior_pred.std([2,3], keepdim=True)
                        noise_mean = noise_pred.mean([2,3], keepdim=True)
                        noise_std = noise_pred.std([2,3], keepdim=True)

                        mean_adjust = prior_mean - noise_mean
                        std_adjust = prior_std - noise_std

                        mean_adjust = mean_adjust * self.train_config.correct_pred_norm_multiplier
                        std_adjust = std_adjust * self.train_config.correct_pred_norm_multiplier

                        target_mean = noise_mean + mean_adjust
                        target_std = noise_std + std_adjust

                        eps = 1e-5
                        # match the noise to the prior
                        noise = (noise - noise_mean) / (noise_std + eps)
                        noise = noise * (target_std + eps) + target_mean
                        noise = noise.detach()

            if self.train_config.inverted_mask_prior and prior_pred is not None and has_mask:
                assert not self.train_config.train_turbo
                with torch.no_grad():
                    prior_mask = batch.mask_tensor.to(self.device_torch, dtype=dtype)
                    if len(noise_pred.shape) == 5:
                        # video B,C,T,H,W
                        lat_height = batch.latents.shape[3]
                        lat_width = batch.latents.shape[4]
                    else: 
                        lat_height = batch.latents.shape[2]
                        lat_width = batch.latents.shape[3]
                    # resize to size of noise_pred
                    prior_mask = torch.nn.functional.interpolate(prior_mask, size=(lat_height, lat_width), mode='bicubic')
                    # stack first channel to match channels of noise_pred
                    prior_mask = torch.cat([prior_mask[:1]] * noise_pred.shape[1], dim=1)
                    
                    if len(noise_pred.shape) == 5:
                        prior_mask = prior_mask.unsqueeze(2)  # add time dimension back for video
                        prior_mask = prior_mask.repeat(1, 1, noise_pred.shape[2], 1, 1) 

                    prior_mask_multiplier = 1.0 - prior_mask
                    
                    # scale so it is a mean of 1
                    prior_mask_multiplier = prior_mask_multiplier / prior_mask_multiplier.mean()
                if hasattr(self.sd, 'get_loss_target'):
                    target = self.sd.get_loss_target(
                        noise=noise, 
                        batch=batch, 
                        timesteps=timesteps,
                    ).detach()
                elif self.sd.is_flow_matching:
                    target = (noise - batch.latents).detach()
                else:
                    target = noise
        elif prior_pred is not None and not self.train_config.do_prior_divergence:
            assert not self.train_config.train_turbo
            # matching adapter prediction
            target = prior_pred
            if getattr(self.sd, 'dopsd_self_ref', False):
                if isinstance(prior_pred, DTO) and prior_pred.get('audio') is not None:
                    # the teacher's audio prediction is the audio target too
                    audio_target = prior_pred.get('audio').detach()
                # D-OPSD bleed: also train against the normal (non-teacher) target
                if hasattr(self.sd, 'get_loss_target'):
                    dopsd_normal_target = self.sd.get_loss_target(
                        noise=noise,
                        batch=batch,
                        timesteps=timesteps,
                    ).detach()
                elif self.sd.is_flow_matching:
                    dopsd_normal_target = (noise - batch.latents).detach()
                else:
                    dopsd_normal_target = noise
        elif self.sd.prediction_type == 'v_prediction':
            # v-parameterization training
            target = self.sd.noise_scheduler.get_velocity(batch.tensor, noise, timesteps)
        elif self.train_config.do_signal_amplification:
            if not self.sd.is_flow_matching:
                raise ValueError("Signal amplification is only supported for flow matching models")
            with torch.no_grad():
                nas = 1.0 - (timesteps / 1000).to(noise.device, dtype=noise.dtype)
                nas = nas * self.train_config.signal_amplification_strength
                while len(nas.shape) < len(noise.shape):
                    nas = nas.unsqueeze(-1)
                aug = batch.latents * nas
                target = noise - (batch.latents + aug)
                target = target.detach()
        elif hasattr(self.sd, 'get_loss_target'):
            target = self.sd.get_loss_target(
                noise=noise, 
                batch=batch, 
                timesteps=timesteps,
            ).detach()
            
        elif self.sd.is_flow_matching:
            # forward ODE
            target = (noise - batch.latents).detach()
            # reverse ODE
            # target = (batch.latents - noise).detach()
        else:
            target = noise
            
        if self.dfe is not None:
            if self.dfe.version == 1:
                model = self.sd
                if model is not None and hasattr(model, 'get_stepped_pred'):
                    stepped_latents = model.get_stepped_pred(noise_pred, noise)
                else:
                    # stepped_latents = noise - noise_pred
                    # first we step the scheduler from current timestep to the very end for a full denoise
                    bs = noise_pred.shape[0]
                    noise_pred_chunks = torch.chunk(noise_pred, bs)
                    timestep_chunks = torch.chunk(timesteps, bs)
                    noisy_latent_chunks = torch.chunk(noisy_latents, bs)
                    stepped_chunks = []
                    for idx in range(bs):
                        model_output = noise_pred_chunks[idx]
                        timestep = timestep_chunks[idx]
                        self.sd.noise_scheduler._step_index = None
                        self.sd.noise_scheduler._init_step_index(timestep)
                        sample = noisy_latent_chunks[idx].to(torch.float32)
                        
                        sigma = self.sd.noise_scheduler.sigmas[self.sd.noise_scheduler.step_index]
                        sigma_next = self.sd.noise_scheduler.sigmas[-1] # use last sigma for final step
                        prev_sample = sample + (sigma_next - sigma) * model_output
                        stepped_chunks.append(prev_sample)
                    
                    stepped_latents = torch.cat(stepped_chunks, dim=0)
                    
                stepped_latents = stepped_latents.to(self.device_torch, dtype=self.sd.vae.dtype)
                sl = stepped_latents
                if len(sl.shape) == 5:
                    # video B,C,T,H,W
                    sl = sl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                    b, t, c, h, w = sl.shape
                    sl = sl.reshape(b * t, c, h, w)
                pred_features = self.dfe(sl.float())
                with torch.no_grad():
                    bl = batch.latents
                    bl = bl.to(self.device_torch)
                    if len(bl.shape) == 5:
                        # video B,C,T,H,W
                        bl = bl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                        b, t, c, h, w = bl.shape
                        bl = bl.reshape(b * t, c, h, w)
                    target_features = self.dfe(bl.float())
                    # scale dfe so it is weaker at higher noise levels
                    dfe_scaler = 1 - (timesteps.float() / 1000.0).view(-1, 1, 1, 1).to(self.device_torch)
                
                dfe_loss = torch.nn.functional.mse_loss(pred_features, target_features, reduction="none") * \
                    self.train_config.diffusion_feature_extractor_weight * dfe_scaler
                additional_loss += dfe_loss.mean()
            elif self.dfe.version == 2:
                # version 2
                # do diffusion feature extraction on target
                with torch.no_grad():
                    rectified_flow_target = noise.float() - batch.latents.float()
                    target_feature_list = self.dfe(torch.cat([rectified_flow_target, noise.float()], dim=1))
                
                # do diffusion feature extraction on prediction
                pred_feature_list = self.dfe(torch.cat([noise_pred.float(), noise.float()], dim=1))
                
                dfe_loss = 0.0
                for i in range(len(target_feature_list)):
                    dfe_loss += torch.nn.functional.mse_loss(pred_feature_list[i], target_feature_list[i], reduction="mean")
                
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight * 100.0
            elif self.dfe.version in [3, 4, 5, 6, 7, 8, 9, 10]:
                dfe_loss = self.dfe(
                    noise=noise,
                    noise_pred=noise_pred,
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    batch=batch,
                    scheduler=self.sd.noise_scheduler
                )
                dfe_loss = dfe_loss.mean()
                self.additional_logs['loss/dfe'] = dfe_loss.item()
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight 
            else:
                raise ValueError(f"Unknown diffusion feature extractor version {self.dfe.version}")
        
        if self.train_config.do_guidance_loss:
            with torch.no_grad():
                # we make cached blank prompt embeds that match the batch size
                unconditional_embeds = concat_prompt_embeds(
                    [self.unconditional_embeds] * noisy_latents.shape[0],
                )
                unconditional_target = self.predict_noise(
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    conditional_embeds=unconditional_embeds,
                    unconditional_embeds=None,
                    batch=batch,
                )
                # joint audio models: this pass's DTO carries its own audio pred
                audio_uncond = unconditional_target.get('audio') if isinstance(unconditional_target, DTO) else None
                is_video = len(target.shape) == 5
                
                if self.train_config.do_guidance_loss_cfg_zero:
                    # zero cfg
                    # ref https://github.com/WeichenFan/CFG-Zero-star/blob/cdac25559e3f16cb95f0016c04c709ea1ab9452b/wan_pipeline.py#L557
                    batch_size = target.shape[0]
                    positive_flat = target.view(batch_size, -1)
                    negative_flat = unconditional_target.view(batch_size, -1)
                    # Calculate dot production
                    dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
                    # Squared norm of uncondition
                    squared_norm = torch.sum(negative_flat ** 2, dim=1, keepdim=True) + 1e-8
                    # st_star = v_cond^T * v_uncond / ||v_uncond||^2
                    st_star = dot_product / squared_norm

                    alpha = st_star
                    
                    alpha = alpha.view(batch_size, 1, 1, 1) if not is_video else alpha.view(batch_size, 1, 1, 1, 1)
                else:
                    alpha = 1.0

                guidance_scale = self._guidance_loss_target_batch
                if isinstance(guidance_scale, list):
                    guidance_scale = torch.tensor(guidance_scale).to(target.device, dtype=target.dtype)
                    guidance_scale = guidance_scale.view(-1, 1, 1, 1) if not is_video else guidance_scale.view(-1, 1, 1, 1, 1)

                if self.train_config.guidance_loss_schedule == 'sigma':
                    # the (target - uncond) sample direction carries s * fresh_noise
                    # that nothing can predict at low sigma, so decay the
                    # extrapolation toward a plain flow target as sigma falls
                    sigma = (timesteps.to(target.device) / 1000.0).to(target.dtype)
                    sigma = sigma.view(-1, 1, 1, 1) if not is_video else sigma.view(-1, 1, 1, 1, 1)
                    guidance_scale = 1.0 + (guidance_scale - 1.0) * sigma

                unconditional_target = unconditional_target * alpha
                target = unconditional_target + guidance_scale * (target - unconditional_target)

                # joint audio models carry their audio pred/target on the pred
                # DTOs. Extrapolate the audio target the same way so the audio
                # stream trains contrastively as well.
                if audio_target is not None and audio_uncond is not None:
                    a_dtype = audio_target.dtype
                    a_target = audio_target.float()
                    audio_uncond = audio_uncond.float()
                    audio_dims = [1] * (a_target.dim() - 1)
                    if self.train_config.do_guidance_loss_cfg_zero:
                        batch_size = a_target.shape[0]
                        a_pos_flat = a_target.view(batch_size, -1)
                        a_neg_flat = audio_uncond.view(batch_size, -1)
                        a_dot = torch.sum(a_pos_flat * a_neg_flat, dim=1, keepdim=True)
                        a_squared_norm = torch.sum(a_neg_flat ** 2, dim=1, keepdim=True) + 1e-8
                        audio_uncond = audio_uncond * (a_dot / a_squared_norm).view(-1, *audio_dims)

                    audio_guidance_scale = self._guidance_loss_target_batch
                    if isinstance(audio_guidance_scale, list):
                        audio_guidance_scale = torch.tensor(audio_guidance_scale).to(
                            a_target.device, dtype=a_target.dtype
                        ).view(-1, *audio_dims)

                    if self.train_config.guidance_loss_schedule == 'sigma':
                        # audio streams can run on their own remapped sigma
                        a_sigma = audio_sigma
                        if a_sigma is None:
                            a_sigma = timesteps / 1000.0
                        a_sigma = a_sigma.to(
                            a_target.device, dtype=a_target.dtype
                        ).view(-1, *audio_dims)
                        audio_guidance_scale = 1.0 + (audio_guidance_scale - 1.0) * a_sigma

                    audio_target = (
                        audio_uncond + audio_guidance_scale * (a_target - audio_uncond)
                    ).to(a_dtype).detach()

            if self.train_config.do_differential_guidance:
                with torch.no_grad():
                    guidance_scale = self.train_config.differential_guidance_scale
                    target = noise_pred + guidance_scale * (target - noise_pred)
            
        if target is None:
            target = noise

        pred = noise_pred

        if self.train_config.train_turbo:
            pred, target = self.process_output_for_turbo(pred, noisy_latents, timesteps, noise, batch)

        ignore_snr = False

        if loss_target == 'source' or loss_target == 'unaugmented':
            assert not self.train_config.train_turbo
            # ignore_snr = True
            if batch.sigmas is None:
                raise ValueError("Batch sigmas is None. This should not happen")

            # src https://github.com/huggingface/diffusers/blob/324d18fba23f6c9d7475b0ff7c777685f7128d40/examples/t2i_adapter/train_t2i_adapter_sdxl.py#L1190
            denoised_latents = noise_pred * (-batch.sigmas) + noisy_latents
            weighing = batch.sigmas ** -2.0
            if loss_target == 'source':
                # denoise the latent and compare to the latent in the batch
                target = batch.latents
            elif loss_target == 'unaugmented':
                # we have to encode images into latents for now
                # we also denoise as the unaugmented tensor is not a noisy diffirental
                with torch.no_grad():
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor).to(self.device_torch, dtype=dtype)
                    target = unaugmented_latents.detach()

                # Get the target for loss depending on the prediction type
                if self.sd.noise_scheduler.config.prediction_type == "epsilon":
                    target = target  # we are computing loss against denoise latents
                elif self.sd.noise_scheduler.config.prediction_type == "v_prediction":
                    target = self.sd.noise_scheduler.get_velocity(target, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {self.sd.noise_scheduler.config.prediction_type}")

            # mse loss without reduction
            loss_per_element = (weighing.float() * (denoised_latents.float() - target.float()) ** 2)
            loss = loss_per_element
        else:
            local_loss_scale = 1.0
            if self.train_config.t0_loss_target or self.train_config.do_fft_loss:
                # do the loss on a stepped timestep 0 prediction
                # doto handle doing priors, preservations, masking, etc
                with torch.no_grad():
                    tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
                    # expand shape to match noise_pred
                    while len(tv.shape) < len(noise_pred.shape):
                        tv = tv.unsqueeze(-1)
                        # min 0.001
                        tv = torch.clamp(tv, min=0.001)
                
                # step latent, use here or with do_fft_loss
                if self.sd.x0_pred:
                    t0 = noise_pred
                else:
                    t0 = noisy_latents - tv * noise_pred
                
                if self.train_config.t0_loss_target:
                    # replace the loss targets and pred
                    target = batch.latents.detach()
                    pred = t0
                    # handle velocity equiv loss if set. This scales t0 loss to match velocity of flowmatchhing loss
                    if self.train_config.t0_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.1) ** 2)
                        local_loss_scale = velocity_equiv_weight
                        
                if self.train_config.do_fft_loss:
                    with torch.no_grad():
                        target_mag = torch.fft.rfft2(batch.latents.to(t0.device).float(), norm="ortho").abs()
                    pred_mag = torch.fft.rfft2(t0.float(), norm="ortho").abs()
                    fft_loss = F.mse_loss(pred_mag, target_mag, reduction="none")
                    if self.train_config.do_fft_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.1) ** 2)
                        fft_loss = fft_loss * velocity_equiv_weight
                    fft_loss = fft_loss.mean()
                    self.additional_logs['loss/fft'] = fft_loss.item()
                    additional_loss += fft_loss
            if self.train_config.loss_type == "pseudo_huber":
                diff = pred.float() - target.float()
                c=0.01
                loss =(torch.sqrt(diff.pow(2) + c ** 2) - c)
            elif self.train_config.loss_type == "mae":
                loss = torch.nn.functional.l1_loss(pred.float(), target.float(), reduction="none")
            elif self.train_config.loss_type == "wavelet":
                loss = wavelet_loss(pred, batch.latents, noise)
            elif self.train_config.loss_type == "stepped":
                loss = stepped_loss(pred, batch.latents, noise, noisy_latents, timesteps, self.sd.noise_scheduler)
                # the way this loss works, it is low, increase it to match predictable LR effects
                loss = loss * 10.0
            else:
                loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none")
            
            loss = loss * local_loss_scale
            
            # apply model specific loss scaling
            loss = self.sd.scale_loss(loss)
                
            do_weighted_timesteps = False
            if self.sd.is_flow_matching:
                if self.train_config.linear_timesteps or self.train_config.linear_timesteps2:
                    do_weighted_timesteps = True
                if self.train_config.timestep_type == "weighted":
                    # use the noise scheduler to get the weights for the timesteps
                    do_weighted_timesteps = True

            # handle linear timesteps and only adjust the weight of the timesteps
            if do_weighted_timesteps:
                # calculate the weights for the timesteps
                timestep_weight = self.sd.noise_scheduler.get_weights_for_timesteps(
                    timesteps,
                    v2=self.train_config.linear_timesteps2,
                    timestep_type=self.train_config.timestep_type,
                    x0_pred=self.sd.x0_pred,
                ).to(loss.device, dtype=loss.dtype)
                if len(loss.shape) == 4:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1).detach()
                elif len(loss.shape) == 5:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1, 1).detach()
                loss = loss * timestep_weight

        if dopsd_normal_target is not None:
            if self.train_config.loss_type == "mae":
                bleed_loss = torch.nn.functional.l1_loss(pred.float(), dopsd_normal_target.float(), reduction="none")
            else:
                bleed_loss = torch.nn.functional.mse_loss(pred.float(), dopsd_normal_target.float(), reduction="none")
            # scale normal loss to the dopsd loss magnitude, then apply bleed strength
            with torch.no_grad():
                bleed_scale = loss.detach().mean() / bleed_loss.detach().mean().clamp(min=1e-8)
            bleed_strength = float(getattr(self.sd, 'dopsd_bleed_strength', 1.0))
            loss = loss + bleed_loss * bleed_scale * bleed_strength

        if self.train_config.do_prior_divergence and prior_pred is not None:
            loss = loss + (torch.nn.functional.mse_loss(pred.float(), prior_pred.float(), reduction="none") * -1.0)

        if self.train_config.train_turbo:
            mask_multiplier = mask_multiplier[:, 3:, :, :]
            # resize to the size of the loss
            mask_multiplier = torch.nn.functional.interpolate(mask_multiplier, size=(pred.shape[2], pred.shape[3]), mode='nearest')

        # multiply by our mask
        try:
            if len(noise_pred.shape) == 5:
                # video B,C,T,H,W
                mask_multiplier = mask_multiplier.unsqueeze(2)  # add time dimension back for video
                mask_multiplier = mask_multiplier.repeat(1, 1, noise_pred.shape[2], 1, 1)
            loss = loss * mask_multiplier
        except Exception as e:
            # todo handle mask with video models
            print("Could not apply mask multiplier to loss")
            print(e)
            pass

        prior_loss = None
        if self.train_config.inverted_mask_prior and prior_pred is not None and prior_mask_multiplier is not None:
            assert not self.train_config.train_turbo
            if self.train_config.loss_type == "mae":
                prior_loss = torch.nn.functional.l1_loss(pred.float(), prior_pred.float(), reduction="none")
            else:
                prior_loss = torch.nn.functional.mse_loss(pred.float(), prior_pred.float(), reduction="none")

            prior_loss = prior_loss * prior_mask_multiplier * self.train_config.inverted_mask_prior_multiplier
            if not torch.isfinite(prior_loss).all():
                print_acc("Prior loss is nan")
                prior_loss = None
            else:
                if len(noise_pred.shape) == 5:
                    # video B,C,T,H,W
                    prior_loss = prior_loss.mean([1, 2, 3, 4])
                else:
                    prior_loss = prior_loss.mean([1, 2, 3])
                # loss = loss + prior_loss
                # loss = loss + prior_loss
            # loss = loss + prior_loss
        if len(noise_pred.shape) == 5:
            loss = loss.mean([1, 2, 3, 4])
        else:
            loss = loss.mean([1, 2, 3])
        # apply loss multiplier before prior loss
        # multiply by our mask
        try:
            loss = loss * loss_multiplier
        except:
            # todo handle mask with video models
            pass
        if prior_loss is not None:
            loss = loss + prior_loss

        if not self.train_config.train_turbo:
            if self.train_config.learnable_snr_gos:
                # add snr_gamma
                loss = apply_learnable_snr_gos(loss, timesteps, self.snr_gos)
            elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001 and not ignore_snr:
                # add snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma,
                                        fixed=True)
            elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001 and not ignore_snr:
                # add min_snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        loss = loss.mean()
        
        # check for audio loss
        if audio_pred is not None and audio_target is not None:
            audio_loss = torch.nn.functional.mse_loss(audio_pred.float(), audio_target.float(), reduction="mean")
            audio_loss = audio_loss * self.train_config.audio_loss_multiplier
            self.additional_logs['loss/img'] = loss.item()
            self.additional_logs['loss/audio'] = audio_loss.item()
            loss = loss + audio_loss

        # check for additional losses
        if self.adapter is not None and hasattr(self.adapter, "additional_loss") and self.adapter.additional_loss is not None:

            loss = loss + self.adapter.additional_loss.mean()
            self.adapter.additional_loss = None

        if self.train_config.target_norm_std:
            # seperate out the batch and channels
            pred_std = noise_pred.std([2, 3], keepdim=True)
            norm_std_loss = torch.abs(self.train_config.target_norm_std_value - pred_std).mean()
            loss = loss + norm_std_loss


        loss = loss + additional_loss
        
        if hasattr(self.sd, "get_additional_loss"):
            additional_model_loss = self.sd.get_additional_loss(pred, target)
            if additional_model_loss is not None:
                loss = loss + additional_model_loss
                self.additional_logs["additional_model_loss"] = additional_model_loss.item()
            # per-term breakdown, if the model keeps one
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})

        if self.train_config.max_loss_debug and self.train_config.max_loss is not None:
            if loss.item() > self.train_config.max_loss:
                print_acc(f"Loss {loss.item()} is greater than max loss {self.train_config.max_loss}. Clipping to max loss.")
                print_acc(f"timesteps: {timesteps}")

        if self.train_config.max_loss is not None:
            loss = torch.clamp(loss, max=self.train_config.max_loss)
        
        return loss

    def preprocess_batch(self, batch: 'DataLoaderBatchDTO'):
        return batch

    def get_guided_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        loss = get_guidance_loss(
            noisy_latents=noisy_latents,
            conditional_embeds=conditional_embeds,
            match_adapter_assist=match_adapter_assist,
            network_weight_list=network_weight_list,
            timesteps=timesteps,
            pred_kwargs=pred_kwargs,
            batch=batch,
            noise=noise,
            sd=self.sd,
            unconditional_embeds=unconditional_embeds,
            train_config=self.train_config,
            **kwargs
        )

        return loss
    
    
    # ------------------------------------------------------------------
    #  Mean-Flow loss (Geng et al., “Mean Flows for One-step Generative
    #  Modelling”, 2025 – see Alg. 1 + Eq. (6) of the paper)
    # This version avoids jvp / double-back-prop issues with Flash-Attention
    # adapted from the work of lodestonerock
    # ------------------------------------------------------------------
    def get_mean_flow_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)  # e.g. 1000
        base_eps = 1e-3
        min_time_gap = 1e-2
        
        with torch.no_grad():
            num_train_timesteps = self.sd.noise_scheduler.config.num_train_timesteps
            batch_size = batch.latents.shape[0]
            timestep_t_list = []
            timestep_r_list = []

            for i in range(batch_size):
                t1 = random.randint(0, num_train_timesteps - 1)
                t2 = random.randint(0, num_train_timesteps - 1)
                t_t = self.sd.noise_scheduler.timesteps[min(t1, t2)]
                t_r = self.sd.noise_scheduler.timesteps[max(t1, t2)]
                if (t_t - t_r).item() < min_time_gap * 1000:
                    scaled_time_gap = min_time_gap * 1000
                    if t_t.item() + scaled_time_gap > 1000:
                        t_r = t_r - scaled_time_gap
                    else:
                        t_t = t_t + scaled_time_gap
                timestep_t_list.append(t_t)
                timestep_r_list.append(t_r)

            timesteps_t = torch.stack(timestep_t_list, dim=0).float()
            timesteps_r = torch.stack(timestep_r_list, dim=0).float()

            t_frac = timesteps_t / total_steps  # [0,1]
            r_frac = timesteps_r / total_steps  # [0,1]

            latents_clean = batch.latents.to(dtype)
            noise_sample = noise.to(dtype)

            lerp_vector = latents_clean * (1.0 - t_frac[:, None, None, None]) + noise_sample * t_frac[:, None, None, None]

            eps = base_eps

            # concatenate timesteps as input for u(z, r, t)
            timesteps_cat = torch.cat([t_frac, r_frac], dim=0) * total_steps

        # model predicts u(z, r, t)
        u_pred = self.predict_noise(
            noisy_latents=lerp_vector.to(dtype),
            timesteps=timesteps_cat.to(dtype),
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            batch=batch,
            **pred_kwargs
        )

        with torch.no_grad():
            t_frac_plus_eps = (t_frac + eps).clamp(0.0, 1.0)
            lerp_perturbed = latents_clean * (1.0 - t_frac_plus_eps[:, None, None, None]) + noise_sample * t_frac_plus_eps[:, None, None, None]
            timesteps_cat_perturbed = torch.cat([t_frac_plus_eps, r_frac], dim=0) * total_steps

            u_perturbed = self.predict_noise(
                noisy_latents=lerp_perturbed.to(dtype),
                timesteps=timesteps_cat_perturbed.to(dtype),
                conditional_embeds=conditional_embeds,
                unconditional_embeds=unconditional_embeds,
                batch=batch,
                **pred_kwargs
            )

        # compute du/dt via finite difference (detached)
        du_dt = (u_perturbed - u_pred).detach() / eps
        # du_dt = (u_perturbed - u_pred).detach()
        du_dt = du_dt.to(dtype)
        
        
        time_gap = (t_frac - r_frac)[:, None, None, None].to(dtype)
        time_gap.clamp(min=1e-4)
        u_shifted = u_pred + time_gap * du_dt
        # u_shifted = u_pred + du_dt / time_gap
        # u_shifted = u_pred

        # a step is done like this:
        # stepped_latent = model_input + (timestep_next - timestep) * model_output
        
        # flow target velocity
        # v_target = (noise_sample - latents_clean) / time_gap
        # flux predicts opposite of velocity, so we need to invert it
        v_target = (latents_clean - noise_sample) / time_gap

        # compute loss
        loss = torch.nn.functional.mse_loss(
            u_shifted.float(),
            v_target.float(),
            reduction='none'
        )

        with torch.no_grad():
            pure_loss = loss.mean().detach()
            pure_loss.requires_grad_(True)

        loss = loss.mean()
        if loss.item() > 1e3:
            pass
        self.accelerator.backward(loss)
        return pure_loss

    def _rose_optimizer(self):
        opt = self.optimizer
        seen = set()
        while opt is not None and id(opt) not in seen:
            seen.add(id(opt))
            inner = getattr(opt, "optimizer", None)
            if inner is not None and inner is not opt:
                opt = inner
                continue
            if hasattr(opt, "set_step_scale") and hasattr(opt, "correct_dop"):
                return opt
            return None
        return None

    @staticmethod
    def _dop_bleed(residual: torch.Tensor, prior: torch.Tensor) -> float:
        prior_rms = prior.float().square().mean().sqrt().clamp_min(1e-12)
        return float(residual.float().square().mean().sqrt() / prior_rms)

    def _run_post_step_dop_correction(self):
        pending = self._dop_pending
        if not pending:
            return
        self._dop_pending = []
        rose_opt = self._rose_optimizer()
        if rose_opt is None:
            raise RuntimeError("pending DOP correction requires a Rose optimizer")
        dtype = get_torch_dtype(self.train_config.dtype)
        video_bleeds = []
        audio_bleeds = []
        video_losses = []
        audio_losses = []
        last_multiplier = 1.0

        had_network = self.network is not None
        was_network_active = self.network.is_active if had_network else None
        was_multiplier = self.network.multiplier if had_network else None
        is_custom = self.adapter is not None and isinstance(self.adapter, CustomAdapter)
        was_adapter_uncond = getattr(self.adapter, "is_unconditional_run", None) if is_custom else None
        try:
            with torch.enable_grad():
                for data in pending:
                    batch = data["batch"]
                    prior_pred = data["prior_pred"]
                    preservation_embeds = data["preservation_embeds"]
                    noisy_latents = data["noisy_latents"]
                    timesteps = data["timesteps"]
                    pred_kwargs = data["pred_kwargs"]
                    unconditional_embeds = data["unconditional_embeds"]
                    multiplier = data["multiplier"]
                    last_multiplier = multiplier

                    if had_network:
                        self.network.is_active = True
                        self.network.multiplier = data["network_weight_list"]
                    if is_custom:
                        self.adapter.is_unconditional_run = False

                    preservation_pred = self.predict_noise(
                        noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                        timesteps=timesteps,
                        conditional_embeds=preservation_embeds.to(self.device_torch, dtype=dtype),
                        unconditional_embeds=unconditional_embeds,
                        batch=batch,
                        **pred_kwargs,
                    )

                    pres_video = preservation_pred.tensor if isinstance(preservation_pred, DTO) else preservation_pred
                    prior_video = prior_pred.tensor if isinstance(prior_pred, DTO) else prior_pred
                    residual = pres_video.float() - prior_video.float()
                    dop_loss = torch.nn.functional.mse_loss(pres_video.float(), prior_video.float())
                    video_losses.append((dop_loss * multiplier).detach())
                    video_bleeds.append(self._dop_bleed(residual, prior_video.float()))

                    audio_pres = preservation_pred.get('audio') if isinstance(preservation_pred, DTO) else None
                    audio_prior = prior_pred.get('audio') if isinstance(prior_pred, DTO) else None
                    if audio_pres is not None and audio_prior is not None:
                        audio_mse = torch.nn.functional.mse_loss(audio_pres.float(), audio_prior.float())
                        audio_losses.append((audio_mse * multiplier * self.train_config.audio_loss_multiplier).detach())
                        audio_bleeds.append(self._dop_bleed(audio_pres.float() - audio_prior.float(), audio_prior.float()))
                        dop_loss = dop_loss + audio_mse * self.train_config.audio_loss_multiplier

                    if not torch.isfinite(dop_loss):
                        self.additional_logs['dop/nonfinite'] = 1
                        continue
                    if multiplier != 0:
                        self.accelerator.backward(dop_loss)

                bleed_video = max(video_bleeds) if video_bleeds else 0.0
                bleed_audio = max(audio_bleeds) if audio_bleeds else None
                gate_bleed = bleed_video if bleed_audio is None else max(bleed_video, bleed_audio)
                if video_losses:
                    self.additional_logs['loss/preservation'] = float(torch.stack(video_losses).mean().item())
                if audio_losses:
                    self.additional_logs['loss/preservation_audio'] = float(torch.stack(audio_losses).mean().item())
                self.additional_logs['dop/bleed'] = bleed_video
                if bleed_audio is not None:
                    self.additional_logs['dop/bleed_audio'] = bleed_audio
                self.additional_logs['dop/bleed_gate'] = gate_bleed
                corrected = rose_opt.correct_dop(
                    bleed=gate_bleed,
                    max_ratio=self.train_config.dop_max_ratio,
                    bleed_ref=self.train_config.dop_bleed_ref,
                    bleed_skip=self.train_config.dop_bleed_skip,
                    budget_scale=last_multiplier,
                )
                self.additional_logs['dop/corrected_params'] = corrected if corrected is not None else 0
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            if had_network:
                self.network.is_active = was_network_active
                self.network.multiplier = was_multiplier
            if is_custom and was_adapter_uncond is not None:
                self.adapter.is_unconditional_run = was_adapter_uncond

    def get_prior_prediction(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            conditioned_prompts=None,
            **kwargs
    ):
        # todo for embeddings, we need to run without trigger words
        was_unet_training = self.sd.unet.training
        was_network_active = False
        if self.network is not None:
            was_network_active = self.network.is_active
            self.network.is_active = False
        can_disable_adapter = False
        was_adapter_active = False
        if self.adapter is not None and (isinstance(self.adapter, IPAdapter) or
                                         isinstance(self.adapter, ReferenceAdapter) or
                                         (isinstance(self.adapter, CustomAdapter))
        ):
            can_disable_adapter = True
            was_adapter_active = self.adapter.is_active
            self.adapter.is_active = False

        if self.train_config.unload_text_encoder and self.adapter is not None and not isinstance(self.adapter, CustomAdapter):
            raise ValueError("Prior predictions currently do not support unloading text encoder with adapter")
        # do a prediction here so we can match its output with network multiplier set to 0.0
        with torch.no_grad():
            dtype = get_torch_dtype(self.train_config.dtype)

            embeds_to_use = conditional_embeds.clone().detach()
            # handle clip vision adapter by removing triggers from prompt and replacing with the class name
            if (self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter)) or self.embedding is not None:
                prompt_list = batch.get_caption_list()
                class_name = ''

                triggers = ['[trigger]', '[name]']
                remove_tokens = []

                if self.embed_config is not None:
                    triggers.append(self.embed_config.trigger)
                    for i in range(1, self.embed_config.tokens):
                        remove_tokens.append(f"{self.embed_config.trigger}_{i}")
                    if self.embed_config.trigger_class_name is not None:
                        class_name = self.embed_config.trigger_class_name

                if self.adapter is not None:
                    triggers.append(self.adapter_config.trigger)
                    for i in range(1, self.adapter_config.num_tokens):
                        remove_tokens.append(f"{self.adapter_config.trigger}_{i}")
                    if self.adapter_config.trigger_class_name is not None:
                        class_name = self.adapter_config.trigger_class_name

                for idx, prompt in enumerate(prompt_list):
                    for remove_token in remove_tokens:
                        prompt = prompt.replace(remove_token, '')
                    for trigger in triggers:
                        prompt = prompt.replace(trigger, class_name)
                    prompt_list[idx] = prompt

                if batch.prompt_embeds is not None:
                    embeds_to_use = batch.prompt_embeds.clone().to(self.device_torch, dtype=dtype)
                else:
                    prompt_kwargs = {}
                    if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                        prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                    embeds_to_use = self.sd.encode_prompt(
                        prompt_list,
                        long_prompts=self.do_long_prompts,
                        **prompt_kwargs).to(
                        self.device_torch,
                        dtype=dtype
                    ).detach()

            # dont use network on this
            # self.network.multiplier = 0.0
            self.sd.unet.eval()

            if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not self.sd.is_flux and not self.sd.is_lumina2:
                # we need to remove the image embeds from the prompt except for flux
                embeds_to_use: PromptEmbeds = embeds_to_use.clone().detach()
                end_pos = embeds_to_use.text_embeds.shape[1] - self.adapter_config.num_tokens
                embeds_to_use.text_embeds = embeds_to_use.text_embeds[:, :end_pos, :]
                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.clone().detach()
                    unconditional_embeds.text_embeds = unconditional_embeds.text_embeds[:, :end_pos]

            if unconditional_embeds is not None:
                unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()
            
            guidance_embedding_scale = self.train_config.cfg_scale
            if self.train_config.do_guidance_loss:
                guidance_embedding_scale = self._guidance_loss_target_batch

            prior_pred = self.sd.predict_noise(
                latents=noisy_latents.to(self.device_torch, dtype=dtype).detach(),
                conditional_embeddings=embeds_to_use.to(self.device_torch, dtype=dtype).detach(),
                unconditional_embeddings=unconditional_embeds,
                timestep=timesteps,
                guidance_scale=self.train_config.cfg_scale,
                guidance_embedding_scale=guidance_embedding_scale,
                rescale_cfg=self.train_config.cfg_rescale,
                batch=batch,
                **pred_kwargs  # adapter residuals in here
            )
            if was_unet_training:
                self.sd.unet.train()
            prior_pred = prior_pred.detach()
            # remove the residuals as we wont use them on prediction when matching control
            if match_adapter_assist and 'down_intrablock_additional_residuals' in pred_kwargs:
                del pred_kwargs['down_intrablock_additional_residuals']
            if match_adapter_assist and 'down_block_additional_residuals' in pred_kwargs:
                del pred_kwargs['down_block_additional_residuals']
            if match_adapter_assist and 'mid_block_additional_residual' in pred_kwargs:
                del pred_kwargs['mid_block_additional_residual']

            if can_disable_adapter:
                self.adapter.is_active = was_adapter_active
            # restore network
            # self.network.multiplier = network_weight_list
            if self.network is not None:
                self.network.is_active = was_network_active
        return prior_pred

    def before_unet_predict(self):
        pass

    def after_unet_predict(self):
        pass

    def end_of_training_loop(self):
        pass

    def predict_noise(
        self,
        noisy_latents: torch.Tensor,
        timesteps: Union[int, torch.Tensor] = 1,
        conditional_embeds: Union[PromptEmbeds, None] = None,
        unconditional_embeds: Union[PromptEmbeds, None] = None,
        batch: Optional['DataLoaderBatchDTO'] = None,
        is_primary_pred: bool = False,
        **kwargs,
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        guidance_embedding_scale = self.train_config.cfg_scale
        if self.train_config.do_guidance_loss:
            guidance_embedding_scale = self._guidance_loss_target_batch
        if getattr(self.train_config, 'forward_only', False) and torch.is_grad_enabled():
            # forward-only mode times the inference kernel path (no graph);
            # required for forward-only attention swaps and it removes the
            # transient activation graph no backward would ever use
            with torch.no_grad():
                return self.sd.predict_noise(
                    latents=noisy_latents.to(self.device_torch, dtype=dtype),
                    conditional_embeddings=conditional_embeds.to(self.device_torch, dtype=dtype),
                    unconditional_embeddings=unconditional_embeds,
                    timestep=timesteps,
                    guidance_scale=self.train_config.cfg_scale,
                    guidance_embedding_scale=guidance_embedding_scale,
                    detach_unconditional=False,
                    rescale_cfg=self.train_config.cfg_rescale,
                    bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
                    batch=batch,
                    **kwargs
                )
        return self.sd.predict_noise(
            latents=noisy_latents.to(self.device_torch, dtype=dtype),
            conditional_embeddings=conditional_embeds.to(self.device_torch, dtype=dtype),
            unconditional_embeddings=unconditional_embeds,
            timestep=timesteps,
            guidance_scale=self.train_config.cfg_scale,
            guidance_embedding_scale=guidance_embedding_scale,
            detach_unconditional=False,
            rescale_cfg=self.train_config.cfg_rescale,
            bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
            batch=batch,
            **kwargs
        )
    

    def train_llm_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        """Text-generating models (BaseModel.is_llm): no noise, scheduler, VAE or prompt
        encoding. The model computes its own loss from the batch (cached media + captions)
        and reports per-term logs through additional_loss_logs."""
        network = self.network if self.network is not None else BlankNetwork()
        network.multiplier = batch.get_network_weight_list()
        with torch.no_grad():
            loss_multiplier = torch.tensor(batch.loss_multiplier_list).to(self.device_torch, dtype=torch.float32)
        with network:
            with self.timer('llm_loss'):
                loss = self.sd.get_llm_loss(batch)
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})
            if not torch.isfinite(loss):
                print_acc("loss is nan")
                loss = torch.zeros_like(loss).requires_grad_(True)
            with self.timer('backward'):
                loss = loss * loss_multiplier.mean()
                # backward stays inside the network context (see the note in the diffusion path)
                self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)
        return loss.detach()

    def train_single_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        # accum_scale: 1 / number of micro-batches accumulated per optimizer step, so the
        # summed gradients equal the mean over the effective batch. Applied to the backward
        # only; the returned loss stays unscaled for logging.
        if getattr(self.sd, 'is_llm', False):
            return self.train_llm_accumulation(batch, accum_scale=accum_scale)
        with torch.no_grad():
            self.timer.start('preprocess_batch')
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_raw(batch)
            batch = self.preprocess_batch(batch)
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_processed(batch)
            dtype = get_torch_dtype(self.train_config.dtype)

            noisy_latents, noise, timesteps, conditioned_prompts, imgs = self.process_general_training_batch(batch)
            if self.train_config.do_cfg or self.train_config.do_random_cfg:
                # pick random negative prompts
                if self.negative_prompt_pool is not None:
                    negative_prompts = []
                    for i in range(noisy_latents.shape[0]):
                        num_neg = random.randint(1, self.train_config.max_negative_prompts)
                        this_neg_prompts = [random.choice(self.negative_prompt_pool) for _ in range(num_neg)]
                        this_neg_prompt = ', '.join(this_neg_prompts)
                        negative_prompts.append(this_neg_prompt)
                    self.batch_negative_prompt = negative_prompts
                else:
                    self.batch_negative_prompt = ['' for _ in range(batch.latents.shape[0])]

            if self.adapter and isinstance(self.adapter, CustomAdapter):
                # condition the prompt
                # todo handle more than one adapter image
                conditioned_prompts = self.adapter.condition_prompt(conditioned_prompts)

            network_weight_list = batch.get_network_weight_list()
            if self.train_config.single_item_batching:
                network_weight_list = network_weight_list + network_weight_list

            has_adapter_img = batch.control_tensor is not None
            has_clip_image = batch.clip_image_tensor is not None
            has_clip_image_embeds = batch.clip_image_embeds is not None
            # force it to be true if doing regs as we handle those differently
            if any([batch.file_items[idx].is_reg for idx in range(len(batch.file_items))]):
                has_clip_image = True
                if self._clip_image_embeds_unconditional is not None:
                    has_clip_image_embeds = True  # we are caching embeds, handle that differently
                    has_clip_image = False

            # do prior pred if prior regularization batch
            do_reg_prior = False
            if any([batch.file_items[idx].prior_reg for idx in range(len(batch.file_items))]):
                do_reg_prior = True

            if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not has_clip_image and has_adapter_img:
                raise ValueError(
                    "IPAdapter control image is now 'clip_image_path' instead of 'control_path'. Please update your dataset config ")

            match_adapter_assist = False

            # check if we are matching the adapter assistant
            if self.assistant_adapter:
                if self.train_config.match_adapter_chance == 1.0:
                    match_adapter_assist = True
                elif self.train_config.match_adapter_chance > 0.0:
                    match_adapter_assist = torch.rand(
                        (1,), device=self.device_torch, dtype=dtype
                    ) < self.train_config.match_adapter_chance

            self.timer.stop('preprocess_batch')

            is_reg = False
            rose_r1 = self._rose_optimizer() is not None
            reg_flags = [bool(file_item.is_reg) for file_item in batch.file_items]
            if rose_r1 and any(reg_flags) and not all(reg_flags):
                raise ValueError(
                    "Rose regularization steps require regularization and main "
                    "samples to be in separate batches"
                )
            # per-sample count, ragged-safe: this tensor is only ever consumed
            # as a whole (loss_multiplier.mean()), so a ragged batch needs the
            # same construction -- only the count cannot come from .shape[0]
            b_count = len(noisy_latents) if is_ragged(noisy_latents) else noisy_latents.shape[0]
            loss_multiplier = torch.ones((b_count, 1, 1, 1), device=self.device_torch, dtype=dtype)
            for idx, file_item in enumerate(batch.file_items):
                if file_item.is_reg:
                    if not rose_r1:
                        loss_multiplier[idx] = loss_multiplier[idx] * self.train_config.reg_weight
                    is_reg = True

            adapter_images = None
            sigmas = None
            if has_adapter_img and (self.adapter or self.assistant_adapter):
                with self.timer('get_adapter_images'):
                    # todo move this to data loader
                    if batch.control_tensor is not None:
                        adapter_images = batch.control_tensor.to(self.device_torch, dtype=dtype).detach()
                        # match in channels
                        if self.assistant_adapter is not None:
                            in_channels = self.assistant_adapter.config.in_channels
                            if adapter_images.shape[1] != in_channels:
                                # we need to match the channels
                                adapter_images = adapter_images[:, :in_channels, :, :]
                    else:
                        raise NotImplementedError("Adapter images now must be loaded with dataloader")

            clip_images = None
            if has_clip_image:
                with self.timer('get_clip_images'):
                    # todo move this to data loader
                    if batch.clip_image_tensor is not None:
                        clip_images = batch.clip_image_tensor.to(self.device_torch, dtype=dtype).detach()

            mask_multiplier = torch.ones((b_count, 1, 1, 1), device=self.device_torch, dtype=dtype)
            token_subset_loss_weights = getattr(batch, 'token_subset_loss_weights', None)
            if token_subset_loss_weights is not None:
                with self.timer('get_mask_multiplier'):
                    weights = token_subset_loss_weights.to(
                        self.device_torch, dtype=torch.float32
                    ).detach()
                    if weights.shape[0] != b_count:
                        raise ValueError(
                            f"token_subset_loss_weights batch {weights.shape[0]} does not "
                            f"match latents batch {b_count}"
                        )
                    token_slots = weights.shape[1]
                    if noisy_latents.shape[2] != 1 or noisy_latents.shape[3] != token_slots:
                        raise ValueError(
                            "token_subset_loss_weights only supports the token-subset "
                            f"latent shape (B, C, 1, {token_slots}), got "
                            f"{tuple(noisy_latents.shape)}"
                        )
                    denom = weights.sum(dim=1, keepdim=True)
                    if bool((denom <= 0).any()):
                        raise ValueError("token_subset_loss_weights has a sample with no weight")
                    weights = weights * (token_slots / denom)
                    mask_multiplier = weights.view(
                        weights.shape[0], 1, 1, token_slots
                    ).expand(-1, noisy_latents.shape[1], 1, token_slots).to(dtype)
            elif batch.mask_tensor is not None and self.sd.do_masked_loss:
                with self.timer('get_mask_multiplier'):
                    # upsampling no supported for bfloat16
                    mask_multiplier = batch.mask_tensor.to(self.device_torch, dtype=torch.float16).detach()
                    # scale down to the size of the latents, mask multiplier shape(bs, 1, width, height), noisy_latents shape(bs, channels, width, height)
                    if len(noisy_latents.shape) == 5:
                        # video B,C,T,H,W
                        h = noisy_latents.shape[3]
                        w = noisy_latents.shape[4]
                    else:
                        h = noisy_latents.shape[2]
                        w = noisy_latents.shape[3]
                    mask_multiplier = torch.nn.functional.interpolate(
                        mask_multiplier, size=(h, w)
                    )
                    # expand to match latents
                    mask_multiplier = mask_multiplier.expand(-1, noisy_latents.shape[1], -1, -1)
                    mask_multiplier = mask_multiplier.to(self.device_torch, dtype=dtype).detach()
                    # make avg 1.0
                    mask_multiplier = mask_multiplier / mask_multiplier.mean()

        def get_adapter_multiplier():
            if self.adapter and isinstance(self.adapter, T2IAdapter):
                # training a t2i adapter, not using as assistant.
                return 1.0
            elif match_adapter_assist:
                # training a texture. We want it high
                adapter_strength_min = 0.9
                adapter_strength_max = 1.0
            else:
                # training with assistance, we want it low
                # adapter_strength_min = 0.4
                # adapter_strength_max = 0.7
                adapter_strength_min = 0.5
                adapter_strength_max = 1.1

            adapter_conditioning_scale = torch.rand(
                (1,), device=self.device_torch, dtype=dtype
            )

            adapter_conditioning_scale = value_map(
                adapter_conditioning_scale,
                0.0,
                1.0,
                adapter_strength_min,
                adapter_strength_max
            )
            return adapter_conditioning_scale

        # flush()
        with self.timer('grad_setup'):

            # text encoding
            grad_on_text_encoder = False
            if self.train_config.train_text_encoder:
                grad_on_text_encoder = True

            if self.embedding is not None:
                grad_on_text_encoder = True

            if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                grad_on_text_encoder = True

            if self.adapter_config and self.adapter_config.type == 'te_augmenter':
                grad_on_text_encoder = True

            # have a blank network so we can wrap it in a context and set multipliers without checking every time
            if self.network is not None:
                network = self.network
            else:
                network = BlankNetwork()

            # set the weights
            network.multiplier = network_weight_list

        # activate network if it exits

        prompts_1 = conditioned_prompts
        prompts_2 = None
        if self.train_config.short_and_long_captions_encoder_split and self.sd.is_xl:
            prompts_1 = batch.get_caption_short_list()
            prompts_2 = conditioned_prompts

            # make the batch splits
        if self.train_config.single_item_batching:
            if self.model_config.refiner_name_or_path is not None:
                raise ValueError("Single item batching is not supported when training the refiner")
            batch_size = noisy_latents.shape[0]
            # chunk/split everything
            noisy_latents_list = torch.chunk(noisy_latents, batch_size, dim=0)
            noise_list = torch.chunk(noise, batch_size, dim=0)
            timesteps_list = torch.chunk(timesteps, batch_size, dim=0)
            conditioned_prompts_list = [[prompt] for prompt in prompts_1]
            if imgs is not None:
                imgs_list = torch.chunk(imgs, batch_size, dim=0)
            else:
                imgs_list = [None for _ in range(batch_size)]
            if adapter_images is not None:
                adapter_images_list = torch.chunk(adapter_images, batch_size, dim=0)
            else:
                adapter_images_list = [None for _ in range(batch_size)]
            if clip_images is not None:
                clip_images_list = torch.chunk(clip_images, batch_size, dim=0)
            else:
                clip_images_list = [None for _ in range(batch_size)]
            mask_multiplier_list = torch.chunk(mask_multiplier, batch_size, dim=0)
            if prompts_2 is None:
                prompt_2_list = [None for _ in range(batch_size)]
            else:
                prompt_2_list = [[prompt] for prompt in prompts_2]

        else:
            noisy_latents_list = [noisy_latents]
            noise_list = [noise]
            timesteps_list = [timesteps]
            conditioned_prompts_list = [prompts_1]
            imgs_list = [imgs]
            adapter_images_list = [adapter_images]
            clip_images_list = [clip_images]
            mask_multiplier_list = [mask_multiplier]
            if prompts_2 is None:
                prompt_2_list = [None]
            else:
                prompt_2_list = [prompts_2]

        for noisy_latents, noise, timesteps, conditioned_prompts, imgs, adapter_images, clip_images, mask_multiplier, prompt_2 in zip(
                noisy_latents_list,
                noise_list,
                timesteps_list,
                conditioned_prompts_list,
                imgs_list,
                adapter_images_list,
                clip_images_list,
                mask_multiplier_list,
                prompt_2_list
        ):

            # if self.train_config.negative_prompt is not None:
            #     # add negative prompt
            #     conditioned_prompts = conditioned_prompts + [self.train_config.negative_prompt for x in
            #                                                  range(len(conditioned_prompts))]
            #     if prompt_2 is not None:
            #         prompt_2 = prompt_2 + [self.train_config.negative_prompt for x in range(len(prompt_2))]

            with (network):
                # encode clip adapter here so embeds are active for tokenizer
                if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                    with self.timer('encode_clip_vision_embeds'):
                        if has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True
                            )
                        else:
                            # just do a blank one
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                torch.zeros(
                                    (noisy_latents.shape[0], 3, 512, 512),
                                    device=self.device_torch, dtype=dtype
                                ),
                                is_training=True,
                                has_been_preprocessed=True,
                                drop=True
                            )
                        # it will be injected into the tokenizer when called
                        self.adapter(conditional_clip_embeds)

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or is_reg):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    self.adapter.trigger_pre_te(
                        tensors_preprocessed=clip_images if not is_reg else None,  # on regs we send none to get random noise
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count,
                        batch_tensor=batch.tensor if not is_reg else None,
                        batch_size=noisy_latents.shape[0]
                    )

                with self.timer('encode_prompt'):
                    unconditional_embeds = None
                    prompt_kwargs = {}
                    embeds_prepared = False
                    if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                        prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                    if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
                        with torch.set_grad_enabled(False):
                            if batch.prompt_embeds is not None:
                                # use the cached embeds (the model decides
                                # between a fresh move and a cached GPU copy)
                                conditional_embeds = self.sd.prepare_step_embeds(
                                    batch.prompt_embeds, dtype, batch=batch,
                                    device=self.device_torch,
                                )
                                embeds_prepared = True
                            else:
                                # dropout / caption-less step: ALWAYS the
                                # blank embed. The trigger word identifies
                                # the trained subject; injecting it here
                                # would mingle the conditional and
                                # unconditional training classes (owner
                                # contract 2026-10-27)
                                embeds_to_use = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                conditional_embeds = concat_prompt_embeds(
                                    [embeds_to_use] * noisy_latents.shape[0]
                                )
                            if self.train_config.do_cfg:
                                if self.negative_prompt_pool is not None:
                                    # pool negatives are strings, not dataset
                                    # files: encode them live (the text encoder
                                    # is kept resident for this)
                                    unconditional_embeds = self.sd.encode_prompt(
                                        self.batch_negative_prompt,
                                        dropout_prob=self.train_config.prompt_dropout_prob,
                                        long_prompts=self.do_long_prompts,
                                        **prompt_kwargs
                                    ).to(self.device_torch, dtype=dtype)
                                else:
                                    unconditional_embeds = self.cached_blank_embeds.clone().detach().to(
                                        self.device_torch, dtype=dtype
                                    )
                                    unconditional_embeds = concat_prompt_embeds(
                                        [unconditional_embeds] * noisy_latents.shape[0]
                                    )

                            if self.train_config.diff_output_preservation:
                                if batch.dop_prompt_embeds is not None:
                                    # cached to disk with the trigger word replaced per dataset
                                    self.diff_output_preservation_embeds = batch.dop_prompt_embeds.clone().detach().to(
                                        self.device_torch, dtype=dtype
                                    )
                                else:
                                    # no per item cache, fall back to the class only embeds
                                    self.diff_output_preservation_embeds = self.cached_dop_class_embeds

                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False

                    elif grad_on_text_encoder:
                        with torch.set_grad_enabled(True):
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)

                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                # todo only do one and repeat it
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                    else:
                        with torch.set_grad_enabled(False):
                            # make sure it is in eval mode
                            if isinstance(self.sd.text_encoder, list):
                                for te in self.sd.text_encoder:
                                    te.eval()
                            else:
                                self.sd.text_encoder.eval()
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            if self.sd.encode_control_in_text_embeddings and batch.control_tensor_list is not None:
                                prompt_kwargs['control_images'] = batch.control_tensor_list
                                prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)
                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                            
                            if self.train_config.diff_output_preservation:
                                # datasets can have their own trigger words, replace per item
                                def replace_trigger_with_class(prompt, file_item):
                                    if getattr(file_item, '_caption_was_dropped', False):
                                        # dropout means DROPPED for the regular
                                        # pass (''), but DOP is not dropout: on
                                        # a dropped step the regularisation
                                        # prediction still conditions on the
                                        # class side (owner contract
                                        # 2026-10-27; matches cached mode)
                                        return file_item.get_dop_dropout_caption()
                                    # inline trigger tokens back to classes, config
                                    # trigger to the preservation class -- the swap
                                    # derivation is defined ONCE in the mixins
                                    # contract block (dop_class_side_prompt); this
                                    # closure is a per-item adapter onto it
                                    return dop_class_side_prompt(
                                        prompt,
                                        getattr(file_item, '_inline_dop_pairs', None),
                                        file_item.trigger_word if file_item.trigger_word is not None else self.trigger_word,
                                        self.train_config.diff_output_preservation_class,
                                    )
                                dop_prompts = [replace_trigger_with_class(p, fi) for p, fi in zip(conditioned_prompts, batch.file_items)]
                                dop_prompts_2 = None
                                if prompt_2 is not None:
                                    dop_prompts_2 = [replace_trigger_with_class(p, fi) for p, fi in zip(prompt_2, batch.file_items)]
                                self.diff_output_preservation_embeds = self.sd.encode_prompt(
                                    dop_prompts, dop_prompts_2,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                        # detach the embeddings
                        conditional_embeds = conditional_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_embeds = unconditional_embeds.detach()
                    
                    if self.decorator:
                        conditional_embeds.text_embeds = self.decorator(
                            conditional_embeds.text_embeds
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds.text_embeds = self.decorator(
                                unconditional_embeds.text_embeds, 
                                is_unconditional=True
                            )

                # flush()
                pred_kwargs = {}

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, T2IAdapter)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, T2IAdapter)):
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                down_block_additional_residuals = adapter(adapter_images)
                                if self.assistant_adapter:
                                    # not training. detach
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype).detach() * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]
                                else:
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype) * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]

                                pred_kwargs['down_intrablock_additional_residuals'] = down_block_additional_residuals

                if self.adapter and isinstance(self.adapter, IPAdapter):
                    with self.timer('encode_adapter_embeds'):
                        # number of images to do if doing a quad image
                        quad_count = random.randint(1, 4)
                        image_size = self.adapter.input_size
                        if has_clip_image_embeds and not is_reg:
                            # reg images take the zeroed path below; the
                            # unconditional caches stay untouched by the
                            # train loop (no per-step disk reads)
                            conditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                batch.clip_image_embeds,
                                quad_count=quad_count
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                    batch.clip_image_embeds_unconditional,
                                    quad_count=quad_count
                                )
                        elif is_reg:
                            # we will zero it out in the img embedder
                            clip_images = torch.zeros(
                                (noisy_latents.shape[0], 3, image_size, image_size),
                                device=self.device_torch, dtype=dtype
                            ).detach()
                            # drop will zero it out
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images,
                                drop=True,
                                is_training=True,
                                has_been_preprocessed=False,
                                quad_count=quad_count
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    torch.zeros(
                                        (noisy_latents.shape[0], 3, image_size, image_size),
                                        device=self.device_torch, dtype=dtype
                                    ).detach(),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=False,
                                    quad_count=quad_count
                                )
                        elif has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True,
                                quad_count=quad_count,
                                # do cfg on clip embeds to normalize the embeddings for when doing cfg
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    clip_images.detach().to(self.device_torch, dtype=dtype),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=True,
                                    quad_count=quad_count
                                )
                        else:
                            print_acc("No Clip Image")
                            print_acc([file_item.path for file_item in batch.file_items])
                            raise ValueError("Could not find clip image")

                    if not self.adapter_config.train_image_encoder:
                        # we are not training the image encoder, so we need to detach the embeds
                        conditional_clip_embeds = conditional_clip_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_clip_embeds = unconditional_clip_embeds.detach()

                    with self.timer('encode_adapter'):
                        self.adapter.train()
                        conditional_embeds = self.adapter(
                            conditional_embeds.detach(),
                            conditional_clip_embeds,
                            is_unconditional=False
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds = self.adapter(
                                unconditional_embeds.detach(),
                                unconditional_clip_embeds,
                                is_unconditional=True
                            )
                        else:
                            # wipe out unconsitional
                            self.adapter.last_unconditional = None

                if self.adapter and isinstance(self.adapter, ReferenceAdapter):
                    # pass in our scheduler
                    self.adapter.noise_scheduler = self.lr_scheduler
                    if has_clip_image or has_adapter_img:
                        img_to_use = clip_images if has_clip_image else adapter_images
                        # currently 0-1 needs to be -1 to 1
                        reference_images = ((img_to_use - 0.5) * 2).detach().to(self.device_torch, dtype=dtype)
                        self.adapter.set_reference_images(reference_images)
                        self.adapter.noise_scheduler = self.sd.noise_scheduler
                    elif is_reg:
                        self.adapter.set_blank_reference_images(noisy_latents.shape[0])
                    else:
                        self.adapter.set_reference_images(None)

                if self.train_config.do_guidance_loss and isinstance(self.train_config.guidance_loss_target, list):
                    batch_size = noisy_latents.shape[0]
                    # update the guidance value, random float between guidance_loss_target[0] and guidance_loss_target[1]
                    # sample before the prior prediction so the prior, main, uncond, and
                    # preservation passes all run at the same guidance values
                    self._guidance_loss_target_batch = [
                        random.uniform(
                            self.train_config.guidance_loss_target[0],
                            self.train_config.guidance_loss_target[1]
                        ) for _ in range(batch_size)
                    ]

                prior_pred = None

                do_inverted_masked_prior = False
                if self.train_config.inverted_mask_prior and batch.mask_tensor is not None:
                    do_inverted_masked_prior = True

                do_correct_pred_norm_prior = self.train_config.correct_pred_norm

                do_guidance_prior = False

                if batch.unconditional_latents is not None:
                    # for this not that, we need a prior pred to normalize
                    guidance_type: GuidanceType = batch.file_items[0].dataset_config.guidance_type
                    if guidance_type == 'tnt':
                        do_guidance_prior = True

                if ((
                        has_adapter_img and self.assistant_adapter and match_adapter_assist) or self.do_prior_prediction or do_guidance_prior or do_reg_prior or do_inverted_masked_prior or self.train_config.correct_pred_norm):
                    with self.timer('prior predict'):
                        prior_embeds_to_use = conditional_embeds
                        # use diff_output_preservation embeds if doing dfe
                        if self.train_config.diff_output_preservation:
                            prior_embeds_to_use = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                        
                        if self.train_config.blank_prompt_preservation:
                            blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            prior_embeds_to_use = concat_prompt_embeds(
                                [blank_embeds] * noisy_latents.shape[0]
                            )
                        
                        is_dopsd = getattr(self.sd, 'dopsd_self_ref', False)
                        if is_dopsd:
                            # teacher embeds: caption + vision block naming the item as its own reference
                            if batch.dopsd_prompt_embeds is None:
                                raise ValueError(
                                    "D-OPSD requires cached text embeddings; enable "
                                    "train.cache_text_embeddings"
                                )
                            prior_embeds_to_use = batch.dopsd_prompt_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            batch.dopsd_teacher_pass = True

                        prior_pred = self.get_prior_prediction(
                            noisy_latents=noisy_latents,
                            conditional_embeds=prior_embeds_to_use,
                            match_adapter_assist=match_adapter_assist,
                            network_weight_list=network_weight_list,
                            timesteps=timesteps,
                            pred_kwargs=pred_kwargs,
                            noise=noise,
                            batch=batch,
                            unconditional_embeds=unconditional_embeds,
                            conditioned_prompts=conditioned_prompts
                        )
                        if is_dopsd:
                            batch.dopsd_teacher_pass = False
                        if prior_pred is not None:
                            # a DTO prior pred keeps its audio extras through detach
                            prior_pred = prior_pred.detach()

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or self.adapter_config.type in ['llm_adapter', 'text_encoder']):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    conditional_embeds = self.adapter.condition_encoded_embeds(
                        tensors_0_1=clip_images,
                        prompt_embeds=conditional_embeds,
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count
                    )
                    if self.train_config.do_cfg and unconditional_embeds is not None:
                        unconditional_embeds = self.adapter.condition_encoded_embeds(
                            tensors_0_1=clip_images,
                            prompt_embeds=unconditional_embeds,
                            is_training=True,
                            has_been_preprocessed=True,
                            is_unconditional=True,
                            quad_count=quad_count
                        )

                if self.adapter and isinstance(self.adapter, CustomAdapter) and batch.extra_values is not None:
                    self.adapter.add_extra_values(batch.extra_values.detach())

                    if self.train_config.do_cfg:
                        self.adapter.add_extra_values(torch.zeros_like(batch.extra_values.detach()),
                                                      is_unconditional=True)

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, ControlNetModel)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, ControlNetModel)):
                        if self.train_config.do_cfg:
                            raise ValueError("ControlNetModel is not supported with CFG")
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter: ControlNetModel = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                # add_text_embeds is pooled_prompt_embeds for sdxl
                                added_cond_kwargs = {}
                                if self.sd.is_xl:
                                    added_cond_kwargs["text_embeds"] = conditional_embeds.pooled_embeds
                                    added_cond_kwargs['time_ids'] = self.sd.get_time_ids_from_latents(noisy_latents)
                                down_block_res_samples, mid_block_res_sample = adapter(
                                    noisy_latents,
                                    timesteps,
                                    encoder_hidden_states=conditional_embeds.text_embeds,
                                    controlnet_cond=adapter_images,
                                    conditioning_scale=1.0,
                                    guess_mode=False,
                                    added_cond_kwargs=added_cond_kwargs,
                                    return_dict=False,
                                )
                                pred_kwargs['down_block_additional_residuals'] = down_block_res_samples
                                pred_kwargs['mid_block_additional_residual'] = mid_block_res_sample
                
                self.before_unet_predict()
                
                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()
                with self.timer('condition_noisy_latents'):
                    # do it for the model
                    noisy_latents = self.sd.condition_noisy_latents(noisy_latents, batch)
                    if self.adapter and isinstance(self.adapter, CustomAdapter):
                        noisy_latents = self.adapter.condition_noisy_latents(noisy_latents, batch)
                
                if self.train_config.timestep_type == 'next_sample':
                    with self.timer('next_sample_step'):
                        with torch.no_grad():
                            
                            stepped_timestep_indicies = [self.sd.noise_scheduler.index_for_timestep(t) + 1 for t in timesteps]
                            stepped_timesteps = [self.sd.noise_scheduler.timesteps[x] for x in stepped_timestep_indicies]
                            stepped_timesteps = torch.stack(stepped_timesteps, dim=0)
                            
                            # do a sample at the current timestep and step it, then determine new noise
                            next_sample_pred = self.predict_noise(
                                noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                                timesteps=timesteps,
                                conditional_embeds=conditional_embeds.to(self.device_torch, dtype=dtype),
                                unconditional_embeds=unconditional_embeds,
                                batch=batch,
                                **pred_kwargs
                            )
                            stepped_latents = self.sd.step_scheduler(
                                next_sample_pred,
                                noisy_latents,
                                timesteps,
                                self.sd.noise_scheduler
                            )
                            # stepped latents is our new noisy latents. Now we need to determine noise in the current sample
                            noisy_latents = stepped_latents
                            original_samples = batch.latents.to(self.device_torch, dtype=dtype)
                            # todo calc next timestep, for now this may work as it
                            t_01 = (stepped_timesteps / 1000).to(original_samples.device)
                            if len(stepped_latents.shape) == 4:
                                t_01 = t_01.view(-1, 1, 1, 1)
                            elif len(stepped_latents.shape) == 5:
                                t_01 = t_01.view(-1, 1, 1, 1, 1)
                            else:
                                raise ValueError("Unknown stepped latents shape", stepped_latents.shape)
                            next_sample_noise = (stepped_latents - (1.0 - t_01) * original_samples) / t_01
                            noise = next_sample_noise
                            timesteps = stepped_timesteps
                # do a prior pred if we have an unconditional image, we will swap out the giadance later
                if batch.unconditional_latents is not None or self.do_guided_loss:
                    # do guided loss
                    loss = self.get_guided_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        mask_multiplier=mask_multiplier,
                        prior_pred=prior_pred,
                    )
                    
                elif self.train_config.loss_type == 'mean_flow':
                    loss = self.get_mean_flow_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        prior_pred=prior_pred,
                    )
                else:
                    with self.timer('predict_unet'):
                        # prepare_step_embeds already placed the cached
                        # container on the train device with the step dtype;
                        # re-walking every tensor with .to() just rebuilds
                        # the container (hundreds of no-op dispatches/step)
                        if not embeds_prepared:
                            conditional_embeds = conditional_embeds.to(
                                self.device_torch, dtype=dtype
                            )
                        noise_pred = self.predict_noise(
                            noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                            timesteps=timesteps,
                            conditional_embeds=conditional_embeds,
                            unconditional_embeds=unconditional_embeds,
                            batch=batch,
                            is_primary_pred=True,
                            **pred_kwargs
                        )
                    self.after_unet_predict()

                    with self.timer('calculate_loss'):
                        noise = noise.to(self.device_torch, dtype=dtype).detach()
                        prior_to_calculate_loss = prior_pred
                        # if we are doing diff_output_preservation and not noing inverted masked prior
                        # then we need to send none here so it will not target the prior
                        doing_preservation = self.train_config.diff_output_preservation or self.train_config.blank_prompt_preservation
                        if doing_preservation and not do_inverted_masked_prior:
                            prior_to_calculate_loss = None
                        
                        loss = self.calculate_loss(
                            noise_pred=noise_pred,
                            noise=noise,
                            noisy_latents=noisy_latents,
                            timesteps=timesteps,
                            batch=batch,
                            mask_multiplier=mask_multiplier,
                            prior_pred=prior_to_calculate_loss,
                        )
                    
                    if self.train_config.diff_output_preservation or self.train_config.blank_prompt_preservation:
                        with torch.no_grad():
                            if self.train_config.diff_output_preservation:
                                preservation_embeds = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                            elif self.train_config.blank_prompt_preservation:
                                blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                preservation_embeds = concat_prompt_embeds(
                                    [blank_embeds] * noisy_latents.shape[0]
                                )
                        multiplier = self.train_config.diff_output_preservation_multiplier if self.train_config.diff_output_preservation else self.train_config.blank_prompt_preservation_multiplier
                        if self._rose_optimizer() is not None and not getattr(self.train_config, 'forward_only', False):
                            self.additional_logs['loss/normal'] = loss.item()
                            self._dop_pending.append({
                                'noisy_latents': noisy_latents,
                                'timesteps': timesteps,
                                'prior_pred': prior_pred,
                                'preservation_embeds': preservation_embeds,
                                'batch': batch,
                                'pred_kwargs': dict(pred_kwargs),
                                'unconditional_embeds': unconditional_embeds,
                                'network_weight_list': network_weight_list,
                                'multiplier': multiplier,
                            })
                        else:
                            preservation_pred = self.predict_noise(
                                noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                                timesteps=timesteps,
                                conditional_embeds=preservation_embeds.to(self.device_torch, dtype=dtype),
                                unconditional_embeds=unconditional_embeds,
                                batch=batch,
                                **pred_kwargs
                            )
                            preservation_loss = torch.nn.functional.mse_loss(preservation_pred, prior_pred) * multiplier
                            self.additional_logs['loss/normal'] = loss.item()
                            self.additional_logs['loss/preservation'] = preservation_loss.item()

                            # preserve the audio stream of joint audio models too.
                            # Both passes ran on the same noisy audio, so this holds
                            # the audio branch to its base model output.
                            audio_pres = preservation_pred.get('audio') if isinstance(preservation_pred, DTO) else None
                            audio_prior = prior_pred.get('audio') if isinstance(prior_pred, DTO) else None
                            if audio_pres is not None and audio_prior is not None:
                                audio_preservation_loss = torch.nn.functional.mse_loss(
                                    audio_pres.float(),
                                    audio_prior.float(),
                                ) * multiplier * self.train_config.audio_loss_multiplier
                                self.additional_logs['loss/preservation_audio'] = audio_preservation_loss.item()
                                preservation_loss = preservation_loss + audio_preservation_loss

                            loss = loss + preservation_loss

                # forward-only measurement mode (train.forward_only): the
                # prediction above is the step's work; loss and backward are
                # skipped so step timing reflects the forward alone. All
                # loss-type branches converge here after their predict.
                if getattr(self.train_config, 'forward_only', False):
                    return None

                # check if nan
                if not torch.isfinite(loss):
                    print_acc("loss is nan")
                    loss = torch.zeros_like(loss).requires_grad_(True)

                with self.timer('backward'):
                    # todo we have multiplier seperated. works for now as res are not in same batch, but need to change
                    loss = loss * loss_multiplier.mean()
                    # IMPORTANT if gradient checkpointing do not leave with network when doing backward
                    # it will destroy the gradients. This is because the network is a context manager
                    # and will change the multipliers back to 0.0 when exiting. They will be
                    # 0.0 for the backward pass and the gradients will be 0.0
                    # I spent weeks on fighting this. DON'T DO IT
                    # with fsdp_overlap_step_with_backward():
                    # if self.is_bfloat:
                    # loss.backward()
                    # else:
                    self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)

        return loss.detach()
        # flush()

    def hook_train_loop(self, batch: Union[DataLoaderBatchDTO, List[DataLoaderBatchDTO]]):
        # Performance instrumentation, inert unless the AITK_* env vars
        # are set. AITK_PROF_DIR=<dir>: torch-profiler window over
        # AITK_PROF_START..+AITK_PROF_ACTIVE steps, exports chrome trace
        # and kernel-averages tables to <dir>. AITK_STEP_TIME=1: prints
        # rolling fwd+bwd / post-step wall times every 20 steps.
        import os as _os
        import time as _time
        if _os.environ.get('AITK_PROF_DIR'):
            if not hasattr(self, '_kt_n'):
                self._kt_n = 0
                self._kt_prof = None
            self._kt_n += 1
            start = int(_os.environ.get('AITK_PROF_START', '60'))
            active = int(_os.environ.get('AITK_PROF_ACTIVE', '3'))
            if _os.environ.get('AITK_PROF_STACK'):
                # HAZARD: per-event python stacks for a full H3 step
                # (~25k aten events) exhaust host ram even over a 2-step
                # window; it does not degrade like a
                # torch CUDA OOM, it takes the machine. One step only.
                active = 1
            if self._kt_prof == 'done':
                pass
            elif self._kt_n == start and self._kt_prof is None:
                stack_kwargs = {}
                if _os.environ.get('AITK_PROF_STACK'):
                    # python call sites in the trace (window clamped to
                    # one step at the active/ parse above)
                    stack_kwargs['with_stack'] = True
                self._kt_prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True, **stack_kwargs)
                self._kt_prof.__enter__()
            elif isinstance(self._kt_prof, torch.profiler.profile) and self._kt_n > start + active:
                p = self._kt_prof
                p.__exit__(None, None, None)
                out = _os.environ['AITK_PROF_DIR']
                p.export_chrome_trace(out + '/trace.json')
                with open(out + '/kavgs.txt', 'w') as f:
                    f.write(p.key_averages().table(sort_by='cuda_time_total', row_limit=60))
                with open(out + '/kavgs_shapes.txt', 'w') as f:
                    f.write(p.key_averages(group_by_input_shape=True).table(
                        sort_by='self_cuda_time_total', row_limit=120))
                if _os.environ.get('AITK_PROF_STACK'):
                    with open(out + '/kavgs_stacks.txt', 'w') as f:
                        f.write(p.key_averages(group_by_stack_n=8).table(
                            sort_by='self_cpu_time_total', row_limit=120))
                self._kt_prof = 'done'
        if isinstance(batch, list):
            batch_list = batch
        else:
            batch_list = [batch]
        total_loss = None
        forward_only = bool(getattr(self.train_config, 'forward_only', False))
        if forward_only and not getattr(self, '_forward_only_announced', False):
            self._forward_only_announced = True
            print(
                "forward-only training mode (train.forward_only): loss, "
                "backward, optimizer, EMA and scheduler are skipped; step "
                "timing reflects the forward pass only",
                flush=True,
            )
        self.optimizer.zero_grad()
        # micro-batches per optimizer step: a batch list (gradient_accumulation) or repeated
        # calls (gradient_accumulation_steps). -1 (whole epoch) has no fixed count; left summed.
        n_accum = len(batch_list)
        if self.train_config.gradient_accumulation_steps > 1:
            n_accum *= self.train_config.gradient_accumulation_steps
        accum_scale = 1.0 / n_accum
        rose_opt = self._rose_optimizer() if not forward_only else None
        if rose_opt is not None:
            call_has_reg = False
            call_has_main = False
            for b in batch_list:
                if b is None:
                    continue
                for file_item in getattr(b, 'file_items', None) or []:
                    if file_item.is_reg:
                        call_has_reg = True
                    else:
                        call_has_main = True
            if (self._rose_accum_has_reg or call_has_reg) and (self._rose_accum_has_main or call_has_main):
                raise ValueError(
                    "Rose regularization steps require regularization and main "
                    "batches to be in separate optimizer steps"
                )
            self._rose_accum_has_reg = self._rose_accum_has_reg or call_has_reg
            self._rose_accum_has_main = self._rose_accum_has_main or call_has_main
        _st = bool(_os.environ.get('AITK_STEP_TIME'))
        _t0 = _time.perf_counter() if _st else 0
        for batch in batch_list:
            if self.sd.is_multistage:
                # handle multistage switching
                if self.steps_this_boundary >= self.train_config.switch_boundary_every or self.current_boundary_index not in self.sd.trainable_multistage_boundaries:
                    # iterate to make sure we only train trainable_multistage_boundaries
                    while True:
                        self.steps_this_boundary = 0
                        self.current_boundary_index += 1
                        if self.current_boundary_index >= len(self.sd.multistage_boundaries):
                            self.current_boundary_index = 0
                        if self.current_boundary_index in self.sd.trainable_multistage_boundaries:
                            # if this boundary is trainable, we can stop looking
                            break
                # hand the active expert identity to the model explicitly; the
                # model never infers the expert from timestep values (the
                # rotation is the single authority for which boundary is active)
                self.sd.set_active_boundary_index(self.current_boundary_index)
            loss = self.train_single_accumulation(batch, accum_scale=accum_scale)
            if _st:
                torch.cuda.synchronize()
                _t1 = _time.perf_counter()
            self.steps_this_boundary += 1
            if loss is not None:
                if total_loss is None:
                    total_loss = loss
                else:
                    total_loss += loss
            if len(batch_list) > 1 and self.model_config.low_vram:
                torch.cuda.empty_cache()


        if not forward_only and not self.is_grad_accumulation_step:
            # grads of memory-managed (offloaded) params are async D2H copies into
            # pinned tensors; join them before anything on the CPU reads .grad
            sync_grad_transfers()
            # fix this for multi params
            if self.train_config.optimizer != 'adafactor':
                if isinstance(self.params[0], dict):
                    for i in range(len(self.params)):
                        self.accelerator.clip_grad_norm_(self.params[i]['params'], self.train_config.max_grad_norm)
                else:
                    self.accelerator.clip_grad_norm_(self.params, self.train_config.max_grad_norm)
            # only step if we are not accumulating
            if rose_opt is not None:
                if self._rose_accum_has_reg and self._rose_accum_has_main:
                    raise ValueError(
                        "Rose regularization steps require regularization and main "
                        "batches to be in separate optimizer steps"
                    )
                step_scale = float(self.train_config.reg_weight) if self._rose_accum_has_reg else 1.0
                rose_opt.set_step_scale(step_scale)
                if self._dop_pending:
                    rose_opt.capture_update_stats(True)
            try:
                with self.timer('optimizer_step'):
                    self.optimizer.step()

                    self.optimizer.zero_grad(set_to_none=True)
                    step_skipped = bool(getattr(self.optimizer, "step_was_skipped", False))
                    if self._dop_pending:
                        if step_skipped:
                            self._dop_pending = []
                        else:
                            self._run_post_step_dop_correction()
                    if self.adapter and isinstance(self.adapter, CustomAdapter):
                        self.adapter.post_weight_update()
            finally:
                if rose_opt is not None:
                    rose_opt.capture_update_stats(False)
                    rose_opt.set_step_scale(1.0)
                    self._rose_accum_has_reg = False
                    self._rose_accum_has_main = False
            if self.ema is not None:
                with self.timer('ema_update'):
                    self.ema.update()
        else:
            # gradient accumulation. Just a place for breakpoint
            pass

        # TODO Should we only step scheduler on grad step? If so, need to recalculate last step
        if not forward_only:
            with self.timer('scheduler_step'):
                self.lr_scheduler.step()

        if self.embedding is not None:
            with self.timer('restore_embeddings'):
                # Let's make sure we don't update any embedding weights besides the newly added token
                self.embedding.restore_embeddings()
        if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
            with self.timer('restore_adapter'):
                # Let's make sure we don't update any embedding weights besides the newly added token
                self.adapter.restore_embeddings()

        # the step's activations die with its graph; the convrot rotate/act-quant
        # memos key on those tensors' identity, so entries left past the step
        # can never hit and only pin their payloads into the next action
        from toolkit.util.convrot_quant import sweep_act_memo

        sweep_act_memo()

        # forward-only steps carry no loss; the empty dict keeps every
        # downstream iteration site (tensorboard, additional logs) intact
        if total_loss is None:
            loss_dict = OrderedDict()
        else:
            loss_dict = OrderedDict(
                {'loss': (total_loss / len(batch_list)).item()}
            )

        if _st:
            torch.cuda.synchronize()
            _t2 = _time.perf_counter()
            hist = getattr(self, '_kt_st', None)
            if hist is None:
                hist = self._kt_st = []
            hist.append((_t1 - _t0, _t2 - _t1))
            if len(hist) > 20 and len(hist) % 20 == 0:
                fb = sum(h[0] for h in hist[-20:]) / 20 * 1000
                ot = sum(h[1] for h in hist[-20:]) / 20 * 1000
                print(f'STEP-TIME fwd+bwd {fb:.1f} ms, post {ot:.1f} ms, '
                      f'total {fb + ot:.1f} ms', flush=True)

        self.end_of_training_loop()

        return loss_dict
