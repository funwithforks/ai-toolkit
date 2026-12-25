import copy
import glob
import inspect
import json
import random
import shutil
from collections import OrderedDict
from types import SimpleNamespace
import os
import re
import traceback
from typing import Union, List, Optional

import numpy as np
import yaml
from PIL import Image, ImageOps
from torchvision import transforms
from diffusers import T2IAdapter, ControlNetModel
from diffusers.training_utils import compute_density_for_timestep_sampling
from safetensors.torch import save_file, load_file
# from lycoris.config import PRESET
from torch.utils.data import DataLoader
import torch
import torch.backends.cuda
from huggingface_hub import HfApi, interpreter_login
from toolkit.memory_management import MemoryManager

from toolkit.basic import value_map, get_quick_signature_string
from toolkit.buckets import get_bucket_for_image_size
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.data_loader import get_dataloader_from_datasets, build_datasets, trigger_dataloader_setup_epoch
from toolkit.data_transfer_object.data_loader import FileItemDTO, DataLoaderBatchDTO
from toolkit.ema import ExponentialMovingAverage
from toolkit.embedding import Embedding
from toolkit.image_utils import show_tensors, show_latents, reduce_contrast
from toolkit.ip_adapter import IPAdapter
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.lorm import convert_diffusers_unet_to_lorm, count_parameters, print_lorm_extract_details, \
    lorm_ignore_if_contains, lorm_parameter_threshold, LORM_TARGET_REPLACE_MODULE
from toolkit.lycoris_special import LycorisSpecialNetwork
from toolkit.models.decorator import Decorator
from toolkit.network_mixins import Network
from toolkit.optimizer import get_optimizer
from toolkit.paths import CONFIG_ROOT
from toolkit.progress_bar import ToolkitProgressBar
from toolkit.prompt_utils import concat_prompt_embeds, PromptEmbeds
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.sampler import get_sampler
from toolkit.saving import save_t2i_from_diffusers, load_t2i_model, save_ip_adapter_from_diffusers, \
    load_ip_adapter_model, load_custom_adapter_model

from toolkit.scheduler import get_lr_scheduler
from toolkit.sd_device_states_presets import get_train_sd_device_state_preset
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork

from jobs.process import BaseTrainProcess
from toolkit.metadata import get_meta_for_safetensors, load_metadata_from_safetensors, add_base_model_info_to_meta, \
    parse_metadata_from_safetensors
from toolkit.train_tools import get_torch_dtype, LearnableSNRGamma, apply_learnable_snr_gos, apply_snr_weight
import gc

from tqdm import tqdm

from toolkit.config_modules import SaveConfig, LoggingConfig, SampleConfig, NetworkConfig, TrainConfig, ModelConfig, \
    GenerateImageConfig, EmbeddingConfig, DatasetConfig, preprocess_dataset_raw_config, AdapterConfig, GuidanceConfig, validate_configs, \
    DecoratorConfig, MASK_MODEL_PASS_ORDER, CONTROL_PASS_ORDER, DEFAULT_VALIDATION_SIGMAS, \
    sanitize_metric_label
from toolkit.validation_schedule import sigmas_from_schedule
from toolkit.control_generator import ControlGenerator
from toolkit.logging_aitk import create_logger
from toolkit.ragged import RaggedBatch, is_ragged
from diffusers import FluxTransformer2DModel
from toolkit.accelerator import get_accelerator, unwrap_model, drop_fp32_outcome_wrapper
from toolkit.print import print_acc
from accelerate import Accelerator
import transformers
import diffusers
import hashlib

from toolkit.util.blended_blur_noise import get_blended_blur_noise
from toolkit.util.get_model import get_model_class
from toolkit.basic import flush


class BaseSDTrainProcess(BaseTrainProcess):

    def __init__(self, process_id: int, job, config: OrderedDict, custom_pipeline=None):
        super().__init__(process_id, job, config)
        self.accelerator: Accelerator = get_accelerator()
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_error()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()
        
        self.sd: StableDiffusion
        self.embedding: Union[Embedding, None] = None

        self.custom_pipeline = custom_pipeline
        self.step_num = 0
        self.start_step = 0
        self.epoch_num = 0
        self.last_save_step = 0
        # start at 1 so we can do a sample at the start
        self.grad_accumulation_step = 1
        # if true, then we do not do an optimizer step. We are accumulating gradients
        self.is_grad_accumulation_step = False
        self.device = str(self.accelerator.device)
        self.device_torch = self.accelerator.device
        network_config = self.get_conf('network', None)
        if network_config is not None:
            self.network_config = NetworkConfig(**network_config)
        else:
            self.network_config = None
        self.train_config = TrainConfig(**self.get_conf('train', {}))
        model_config = self.get_conf('model', {})
        self.modules_being_trained: List[torch.nn.Module] = []

        # update modelconfig dtype to match train
        model_config['dtype'] = self.train_config.dtype
        self.model_config = ModelConfig(**model_config)

        self.save_config = SaveConfig(**self.get_conf('save', {}))
        if self.save_config.disable_saving:
            print_acc(
                "Checkpoint saving is DISABLED (save.disable_saving: true). "
                "No checkpoints or optimizer state will be written and this job cannot be resumed."
            )
        self.sample_config = SampleConfig(**self.get_conf('sample', {}))
        first_sample_config = self.get_conf('first_sample', None)
        if first_sample_config is not None:
            self.has_first_sample_requested = True
            self.first_sample_config = SampleConfig(**first_sample_config)
        else:
            self.has_first_sample_requested = False
            self.first_sample_config = self.sample_config
        self.logging_config = LoggingConfig(**self.get_conf('logging', {}))
        self.logger = create_logger(self.logging_config, config, self.save_root)
        self.optimizer: torch.optim.Optimizer = None
        self.lr_scheduler = None
        self.data_loader: Union[DataLoader, None] = None
        self.data_loader_reg: Union[DataLoader, None] = None
        self.trigger_word = self.get_conf('trigger_word', None)

        self.guidance_config: Union[GuidanceConfig, None] = None
        guidance_config_raw = self.get_conf('guidance', None)
        if guidance_config_raw is not None:
            self.guidance_config = GuidanceConfig(**guidance_config_raw)

        # store is all are cached. Allows us to not load vae if we don't need to
        self.is_latents_cached = True
        raw_datasets = self.get_conf('datasets', None)
        if raw_datasets is not None and len(raw_datasets) > 0:
            raw_datasets = preprocess_dataset_raw_config(raw_datasets)
        self.datasets = None
        self.datasets_reg = None
        self.dataset_configs: List[DatasetConfig] = []
        self.params = []
        
        # add dataset text embedding cache to their config
        if self.train_config.cache_text_embeddings:
            for raw_dataset in raw_datasets:
                raw_dataset['cache_text_embeddings'] = True

        # pass diff output preservation to the datasets so the data loader can build
        # and cache the DOP caption (dataset trigger word replaced with the class)
        if self.train_config.diff_output_preservation and raw_datasets is not None:
            for raw_dataset in raw_datasets:
                raw_dataset['diff_output_preservation'] = True
                raw_dataset['diff_output_preservation_class'] = self.train_config.diff_output_preservation_class
        
        if raw_datasets is not None and len(raw_datasets) > 0:
            for raw_dataset in raw_datasets:
                dataset = DatasetConfig(**raw_dataset)
                # handle trigger word per dataset
                if dataset.trigger_word is None and self.trigger_word is not None:
                    dataset.trigger_word = self.trigger_word
                is_caching = dataset.cache_latents or dataset.cache_latents_to_disk
                if not is_caching:
                    self.is_latents_cached = False
                if dataset.is_reg:
                    if self.datasets_reg is None:
                        self.datasets_reg = []
                    self.datasets_reg.append(dataset)
                else:
                    if self.datasets is None:
                        self.datasets = []
                    self.datasets.append(dataset)
                self.dataset_configs.append(dataset)
        
        self.is_caching_text_embeddings = any(
            dataset.cache_text_embeddings for dataset in self.dataset_configs
        )

        self.embed_config = None
        embedding_raw = self.get_conf('embedding', None)
        if embedding_raw is not None:
            self.embed_config = EmbeddingConfig(**embedding_raw)
        
        self.decorator_config: DecoratorConfig = None
        decorator_raw = self.get_conf('decorator', None)
        if decorator_raw is not None:
            if not self.model_config.is_flux:
                raise ValueError("Decorators are only supported for Flux models currently")
            self.decorator_config = DecoratorConfig(**decorator_raw)

        # t2i adapter
        self.adapter_config = None
        adapter_raw = self.get_conf('adapter', None)
        if adapter_raw is not None:
            self.adapter_config = AdapterConfig(**adapter_raw)
            # sdxl adapters end in _xl. Only full_adapter_xl for now
            if self.model_config.is_xl and not self.adapter_config.adapter_type.endswith('_xl'):
                self.adapter_config.adapter_type += '_xl'

        # to hold network if there is one
        self.network: Union[Network, None] = None
        self.adapter: Union[T2IAdapter, IPAdapter, ClipVisionAdapter, ReferenceAdapter, CustomAdapter, ControlNetModel, None] = None
        self.embedding: Union[Embedding, None] = None
        self.decorator: Union[Decorator, None] = None
        # how the vae lives during training: unload | reload | keep
        # (computed from the config in the phased load block)
        self.vae_training_mode = 'keep'

        is_training_adapter = self.adapter_config is not None and self.adapter_config.train

        self.do_lorm = self.get_conf('do_lorm', False)
        self.lorm_extract_mode = self.get_conf('lorm_extract_mode', 'ratio')
        self.lorm_extract_mode_param = self.get_conf('lorm_extract_mode_param', 0.25)
        # 'ratio', 0.25)

        # get the device state preset based on what we are training
        self.train_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=False  # we ensure them later
        )
        
        self.get_params_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=True  # We check for grads when getting params
        )

        # fine_tuning here is for training actual SD network, not LoRA, embeddings, etc. it is (Dreambooth, etc)
        self.is_fine_tuning = True
        if self.network_config is not None or is_training_adapter or self.embed_config is not None or self.decorator_config is not None:
            self.is_fine_tuning = False

        self.named_lora = False
        if self.embed_config is not None or is_training_adapter:
            self.named_lora = True
        self.snr_gos: Union[LearnableSNRGamma, None] = None
        self.ema: ExponentialMovingAverage = None
        
        validate_configs(self.train_config, self.model_config, self.save_config, self.dataset_configs)
        if self.sample_config.comfy or self.first_sample_config.comfy:
            from toolkit.comfy_sampler import validate_comfy_sample_setup
            validate_comfy_sample_setup(self)

        do_profiler = self.get_conf('torch_profiler', False)
        self.torch_profiler = None if not do_profiler else torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        )
        
        self.current_boundary_index = 0
        self.steps_this_boundary = 0
        self.num_consecutive_oom = 0
        self.additional_logs = {}
        # cached latents, prompt embeds, and fixed noise for validation
        self._validation_cache = None
        self._validation_items = None
        # first-round aggregate per metric namespace ('concept', 'neutral');
        # later rounds log their delta against it
        self._validation_baselines = {}

    def post_process_generate_image_config_list(self, generate_image_config_list: List[GenerateImageConfig]):
        # override in subclass
        return generate_image_config_list

    def sample(self, step=None, is_first=False):
        if getattr(self.sd, 'transformer_dropped', False):
            # drop_transformer_for_decode one-shot run: the transformer was
            # freed after an earlier decode and this job's samples exist
            print_acc("Transformer was dropped for decode; skipping this sample round")
            return
        if not self.accelerator.is_main_process:
            return
        flush()
        sample_folder = os.path.join(self.save_root, 'samples')
        gen_img_config_list = []

        sample_config = self.first_sample_config if is_first else self.sample_config
        start_seed = sample_config.seed
        current_seed = start_seed

        test_image_paths = []
        if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
            test_image_path_list = self.adapter_config.test_img_path
            # divide up images so they are evenly distributed across prompts
            for i in range(len(sample_config.prompts)):
                test_image_paths.append(test_image_path_list[i % len(test_image_path_list)])

        for i in range(len(sample_config.prompts)):
            if sample_config.walk_seed:
                current_seed = start_seed + i

            step_num = ''
            if step is not None:
                # zero-pad 9 digits
                step_num = f"_{str(step).zfill(9)}"

            filename = f"[time]_{step_num}_[count].{self.sample_config.ext}"

            output_path = os.path.join(sample_folder, filename)

            prompt = sample_config.prompts[i]

            # add embedding if there is one
            # note: diffusers will automatically expand the trigger to the number of added tokens
            # ie test123 will become test123 test123_1 test123_2 etc. Do not add this yourself here
            if self.embedding is not None:
                prompt = self.embedding.inject_embedding_to_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
                prompt = self.adapter.inject_trigger_into_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt, self.trigger_word, add_if_not_present=False
                )

            extra_args = {}
            if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
                extra_args['adapter_image_path'] = test_image_paths[i]
            
            sample_item = sample_config.samples[i]
            if sample_item.seed is not None:
                current_seed = sample_item.seed

            gen_img_config_list.append(GenerateImageConfig(
                prompt=prompt,  # it will autoparse the prompt
                width=sample_item.width,
                height=sample_item.height,
                negative_prompt=sample_item.neg,
                seed=current_seed,
                guidance_scale=sample_item.guidance_scale,
                guidance_rescale=sample_config.guidance_rescale,
                num_inference_steps=sample_item.sample_steps,
                network_multiplier=sample_item.network_multiplier,
                output_path=output_path,
                output_ext=sample_config.ext,
                adapter_conditioning_scale=sample_config.adapter_conditioning_scale,
                refiner_start_at=sample_config.refiner_start_at,
                extra_values=sample_config.extra_values,
                logger=self.logger,
                num_frames=sample_item.num_frames,
                fps=sample_item.fps,
                duration=sample_item.duration,
                ctrl_img=sample_item.ctrl_img,
                ctrl_idx=sample_item.ctrl_idx,
                ctrl_img_1=sample_item.ctrl_img_1,
                ctrl_img_2=sample_item.ctrl_img_2,
                ctrl_img_3=sample_item.ctrl_img_3,
                do_cfg_norm=sample_config.do_cfg_norm,
                **extra_args
            ))

        # post process
        gen_img_config_list = self.post_process_generate_image_config_list(gen_img_config_list)

        # if we have an ema, set it to validation mode
        if self.ema is not None:
            self.ema.eval()

        # let adapter know we are sampling
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            self.adapter.is_sampling = True

        if sample_config.comfy:
            # remote rendering: snapshot the weights and queue the round on
            # the comfy worker. No local generation runs, so no VAE or text
            # encoder load is triggered (see toolkit/comfy_sampler.py).
            from toolkit.comfy_sampler import get_comfy_sampler
            get_comfy_sampler(self).submit_round(
                gen_img_config_list, step, is_first=is_first)
        else:
            if (
                self.vae_training_mode == 'reload'
                and self.sd.vae is None
                and not getattr(self.sd, 'staged_sampling', False)
            ):
                # the vae was freed after dataset prep. Sampling decodes through
                # it, so load it back for this round (see vae_training_mode).
                # staged_sampling models skip this: they want the denoise loop
                # without the vae and load it themselves for the decode pass.
                print_acc("Loading vae for sampling")
                self.sd.load_vae()

            # one-shot vae decode testing: the transformer is freed after the
            # denoise pass and never restored, so the job must end at its
            # samples (steps: 0)
            if self.train_config.drop_transformer_for_decode:
                remaining = self.train_config.steps - self.step_num
                if remaining > 0:
                    raise ValueError(
                        "drop_transformer_for_decode frees the transformer "
                        f"after the denoise pass, but this job still has "
                        f"{remaining} training steps after this sample round. "
                        "Use steps: 0."
                    )
                self.sd.drop_transformer_for_decode = True

            # send to be generated
            self.sd.generate_images(
                gen_img_config_list,
                sampler=sample_config.sampler,
                scheduler=sample_config.scheduler,
                shift=sample_config.shift,
            )

            if self.vae_training_mode in ('reload', 'unload'):
                # free it again until the next sample round (also catches the vae
                # a staged model loaded itself for decoding)
                print_acc("VAE unloaded until next sample round")
                self.sd.vae = None
                flush()

        
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            self.adapter.is_sampling = False

        if self.ema is not None:
            self.ema.train()
        print_acc("") # add a line break

    def update_training_metadata(self):
        o_dict = OrderedDict({
            "training_info": self.get_training_info()
        })
        o_dict['ss_base_model_version'] = self.sd.get_base_model_version()

        # o_dict = add_base_model_info_to_meta(
        #     o_dict,
        #     is_v2=self.model_config.is_v2,
        #     is_xl=self.model_config.is_xl,
        # )
        o_dict['ss_output_name'] = self.job.name

        if self.trigger_word is not None:
            # just so auto1111 will pick it up
            o_dict['ss_tag_frequency'] = {
                f"1_{self.trigger_word}": {
                    f"{self.trigger_word}": 1
                }
            }

        self.add_meta(o_dict)

    def get_training_info(self):
        info = OrderedDict({
            'step': self.step_num,
            'epoch': self.epoch_num,
        })
        return info

    def clean_up_saves(self):
        if not self.accelerator.is_main_process:
            return
        # remove old saves
        # get latest saved step
        latest_item = None
        if os.path.exists(self.save_root):
            # pattern is {job_name}_{zero_filled_step} for both files and directories
            pattern = f"{self.job.name}_*"
            items = glob.glob(os.path.join(self.save_root, pattern))
            # Separate files and directories
            safetensors_files = [f for f in items if f.endswith('.safetensors')]
            pt_files = [f for f in items if f.endswith('.pt')]
            directories = [d for d in items if os.path.isdir(d) and not d.endswith('.safetensors')]
            # per-step resume-set aux (full FT): pruned below by step
            # membership of the kept model saves, never through the
            # pt_files count bucket (which would double-count against
            # max_step_saves_to_keep and fight save_format=pt)
            aux_files = [f for f in items if os.path.isfile(f)
                         and (f.endswith('_ema_resume.pt')
                              or f.endswith('_optimizer.pt'))
                         and os.path.basename(f).startswith(f"{self.job.name}_")]
            pt_files = [f for f in pt_files if f not in aux_files]
            embed_files = []
            # do embedding files
            if self.embed_config is not None:
                embed_pattern = f"{self.embed_config.trigger}_*"
                embed_items = glob.glob(os.path.join(self.save_root, embed_pattern))
                # will end in safetensors or pt
                embed_files = [f for f in embed_items if f.endswith('.safetensors') or f.endswith('.pt')]

            # check for critic files
            critic_pattern = f"CRITIC_{self.job.name}_*"
            critic_items = glob.glob(os.path.join(self.save_root, critic_pattern))

            # Sort the lists by creation time if they are not empty
            if safetensors_files:
                safetensors_files.sort(key=os.path.getctime)
            if pt_files:
                pt_files.sort(key=os.path.getctime)
            if directories:
                directories.sort(key=os.path.getctime)
            if embed_files:
                embed_files.sort(key=os.path.getctime)
            if critic_items:
                critic_items.sort(key=os.path.getctime)

            # Combine and sort the lists
            combined_items = safetensors_files + directories + pt_files
            combined_items.sort(key=os.path.getctime)
            
            num_saves_to_keep = self.save_config.max_step_saves_to_keep
            
            if hasattr(self.sd, 'max_step_saves_to_keep_multiplier'):
                num_saves_to_keep *= self.sd.max_step_saves_to_keep_multiplier

            # Use slicing with a check to avoid 'NoneType' error
            safetensors_to_remove = safetensors_files[
                                    :-num_saves_to_keep] if safetensors_files else []
            pt_files_to_remove = pt_files[:-num_saves_to_keep] if pt_files else []
            directories_to_remove = directories[:-num_saves_to_keep] if directories else []
            embeddings_to_remove = embed_files[:-num_saves_to_keep] if embed_files else []
            critic_to_remove = critic_items[:-num_saves_to_keep] if critic_items else []

            items_to_remove = safetensors_to_remove + pt_files_to_remove + directories_to_remove + embeddings_to_remove + critic_to_remove

            # resume-set aux (optimizer step-state + EMA resume state)
            # follow the model save they belong to: an aux whose step is
            # no longer among the kept model saves is pruned, so a step
            # set is retained or dropped as a whole.
            if aux_files:
                kept_models = set(
                    safetensors_files[max(0, len(safetensors_files) - num_saves_to_keep):]
                    + pt_files[max(0, len(pt_files) - num_saves_to_keep):])
                kept_steps = set()
                for f in kept_models:
                    m = re.search(r"_(\d{9})\.(safetensors|pt)$", os.path.basename(f))
                    if m:
                        kept_steps.add(m.group(1))
                for f in aux_files:
                    m = re.search(r"_(\d{9})_(ema_resume|optimizer)\.pt$",
                                  os.path.basename(f))
                    if m is None:
                        continue  # not one of ours
                    if m.group(1) not in kept_steps:
                        items_to_remove.append(f)

            # remove all but the latest max_step_saves_to_keep
            # items_to_remove = combined_items[:-num_saves_to_keep]

            # remove duplicates
            items_to_remove = list(dict.fromkeys(items_to_remove))

            for item in items_to_remove:
                print_acc(f"Removing old save: {item}")
                if os.path.isdir(item):
                    shutil.rmtree(item)
                else:
                    os.remove(item)
                # see if a yaml file with same name exists
                yaml_file = os.path.splitext(item)[0] + ".yaml"
                if os.path.exists(yaml_file):
                    os.remove(yaml_file)
            if combined_items:
                latest_item = combined_items[-1]
        return latest_item

    def post_save_hook(self, save_path):
        # override in subclass
        pass
    
    def done_hook(self):
        # never wait on the remote box at end of run: hand unfinished comfy
        # sample rounds to a detached collector (toolkit/comfy_sampler.py)
        sampler = getattr(self, '_comfy_sampler', None)
        if sampler is not None:
            sampler.spawn_collector()

    def on_error(self, e: Exception):
        # same handoff on stop/pause/error paths, which skip done_hook
        sampler = getattr(self, '_comfy_sampler', None)
        if sampler is not None:
            sampler.spawn_collector()
        super().on_error(e)
    
    def end_step_hook(self):
        pass

    def save(self, step=None):
        if not self.accelerator.is_main_process:
            return
        flush()
        if self.ema is not None:
            # always save params as ema
            self.ema.eval()

        if not os.path.exists(self.save_root):
            os.makedirs(self.save_root, exist_ok=True)

        step_num = ''
        if step is not None:
            self.last_save_step = step
            # zeropad 9 digits
            step_num = f"_{str(step).zfill(9)}"

        self.update_training_metadata()
        filename = f'{self.job.name}{step_num}.safetensors'
        file_path = os.path.join(self.save_root, filename)

        save_meta = copy.deepcopy(self.meta)
        # get extra meta
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            additional_save_meta = self.adapter.get_additional_save_metadata()
            if additional_save_meta is not None:
                for key, value in additional_save_meta.items():
                    save_meta[key] = value

        # prepare meta
        save_meta = get_meta_for_safetensors(save_meta, self.job.name)
        if not self.is_fine_tuning and not self.train_config.merge_network_on_save:
            if self.network is not None:
                lora_name = self.job.name
                if self.named_lora:
                    # add _lora to name
                    lora_name += '_LoRA'

                filename = f'{lora_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                prev_multiplier = self.network.multiplier
                self.network.multiplier = 1.0

                # if we are doing embedding training as well, add that
                embedding_dict = self.embedding.state_dict() if self.embedding else None
                self.network.save_weights(
                    file_path,
                    dtype=get_torch_dtype(self.save_config.dtype),
                    metadata=save_meta,
                    extra_state_dict=embedding_dict
                )
                self.network.multiplier = prev_multiplier
                # if we have an embedding as well, pair it with the network

            # even if added to lora, still save the trigger version
            if self.embedding is not None:
                emb_filename = f'{self.embed_config.trigger}{step_num}.safetensors'
                emb_file_path = os.path.join(self.save_root, emb_filename)
                # for combo, above will get it
                # set current step
                self.embedding.step = self.step_num
                # change filename to pt if that is set
                if self.embed_config.save_format == "pt":
                    # replace extension
                    emb_file_path = os.path.splitext(emb_file_path)[0] + ".pt"
                self.embedding.save(emb_file_path)
            
            if self.decorator is not None:
                dec_filename = f'{self.job.name}{step_num}.safetensors'
                dec_file_path = os.path.join(self.save_root, dec_filename)
                decorator_state_dict = self.decorator.state_dict()
                for key, value in decorator_state_dict.items():
                    if isinstance(value, torch.Tensor):
                        decorator_state_dict[key] = value.clone().to('cpu', dtype=get_torch_dtype(self.save_config.dtype))
                save_file(
                    decorator_state_dict,
                    dec_file_path,
                    metadata=save_meta,
                )

            if self.adapter is not None and self.adapter_config.train:
                adapter_name = self.job.name
                if self.network_config is not None or self.embedding is not None:
                    # add _lora to name
                    if self.adapter_config.type == 't2i':
                        adapter_name += '_t2i'
                    elif self.adapter_config.type == 'control_net':
                        adapter_name += '_cn'
                    elif self.adapter_config.type == 'clip':
                        adapter_name += '_clip'
                    elif self.adapter_config.type.startswith('ip'):
                        adapter_name += '_ip'
                    else:
                        adapter_name += '_adapter'

                filename = f'{adapter_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                # save adapter
                state_dict = self.adapter.state_dict()
                if self.adapter_config.type == 't2i':
                    save_t2i_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype)
                    )
                elif self.adapter_config.type == 'control_net':
                    # save in diffusers format
                    name_or_path = file_path.replace('.safetensors', '')
                    # move it to the new dtype and cpu
                    orig_device = self.adapter.device
                    orig_dtype = self.adapter.dtype
                    self.adapter = self.adapter.to(torch.device('cpu'), dtype=get_torch_dtype(self.save_config.dtype))
                    self.adapter.save_pretrained(
                        name_or_path,
                        dtype=get_torch_dtype(self.save_config.dtype),
                        safe_serialization=True
                    )
                    meta_path = os.path.join(name_or_path, 'aitk_meta.yaml')
                    with open(meta_path, 'w') as f:
                        yaml.dump(self.meta, f)
                    # move it back
                    self.adapter = self.adapter.to(orig_device, dtype=orig_dtype)
                else:
                    direct_save = False
                    if self.adapter_config.train_only_image_encoder:
                        direct_save = True
                    elif isinstance(self.adapter, CustomAdapter):
                        direct_save = self.adapter.do_direct_save
                    save_ip_adapter_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype),
                        direct_save=direct_save
                    )
        else:
            if self.network is not None and self.train_config.merge_network_on_save:
                # merge the network weights into a full model and save that.
                # torchao quantized weights can be force merged here (dequantize -> merge -> re-quantize)
                # even though can_merge_in is False (kept False so sampling never merges). quanto and
                # layer_offloading still cannot merge.
                from toolkit.util.quantize import get_torchao_config
                can_force_quantized_merge = (
                    self.model_config.quantize and not self.model_config.layer_offloading
                    and get_torchao_config(self.model_config.qtype) is not None
                )
                if not self.network.can_merge_in and not can_force_quantized_merge:
                    raise ValueError("Network cannot merge in weights. Cannot save full model.")

                print_acc("Merging network weights into full model for saving...")

                self.network.merge_in(merge_weight=self.train_config.merge_network_on_save_strength)
                # reset weights to zero
                self.network.reset_weights()
                self.network.is_merged_in = False
                
                print_acc("Done merging network weights. Saving model...")
                
            if self.save_config.save_format == "diffusers":
                # saving as a folder path
                file_path = file_path.replace('.safetensors', '')
                # convert it back to normal object
                save_meta = parse_metadata_from_safetensors(save_meta)

            if self.sd.refiner_unet and self.train_config.train_refiner:
                # save refiner
                refiner_name = self.job.name + '_refiner'
                filename = f'{refiner_name}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                self.sd.save_refiner(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )
            if self.train_config.train_unet or self.train_config.train_text_encoder:
                self.sd.save(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )

        # save learnable params as json if we have thim
        if self.snr_gos:
            json_data = {
                'offset_1': self.snr_gos.offset_1.item(),
                'offset_2': self.snr_gos.offset_2.item(),
                'scale': self.snr_gos.scale.item(),
                'gamma': self.snr_gos.gamma.item(),
            }
            path_to_save = file_path = os.path.join(self.save_root, 'learnable_snr.json')
            with open(path_to_save, 'w') as f:
                json.dump(json_data, f, indent=4)
        
        print_acc(f"Saved checkpoint to {file_path}")

        # save optimizer
        opt_state_dict = None
        if self.optimizer is not None:
            try:
                filename = f'optimizer.pt'
                file_path = os.path.join(self.save_root, filename)
                try:
                    state_dict = unwrap_model(self.optimizer).state_dict()
                except Exception as e:
                    state_dict = self.optimizer.state_dict()
                torch.save(state_dict, file_path)
                print_acc(f"Saved optimizer to {file_path}")
                opt_state_dict = state_dict
            except Exception as e:
                print_acc(e)
                print_acc("Could not save optimizer")

        # Full fine-tune checkpoint SETS: model safetensors + optimizer
        # state + EMA resume state are written per step so rolling back
        # to any retained checkpoint restores a matched triple. Pruned
        # as sets by clean_up_saves() under max_step_saves_to_keep.
        # LoRA/adapter runs keep the old fixed-name single-slot optimizer
        # behaviour exactly (no aux files are ever written for them).
        if self.is_fine_tuning and step is not None and opt_state_dict is not None:
            opt_step_path = os.path.join(
                self.save_root, f'{self.job.name}{step_num}_optimizer.pt')
            torch.save(opt_state_dict, opt_step_path)
            print_acc(f"Saved step-matched optimizer state to {opt_step_path}")

        # EMA resume state. While the EMA swap above is active the
        # safetensors intentionally contains EMA weights -- the live
        # trajectory exists ONLY in ema.collected_params (the store()
        # clone), and the shadow was never persisted at all. Resume
        # therefore lost both. Persist live weights + shadow + counters
        # so resume restores the real run. Full fine-tune: per-step file
        # (set-pruned); otherwise fixed name, overwritten. Failure
        # raises: an EMA run whose resume state silently failed to save
        # is a lie waiting to run.
        if self.ema is not None:
            ema_state = self.ema.state_dict()  # joins parked blend worker
            ema_state["shadow_params"] = [
                p.detach().cpu() for p in ema_state["shadow_params"]
            ]
            if ema_state["collected_params"] is not None:
                ema_state["collected_params"] = [
                    p.detach().cpu() for p in ema_state["collected_params"]
                ]
            if self.is_fine_tuning and step is not None:
                ema_file_path = os.path.join(
                    self.save_root, f'{self.job.name}{step_num}_ema_resume.pt')
            else:
                ema_file_path = os.path.join(self.save_root, 'ema_resume_state.pt')
            torch.save({"ema_state": ema_state, "step": int(self.step_num)},
                       ema_file_path)
            print_acc(f"Saved EMA resume state (live weights + shadow) to {ema_file_path}")

        self.clean_up_saves()
        self.post_save_hook(file_path)

        if self.ema is not None:
            self.ema.train()
        flush()

    # Called before the model is loaded
    def hook_before_model_load(self):
        # override in subclass
        pass

    def cache_pre_train_text_embeddings(self):
        # Called during the text encoder load phase, after dataset embedding
        # caching. Trainers that need fixed prompt embeddings (unconditional,
        # blank, trigger, sample prompts) encode them here while the text
        # encoder is resident and may then free it.
        pass

    def needs_text_encoder_load(self):
        # Checked before the text encoder phase. A trainer may return False
        # when every prompt embed it needs (dataset captions and fixed
        # prompts) is already on disk and nothing encodes live, letting the
        # process skip loading the encoder entirely.
        return True

    def hook_after_model_load(self):
        # override in subclass
        pass

    def hook_add_extra_train_params(self, params):
        # override in subclass
        return params

    def hook_before_train_loop(self):
        if self.accelerator.is_main_process:
            self.logger.start()
        self.prepare_accelerator()
        
    def sample_step_hook(self, img_num, total_imgs):
        pass
    
    def prepare_accelerator(self):
        # set some config
        self.accelerator.even_batches=False
        
        # # prepare all the models stuff for accelerator (hopefully we dont miss any)
        if self.sd.vae is not None:
            self.sd.vae = self.accelerator.prepare(self.sd.vae)
        if self.sd.unet is not None:
            self.sd.unet = self.accelerator.prepare(self.sd.unet)
            # todo always tdo it?
            self.modules_being_trained.append(self.sd.unet)
        if self.sd.text_encoder is not None and self.train_config.train_text_encoder:
            if isinstance(self.sd.text_encoder, list):
                self.sd.text_encoder = [self.accelerator.prepare(model) for model in self.sd.text_encoder]
                self.modules_being_trained.extend(self.sd.text_encoder)
            else:
                self.sd.text_encoder = self.accelerator.prepare(self.sd.text_encoder)
                self.modules_being_trained.append(self.sd.text_encoder)
        if self.sd.refiner_unet is not None and self.train_config.train_refiner:
            self.sd.refiner_unet = self.accelerator.prepare(self.sd.refiner_unet)
            self.modules_being_trained.append(self.sd.refiner_unet)
        # todo, do we need to do the network or will "unet" get it?
        if self.sd.network is not None:
            self.sd.network = self.accelerator.prepare(self.sd.network)
            self.modules_being_trained.append(self.sd.network)
        if self.adapter is not None and self.adapter_config.train:
            # todo adapters may not be a module. need to check
            self.adapter = self.accelerator.prepare(self.adapter)
            self.modules_being_trained.append(self.adapter)

        # native-dtype training policy: undo accelerate's
        # autocast+convert_outputs_to_fp32 forward binding so models train
        # in their own dtypes (see toolkit.accelerator).
        for model in [
            self.sd.vae, self.sd.unet, self.sd.refiner_unet,
            self.sd.network, self.adapter,
        ] + (
            self.sd.text_encoder if isinstance(self.sd.text_encoder, list)
            else [self.sd.text_encoder]
        ):
            if model is not None:
                drop_fp32_outcome_wrapper(model)
        
        # prepare other things
        if self.optimizer is not None:
            self.optimizer = self.accelerator.prepare(self.optimizer)
        if self.lr_scheduler is not None:
            self.lr_scheduler = self.accelerator.prepare(self.lr_scheduler)
        # self.data_loader = self.accelerator.prepare(self.data_loader)
        # if self.data_loader_reg is not None:
        #     self.data_loader_reg = self.accelerator.prepare(self.data_loader_reg)
            

    def ensure_params_requires_grad(self, force=False):
        if self.train_config.do_paramiter_swapping and not force:
            # the optimizer will handle this if we are not forcing
            return
        for group in self.params:
            for param in group['params']:
                if isinstance(param, torch.nn.Parameter):  # Ensure it's a proper parameter
                    param.requires_grad_(True)

    def setup_ema(self):
        if self.train_config.ema_config.use_ema:
            # our params are in groups. We need them as a single iterable
            params = []
            for group in self.optimizer.param_groups:
                for param in group['params']:
                    params.append(param)
            self.ema = ExponentialMovingAverage(
                params,
                decay=self.train_config.ema_config.ema_decay,
                use_feedback=self.train_config.ema_config.use_feedback,
                feedback_rate=self.train_config.ema_config.feedback_rate,
                param_multiplier=self.train_config.ema_config.param_multiplier,
                interval=self.train_config.ema_config.ema_interval,
                park_cpu=self.train_config.ema_config.ema_park_cpu,
            )
            # expose to the model: models that run an EMA-teacher forward during training
            # (e.g. wan21_pixel self_flow) read it from here
            self.sd.ema = self.ema

    def before_dataset_load(self):
        pass

    def get_params(self):
        # you can extend this in subclass to get params
        # otherwise params will be gathered through normal means
        return None

    def hook_train_loop(self, batch):
        # return loss
        return 0.0
    
    def hook_after_sd_init_before_load(self):
        pass

    def get_latest_save_path(self, name=None, post='', include_pretrained_lora=True):
        if name == None:
            name = self.job.name
        # get latest saved step
        latest_path = None
        if os.path.exists(self.save_root):
            # Define patterns for both files and directories
            patterns = [
                f"{name}*{post}.safetensors",
                f"{name}*{post}.pt",
                f"{name}*{post}"
            ]
            # Search for both files and directories
            paths = []
            for pattern in patterns:
                paths.extend(glob.glob(os.path.join(self.save_root, pattern)))

            # never resume from a resume-set aux file (step optimizer state
            # / EMA state): they are companions to a model save, not models
            paths = [p for p in paths
                     if not (p.endswith('_ema_resume.pt')
                             or p.endswith('_optimizer.pt'))]

            # Filter out non-existent paths and sort by creation time
            if paths:
                paths = [p for p in paths if os.path.exists(p)]
                # remove false positives
                if '_LoRA' not in name:
                    paths = [p for p in paths if '_LoRA' not in p]
                if '_refiner' not in name:
                    paths = [p for p in paths if '_refiner' not in p]
                if '_t2i' not in name:
                    paths = [p for p in paths if '_t2i' not in p]
                if '_cn' not in name:
                    paths = [p for p in paths if '_cn' not in p]

                if len(paths) > 0:
                    latest_path = max(paths, key=os.path.getctime)
        
        if include_pretrained_lora and latest_path is None and self.network_config is not None and self.network_config.pretrained_lora_path is not None:
            # set pretrained lora path as load path if we do not have a checkpoint to resume from
            if os.path.exists(self.network_config.pretrained_lora_path):
                latest_path = self.network_config.pretrained_lora_path
                print_acc(f"Using pretrained lora path from config: {latest_path}")
            else:
                # no pretrained lora found
                print_acc(f"Pretrained lora path from config does not exist: {self.network_config.pretrained_lora_path}")

        return latest_path

    def load_training_state_from_metadata(self, path):
        if not self.accelerator.is_main_process:
            return
        if path is not None and self.network_config is not None and path == self.network_config.pretrained_lora_path:
            # dont load metadata from pretrained lora
            return
        meta = None
        # if path is folder, then it is diffusers
        if os.path.isdir(path):
            meta_path = os.path.join(path, 'aitk_meta.yaml')
            # load it
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = yaml.load(f, Loader=yaml.FullLoader)
        else:
            meta = load_metadata_from_safetensors(path)
        # if 'training_info' in Orderdict keys
        if meta is not None and 'training_info' in meta and 'step' in meta['training_info'] and self.train_config.start_step is None:
            self.step_num = meta['training_info']['step']
            if 'epoch' in meta['training_info']:
                self.epoch_num = meta['training_info']['epoch']
            self.start_step = self.step_num
            print_acc(f"Found step {self.step_num} in metadata, starting from there")

    def load_weights(self, path):
        if self.network is not None:
            extra_weights = self.network.load_weights(path)
            self.load_training_state_from_metadata(path)
            return extra_weights
        else:
            print_acc("load_weights not implemented for non-network models")
            return None

    def apply_snr(self, seperated_loss, timesteps):
        if self.train_config.learnable_snr_gos:
            # add snr_gamma
            seperated_loss = apply_learnable_snr_gos(seperated_loss, timesteps, self.snr_gos)
        elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001:
            # add snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma, fixed=True)
        elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001:
            # add min_snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        return seperated_loss

    def load_lorm(self):
        latest_save_path = self.get_latest_save_path()
        if latest_save_path is not None:
            # hacky way to reload weights for now
            # todo, do this
            state_dict = load_file(latest_save_path, device=self.device)
            self.sd.unet.load_state_dict(state_dict)

            meta = load_metadata_from_safetensors(latest_save_path)
            # if 'training_info' in Orderdict keys
            if 'training_info' in meta and 'step' in meta['training_info']:
                self.step_num = meta['training_info']['step']
                if 'epoch' in meta['training_info']:
                    self.epoch_num = meta['training_info']['epoch']
                self.start_step = self.step_num
                print_acc(f"Found step {self.step_num} in metadata, starting from there")

    # def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
    #     self.sd.noise_scheduler.set_timesteps(1000, device=self.device_torch)
    #     sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device_torch, dtype=dtype)
    #     schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device_torch, )
    #     timesteps = timesteps.to(self.device_torch, )
    #
    #     # step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    #     step_indices = [t for t in timesteps]
    #
    #     sigma = sigmas[step_indices].flatten()
    #     while len(sigma.shape) < n_dim:
    #         sigma = sigma.unsqueeze(-1)
    #     return sigma

    def load_additional_training_modules(self, params):
        # override in subclass
        return params

    def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
        sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device, dtype=dtype)
        schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device)
        timesteps = timesteps.to(self.device)

        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma
    
    def get_optimal_noise(self, latents, dtype=torch.float32):
        batch_num = latents.shape[0]
        chunks = torch.chunk(latents, batch_num, dim=0)
        noise_chunks = []
        for chunk in chunks:
            noise_samples = [torch.randn_like(chunk, device=chunk.device, dtype=dtype) for _ in range(self.train_config.optimal_noise_pairing_samples)]
            # find the one most similar to the chunk
            lowest_loss = 999999999999
            best_noise = None
            for noise in noise_samples:
                loss = torch.nn.functional.mse_loss(chunk, noise)
                if loss < lowest_loss:
                    lowest_loss = loss
                    best_noise = noise
            noise_chunks.append(best_noise)
        noise = torch.cat(noise_chunks, dim=0)
        return noise
    
    def get_consistent_noise(self, latents, batch: 'DataLoaderBatchDTO', dtype=torch.float32):
        ragged = is_ragged(latents)
        batch_num = len(latents) if ragged else latents.shape[0]
        # a ragged batch IS a list of per-sample tensors already; the stacked
        # chunk split would need the rectangle it does not have. The seed per
        # item comes from its path either way, so a ragged and a bucketed run
        # over the same images draw the same noise -- what makes a trainer
        # level A/B comparison meaningful.
        chunks = list(latents) if ragged else torch.chunk(latents, batch_num, dim=0)
        noise_chunks = []
        for idx, chunk in enumerate(chunks):
            # get seed from path
            file_item = batch.file_items[idx]
            img_path = file_item.path
            # add augmentors
            if file_item.flip_x:
                img_path += '_fx'
            if file_item.flip_y:
                img_path += '_fy'
            seed = int(hashlib.md5(img_path.encode()).hexdigest(), 16) & 0xffffffff
            generator = torch.Generator("cpu").manual_seed(seed)
            noise_chunk = torch.randn(chunk.shape, generator=generator).to(chunk.device, dtype=dtype)
            noise_chunks.append(noise_chunk)
        if ragged:
            return RaggedBatch(noise_chunks)
        noise = torch.cat(noise_chunks, dim=0).to(dtype=dtype)
        return noise
            

    def get_noise(
        self, 
        latents, 
        batch_size, 
        dtype=torch.float32, 
        batch: 'DataLoaderBatchDTO' = None,
        timestep=None,
    ):
        ragged = is_ragged(latents)
        if self.train_config.optimal_noise_pairing_samples > 1:
            if ragged:
                raise ValueError(
                    "optimal_noise_pairing_samples stacks the batch to pair "
                    "noise; not supported with ragged batches")
            noise = self.get_optimal_noise(latents, dtype=dtype)
        elif self.train_config.force_consistent_noise:
            if batch is None:
                raise ValueError("Batch must be provided for consistent noise")
            noise = self.get_consistent_noise(latents, batch, dtype=dtype)
        else:
            if hasattr(self.sd, 'get_latent_noise_from_latents'):
                if ragged:
                    # same recipe as the stacked path, per sample. The unsqueeze
                    # matters: the noise offset is drawn per (batch item,
                    # channel), so each sample must pass as a batch of one.
                    noise = latents.map(
                        lambda t: self.sd.get_latent_noise_from_latents(
                            t.unsqueeze(0),
                            noise_offset=self.train_config.noise_offset,
                        ).squeeze(0)
                    ).to(self.device_torch, dtype=dtype)
                else:
                    noise = self.sd.get_latent_noise_from_latents(
                        latents,
                        noise_offset=self.train_config.noise_offset
                    ).to(self.device_torch, dtype=dtype)
            else:
                if ragged:
                    raise ValueError(
                        "this model builds noise from one height/width for the "
                        "whole batch; ragged batches need a per-sample noise "
                        "source (get_latent_noise_from_latents)")
                # get noise
                noise = self.sd.get_latent_noise(
                    height=latents.shape[2],
                    width=latents.shape[3],
                    num_channels=latents.shape[1],
                    batch_size=batch_size,
                    noise_offset=self.train_config.noise_offset,
                ).to(self.device_torch, dtype=dtype)
        
        if self.train_config.blended_blur_noise:
            if ragged:
                raise ValueError(
                    "blended_blur_noise operates on the stacked batch; not "
                    "supported with ragged batches")
            noise = get_blended_blur_noise(
                latents, noise, timestep
            )

        return noise

    def _guard_ragged_unsupported(self, batch: 'DataLoaderBatchDTO'):
        """A ragged batch carries no rectangle, so every knob that reaches for
        ``latents.shape`` or a stacked (B, C, H, W) tensor is refused here by
        name. Naming the knob is the point: a silent fallback would train
        something the config did not ask for. Each of these can be taught
        per-sample math later; until then it is an error, not a surprise."""
        tc = self.train_config
        checks = [
            (tc.dynamic_noise_offset, 'dynamic_noise_offset'),
            (tc.adaptive_scaling_factor, 'adaptive_scaling_factor'),
            (tc.do_blank_stabilization, 'do_blank_stabilization'),
            (tc.do_signal_correction_noise, 'do_signal_correction_noise'),
            (tc.do_batch_noise_correction, 'do_batch_noise_correction'),
            (tc.random_noise_shift > 0.0, 'random_noise_shift'),
            (tc.random_noise_multiplier > 0.0, 'random_noise_multiplier'),
            (tc.short_and_long_captions, 'short_and_long_captions'),
            (tc.do_cfg, 'do_cfg'),
            (tc.do_random_cfg, 'do_random_cfg'),
            (tc.train_turbo, 'train_turbo'),
            (tc.inverted_mask_prior, 'inverted_mask_prior'),
            (tc.match_noise_norm, 'match_noise_norm'),
            (tc.correct_pred_norm, 'correct_pred_norm'),
            (tc.single_item_batching, 'single_item_batching'),
            (tc.diff_output_preservation, 'diff_output_preservation'),
            (tc.blank_prompt_preservation, 'blank_prompt_preservation'),
            (tc.do_guidance_loss, 'do_guidance_loss'),
            (getattr(self, 'adapter', None) is not None, 'adapter'),
            (tc.t0_loss_target, 't0_loss_target'),
            (tc.do_fft_loss, 'do_fft_loss'),
            (tc.do_differential_guidance, 'do_differential_guidance'),
            (tc.loss_target in ('source', 'unaugmented', 'differential_noise'),
             f"loss_target={tc.loss_target}"),
            (tc.loss_type in ('wavelet', 'stepped'), f"loss_type={tc.loss_type}"),
            (batch.mask_tensor is not None, 'mask datasets'),
            (batch.unaugmented_tensor is not None, 'unaugmented tensors'),
            (batch.control_tensor is not None
             or batch.control_tensor_list is not None, 'control images'),
            (bool(self.model_config.refiner_name_or_path), 'refiner'),
        ]
        hit = [name for cond, name in checks if cond]
        if hit:
            raise NotImplementedError(
                "ragged batching (dataset ragged_batches: true) does not "
                "support: " + ", ".join(hit) + ". Each one operates on the "
                "batch as a single rectangle. Turn it off, or drop "
                "ragged_batches and use aspect ratio buckets.")

    def process_general_training_batch(self, batch: 'DataLoaderBatchDTO'):
        with torch.no_grad():
            if is_ragged(batch.latents):
                self._guard_ragged_unsupported(batch)
            with self.timer('prepare_prompt'):
                prompts = batch.get_caption_list()
                is_reg_list = batch.get_is_reg_list()

                is_any_reg = any([is_reg for is_reg in is_reg_list])

                do_double = self.train_config.short_and_long_captions and not is_any_reg

                if self.train_config.short_and_long_captions and do_double:
                    # dont do this with regs. No point

                    # double batch and add short captions to the end
                    prompts = prompts + batch.get_caption_short_list()
                    is_reg_list = is_reg_list + is_reg_list
                if self.model_config.refiner_name_or_path is not None and self.train_config.train_unet:
                    prompts = prompts + prompts
                    is_reg_list = is_reg_list + is_reg_list

                conditioned_prompts = []

                for prompt, is_reg in zip(prompts, is_reg_list):

                    # make sure the embedding is in the prompts
                    if self.embedding is not None:
                        prompt = self.embedding.inject_embedding_to_prompt(
                            prompt,
                            expand_token=True,
                            add_if_not_present=not is_reg,
                        )

                    if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                        prompt = self.adapter.inject_trigger_into_prompt(
                            prompt,
                            expand_token=True,
                            add_if_not_present=not is_reg,
                        )

                    # make sure trigger is in the prompts if not a regularization run
                    if self.trigger_word is not None:
                        prompt = self.sd.inject_trigger_into_prompt(
                            prompt,
                            trigger=self.trigger_word,
                            add_if_not_present=not is_reg,
                        )

                    if not is_reg and self.train_config.prompt_saturation_chance > 0.0:
                        # do random prompt saturation by expanding the prompt to hit at least 77 tokens
                        if random.random() < self.train_config.prompt_saturation_chance:
                            est_num_tokens = len(prompt.split(' '))
                            if est_num_tokens < 77:
                                num_repeats = int(77 / est_num_tokens) + 1
                                prompt = ', '.join([prompt] * num_repeats)


                    conditioned_prompts.append(prompt)

            with self.timer('prepare_latents'):
                dtype = get_torch_dtype(self.train_config.dtype)
                imgs = None
                is_reg = any(batch.get_is_reg_list())
                if batch.tensor is not None:
                    imgs = batch.tensor
                    # waveforms stay fp32 into the audio encoder
                    imgs = imgs.to(self.device_torch, dtype=torch.float32 if getattr(self.sd, 'is_audio_model', False) else dtype)
                    # dont adjust for regs.
                    if self.train_config.img_multiplier is not None and not is_reg:
                        # do it ad contrast
                        imgs = reduce_contrast(imgs, self.train_config.img_multiplier)
                if batch.latents is not None:
                    latents = batch.latents.to(self.device_torch, dtype=dtype)
                    batch.latents = latents
                    if getattr(batch, 'stripped_token_indices', None) is not None:
                        batch.stripped_token_indices = (
                            batch.stripped_token_indices.to(self.device_torch)
                        )
                else:
                    # normalize to
                    if self.train_config.standardize_images:
                        if self.sd.is_xl or self.sd.is_vega or self.sd.is_ssd:
                            target_mean_list = [0.0002, -0.1034, -0.1879]
                            target_std_list = [0.5436, 0.5116, 0.5033]
                        else:
                            target_mean_list = [-0.0739, -0.1597, -0.2380]
                            target_std_list = [0.5623, 0.5295, 0.5347]
                        # Mean: tensor([-0.0739, -0.1597, -0.2380])
                        # Standard Deviation: tensor([0.5623, 0.5295, 0.5347])
                        imgs_channel_mean = imgs.mean(dim=(2, 3), keepdim=True)
                        imgs_channel_std = imgs.std(dim=(2, 3), keepdim=True)
                        imgs = (imgs - imgs_channel_mean) / imgs_channel_std
                        target_mean = torch.tensor(target_mean_list, device=self.device_torch, dtype=dtype)
                        target_std = torch.tensor(target_std_list, device=self.device_torch, dtype=dtype)
                        # expand them to match dim
                        target_mean = target_mean.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                        target_std = target_std.unsqueeze(0).unsqueeze(2).unsqueeze(3)

                        imgs = imgs * target_std + target_mean
                        batch.tensor = imgs

                        # show_tensors(imgs, 'imgs')

                    latents = self.sd.encode_images(imgs)
                    batch.latents = latents

                if batch.unconditional_tensor is not None and batch.unconditional_latents is None:
                    unconditional_imgs = batch.unconditional_tensor
                    unconditional_imgs = unconditional_imgs.to(self.device_torch, dtype=dtype)
                    unconditional_latents = self.sd.encode_images(unconditional_imgs)
                    batch.unconditional_latents = unconditional_latents

                unaugmented_latents = None
                if self.train_config.loss_target == 'differential_noise':
                    # we determine noise from the differential of the latents
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor)

            with self.timer('prepare_scheduler'):
                
                batch_size = len(batch.file_items)
                min_noise_steps = self.train_config.min_denoising_steps
                max_noise_steps = self.train_config.max_denoising_steps
                if self.model_config.refiner_name_or_path is not None:
                    # if we are not training the unet, then we are only doing refiner and do not need to double up
                    if self.train_config.train_unet:
                        max_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = True
                    else:
                        min_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = False

                num_train_timesteps = self.train_config.num_train_timesteps

                if self.train_config.noise_scheduler in ['custom_lcm']:
                    # we store this value on our custom one
                    self.sd.noise_scheduler.set_timesteps(
                        self.sd.noise_scheduler.train_timesteps, device=self.device_torch
                    )
                elif self.train_config.noise_scheduler in ['lcm']:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch, original_inference_steps=num_train_timesteps
                    )
                elif self.train_config.noise_scheduler == 'flowmatch':
                    linear_timesteps = any([
                        self.train_config.linear_timesteps,
                        self.train_config.linear_timesteps2,
                        self.train_config.timestep_type == 'linear',
                        self.train_config.timestep_type in ['one_step', 'two_step', 'four_step', 'eight_step'],
                    ])
                    
                    timestep_type = 'linear' if linear_timesteps else None
                    if timestep_type is None:
                        timestep_type = self.train_config.timestep_type
                    
                    if self.train_config.timestep_type == 'next_sample':
                        # simulate a sample
                        num_train_timesteps = self.train_config.next_sample_timesteps
                        timestep_type = 'shift'
                    
                    patch_size = 1
                    if self.sd.is_flux or 'flex' in self.sd.arch:
                        # flux is a patch size of 1, but latents are divided by 2, so we need to double it
                        patch_size = 2
                    elif hasattr(self.sd.unet, 'config') and hasattr(self.sd.unet.config, 'patch_size'):
                        patch_size = self.sd.unet.config.patch_size
                    
                    # deployment grids ("HyperFlow Flash Grid" /
                    # "MiniMax H3 Image Grid" in the UI): the model exposes
                    # the sigma grid it was distilled on and the scheduler
                    # trains whole steps of it. 'deployment_grid' is the old
                    # flash-only name, kept as a loud alias.
                    if timestep_type in (
                        "hyperflow_grid", "minimax_h3_image_grid", "deployment_grid",
                    ):
                        if timestep_type == "deployment_grid":
                            print(
                                "timestep_type 'deployment_grid' is deprecated: use "
                                "'hyperflow_grid' (HyperFlow Flash) or "
                                "'minimax_h3_image_grid' (MiniMax H3 Image)"
                            )
                        grid = getattr(self.sd, "train_sigma_grid", None)
                        if grid is None:
                            raise ValueError(
                                f"timestep_type {self.train_config.timestep_type!r} "
                                "needs a model that exposes a sigma grid (this "
                                "arch has none)"
                            )
                        # the optional-scheduler channel: set_train_timesteps
                        # emits exactly these sigmas (terminal 0 appended),
                        # and the timestep draw picks whole steps of the grid
                        self.sd.noise_scheduler.fixed_train_sigmas = (
                            grid[:-1].tolist()
                        )

                    self.sd.noise_scheduler.set_train_timesteps(
                        num_train_timesteps,
                        device=self.device_torch,
                        timestep_type=timestep_type,
                        latents=latents,
                        patch_size=patch_size,
                    )
                else:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch
                    )
            if self.sd.is_multistage:
                with self.timer('adjust_multistage_timesteps'):
                    # get our current sample range
                    boundaries = [1] + self.sd.multistage_boundaries
                    boundary_max, boundary_min = boundaries[self.current_boundary_index], boundaries[self.current_boundary_index + 1]
                    asc_timesteps = torch.flip(self.sd.noise_scheduler.timesteps, dims=[0])
                    lo = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_max * 1000, device=asc_timesteps.device), right=False)
                    hi = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_min * 1000, device=asc_timesteps.device), right=True)
                    first_idx = (lo - 1).item() if hi > lo else 0
                    last_idx  = (hi - 1).item() if hi > lo else 999
                    min_noise_steps = first_idx
                    max_noise_steps = last_idx

            # clip min max indicies
            min_noise_steps = max(min_noise_steps, 0)
            max_noise_steps = min(max_noise_steps, num_train_timesteps - 1)
            
                    
            with self.timer('prepare_timesteps_indices'):

                content_or_style = self.train_config.content_or_style
                if is_reg:
                    content_or_style = self.train_config.content_or_style_reg

                # "deployment grids" (UI: HyperFlow Flash Grid / MiniMax H3
                # Image Grid): prepare_scheduler hands the model's exposed
                # sigma grid to the scheduler as fixed_train_sigmas, and the
                # draw below picks whole steps of it, so the noising sigma
                # lands exactly on the schedule the model was distilled for.
                # Selected explicitly via timestep_type -- the arch never
                # overrides the config's own timestep type. Every other value
                # (sigmoid, shift, ...) samples continuously and the endpoint
                # column pairs each sigma with the next deployment point
                # below it.
                sigma_grid = None
                fixed_sigmas = getattr(
                    self.sd.noise_scheduler, "fixed_train_sigmas", None
                )
                if fixed_sigmas is not None:
                    # the scheduler's timesteps are the model's own deployment
                    # grid: each step-distilled head only ever sees its own
                    # sigma
                    timestep_indices = torch.randint(
                        0,
                        len(self.sd.noise_scheduler.timesteps),
                        (batch_size,),
                        device=self.device_torch
                    )
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type in ['two_step', 'four_step', 'eight_step']:
                    if self.train_config.timestep_type == 'two_step':
                        indice_choices = [0, 499]
                    elif self.train_config.timestep_type == 'four_step':
                        indice_choices = [0, 250, 500, 750]
                    elif self.train_config.timestep_type == 'eight_step':
                        indice_choices = [0, 125, 250, 375, 500, 625, 750, 875]
                    timestep_indices = torch.tensor(random.choices(indice_choices, k=batch_size), device=self.device_torch)
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'next_sample':
                    timestep_indices = torch.randint(
                            0,
                            num_train_timesteps - 2, # -1 for 0 idx, -1 so we can step
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'one_step':
                    timestep_indices = torch.zeros((batch_size,), device=self.device_torch, dtype=torch.long)
                elif content_or_style in ['style', 'content']:
                    # this is from diffusers training code
                    # Cubic sampling for favoring later or earlier timesteps
                    # For more details about why cubic sampling is used for content / structure,
                    # refer to section 3.4 of https://arxiv.org/abs/2302.08453

                    # for content / structure, it is best to favor earlier timesteps
                    # for style, it is best to favor later timesteps

                    orig_timesteps = torch.rand((batch_size,), device=latents.device)

                    if content_or_style == 'content':
                        timestep_indices = orig_timesteps ** 3 * self.train_config.num_train_timesteps
                    elif content_or_style == 'style':
                        timestep_indices = (1 - orig_timesteps ** 3) * self.train_config.num_train_timesteps

                    timestep_indices = value_map(
                        timestep_indices,
                        0,
                        self.train_config.num_train_timesteps - 1,
                        min_noise_steps,
                        max_noise_steps
                    )
                    timestep_indices = timestep_indices.long().clamp(
                        min_noise_steps,
                        max_noise_steps
                    )
                    
                elif content_or_style == 'balanced':
                    if min_noise_steps == max_noise_steps:
                        timestep_indices = torch.ones((batch_size,), device=self.device_torch) * min_noise_steps
                    else:
                        # todo, some schedulers use indices, otheres use timesteps. Not sure what to do here
                        min_idx = min_noise_steps + 1
                        max_idx = max_noise_steps - 1
                        if self.train_config.noise_scheduler == 'flowmatch':
                            # flowmatch uses indices, so we need to use indices
                            min_idx = min_noise_steps
                            max_idx = max_noise_steps
                        timestep_indices = torch.randint(
                            min_idx,
                            max_idx,
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                else:
                    raise ValueError(f"Unknown content_or_style {content_or_style}")

                if sigma_grid is None and fixed_sigmas is None and self.train_config.first_timestep_chance > 0.0:
                    # index 0 is full noise; per-sample chance to force it
                    force_first = torch.rand((batch_size,), device=timestep_indices.device) < self.train_config.first_timestep_chance
                    timestep_indices = torch.where(force_first, torch.zeros_like(timestep_indices), timestep_indices)
            with self.timer('convert_timestep_indices_to_timesteps'):
                # convert the timestep_indices to a timestep (grid sampling
                # built timesteps directly above)
                if sigma_grid is None:
                    timesteps = self.sd.noise_scheduler.timesteps[timestep_indices.long()]
                
            with self.timer('prepare_noise'):
                # get noise
                noise = self.get_noise(latents, batch_size, dtype=dtype, batch=batch, timestep=timesteps)

                # add dynamic noise offset. Dynamic noise is offsetting the noise to the same channelwise mean as the latents
                # this will negate any noise offsets
                if self.train_config.dynamic_noise_offset and not is_reg:
                    latents_channel_mean = latents.mean(dim=(2, 3), keepdim=True) / 2
                    # subtract channel mean to that we compensate for the mean of the latents on the noise offset per channel
                    noise = noise + latents_channel_mean

                if self.train_config.loss_target == 'differential_noise':
                    differential = latents - unaugmented_latents
                    # add noise to differential
                    # noise = noise + differential
                    noise = noise + (differential * 0.5)
                    # noise = value_map(differential, 0, torch.abs(differential).max(), 0, torch.abs(noise).max())
                    latents = unaugmented_latents

                noise_multiplier = self.train_config.noise_multiplier
                
                # broadcast shape for the per-channel noise knobs below. A
                # ragged batch has no batch shape, and both knobs that read it
                # are refused for ragged up front; the scalar multiply on the
                # next-but-one line is per-sample by construction, so nothing
                # here needs a rectangle.
                s = None
                if not is_ragged(noise):
                    s = (noise.shape[0], noise.shape[1], 1, 1)
                    if len(noise.shape) == 5:
                        # if we have a 5d tensor, then we need to do it on a per batch item, per channel basis, per frame
                        s = (noise.shape[0], noise.shape[1], noise.shape[2], 1, 1)
                
                noise = noise * noise_multiplier
                
                if self.train_config.do_signal_correction_noise:
                    batch_noise = latents.clone().to(noise.device, dtype=noise.dtype)
                    scn_scale = torch.randn(
                        batch_noise.shape[0], batch_noise.shape[1], 1, 1,
                        device=batch_noise.device, 
                        dtype=batch_noise.dtype
                    ) * self.train_config.signal_correction_noise_scale
                    batch_noise = batch_noise * scn_scale
                    noise = noise + batch_noise 
                
                if self.train_config.do_batch_noise_correction:
                    if latents.shape[0] == 1:
                        # if we only have a batch size of 1, then we cant do batch noise correction, so we skip it
                        print_acc("Skipping batch noise correction because batch size is 1, increase batch size and num_repeats to use this feature")
                    else:
                        # shuffle tensors ensuring that no tensor is in the same position as before
                        batch_noise = latents.clone().roll(shifts=torch.randint(1, latents.shape[0], (1,)).item(), dims=0).to(noise.device, dtype=noise.dtype)
                        batch_noise_scale = torch.randn(
                            batch_noise.shape[0], batch_noise.shape[1], 1, 1,
                            device=batch_noise.device,
                            dtype=batch_noise.dtype
                        ) * self.train_config.batch_noise_correction_scale
                        batch_noise = batch_noise * batch_noise_scale
                        noise = noise + batch_noise
                
                if self.train_config.random_noise_shift > 0.0:
                    # get random noise -1 to 1
                    noise_shift = torch.randn(
                        s,
                        device=noise.device,
                        dtype=noise.dtype
                    ) * self.train_config.random_noise_shift
                    # add to noise
                    noise += noise_shift
                
                if self.train_config.random_noise_multiplier > 0.0:
                    sigma = self.train_config.random_noise_multiplier
                    noise_multiplier = torch.exp(torch.randn(s, device=noise.device, dtype=noise.dtype) * sigma)
                    noise = noise * noise_multiplier
            with self.timer('make_noisy_latents'):

                # handle adaptive scaling mased on std
                if self.train_config.adaptive_scaling_factor:
                    std = latents.std(dim=(2, 3), keepdim=True)
                    latents = latents * (1 / (std + 1e-6))

                if self.train_config.do_blank_stabilization:
                    # zero out latents with blank prompts
                    blank_latent = torch.zeros_like(latents)
                    for i, prompt in enumerate(conditioned_prompts):
                        if prompt.strip() == '':
                            latents[i] = blank_latent[i]

                batch.latents = latents

                # normalize latents to a mean of 0 and an std of 1
                # mean_zero_latents = latents - latents.mean()
                # latents = mean_zero_latents / mean_zero_latents.std()

                noisy_latents = self.sd.add_noise(latents, noise, timesteps)

                # determine scaled noise
                # todo do we need to scale this or does it always predict full intensity
                # noise = noisy_latents - latents

                # https://github.com/huggingface/diffusers/blob/324d18fba23f6c9d7475b0ff7c777685f7128d40/examples/t2i_adapter/train_t2i_adapter_sdxl.py#L1170C17-L1171C77
                if self.train_config.loss_target == 'source' or self.train_config.loss_target == 'unaugmented':
                    sigmas = self.get_sigmas(timesteps, len(noisy_latents.shape), noisy_latents.dtype)
                    # add it to the batch
                    batch.sigmas = sigmas
                    # todo is this for sdxl? find out where this came from originally
                    # noisy_latents = noisy_latents / ((sigmas ** 2 + 1) ** 0.5)

            def double_up_tensor(tensor: torch.Tensor):
                if tensor is None:
                    return None
                return torch.cat([tensor, tensor], dim=0)

            if do_double:
                if self.model_config.refiner_name_or_path:
                    # apply refiner double up
                    refiner_timesteps = torch.randint(
                        max_noise_steps,
                        self.train_config.max_denoising_steps,
                        (batch_size,),
                        device=self.device_torch
                    )
                    refiner_timesteps = refiner_timesteps.long()
                    # add our new timesteps on to end
                    timesteps = torch.cat([timesteps, refiner_timesteps], dim=0)

                    refiner_noisy_latents = self.sd.noise_scheduler.add_noise(latents, noise, refiner_timesteps)
                    noisy_latents = torch.cat([noisy_latents, refiner_noisy_latents], dim=0)

                else:
                    # just double it
                    noisy_latents = double_up_tensor(noisy_latents)
                    timesteps = double_up_tensor(timesteps)

                noise = double_up_tensor(noise)
                # prompts are already updated above
                imgs = double_up_tensor(imgs)
                batch.mask_tensor = double_up_tensor(batch.mask_tensor)
                batch.control_tensor = double_up_tensor(batch.control_tensor)

            noisy_latent_multiplier = self.train_config.noisy_latent_multiplier

            if noisy_latent_multiplier != 1.0:
                noisy_latents = noisy_latents * noisy_latent_multiplier

            # remove grads for these. Per-item detach is the identical
            # operation on a ragged batch: its items never share a graph
            # node, so there is no batch-level flag to clear.
            if is_ragged(noisy_latents):
                noisy_latents = noisy_latents.detach()
                noise = noise.detach()
            else:
                noisy_latents.requires_grad = False
                noisy_latents = noisy_latents.detach()
                noise.requires_grad = False
                noise = noise.detach()

        return noisy_latents, noise, timesteps, conditioned_prompts, imgs

    def setup_adapter(self):
        # t2i adapter
        is_t2i = self.adapter_config.type == 't2i'
        is_control_net = self.adapter_config.type == 'control_net'
        if self.adapter_config.type == 't2i':
            suffix = 't2i'
        elif self.adapter_config.type == 'control_net':
            suffix = 'cn'
        elif self.adapter_config.type == 'clip':
            suffix = 'clip'
        elif self.adapter_config.type == 'reference':
            suffix = 'ref'
        elif self.adapter_config.type.startswith('ip'):
            suffix = 'ip'
        else:
            suffix = 'adapter'
        adapter_name = self.name
        if self.network_config is not None:
            adapter_name = f"{adapter_name}_{suffix}"
        latest_save_path = self.get_latest_save_path(adapter_name)
        
        if latest_save_path is not None and not self.adapter_config.train:
            # the save path is for something else since we are not training
            latest_save_path = self.adapter_config.name_or_path

        dtype = get_torch_dtype(self.train_config.dtype)
        if is_t2i:
            # if we do not have a last save path and we have a name_or_path,
            # load from that
            if latest_save_path is None and self.adapter_config.name_or_path is not None:
                self.adapter = T2IAdapter.from_pretrained(
                    self.adapter_config.name_or_path,
                    torch_dtype=get_torch_dtype(self.train_config.dtype),
                    varient="fp16",
                    # use_safetensors=True,
                )
            else:
                self.adapter = T2IAdapter(
                    in_channels=self.adapter_config.in_channels,
                    channels=self.adapter_config.channels,
                    num_res_blocks=self.adapter_config.num_res_blocks,
                    downscale_factor=self.adapter_config.downscale_factor,
                    adapter_type=self.adapter_config.adapter_type,
                )
        elif is_control_net:
            if self.adapter_config.name_or_path is None:
                raise ValueError("ControlNet requires a name_or_path to load from currently")
            load_from_path = self.adapter_config.name_or_path
            if latest_save_path is not None:
                load_from_path = latest_save_path
            self.adapter = ControlNetModel.from_pretrained(
                load_from_path,
                torch_dtype=get_torch_dtype(self.train_config.dtype),
            )
        elif self.adapter_config.type == 'clip':
            self.adapter = ClipVisionAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type == 'reference':
            self.adapter = ReferenceAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type.startswith('ip'):
            self.adapter = IPAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
            if self.train_config.gradient_checkpointing:
                self.adapter.enable_gradient_checkpointing()
        else:
            self.adapter = CustomAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
                train_config=self.train_config,
            )
        self.adapter.to(self.device_torch, dtype=dtype)
        if latest_save_path is not None and not is_control_net:
            # load adapter from path
            print_acc(f"Loading adapter from {latest_save_path}")
            if is_t2i:
                loaded_state_dict = load_t2i_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
            elif self.adapter_config.type.startswith('ip'):
                # ip adapter
                loaded_state_dict = load_ip_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype,
                    direct_load=self.adapter_config.train_only_image_encoder
                )
                self.adapter.load_state_dict(loaded_state_dict)
            else:
                # custom adapter
                loaded_state_dict = load_custom_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
        if latest_save_path is not None and self.adapter_config.train:
            self.load_training_state_from_metadata(latest_save_path)
        # set trainable params
        self.sd.adapter = self.adapter
    
    def _valid_validation_items(self):
        """Config validation items whose images exist. Items with missing
        images are skipped loudly in the setup passes; here it is a silent
        filter (the gates call this on every run)."""
        val_config = self.train_config.validation_config
        if val_config is None:
            return []
        return [
            item for item in val_config.validation_items
            if item.image_path and os.path.exists(item.image_path)
        ]

    def _validation_items_configured(self):
        """True when a validation config with items exists; raises when the
        config has items but none of the image paths exist -- that config
        can never validate, and a silent skip would read as a working
        validation that never runs. The gates keep using the silent
        _valid_validation_items filter and stay exception-free."""
        val_config = self.train_config.validation_config
        if val_config is None or not val_config.validation_items:
            return False
        if not self._valid_validation_items():
            raise ValueError(
                f"validation_config has {len(val_config.validation_items)} "
                "items and none of the image paths exist: "
                f"{[i.image_path for i in val_config.validation_items]}"
            )
        return True

    def _validation_item_keys(self):
        """Metric-key suffix per valid validation item, in item order:
        item{index} or item{index}_{sanitized label}."""
        keys = []
        for idx, item in enumerate(self._valid_validation_items()):
            label = sanitize_metric_label(getattr(item, 'label', '') or '')
            keys.append(f"item{idx}" if not label else f"item{idx}_{label}")
        return keys

    def _validation_prompts(self):
        """Prompts for the valid validation items, in item order -- the embed
        cache digest covers the injected form. Concept items get the trigger
        injection; neutral items use their caption verbatim."""
        prompts = []
        for item in self._valid_validation_items():
            prompt = item.prompt
            if (self.trigger_word is not None and getattr(item, 'kind', 'concept') == 'concept'):
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt,
                    trigger=self.trigger_word,
                    add_if_not_present=False,
                )
            prompts.append(prompt)
        return prompts

    def _validation_latent_cache_info(self):
        """(path, meta, items) for the validation latent cache file, or None
        when validation is not configured with valid images. Pure config,
        stat and image headers -- no vae, safe to call from the gates. The
        meta keys the cache on image contents, bucket dims, vae identity and
        the seed constants; a model without a vae_id skips validation loudly
        (non-registry models are out of scope)."""
        items = self._valid_validation_items()
        if not items or self.sd is None:
            return None
        vae_id = getattr(self.sd, 'vae_id', None)
        if vae_id is None:
            print_acc(
                f"{type(self.sd).__name__} declares no vae_id: validation "
                "latent caching is keyed to the vae through the registry -- "
                "skipping validation"
            )
            return None
        val_config = self.train_config.validation_config
        resolution = val_config.resolution
        divisibility = self.sd.get_bucket_divisibility()
        meta_items = []
        for item in items:
            img = Image.open(item.image_path)
            img = ImageOps.exif_transpose(img).convert('RGB')
            bucket = get_bucket_for_image_size(
                img.width, img.height,
                resolution=resolution,
                divisibility=divisibility,
            )
            meta_items.append({
                'sig': get_quick_signature_string(item.image_path),
                'w': bucket['width'],
                'h': bucket['height'],
            })
        meta = {
            'items': meta_items,
            'vae_id': vae_id,
            'encode_seed': 42,
            'noise_seed_base': 42,
        }
        vae_hash = hashlib.md5(str(vae_id).encode()).hexdigest()[:12]
        digest = hashlib.md5(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
        cache_dir = os.path.join(self.training_folder, '.validation_cache', vae_hash)
        return os.path.join(cache_dir, f'latents_{digest}.safetensors'), meta, items

    def _validation_latents_pending(self):
        """True when validation is configured and its latent cache file is
        missing or stale (the vae gate's validation question)."""
        info = self._validation_latent_cache_info()
        if info is None:
            return False
        path, _, _ = info
        return not os.path.exists(path)

    def _validation_embed_cache_path(self, idx, prompt):
        """Shared prompt-embed-cache namespace, kind validation_pos_{idx} --
        same scheme as the fixed embeds (model identity + space version in
        the directory, prompt in the digest)."""
        model_id = f"{self.sd.arch}|{self.sd.model_config.name_or_path}"
        space_version = getattr(self.sd, 'text_embedding_space_version', 0)
        digest = hashlib.md5(
            f"validation_pos_{idx}|{model_id}|{space_version}|{prompt}|".encode()
        ).hexdigest()[:16]
        shared_dir = os.path.join(
            self.training_folder,
            '.prompt_embed_cache',
            hashlib.md5(f"{model_id}|{space_version}".encode()).hexdigest()[:12],
        )
        return os.path.join(shared_dir, f"validation_pos_{idx}_{digest}.safetensors")

    def _validation_embeds_pending(self):
        """True when validation is configured and any prompt embed cache file
        is missing (the TE gate's validation question)."""
        items = self._valid_validation_items()
        if not items or self.sd is None:
            return False
        for idx, prompt in enumerate(self._validation_prompts()):
            cache_path = self._validation_embed_cache_path(idx, prompt)
            if not os.path.exists(cache_path) or not self.sd.embed_file_valid(cache_path):
                return True
        return False

    def setup_validation_latents(self):
        # phase 1 half of validation prep: images -> latents + fixed noise,
        # cached to disk like every other latent (keyed on image contents,
        # bucket dims, vae identity and the seed constants). Runs while phase
        # 1 holds the vae; a warm run loads the file and never touches it.
        self._validation_items = None
        if not self.accelerator.is_main_process:
            return
        if not self._validation_items_configured():
            return
        info = self._validation_latent_cache_info()
        if info is None:
            return
        path, meta, validation_items = info
        self._validation_items = validation_items
        val_config = self.train_config.validation_config
        skipped_count = len(val_config.validation_items) - len(validation_items)
        if skipped_count:
            print_acc(f"Skipping {skipped_count} validation items with missing images")

        if os.path.exists(path):
            state_dict = load_file(path, device='cpu')
            latent_list = [state_dict[f'latent_{i}'] for i in range(len(validation_items))]
            noise_list = [state_dict[f'noise_{i}'] for i in range(len(validation_items))]
            self._validation_cache = {'latents': latent_list, 'noise': noise_list, 'embeds': None}
            print_acc(f"Loading validation latents from cache ({len(validation_items)} images)")
            return

        print_acc(f"Caching validation latents for {len(validation_items)} images")
        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        resolution = val_config.resolution

        divisibility = self.sd.get_bucket_divisibility()

        image_list = []
        for item in validation_items:
            img = Image.open(item.image_path)
            img = ImageOps.exif_transpose(img).convert('RGB')
            # deterministic resize that keeps the aspect ratio, matches the pixel budget
            # of the resolution and the bucket divisibility of the model
            bucket = get_bucket_for_image_size(
                img.width, img.height,
                resolution=resolution,
                divisibility=divisibility,
            )
            img = img.resize((bucket['width'], bucket['height']), Image.BICUBIC)
            tensor = transforms.ToTensor()(img) * 2.0 - 1.0
            image_list.append(tensor)

        fork_devices = [device] if device.type == 'cuda' else []
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            # seed so the vae latent dist sampling is always identical
            torch.manual_seed(42)
            orig_vae_device = self.sd.vae.device
            # images can have different aspect ratios so they are encoded one at a time
            latent_list = [
                self.sd.encode_images([image], device=device, dtype=dtype).to('cpu', dtype=torch.float32)
                for image in image_list
            ]
            self.sd.vae.to(orig_vae_device)

            # fixed noise per image, seeds start at 42 and increment for each image
            noise_list = []
            for i, latent in enumerate(latent_list):
                generator = torch.Generator(device='cpu').manual_seed(42 + i)
                noise_list.append(
                    torch.randn(latent.shape, generator=generator, dtype=torch.float32)
                )

        state_dict = {}
        for i, (latent, noise) in enumerate(zip(latent_list, noise_list)):
            state_dict[f'latent_{i}'] = latent
            state_dict[f'noise_{i}'] = noise
        state_dict['meta_json'] = torch.frombuffer(
            bytearray(json.dumps(meta, sort_keys=True).encode('utf-8')), dtype=torch.uint8
        )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file(state_dict, path, metadata={"format": "pt"})
        self._validation_cache = {
            'latents': latent_list,
            'noise': noise_list,
            'embeds': None,
        }
        flush()

    def setup_validation_embeds(self):
        # phase 2 half of validation prep: prompts -> embeds, cached in the
        # shared prompt-embed-cache namespace like every other embedding.
        # Runs while phase 2 holds the text encoder; a warm run loads the
        # files and never touches it.
        if getattr(self, '_validation_items', None) is None:
            return
        if not self.accelerator.is_main_process:
            return
        if not getattr(self.sd, 'has_text_encoder', True):
            raise ValueError(
                f"{type(self.sd).__name__} declares no text encoder: "
                "prompt-embed validation does not exist for encoderless "
                "archs. Remove validation_config from this run"
            )
        device = self.device_torch
        prompt_list = self._validation_prompts()

        embeds_list = [None] * len(prompt_list)
        to_encode = []
        for idx, prompt in enumerate(prompt_list):
            cache_path = self._validation_embed_cache_path(idx, prompt)
            if os.path.exists(cache_path) and self.sd.embed_file_valid(cache_path):
                embeds_list[idx] = PromptEmbeds.load(cache_path)
            else:
                to_encode.append((idx, prompt, cache_path))

        if not to_encode:
            print_acc(f"Loading validation prompt embeddings from cache ({len(prompt_list)} images)")
            self._validation_cache['embeds'] = embeds_list
            return

        print_acc(f"Caching validation prompt embeddings for {len(to_encode)} images")
        fork_devices = [device] if device.type == 'cuda' else []
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            # encode the prompts one at a time so they can be reassembled per sigma later
            te = self.sd.text_encoder
            te_list = te if isinstance(te, list) else ([te] if te is not None else [])
            orig_te_devices = [next(t.parameters()).device for t in te_list]
            self.sd.text_encoder_to(device)
            for idx, prompt, cache_path in to_encode:
                embeds = self.sd.encode_prompt([prompt]).to('cpu', dtype=torch.float32).detach()
                embeds.save(cache_path)
                embeds_list[idx] = embeds
            for t, te_device in zip(te_list, orig_te_devices):
                t.to(te_device)

        self._validation_cache['embeds'] = embeds_list
        flush()

    def _ensure_validation_cache(self):
        """Fill _validation_cache from disk for runs whose config excluded
        the prep phases (phases-subset resumes with warm caches). Disk reads
        only -- a missing cache raises instead of loading a component, since
        component-bound prep belongs to the phase that owns the component."""
        if self._validation_cache is not None:
            return
        if not self.accelerator.is_main_process:
            return
        if not self._validation_items_configured():
            return
        info = self._validation_latent_cache_info()
        if info is None:
            # no vae_id: the loud skip is printed by the info helper
            return
        latent_path, _, items = info
        if not os.path.exists(latent_path):
            raise ValueError(
                "the validation latent cache does not exist and this run "
                "does not include the vae phase: run a prep job with the "
                "vae phase (or a full run) to build it"
            )
        if not getattr(self.sd, 'has_text_encoder', True):
            raise ValueError(
                f"{type(self.sd).__name__} declares no text encoder: "
                "prompt-embed validation does not exist for encoderless "
                "archs. Remove validation_config from this run"
            )
        embeds_list = []
        for idx, prompt in enumerate(self._validation_prompts()):
            cache_path = self._validation_embed_cache_path(idx, prompt)
            if not os.path.exists(cache_path) or not self.sd.embed_file_valid(cache_path):
                raise ValueError(
                    "a validation prompt embeds cache is missing or stale "
                    "and this run does not include the text-encoder phase: "
                    "run a prep job with the text-encoder phase (or a full "
                    f"run) to build it ({cache_path})"
                )
            embeds_list.append(PromptEmbeds.load(cache_path))
        state_dict = load_file(latent_path, device='cpu')
        self._validation_cache = {
            'latents': [state_dict[f'latent_{i}'] for i in range(len(items))],
            'noise': [state_dict[f'noise_{i}'] for i in range(len(items))],
            'embeds': embeds_list,
        }
        print_acc(
            f"Loaded validation caches from disk ({len(items)} items) -- "
            "this run's config excluded the prep phases"
        )

    def _resolve_validation_sigmas(self, val_config, tier: str):
        """Probe grid for a validation tier. Resolution order: the tier's own
        explicit grid (checkpoint block) > the config's sigmas or schedule >
        the arch's default > the shared fallback."""
        ck = getattr(val_config, 'checkpoint_validation', None)
        if tier == 'checkpoint' and ck is not None:
            if ck.sigmas is not None:
                return list(ck.sigmas)
            if ck.schedule is not None:
                return sigmas_from_schedule(ck.schedule, self.sd.noise_scheduler.sigmas)
        if val_config.validation_sigmas is not None:
            return list(val_config.validation_sigmas)
        if getattr(val_config, 'validation_schedule', None) is not None:
            return sigmas_from_schedule(
                val_config.validation_schedule, self.sd.noise_scheduler.sigmas)
        return list(self.sd.validation_sigmas())

    def _log_validation_metrics(self, namespace: str, sigmas, per_sigma_losses,
                                per_sigma_cosines, item_losses, val_loss):
        """Push one namespace's validation metric vector into
        additional_logs. Concept items log under val/, neutral items under
        val/neutral/ -- a neutral item's drift is the bleed signal and must
        not dilute the concept aggregates."""
        fmt = lambda s: f"{s:g}"
        prefix = 'val' if namespace == 'concept' else f'val/{namespace}'
        self.additional_logs[f'{prefix}/loss'] = val_loss
        for i, sigma in enumerate(sigmas):
            self.additional_logs[f'{prefix}/loss_s{fmt(sigma)}'] = per_sigma_losses[i]
            self.additional_logs[f'{prefix}/cos_s{fmt(sigma)}'] = per_sigma_cosines[i]
        for key, item_loss in item_losses:
            self.additional_logs[f'{prefix}/loss_{key}'] = item_loss
        baseline = self._validation_baselines.get(namespace)
        if baseline is not None:
            self.additional_logs[f'{prefix}/loss_delta'] = val_loss - baseline
        else:
            self._validation_baselines[namespace] = val_loss

    def validate(self, tier: str = 'frequent'):
        val_config = self.train_config.validation_config
        if val_config is None:
            return
        self._ensure_validation_cache()
        if self._validation_cache is None:
            return
        if not self.accelerator.is_main_process:
            return
        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        sigmas = self._resolve_validation_sigmas(val_config, tier)
        cache = self._validation_cache

        was_unet_training = self.sd.unet.training
        self.sd.unet.eval()
        # the network is only active inside its context, without this the base model is validated
        network = self.network if self.network is not None else BlankNetwork()
        start_multiplier = network.multiplier
        network.multiplier = 1.0
        with torch.no_grad(), network:
            if self.sd.is_flow_matching:
                timestep_values = [sigma * 1000.0 for sigma in sigmas]
            else:
                num_train_timesteps = self.sd.noise_scheduler.config.num_train_timesteps
                timestep_values = [
                    min(int(round(sigma * num_train_timesteps)), num_train_timesteps - 1)
                    for sigma in sigmas
                ]
            timesteps = torch.tensor(timestep_values, device=device)
            num_sigmas = len(sigmas)

            # one forward per sigma at the item's natural batch size: a
            # sigma-concatenated batch scales every intermediate (and the
            # int8 mm outputs) with the probe count and OOMs the fit tier
            # on video models; this way the peak transient matches a
            # training forward and the probe cost is only time-linear
            item_keys = self._validation_item_keys()
            kinds = [getattr(it, 'kind', 'concept') or 'concept'
                     for it in self._valid_validation_items()]
            accumulators = {
                kind: {'sigma_loss': torch.zeros(num_sigmas, dtype=torch.float64),
                       'sigma_cos': torch.zeros(num_sigmas, dtype=torch.float64),
                       'items': []}
                for kind in set(kinds)
            }
            for idx, (latents_cpu, noise_cpu, embeds_cpu) in enumerate(
                    zip(cache['latents'], cache['noise'], cache['embeds'])):
                latents = latents_cpu.to(device, dtype=dtype)
                noise = noise_cpu.to(device, dtype=dtype)
                embeds = embeds_cpu.clone().to(device, dtype=dtype)

                item_sigma_losses = []
                item_sigma_cosines = []
                for i in range(num_sigmas):
                    ts_i = timesteps[i:i + 1]
                    noisy_latents = self.sd.add_noise(latents, noise, ts_i).detach()

                    noise_pred = self.sd.predict_noise(
                        latents=noisy_latents.to(device, dtype=dtype),
                        conditional_embeddings=embeds,
                        timestep=ts_i,
                        guidance_scale=1.0,
                        guidance_embedding_scale=self.train_config.cfg_scale,
                        bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
                    )

                    if self.sd.is_flow_matching:
                        if hasattr(self.sd, 'get_loss_target'):
                            # the model owns the train-layout conversion of
                            # its latents (the cache holds the shared
                            # canonical form); a bare namespace is enough --
                            # get_loss_target reads batch.latents only
                            target = self.sd.get_loss_target(
                                noise=noise,
                                batch=SimpleNamespace(latents=latents),
                            ).detach()
                        else:
                            target = noise - latents
                    elif self.sd.prediction_type == 'v_prediction':
                        target = self.sd.noise_scheduler.get_velocity(latents, noise, ts_i)
                    else:
                        target = noise

                    pred_f = noise_pred.float()
                    target_f = target.float()
                    item_sigma_losses.append(
                        torch.nn.functional.mse_loss(pred_f, target_f))
                    item_sigma_cosines.append(torch.nn.functional.cosine_similarity(
                        pred_f.reshape(pred_f.shape[0], -1),
                        target_f.reshape(target_f.shape[0], -1), dim=1).mean())
                acc = accumulators[kinds[idx]]
                acc['items'].append((item_keys[idx], torch.stack(item_sigma_losses).mean().item()))
                acc['sigma_loss'] += torch.stack(item_sigma_losses).double().cpu()
                acc['sigma_cos'] += torch.stack(item_sigma_cosines).double().cpu()

            for kind, acc in accumulators.items():
                num_items = len(acc['items'])
                if num_items == 0:
                    continue
                per_sigma_losses = (acc['sigma_loss'] / num_items).tolist()
                per_sigma_cosines = (acc['sigma_cos'] / num_items).tolist()
                val_loss = sum(l for _, l in acc['items']) / num_items
                self._log_validation_metrics(
                    kind, sigmas, per_sigma_losses, per_sigma_cosines,
                    acc['items'], val_loss)

                val_loss = sum(l for _, l in acc['items']) / num_items
                self._log_validation_metrics(
                    kind, sigmas, per_sigma_losses, per_sigma_cosines,
                    acc['items'], val_loss)
        network.multiplier = start_multiplier
        if was_unet_training:
            self.sd.unet.train()
        parts = []
        for kind, acc in accumulators.items():
            num_items = len(acc['items'])
            if num_items == 0:
                continue
            kind_loss = sum(l for _, l in acc['items']) / num_items
            name = 'loss' if kind == 'concept' else f'{kind} loss'
            parts.append(f"{name} {kind_loss:.4f} x {num_items} items")
        print_acc(
            f"validation ({tier} tier, step {self.step_num}): "
            f"{num_sigmas} sigmas -- " + ", ".join(parts)
        )

    def _run_masking_pass(self, all_dataset_objs):
        """One model load per mask model; every dataset requesting that model
        is served in the same pass, then the model is freed before the next
        one loads. Models no dataset requests are never printed or loaded."""
        requests = {}  # mask model -> [datasets]
        for ds in all_dataset_objs:
            for mask_model in ds.mask_model_requests:
                requests.setdefault(mask_model, []).append(ds)
        generator = ControlGenerator(device=self.sd.device, sd=self.sd)
        try:
            for mask_model in MASK_MODEL_PASS_ORDER:
                datasets = requests.get(mask_model, [])
                if not datasets:
                    continue
                print_acc(
                    f"Mask pass: loading '{mask_model}' for "
                    f"{len(datasets)} dataset(s)"
                )
                for ds in datasets:
                    ds.generate_mask_model_files(generator, mask_model)
        finally:
            # frees the mask model and restores anything the pass parked
            generator.cleanup()
        flush()

    def _run_conditioning_generation_pass(self, all_dataset_objs):
        """One model load per conditioning type; every dataset wanting that
        type is served in the same pass."""
        requests = {}  # control type -> [datasets]
        for ds in all_dataset_objs:
            for control_type in ds.dataset_config.control_types:
                requests.setdefault(control_type, []).append(ds)
        generator = ControlGenerator(device=self.sd.device, sd=self.sd)
        try:
            for control_type in CONTROL_PASS_ORDER:
                datasets = requests.get(control_type, [])
                if not datasets:
                    continue
                print_acc(
                    f"Conditioning pass: generating '{control_type}' for "
                    f"{len(datasets)} dataset(s)"
                )
                for ds in datasets:
                    ds.generate_conditioning_files(generator, control_type)
        finally:
            generator.cleanup()
        flush()

    def run(self):
        # torch.autograd.set_detect_anomaly(True)
        # run base process run
        BaseTrainProcess.run(self)
        params = []

        ### HOOK ###
        self.hook_before_model_load()
        model_config_to_load = copy.deepcopy(self.model_config)

        if self.is_fine_tuning or self.train_config.merge_network_on_save:
            # get the latest checkpoint
            # check to see if we have a latest save
            # exclude pretrained_lora_path here so a pretrained lora is not loaded as full model
            # weights. It is loaded as the initial lora later when building the network.
            latest_save_path = self.get_latest_save_path(include_pretrained_lora=False)

            if latest_save_path is not None:
                print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                model_config_to_load.name_or_path = latest_save_path
                self.load_training_state_from_metadata(latest_save_path)

        ModelClass = get_model_class(self.model_config)
        # if the model class has get_train_scheduler static method
        if hasattr(ModelClass, 'get_train_scheduler'):
            sampler = ModelClass.get_train_scheduler()
        else:
            # get the noise scheduler
            arch = 'sd'
            if self.model_config.is_pixart:
                arch = 'pixart'
            if self.model_config.is_flux:
                arch = 'flux'
            if self.model_config.is_lumina2:
                arch = 'lumina2'
            sampler = get_sampler(
                self.train_config.noise_scheduler,
                {
                    "prediction_type": "v_prediction" if self.model_config.is_v_pred else "epsilon",
                },
                arch=arch,
            )

        if self.train_config.train_refiner and self.model_config.refiner_name_or_path is not None and self.network_config is None:
            previous_refiner_save = self.get_latest_save_path(self.job.name + '_refiner')
            if previous_refiner_save is not None:
                model_config_to_load.refiner_name_or_path = previous_refiner_save
                self.load_training_state_from_metadata(previous_refiner_save)

        self.sd = ModelClass(
            # todo handle single gpu and multi gpu here
            # device=self.device,
            device=self.accelerator.device,
            model_config=model_config_to_load,
            dtype=self.train_config.dtype,
            custom_pipeline=self.custom_pipeline,
            noise_scheduler=sampler,
        )
        
        self.hook_after_sd_init_before_load()

        # ============================================================
        # Phased component load.
        #
        # Dataset preparation (latent/text-embedding caching, validation
        # caches) only ever uses the vae and the text encoder. Load those
        # first and run all preparation while each is the only loaded model,
        # then free them and load the (far larger) transformer last. Nothing
        # ever has to shuffle the transformer between cpu and gpu to make
        # room for prep work.
        # ============================================================

        # ### phase 1: vae + dataset latent caching ###

        # ragged batching cannot encode live: the live encode path stacks the
        # batch pixels into one rectangle, which is exactly what ragged avoids.
        # Latent caching is therefore a hard requirement of the mode, not a
        # preference. Fail at the top of phase 1, before any gated component
        # load, instead of at the first training batch (after the full
        # startup, including the VAE load this configuration forces via
        # vae_training_mode='keep'). The setting is never rewritten here: a
        # dataset with caching disabled says so intentionally. The condition
        # mirrors the process gate's definition of cached (see
        # self.is_latents_cached in __init__); the collate-time check in
        # DataLoaderBatchDTO stays as a backstop.
        for ds_list in [self.datasets, self.datasets_reg]:
            if ds_list is None:
                continue
            for ds in ds_list:
                if getattr(ds, 'ragged_batches', False) and not (
                        ds.cache_latents or ds.cache_latents_to_disk):
                    raise ValueError(
                        f"ragged_batches requires latent caching on dataset "
                        f"{ds.folder_path}: set cache_latents_to_disk (or "
                        f"cache_latents), or disable ragged_batches. Live "
                        f"encoding stacks a batch into one rectangle, which "
                        f"ragged batching cannot carry."
                    )

        ### HOOK ###
        self.before_dataset_load()
        if getattr(self.sd, 'require_pixel_tensor_cache', False):
            # model needs pixel tensors at train time even with cached latents;
            # storing them changes the latent cache key (first run re-caches)
            for ds_list in [self.datasets, self.datasets_reg]:
                if ds_list is None:
                    continue
                for ds in ds_list:
                    if not (ds.cache_latents or ds.cache_latents_to_disk):
                        # live-loading datasets already have pixels on the batch
                        continue
                    if not ds.cache_tensors_to_disk:
                        print_acc(
                            f"Model requires cached pixel tensors: forcing "
                            f"cache_tensors_to_disk on dataset {ds.folder_path}"
                        )
                        ds.cache_tensors_to_disk = True

        # build the datasets without triggering their caching: each cache pass
        # is driven explicitly below, once per model while it is loaded
        self._dataset_objs = None
        self._dataset_reg_objs = None
        if self.datasets is not None:
            self._dataset_objs, _ = build_datasets(
                self.datasets, self.train_config.batch_size, self.sd, defer_caching=True)
        if self.datasets_reg is not None:
            self._dataset_reg_objs, _ = build_datasets(
                self.datasets_reg, self.train_config.batch_size, self.sd, defer_caching=True)
        all_dataset_objs = (self._dataset_objs or []) + (self._dataset_reg_objs or [])

        # decide how the vae lives during training. Ranked by necessity, take
        # the highest that applies: unload < reload < keep.
        # require_vae_during_training forces 'keep' only for models WITHOUT
        # the reference-latent cache (their per-step encode is the design).
        # Cache-capable models never keep the vae for training: sidecars are
        # written in phase 1, and an item whose sidecar fails is removed from
        # the dataset -- never a vae residency "just in case".
        _model_wants_train_vae = getattr(self.sd, 'require_vae_during_training', False) and not (
            getattr(self.sd, 'supports_control_latent_cache', False)
        )
        if not self.is_latents_cached:
            # training encodes every batch; the vae must stay loaded
            self.vae_training_mode = 'keep'
        elif _model_wants_train_vae:
            # the model encodes at train time and at least one control is
            # not cacheable (same-folder pairing, aug replay, non-raw)
            self.vae_training_mode = 'keep'
        elif not self.train_config.disable_sampling:
            # only sampling needs it: load on demand per sample round
            self.vae_training_mode = 'reload'
        else:
            self.vae_training_mode = 'unload'
        if (
            getattr(self.sd, 'require_vae_during_training', False)
            and self.vae_training_mode != 'keep'
        ):
            print_acc(
                "Model declares train-time vae encoding, but every control "
                "reference latent is cached in phase 1 - the vae will not "
                "stay resident for training"
            )

        # load the vae only if something in phase 1 can use it: live latent
        # encoding (keep), a latent cache that is not fully populated, control
        # reference latents still to encode, clip vision caching, or
        # validation latents whose cache file is missing/stale. Otherwise the
        # iron rule below frees it.
        vae_load_needed = self.vae_training_mode == 'keep' or any(
            dataset.is_caching_clip_vision_to_disk
            or not dataset.latent_cache_complete()
            or dataset.control_latents_pending()
            for dataset in all_dataset_objs
        ) or self._validation_latents_pending()
        # Paired clause on the TE gate: SDTrainer.needs_text_encoder_load
        # (_validation_embeds_pending). Validation latents are a disk cache
        # like every other: a warm run loads neither component for them.
        _phase1 = 1 in self.train_config.phases

        # ### generated conditioning images (early phase 1) ###
        # conditioning models need no vae and nothing is resident yet, so
        # their passes run before the vae load: one model per type, every
        # dataset wanting it served in that pass, the model freed before the
        # vae arrives. The latent cache below then encodes them like targets.
        _conditioning_incomplete = any(
            ds.is_generating_conditioning and not ds.conditioning_generation_complete()
            for ds in all_dataset_objs
        )
        if _conditioning_incomplete and not _phase1:
            if 3 in self.train_config.phases:
                raise ValueError(
                    "phases excludes 1 but generated conditioning images are "
                    "still missing: include phase 1 or generate them first"
                )
        elif _phase1 and any(
            ds.is_generating_conditioning for ds in all_dataset_objs
        ):
            self._run_conditioning_generation_pass(all_dataset_objs)

        if not _phase1:
            # a skipped phase may not be one phase 3 still consumes. same
            # simple question as the gate itself: are latents needed and not
            # yet present? vae_load_needed is the fork's own predicate, so a
            # model/dataset that needs no latents passes through untouched.
            if 3 in self.train_config.phases and vae_load_needed:
                raise ValueError(
                    "phases excludes 1 but its work is still needed: the vae "
                    "gate requires a load (uncached latents, clip-vision "
                    "caching, validation latents, or vae_training_mode='keep' "
                    "for live/training-time encoding). Include phase 1 or "
                    "complete the latent caches."
                )
            if 3 in self.train_config.phases and any(
                ds.token_strip_pending() for ds in all_dataset_objs
            ):
                raise ValueError(
                    "phases excludes 1 but the stripped-token cache is "
                    "missing: include phase 1 or build the stripped-token "
                    "cache first"
                )
            print_acc(
                "phase 1 not selected - skipping vae load and latent caching"
            )
        elif vae_load_needed:
            self.sd.load_vae()
        else:
            print_acc("Skipping VAE load - every latent is cached to disk")
        flush()

        if _phase1:
            for dataset in all_dataset_objs:
                if dataset.is_caching_latents:
                    dataset.cache_latents_all_latents()
                    # reference latents ride the same vae residency window
                    dataset.cache_control_reference_latents()
                if dataset.is_caching_clip_vision_to_disk:
                    dataset.cache_clip_vision_to_disk()
            self.setup_validation_latents()
        flush()
        # IRON RULE: at the phase 1 -> 2 boundary the vae must never be left
        # resident unless vae_training_mode is 'keep' (live per-batch latent
        # encoding or model-declared train-time encoding, e.g. edit refs).
        # Anything after this line that needs the vae loads it itself and
        # frees it again: sampling rounds (sample()). All validation work
        # that wants the vae happens before this line, in phase 1.
        # Do not "helpfully" keep it alive across the boundary - that was the
        # bug where a ~6GB video vae sat idle through the entire text encoder
        # phase after its only job (caching) was already done.
        if self.vae_training_mode != 'keep' and self.sd.vae is not None:
            if self.vae_training_mode == 'reload':
                print_acc("VAE unloaded - it will reload for each sample round")
            else:
                print_acc("VAE unloaded for the rest of training")
            self.sd.vae = None
        flush()

        # ### phase 1 audio sidecar pass (models with a second vae identity) ###
        # runs after the video vae frees so the two encoders are never
        # co-resident: the video vae is gone before the audio vae arrives.
        # Models that declare no audio_vae_id never load, never print, and
        # never run a pass here. The entry's loader prints its own "Loading"
        # line; the skip line mirrors the video gate's.
        _audio_model = getattr(self.sd, 'audio_vae_id', None) is not None
        _audio_expected_any = _audio_model and any(
            dataset.is_caching_latents and dataset.dataset_config.do_audio
            for dataset in all_dataset_objs
        )
        _audio_pending = _audio_expected_any and any(
            dataset.audio_latents_pending() for dataset in all_dataset_objs
        )
        if _audio_pending and not _phase1:
            if 3 in self.train_config.phases:
                raise ValueError(
                    "phases excludes 1 but clip audio sidecars are still "
                    "missing: include phase 1 or complete the audio caches"
                )
        elif _audio_pending:
            self.sd.load_audio_vae()
            try:
                for dataset in all_dataset_objs:
                    if dataset.is_caching_latents:
                        dataset.cache_audio_latents_all()
            finally:
                self.sd.release_audio_vae()
            print_acc("Audio VAE unloaded for the rest of training")
        elif _phase1 and _audio_expected_any:
            print_acc(
                "Skipping Audio VAE load - every audio latent is cached to disk"
            )
        flush()

        # ### masking sub-phase (phase 1) ###
        # mask models run one at a time, after the iron rule: in the common
        # cached case nothing is resident, so the mask model loads alone and
        # every dataset requesting it is served in the same pass. In 'keep'
        # mode the vae is still resident; the generator parks it on cpu via
        # the device-state machinery for the duration (reason printed) and
        # restores it after.
        _masking_incomplete = any(
            any(ds.mask_model_requests.values()) and not ds.mask_generation_complete()
            for ds in all_dataset_objs
        )
        if _masking_incomplete and not _phase1:
            if 3 in self.train_config.phases:
                raise ValueError(
                    "phases excludes 1 but generated masks are still "
                    "missing: include phase 1 or generate the masks first"
                )
        elif _phase1 and any(
            any(ds.mask_model_requests.values()) for ds in all_dataset_objs
        ):
            self._run_masking_pass(all_dataset_objs)

        if _phase1:
            for dataset in all_dataset_objs:
                if dataset.token_strip_pending():
                    dataset.cache_stripped_token_latents()

        if (
            2 not in self.train_config.phases
            and 3 not in self.train_config.phases
        ):
            print_acc(
                f"phases={self.train_config.phases} complete: latent caches "
                "built; stopping here (phases 2 and 3 not selected)"
            )
            return

        # ### phase 2: text encoder + embedding caching ###
        _phase2 = 2 in self.train_config.phases
        _needs_te = self.needs_text_encoder_load()
        if not _phase2:
            # same simple question as the TE gate: is the text encoder (or an
            # uncached embedding) still needed by what is selected?
            # needs_text_encoder_load() is the fork's own predicate.
            if 3 in self.train_config.phases and _needs_te:
                raise ValueError(
                    "phases excludes 2 but its work is still needed: the text "
                    "encoder gate requires a load (uncached embeddings, text "
                    "encoder training, embedding training, validation items, "
                    "or live text encoding). Include phase 2 or complete the "
                    "text embedding caches."
                )
            print_acc(
                "phase 2 not selected - skipping text encoder load and "
                "embedding caches"
            )
        elif _needs_te:
            self.sd.load_text_encoder()
        else:
            print_acc("Skipping text encoder load - every embedding is cached")

        if _phase2:
            for dataset in all_dataset_objs:
                if dataset.is_caching_text_embeddings:
                    if not getattr(self.sd, 'has_text_encoder', True):
                        # same refusal as cache_pre_train_text_embeddings
                        # below, raised before the dataset pass crashes
                        # inside encode_prompt on an arch with no prompt
                        # embeddings to cache
                        raise ValueError(
                            f"{type(self.sd).__name__} declares no text "
                            "encoder: cache_text_embeddings has nothing to "
                            "encode. This arch's embeddings are produced by "
                            "the phase-1 latent cache; remove the flag from "
                            "the dataset config."
                        )
                    dataset.cache_text_embeddings()

            # validation prompt embeds (the latents half ran in phase 1)
            self.setup_validation_embeds()


        # embedding training: construct the embedding now, before anything
        # encodes text. The constructor adds its tokens to the tokenizer and
        # resizes the (resident) text encoder, so prompts cached below are
        # encoded with the trained tokens present. Resuming saved vectors also
        # happens here while the text encoder is resident; the step count and
        # optimizer params are picked up in the optimizer setup below.
        if self.embed_config is not None:
            self.embedding = Embedding(
                sd=self.sd,
                embed_config=self.embed_config
            )
            latest_save_path = self.get_latest_save_path(self.embed_config.trigger)
            # load last saved weights
            if latest_save_path is not None:
                self.embedding.load_embedding_from_file(latest_save_path, self.device_torch)

        # fixed prompts the training loop needs (unconditional/blank/trigger,
        # sample prompts). The SD trainer implementation also frees the text
        # encoder here when its embeddings are cached.
        self.cache_pre_train_text_embeddings()

        if self.vae_training_mode in ('unload', 'reload') and self.sd.vae is not None:
            # every dataset encoded from cache. For 'reload' the vae is loaded
            # again around each sample round (note: load_vae re-reads from
            # disk, so reload costs a few seconds per sample round).
            if self.vae_training_mode == 'reload':
                print_acc("VAE unloaded - it will reload for each sample round")
            else:
                print_acc("VAE unloaded for the rest of training")
            self.sd.vae = None
        flush()

        # the embedding phase is over: models that lazily loaded components
        # just to convert embeds (e.g. text projection layers) free them at
        # this boundary; BaseModel is a no-op.
        self.sd.release_encode_phase_components()

        if 3 not in self.train_config.phases:
            print_acc(
                f"phases={self.train_config.phases} complete: caches built; "
                "stopping here (phase 3 not selected, transformer never "
                "loaded)"
            )
            return

        # ### phase 3: transformer ###
        self.sd.load_transformer()

        self.sd.add_after_sample_image_hook(self.sample_step_hook)

        dtype = get_torch_dtype(self.train_config.dtype)

        # components are loaded; grab references for the setup below
        unet = self.sd.unet
        vae = self.sd.vae
        tokenizer = self.sd.tokenizer
        text_encoder = self.sd.text_encoder
        noise_scheduler = self.sd.noise_scheduler
        optimizer = self.optimizer  # None for sampling-only runs (steps: 0)

        if self.train_config.xformers:
            if vae is not None:
                vae.enable_xformers_memory_efficient_attention()
            unet.enable_xformers_memory_efficient_attention()
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    # if it has it
                    if hasattr(te, 'enable_xformers_memory_efficient_attention'):
                        te.enable_xformers_memory_efficient_attention()
        
        if self.train_config.attention_backend != 'native':
            if hasattr(vae, 'set_attention_backend'):
                vae.set_attention_backend(self.train_config.attention_backend)
            if hasattr(unet, 'set_attention_backend'):
                unet.set_attention_backend(self.train_config.attention_backend)
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'set_attention_backend'):
                        te.set_attention_backend(self.train_config.attention_backend)
            else:
                if hasattr(text_encoder, 'set_attention_backend'):
                    text_encoder.set_attention_backend(self.train_config.attention_backend)
        if self.train_config.sdp:
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        
        # # check if we have sage and is flux
        # if self.sd.is_flux:
        #     # try_to_activate_sage_attn()
        #     try:
        #         from sageattention import sageattn
        #         from toolkit.models.flux_sage_attn import FluxSageAttnProcessor2_0
        #         model: FluxTransformer2DModel = self.sd.unet
        #         # enable sage attention on each block
        #         for block in model.transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)
        #         for block in model.single_transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)
                    
        #     except ImportError:
        #         print_acc("sage attention is not installed. Using SDP instead")

        if self.train_config.gradient_checkpointing:
            # if has method enable_gradient_checkpointing
            if hasattr(unet, 'enable_gradient_checkpointing'):
                unet.enable_gradient_checkpointing()
            elif hasattr(unet, 'gradient_checkpointing'):
                unet.gradient_checkpointing = True
            else:
                print("Gradient checkpointing not supported on this model")
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'enable_gradient_checkpointing'):
                        te.enable_gradient_checkpointing()
                    if hasattr(te, "gradient_checkpointing_enable"):
                        te.gradient_checkpointing_enable()
            else:
                if hasattr(text_encoder, 'enable_gradient_checkpointing'):
                    text_encoder.enable_gradient_checkpointing()
                if hasattr(text_encoder, "gradient_checkpointing_enable"):
                    text_encoder.gradient_checkpointing_enable()

        if self.sd.refiner_unet is not None:
            self.sd.refiner_unet.to(self.device_torch, dtype=dtype)
            self.sd.refiner_unet.requires_grad_(False)
            self.sd.refiner_unet.eval()
            if self.train_config.xformers:
                self.sd.refiner_unet.enable_xformers_memory_efficient_attention()
            if self.train_config.gradient_checkpointing:
                self.sd.refiner_unet.enable_gradient_checkpointing()

        if isinstance(text_encoder, list):
            for te in text_encoder:
                te.requires_grad_(False)
                te.eval()
        elif text_encoder is not None:
            text_encoder.requires_grad_(False)
            text_encoder.eval()
        unet.to(self.device_torch, dtype=dtype)
        unet.requires_grad_(False)
        unet.eval()
        if vae is not None:
            vae = vae.to(torch.device('cpu'), dtype=dtype)
            vae.requires_grad_(False)
            vae.eval()
        if self.train_config.learnable_snr_gos:
            self.snr_gos = LearnableSNRGamma(
                self.sd.noise_scheduler, device=self.device_torch
            )
            # check to see if previous settings exist
            path_to_load = os.path.join(self.save_root, 'learnable_snr.json')
            if os.path.exists(path_to_load):
                with open(path_to_load, 'r') as f:
                    json_data = json.load(f)
                    if 'offset' in json_data:
                        # legacy
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset'], device=self.device_torch)
                    else:
                        self.snr_gos.offset_1.data = torch.tensor(json_data['offset_1'], device=self.device_torch)
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset_2'], device=self.device_torch)
                    self.snr_gos.scale.data = torch.tensor(json_data['scale'], device=self.device_torch)
                    self.snr_gos.gamma.data = torch.tensor(json_data['gamma'], device=self.device_torch)

        self.hook_after_model_load()
        flush()
        if not self.is_fine_tuning:
            if self.network_config is not None:
                # TODO should we completely switch to LycorisSpecialNetwork?
                network_kwargs = self.network_config.network_kwargs
                is_lycoris = False
                is_lorm = self.network_config.type.lower() == 'lorm'
                # default to LoCON if there are any conv layers or if it is named
                NetworkClass = LoRASpecialNetwork
                if self.network_config.type.lower() == 'locon' or self.network_config.type.lower() == 'lycoris':
                    NetworkClass = LycorisSpecialNetwork
                    is_lycoris = True

                if is_lorm:
                    network_kwargs['ignore_if_contains'] = lorm_ignore_if_contains
                    network_kwargs['parameter_threshold'] = lorm_parameter_threshold
                    network_kwargs['target_lin_modules'] = LORM_TARGET_REPLACE_MODULE

                # if is_lycoris:
                #     preset = PRESET['full']
                # NetworkClass.apply_preset(preset)
                
                if hasattr(self.sd, 'target_lora_modules'):
                    network_kwargs['target_lin_modules'] = self.sd.target_lora_modules

                self.network = NetworkClass(
                    text_encoder=text_encoder,
                    unet=self.sd.get_model_to_train(),
                    lora_dim=self.network_config.linear,
                    multiplier=1.0,
                    alpha=self.network_config.linear_alpha,
                    train_unet=self.train_config.train_unet,
                    train_text_encoder=self.train_config.train_text_encoder,
                    conv_lora_dim=self.network_config.conv,
                    conv_alpha=self.network_config.conv_alpha,
                    is_sdxl=self.model_config.is_xl or self.model_config.is_ssd,
                    is_v2=self.model_config.is_v2,
                    is_v3=self.model_config.is_v3,
                    is_pixart=self.model_config.is_pixart,
                    is_auraflow=self.model_config.is_auraflow,
                    is_flux=self.model_config.is_flux,
                    is_lumina2=self.model_config.is_lumina2,
                    is_ssd=self.model_config.is_ssd,
                    is_vega=self.model_config.is_vega,
                    dropout=self.network_config.dropout,
                    use_text_encoder_1=self.model_config.use_text_encoder_1,
                    use_text_encoder_2=self.model_config.use_text_encoder_2,
                    use_bias=is_lorm,
                    is_lorm=is_lorm,
                    network_config=self.network_config,
                    network_type=self.network_config.type,
                    transformer_only=self.network_config.transformer_only,
                    is_transformer=self.sd.is_transformer,
                    base_model=self.sd,
                    **network_kwargs
                )


                # Train the adapter network at the train dtype (bf16 on
                # Blackwell): fp32 masters cost per-module upcast/downcast
                # kernels every step for no information gain on bf16/int8
                # bases. Optimizer precision for bf16 params is handled by
                # the optimizers (e.g. automagic2 stochastic rounding).
                # A model class may opt back into fp32 adapter masters
                # (aitk_fp32_lora_masters) for exact upstream parity; the
                # fp32 params also restore the fp32 LoRA GEMMs and the
                # fp32 runtime scale (the input cast and the scale buffer
                # both follow the parameter dtype).
                network_dtype = (
                    torch.float32
                    if getattr(self.sd, "aitk_fp32_lora_masters", False)
                    else dtype
                )
                if network_dtype != dtype:
                    print_acc(
                        f" - {self.sd.__class__.__name__}: LoRA masters at "
                        "fp32 (aitk_fp32_lora_masters)"
                    )
                self.network.force_to(self.device_torch, dtype=network_dtype)
                # give network to sd so it can use it
                self.sd.network = self.network
                self.network._update_torch_multiplier()

                self.network.apply_to(
                    text_encoder,
                    unet,
                    self.train_config.train_text_encoder,
                    self.train_config.train_unet
                )

                # we cannot merge in if quantized or offloading. note: torchao quantized weights can
                # still be force merged at save time for the merge-and-reset method (see save logic),
                # but we keep can_merge_in False here so sampling never merges in/out.
                # models loaded from pre-quantized checkpoints (e.g. comfy convrot/nvfp4
                # imports) never set model_config.quantize, so detect their layers too
                model_is_prequantized = any(
                    getattr(m, 'is_ostris_quantized', False) for m in unet.modules()
                ) if unet is not None else False
                if self.model_config.quantize or self.model_config.layer_offloading or model_is_prequantized:
                    # todo find a way around this
                    self.network.can_merge_in = False

                if is_lorm:
                    self.network.is_lorm = True
                    # make sure it is on the right device
                    self.sd.unet.to(self.sd.device, dtype=dtype)
                    original_unet_param_count = count_parameters(self.sd.unet)
                    self.network.setup_lorm()
                    new_unet_param_count = original_unet_param_count - self.network.calculate_lorem_parameter_reduction()

                    print_lorm_extract_details(
                        start_num_params=original_unet_param_count,
                        end_num_params=new_unet_param_count,
                        num_replaced=len(self.network.get_all_modules()),
                    )

                self.network.prepare_grad_etc(text_encoder, unet)
                flush()

                # LyCORIS doesnt have default_lr
                config = {
                    'text_encoder_lr': self.train_config.lr,
                    'unet_lr': self.train_config.lr,
                }
                sig = inspect.signature(self.network.prepare_optimizer_params)
                if 'default_lr' in sig.parameters:
                    config['default_lr'] = self.train_config.lr
                if 'learning_rate' in sig.parameters:
                    config['learning_rate'] = self.train_config.lr
                params_net = self.network.prepare_optimizer_params(
                    **config
                )

                params += params_net

                if self.train_config.gradient_checkpointing:
                    self.network.enable_gradient_checkpointing()

                lora_name = self.name
                # need to adapt name so they are not mixed up
                if self.named_lora:
                    lora_name = f"{lora_name}_LoRA"

                latest_save_path = self.get_latest_save_path(lora_name)
                extra_weights = None
                if latest_save_path is not None and not self.train_config.merge_network_on_save:
                    print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                    print_acc(f"Loading from {latest_save_path}")
                    extra_weights = self.load_weights(latest_save_path)
                    self.network.multiplier = 1.0
                elif self.train_config.merge_network_on_save and self.network_config.pretrained_lora_path is not None:
                    # with merge_network_on_save, saved checkpoints are full models that get loaded as the
                    # base model. Only load the pretrained lora as the initial lora when we are not resuming
                    # from a saved checkpoint (otherwise it is already merged into the loaded model).
                    resume_save_path = self.get_latest_save_path(include_pretrained_lora=False)
                    if resume_save_path is None and os.path.exists(self.network_config.pretrained_lora_path):
                        print_acc(f"Loading initial lora from pretrained lora path: {self.network_config.pretrained_lora_path}")
                        extra_weights = self.load_weights(self.network_config.pretrained_lora_path)
                        self.network.multiplier = 1.0
                
                if self.network_config.layer_offloading:
                    MemoryManager.attach(
                        self.network,
                        self.device_torch
                    )

            if self.embed_config is not None:
                # we are doing embedding training as well. The embedding was
                # constructed and its saved weights loaded during the text
                # encoder phase (its tokens must exist before prompts are
                # encoded); pick up the resumed step and optimizer params here.
                if self.embedding.step > 1:
                    self.step_num = self.embedding.step
                    self.start_step = self.step_num

                params.append({
                    'params': list(self.embedding.get_trainable_params()),
                    'lr': self.train_config.embedding_lr
                })

                flush()
            
            if self.decorator_config is not None:
                self.decorator = Decorator(
                    num_tokens=self.decorator_config.num_tokens,
                    token_size=4096 # t5xxl hidden size for flux
                )
                latest_save_path = self.get_latest_save_path()
                # load last saved weights
                if latest_save_path is not None:
                    state_dict = load_file(latest_save_path)
                    self.decorator.load_state_dict(state_dict)
                    self.load_training_state_from_metadata(latest_save_path)
                    
                params.append({
                    'params': list(self.decorator.parameters()),
                    'lr': self.train_config.lr
                })
                
                # give it to the sd network
                self.sd.decorator = self.decorator
                self.decorator.to(self.device_torch, dtype=torch.float32)
                self.decorator.train()

                flush()

            if self.adapter_config is not None:
                self.setup_adapter()
                if self.adapter_config.train:

                    if isinstance(self.adapter, IPAdapter):
                        # we have custom LR groups for IPAdapter
                        adapter_param_groups = self.adapter.get_parameter_groups(self.train_config.adapter_lr)
                        for group in adapter_param_groups:
                            params.append(group)
                    else:
                        # set trainable params
                        params.append({
                            'params': list(self.adapter.parameters()),
                            'lr': self.train_config.adapter_lr
                        })

                if self.train_config.gradient_checkpointing:
                    self.adapter.enable_gradient_checkpointing()
                flush()

            params = self.load_additional_training_modules(params)

        else:  # no network, embedding or adapter
            # set the device state preset before getting params
            self.sd.set_device_state(self.get_params_device_state_preset)

            # params = self.get_params()
            if len(params) == 0:
                # will only return savable weights and ones with grad
                params = self.sd.prepare_optimizer_params(
                    unet=self.train_config.train_unet,
                    text_encoder=self.train_config.train_text_encoder,
                    text_encoder_lr=self.train_config.lr,
                    unet_lr=self.train_config.lr,
                    default_lr=self.train_config.lr,
                    refiner=self.train_config.train_refiner and self.sd.refiner_unet is not None,
                    refiner_lr=self.train_config.refiner_lr,
                )
            # we may be using it for prompt injections
            if self.adapter_config is not None and self.adapter is None:
                self.setup_adapter()
        flush()

        ### HOOK ###
        params = self.hook_add_extra_train_params(params)
        self.params = params
        # self.params = []

        # for param in params:
        #     if isinstance(param, dict):
        #         self.params += param['params']
        #     else:
        #         self.params.append(param)

        if self.train_config.start_step is not None:
            self.step_num = self.train_config.start_step
            self.start_step = self.step_num

        optimizer_type = self.train_config.optimizer.lower()
        
        # esure params require grad
        self.ensure_params_requires_grad(force=True)
        if self.train_config.steps == 0:
            # sampling-only run: nothing trains, so no optimizer/scheduler
            # exists; the pre-loop and loop code paths guard on it
            self.optimizer = None
        elif not self.params:
            raise ValueError(
                "No trainable parameters but train.steps is "
                f"{self.train_config.steps}: nothing would train. Set steps: 0 "
                "for a sampling-only run, or enable a trainable network."
            )
        else:
            optimizer = get_optimizer(self.params, optimizer_type, learning_rate=self.train_config.lr,
                                      optimizer_params=self.train_config.optimizer_params)
            self.optimizer = optimizer
        
        # set it to do paramiter swapping
        if self.train_config.do_paramiter_swapping:
            # only works for adafactor, but it should have thrown an error prior to this otherwise
            self.optimizer.enable_paramiter_swapping(self.train_config.paramiter_swapping_factor)

        # check if it exists
        optimizer_state_filename = f'optimizer.pt'
        optimizer_state_file_path = os.path.join(self.save_root, optimizer_state_filename)

        # full fine-tune: the checkpoint set loaded above is identified by
        # self.step_num (metadata step == filename step). Prefer the
        # optimizer state written WITH that save; a step set rolled back
        # past retention warns loudly rather than mixing moments silently.
        step_tag = f"_{str(self.step_num).zfill(9)}"
        if self.is_fine_tuning:
            optimizer_step_path = os.path.join(
                self.save_root, f"{self.job.name}{step_tag}_optimizer.pt")
            if os.path.exists(optimizer_step_path):
                print_acc(f"Using step-matched optimizer state for step "
                          f"{self.step_num}: {optimizer_step_path}")
                optimizer_state_file_path = optimizer_step_path
            elif (os.path.exists(optimizer_state_file_path)
                    and glob.glob(os.path.join(
                        self.save_root,
                        f"{self.job.name}_*_*_optimizer.pt"))):
                print_acc(f"[resume] WARNING: no optimizer state retained for "
                          f"step {self.step_num} (rolled back past retention?); "
                          "loading fixed optimizer.pt from the newest save -- "
                          "moments may not match this checkpoint")

        if os.path.exists(optimizer_state_file_path):
            # try to load
            # previous param groups
            # previous_params = copy.deepcopy(optimizer.param_groups)
            previous_lrs = []
            for group in optimizer.param_groups:
                previous_lrs.append(group['lr'])

            load_optimizer = True
            if self.network is not None:
                if self.network.did_change_weights:
                    # do not load optimizer if the network changed, it will result in
                    # a double state that will oom.
                    load_optimizer = False

            if load_optimizer:
                try:
                    print_acc(f"Loading optimizer state from {optimizer_state_file_path}")
                    optimizer_state_dict = torch.load(optimizer_state_file_path, weights_only=True)
                    optimizer.load_state_dict(optimizer_state_dict)
                    del optimizer_state_dict
                    flush()
                except Exception as e:
                    print_acc(f"Failed to load optimizer state from {optimizer_state_file_path}")
                    print_acc(e)

            # update the optimizer LR from the params
            print_acc(f"Updating optimizer LR from params")
            if len(previous_lrs) > 0:
                for i, group in enumerate(optimizer.param_groups):
                    group['lr'] = previous_lrs[i]
                    group['initial_lr'] = previous_lrs[i]

            # Update the learning rates if they changed
            # optimizer.param_groups = previous_params

        # set up the ema now that the optimizer (and its params) are ready
        self.setup_ema()

        # Full fine-tune resume: restore LIVE model weights, then the EMA
        # shadow + counters. The exported safetensors intentionally carries
        # EMA values, so loading it (above) is NOT a live resume. Order:
        # optimizer state -> model weights -> EMA. The checkpoint set that
        # was loaded is identified by self.step_num (metadata step ==
        # filename step), so the step-tagged aux must come first and its
        # stamped payload step must agree; anything else aborts loudly --
        # restoring a state that does not describe this run is corruption
        # dressed as a resume.
        candidates = []
        if self.is_fine_tuning:
            candidates.append(os.path.join(
                self.save_root,
                f"{self.job.name}{step_tag}_ema_resume.pt"))
        candidates.append(
            os.path.join(self.save_root, 'ema_resume_state.pt'))
        ema_resume_path = next(
            (c for c in candidates if os.path.exists(c)), None)
        if ema_resume_path is not None:
            if self.network is not None and self.network.did_change_weights:
                if self.is_fine_tuning:
                    # aux files for this step would be deleted by the later
                    # embedding cleanup -- the user's intent (new weights)
                    # wins, so drop the stale resume set explicitly.
                    for path in (os.path.join(
                            self.save_root,
                            f"{self.job.name}{step_tag}_ema_resume.pt"),
                            os.path.join(
                            self.save_root,
                            f"{self.job.name}{step_tag}_optimizer.pt")):
                        if os.path.exists(path):
                            print(f"[resume] removing stale checkpoint set "
                                  f"for step {self.step_num} (network "
                                  f"weights changed): {path}")
                            os.remove(path)
                print("[resume] SKIPPING live/EMA restore: network weights "
                      "changed since that save (did_change_weights); "
                      "training continues from the current weights")
            else:
                resume_state = torch.load(ema_resume_path, weights_only=True)
                payload_step = resume_state.get("step", None)
                if payload_step is None:
                    raise RuntimeError(
                        f"{ema_resume_path} predates step stamping and "
                        f"cannot be verified to match step "
                        f"{self.step_num}. Delete it (or resume a run whose "
                        "saves carry the step tag) instead of trusting an "
                        "unverifiable state.")
                if payload_step != int(self.step_num):
                    raise RuntimeError(
                        f"{ema_resume_path} describes step {payload_step} "
                        f"but this run resumes at step {self.step_num}. "
                        "Refusing to restore a mismatched state.")
                ema_state = resume_state["ema_state"]
                live = ema_state.get("collected_params")
                if live is None:
                    raise RuntimeError(
                        f"{ema_resume_path} contains no live weights "
                        "(collected_params); resuming would silently train "
                        "from EMA weights as live. Aborting.")
                params = [p for group in self.optimizer.param_groups
                          for p in group["params"]]
                if len(live) != len(params) or any(
                        t.shape != p.shape for t, p in zip(live, params)):
                    raise RuntimeError(
                        f"{ema_resume_path} does not match this optimizer's "
                        f"param set ({len(live)} saved vs {len(params)} "
                        "params, or shape mismatch). Aborting instead of "
                        "corrupting the run.")
                with torch.no_grad():
                    for p, t in zip(params, live):
                        p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                print(f"[resume] restored LIVE model weights from "
                      f"{ema_resume_path} (step {payload_step})")
                if self.ema is not None:
                    self.ema.load_state_dict(ema_state)
                    print(f"[resume] EMA shadow + counters restored "
                          f"(step_counter={self.ema.step_counter})")
                else:
                    print("[resume] use_ema is off: EMA shadow not restored "
                          "(live weights are)")
                del resume_state, ema_state, live
                flush()

        lr_scheduler_params = self.train_config.lr_scheduler_params

        # make sure it had bare minimum
        if 'max_iterations' not in lr_scheduler_params:
            lr_scheduler_params['total_iters'] = self.train_config.steps

        lr_scheduler = (
            get_lr_scheduler(
                self.train_config.lr_scheduler,
                self.optimizer,
                **lr_scheduler_params
            )
            if self.optimizer is not None else None
        )
        self.lr_scheduler = lr_scheduler
        # wrap the datasets built during the prep phases into dataloaders
        # (all caching was already driven explicitly)
        if self.datasets is not None:
            self.data_loader = get_dataloader_from_datasets(
                self.datasets, self.train_config.batch_size, self.sd,
                datasets=self._dataset_objs)
        if self.datasets_reg is not None:
            self.data_loader_reg = get_dataloader_from_datasets(
                self.datasets_reg, self.train_config.batch_size, self.sd,
                datasets=self._dataset_reg_objs)

        flush()
        self.last_save_step = self.step_num
        ### HOOK ###
        self.hook_before_train_loop()

        # ============================================================
        # COMPILE
        #
        # compile: true
        #     -> whole-model torch.compile
        #
        # compile: true
        # block_compile: true
        #     -> block-level compilation
        # ============================================================
        if self.model_config.compile:
            compiled_refs = []  # (block_list, index, original_block) for rollback on failure
            try:
                inner_unet_check = unwrap_model(self.sd.unet)
                is_unet_offloaded = hasattr(inner_unet_check, '_memory_manager')

                text_encoder = getattr(self.sd, "text_encoder", None)
                text_encoder_check = unwrap_model(text_encoder) if text_encoder is not None else None
                is_te_offloaded = hasattr(text_encoder_check, '_memory_manager') if text_encoder_check is not None else False

                is_unet_quantized = getattr(self.model_config, 'quantize', False)
                is_quantized = is_unet_quantized or getattr(self.model_config, 'quantize_te', False)

                if not is_unet_offloaded:
                    self.sd.unet.to(self.device_torch)

                cache_size_limit = getattr(self.model_config, 'cache_size_limit', None)
                user_set_cache_limit = cache_size_limit is not None
                if user_set_cache_limit:
                    torch._dynamo.config.cache_size_limit = cache_size_limit
                torch._dynamo.config.suppress_errors = False
                # torch 2.9 inductor bug: the new memory-coalescing tiling analysis
                # crashes on some dynamic-shape index expressions (sympy PowByNatural
                # "assert p >= 0", seen with Qwen Image). The analysis doesn't apply
                # to dynamic shapes anyway, so turn it off.
                if hasattr(torch._inductor.config.triton, 'coalesce_tiling_analysis'):
                    torch._inductor.config.triton.coalesce_tiling_analysis = False

                compile_mode = getattr(self.model_config, 'compile_mode', 'default')
                compile_dynamic = getattr(self.model_config, 'compile_dynamic', True)
                compile_fullgraph = getattr(self.model_config, 'compile_fullgraph', False)
                block_compile = getattr(self.model_config, 'block_compile', False)

                # quantized + offloaded unet is incompatible with fullgraph; force it off
                if is_unet_quantized and is_unet_offloaded and compile_fullgraph:
                    print_acc(
                        "Quantized offloaded Transformer detected: fullgraph=True is incompatible, "
                        "switching to fullgraph=False."
                    )
                    compile_fullgraph = False

                cache_info = ""
                # ====================================================
                # BLOCK COMPILE
                # ====================================================
                if block_compile:
                    BLOCK_LIST_ATTRS = self.sd.get_transformer_block_names()

                    if BLOCK_LIST_ATTRS is None or len(BLOCK_LIST_ATTRS) == 0:
                        BLOCK_LIST_ATTRS = [
                            'layers',
                            'transformer_blocks',
                            'single_transformer_blocks',
                            'double_stream_blocks',
                            'single_stream_blocks',
                            'double_blocks',
                            'single_blocks',
                            'blocks',
                        ]
                    inner_unet = unwrap_model(self.sd.unet)

                    compiled_block_count = 0

                    for attr_name in BLOCK_LIST_ATTRS:
                        # attr_name may be a dotted path for models that nest their
                        # blocks (e.g. hidream_o1's "model.language_model.layers").
                        block_list = inner_unet
                        for part in attr_name.split('.'):
                            block_list = getattr(block_list, part, None)
                            if block_list is None:
                                break

                        if block_list is None:
                            continue

                        if not hasattr(block_list, '__len__'):
                            continue

                        for i, block in enumerate(block_list):
                            if not isinstance(block, torch.nn.Module):
                                continue

                            if hasattr(block, '_hf_hook'):
                                continue

                            compiled_refs.append((block_list, i, block))
                            block_list[i] = torch.compile(
                                block,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                            compiled_block_count += 1

                    if compiled_block_count > 0:
                        if user_set_cache_limit:
                            auto_cache_limit = max(cache_size_limit, compiled_block_count * 2)
                            if auto_cache_limit != cache_size_limit:
                                torch._dynamo.config.cache_size_limit = auto_cache_limit
                                cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                            else:
                                cache_info = f", cache_size_limit={cache_size_limit}"
                        else:
                            auto_cache_limit = compiled_block_count * 2
                            torch._dynamo.config.cache_size_limit = auto_cache_limit
                            cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                        print_acc(
                            f"Compiled {compiled_block_count} transformer block(s) "
                            f"with torch.compile (mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic}{cache_info})."
                        )
                        print_acc("The first forward pass will be slow during compile. This is normal.")
                        print_acc("If you are experiencing issues, disable block_compile.")
                    else:
                        print_acc(
                            f"No individual transformer blocks found; "
                            f"falling back to whole-model torch.compile "
                            f"(mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic}{cache_info})."
                        )
                        print_acc("The first forward pass will hang for a while. This is normal.")

                        if is_unet_quantized and not is_unet_offloaded and compile_fullgraph:
                            print_acc(
                                "Quantized model detected: fullgraph=True is incompatible "
                                "for whole-model compile, switching to fullgraph=False."
                            )
                            compile_fullgraph = False

                        if compile_mode == 'default':
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                        else:
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )

                # ====================================================
                # WHOLE MODEL COMPILE
                # ====================================================
                else:
                    print_acc("Compiling model with torch.compile (whole-model compile).")
                    print_acc("The first forward pass will hang for a while. This is normal.")

                    print_acc(
                        f"Using torch.compile settings: "
                        f"mode={compile_mode}, "
                        f"dynamic={compile_dynamic}, "
                        f"fullgraph={compile_fullgraph}{cache_info}"
                    )

                    if compile_fullgraph:
                        print_acc(
                            "fullgraph=True is incompatible with whole-model compile, "
                            "switching to fullgraph=False."
                        )
                        compile_fullgraph = False

                    if compile_mode == 'default':
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )
                    else:
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            mode=compile_mode,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )

                if not is_unet_offloaded:
                    # once compiled, dynamo guards hold weakrefs to the params;
                    # .to() on quantized params requires swap_tensors, which fails
                    # on tensors with weakrefs. The model stays on device anyway,
                    # so make .to() a no-op.
                    unet_module = self.sd.unet
                    unet_module.to = lambda *args, **kwargs: unet_module

            except Exception as e:
                # undo any block-level compiles that happened before the failure,
                # so "continuing without compilation" is actually true
                if len(compiled_refs) > 0:
                    for block_list, i, original_block in compiled_refs:
                        block_list[i] = original_block

                if 'triton' in str(e).lower():
                    print_acc("WARNING: compile is disabled.")
                    print_acc("Triton is not available or not working on this system.")
                    print_acc("Install a working 'triton' package to use compile.")
                    print_acc("Continuing without compilation.")
                else:
                    print_acc(f"Failed to compile model: {e}")
                    print_acc("Continuing without compilation")

        if self.has_first_sample_requested and self.step_num <= 1 and not self.train_config.disable_sampling:
            print_acc("Generating first sample from first sample config")
            self.sample(0, is_first=True)

        # sample first
        if self.train_config.skip_first_sample or self.train_config.disable_sampling:
            print_acc("Skipping first sample due to config setting")
        elif self.step_num <= 1 or self.train_config.force_first_sample:
            print_acc("Generating baseline samples before training")
            self.sample(self.step_num)
        
        if self.accelerator.is_local_main_process:
            self.progress_bar = ToolkitProgressBar(
                total=self.train_config.steps,
                desc=self.job.name,
                leave=True,
                initial=self.step_num,
                iterable=range(0, self.train_config.steps),
            )
            self.progress_bar.pause()
        else:
            self.progress_bar = None

        if self.data_loader is not None:
            dataloader = self.data_loader
            dataloader_iterator = iter(dataloader)
        else:
            dataloader = None
            dataloader_iterator = None

        if self.data_loader_reg is not None:
            dataloader_reg = self.data_loader_reg
            dataloader_iterator_reg = iter(dataloader_reg)
        else:
            dataloader_reg = None
            dataloader_iterator_reg = None

        # main batches served since the last reg batch, used when reg_ratio is set
        main_since_reg = 0

        # zero any gradients
        if self.optimizer is not None:
            self.optimizer.zero_grad()

        if self.lr_scheduler is not None:
            self.lr_scheduler.step(self.step_num)

        self.sd.set_device_state(self.train_device_state_preset)
        flush()
        # self.step_num = 0

        # print_acc(f"Compiling Model")
        # torch.compile(self.sd.unet, dynamic=True)

        # make sure all params require grad
        self.ensure_params_requires_grad(force=True)


        ###################################################################
        # TRAIN LOOP
        ###################################################################


        start_step_num = self.step_num
        did_first_flush = False
        flush_next = False
        for step in range(start_step_num, self.train_config.steps):
            if self.train_config.do_paramiter_swapping:
                self.optimizer.optimizer.swap_paramiters()
            self.timer.start('train_loop')
            if flush_next:
                flush()
                flush_next = False
            if self.train_config.do_random_cfg:
                self.train_config.do_cfg = True
                self.train_config.cfg_scale = value_map(random.random(), 0, 1, 1.0, self.train_config.max_cfg_scale)
            self.step_num = step
            # default to true so various things can turn it off
            self.is_grad_accumulation_step = True
            if self.train_config.free_u:
                self.sd.pipeline.enable_freeu(s1=0.9, s2=0.2, b1=1.1, b2=1.2)
            if self.progress_bar is not None:
                self.progress_bar.unpause()
            with torch.no_grad():
                # if is even step and we have a reg dataset, use that
                # todo improve this logic to send one of each through if we can buckets and batch size might be an issue
                is_reg_step = False
                is_save_step = self.save_config.save_every and self.step_num % self.save_config.save_every == 0
                if self.save_config.disable_saving:
                    is_save_step = False
                is_sample_step = (
                    self.sample_config.sample_every
                    and self.step_num >= self.sample_config.sample_start_step
                    and self.step_num % self.sample_config.sample_every == 0
                )
                if self.train_config.disable_sampling:
                    is_sample_step = False

                batch_list = []

                for b in range(self.train_config.gradient_accumulation):
                    # keep track to alternate on an accumulation step for reg   
                    batch_step = step
                    # don't do a reg step on sample or save steps as we dont want to normalize on those
                    do_reg = dataloader_reg is not None and not is_save_step and not is_sample_step
                    if do_reg:
                        if self.train_config.reg_ratio is not None:
                            # reg fires after this many main batches have actually been
                            # served, so skipped slots (sample/save steps) do not skew it
                            do_reg = main_since_reg >= self.train_config.reg_ratio
                        else:
                            do_reg = batch_step % 2 == 0
                    if do_reg:
                        try:
                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        except StopIteration:
                            with self.timer('reset_batch:reg'):
                                # hit the end of an epoch, reset
                                dataloader_iterator_reg = iter(dataloader_reg)
                                trigger_dataloader_setup_epoch(dataloader_reg)

                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        is_reg_step = True
                        main_since_reg = 0
                    elif dataloader is not None:
                        try:
                            with self.timer('get_batch'):
                                batch = next(dataloader_iterator)
                        except StopIteration:
                            with self.timer('reset_batch'):
                                # hit the end of an epoch, reset
                                dataloader_iterator = iter(dataloader)
                                trigger_dataloader_setup_epoch(dataloader)
                                self.epoch_num += 1
                                if self.train_config.gradient_accumulation_steps == -1:
                                    # if we are accumulating for an entire epoch, trigger a step
                                    self.is_grad_accumulation_step = False
                                    self.grad_accumulation_step = 0
                            with self.timer('get_batch'):
                                batch = next(dataloader_iterator)
                        main_since_reg += 1
                    else:
                        batch = None
                    batch_list.append(batch)
                    batch_step += 1

                # setup accumulation
                if self.train_config.gradient_accumulation_steps == -1:
                    # epoch is handling the accumulation, dont touch it
                    pass
                else:
                    # determine if we are accumulating or not
                    # since optimizer step happens in the loop, we trigger it a step early
                    # since we cannot reprocess it before them
                    optimizer_step_at = self.train_config.gradient_accumulation_steps
                    is_optimizer_step = self.grad_accumulation_step >= optimizer_step_at
                    self.is_grad_accumulation_step = not is_optimizer_step
                    if is_optimizer_step:
                        self.grad_accumulation_step = 0

            # flush()
            ### HOOK ###
            if self.torch_profiler is not None:
                self.torch_profiler.start()
            did_oom = False
            loss_dict = None
            try:
                with self.accelerator.accumulate(self.modules_being_trained):
                    loss_dict = self.hook_train_loop(batch_list)
            except torch.cuda.OutOfMemoryError:
                did_oom = True
            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    did_oom = True
                else:
                    raise  # not an OOM; surface real errors
            if did_oom:
                self.num_consecutive_oom += 1
                if self.num_consecutive_oom > 3:
                    raise RuntimeError("OOM during training step 3 times in a row, aborting training")
                optimizer.zero_grad(set_to_none=True)
                flush()
                torch.cuda.ipc_collect()
                # skip this step and keep going
                print_acc("")
                print_acc("################################################")
                print_acc(f"# OOM during training step, skipping batch {self.num_consecutive_oom}/3 #")
                print_acc("################################################")
                print_acc("")
            else:
                self.num_consecutive_oom = 0
            if self.torch_profiler is not None:
                torch.cuda.synchronize()  # Make sure all CUDA ops are done
                self.torch_profiler.stop()
                
                print("\n==== Profile Results ====")
                print(self.torch_profiler.key_averages().table(sort_by="cpu_time_total", row_limit=1000))
            self.timer.stop('train_loop')

            # run validation before any possible sampling/logging for this step
            if not did_oom and self.train_config.validation_config is not None:
                val_config = self.train_config.validation_config
                ck_config = getattr(val_config, 'checkpoint_validation', None)
                is_checkpoint_val_step = False
                if ck_config is not None:
                    # the extensive tier fires at every checkpoint save by
                    # default; 'every' overrides with its own step interval
                    if ck_config.every is not None:
                        is_checkpoint_val_step = self.step_num % ck_config.every == 0
                    elif self.save_config.disable_saving:
                        if not getattr(self, '_checkpoint_val_never_fires_printed', False):
                            print_acc(
                                "checkpoint_validation has no 'every' interval and "
                                "saving is disabled: the extensive tier will never fire"
                            )
                            self._checkpoint_val_never_fires_printed = True
                    else:
                        is_checkpoint_val_step = is_save_step
                is_validate_step = (
                    self.step_num == self.start_step
                    or (val_config.validate_every_n_steps and self.step_num % val_config.validate_every_n_steps == 0)
                )
                if is_checkpoint_val_step:
                    with self.timer('validate_checkpoint'):
                        self.validate(tier='checkpoint')
                elif is_validate_step:
                    with self.timer('validate'):
                        self.validate()

            if not did_first_flush:
                flush()
                did_first_flush = True
            # flush()
            # setup the networks to gradient checkpointing and everything works
            if self.adapter is not None and isinstance(self.adapter, ReferenceAdapter):
                self.adapter.clear_memory()

            with torch.no_grad():
                # torch.cuda.empty_cache()
                # if optimizer has get_lrs method, then use it
                learning_rate = 0.0
                if not did_oom and loss_dict is not None:
                    if hasattr(optimizer, 'get_avg_learning_rate'):
                        learning_rate = optimizer.get_avg_learning_rate()
                    elif hasattr(optimizer, 'get_learning_rates'):
                        learning_rate = optimizer.get_learning_rates()[0]
                    elif self.train_config.optimizer.lower().startswith('dadaptation') or \
                            self.train_config.optimizer.lower().startswith('prodigy'):
                        learning_rate = (
                                optimizer.param_groups[0]["d"] *
                                optimizer.param_groups[0]["lr"]
                        )
                    else:
                        learning_rate = optimizer.param_groups[0]['lr']

                    prog_bar_string = f"lr: {learning_rate:.1e}"
                    for key, value in loss_dict.items():
                        prog_bar_string += f" {key}: {value:.3e}"

                    if self.progress_bar is not None:
                        self.progress_bar.set_postfix_str(prog_bar_string)

                # if the batch is a DataLoaderBatchDTO, then we need to clean it up
                if isinstance(batch, DataLoaderBatchDTO):
                    with self.timer('batch_cleanup'):
                        batch.cleanup()

                # don't do on first step
                if self.step_num != self.start_step:
                    if is_sample_step or is_save_step:
                        self.accelerator.wait_for_everyone()
                        
                    if is_save_step:
                        self.accelerator
                        # print above the progress bar
                        if self.progress_bar is not None:
                            self.progress_bar.pause()
                        print_acc(f"\nSaving at step {self.step_num}")
                        self.save(self.step_num)
                        self.ensure_params_requires_grad()
                        # clear any grads
                        optimizer.zero_grad()
                        flush()
                        flush_next = True
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()
                            
                    if is_sample_step:
                        if self.progress_bar is not None:
                            self.progress_bar.pause()
                        flush()
                        # print above the progress bar
                        if self.train_config.free_u:
                            self.sd.pipeline.disable_freeu()
                        self.sample(self.step_num)
                        if self.train_config.unload_text_encoder:
                            # make sure the text encoder is unloaded
                            self.sd.text_encoder_to('cpu')
                        flush()

                        self.ensure_params_requires_grad()
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()

                    if self.logging_config.log_every and self.step_num % self.logging_config.log_every == 0:
                        with self.timer('log_to_tensorboard'):
                            # log to tensorboard
                            if self.accelerator.is_main_process:
                                if self.writer is not None:
                                    if loss_dict is not None:
                                        for key, value in loss_dict.items():
                                            self.writer.add_scalar(f"{key}", value, self.step_num)
                                        self.writer.add_scalar(f"lr", learning_rate, self.step_num)

                        if self.accelerator.is_main_process:
                            # log to logger
                            self.logger.log({
                                'learning_rate': learning_rate,
                            })
                            if loss_dict is not None:
                                for key, value in loss_dict.items():
                                    self.logger.log({
                                        f'loss/{key}': value,
                                    })
                            if self.additional_logs is not None:
                                for key, value in self.additional_logs.items():
                                    self.logger.log({
                                        key: value,
                                    })
                                self.additional_logs = {}
                    elif self.logging_config.log_every is None:
                        if self.accelerator.is_main_process:
                            # log every step
                            self.logger.log({
                                'learning_rate': learning_rate,
                            })
                            for key, value in loss_dict.items():
                                self.logger.log({
                                    f'loss/{key}': value,
                                })
                            if self.additional_logs is not None:
                                for key, value in self.additional_logs.items():
                                    self.logger.log({
                                        key: value,
                                    })
                                self.additional_logs = {}


                    if self.performance_log_every > 0 and self.step_num % self.performance_log_every == 0:
                        # print the timers and clear them
                        self.timer.print()
                        self.timer.reset()
                
                # commit log
                if self.accelerator.is_main_process:
                    with self.timer('commit_logger'):
                        self.logger.commit(step=self.step_num)

                # sets progress bar to match our step (step is complete, so completed count is step + 1)
                if self.progress_bar is not None:
                    self.progress_bar.update(step + 1 - self.progress_bar.n)

                #############################
                # End of step
                #############################

                # update various steps
                self.step_num = step + 1
                self.grad_accumulation_step += 1
                self.end_step_hook()


        ###################################################################
        ##  END TRAIN LOOP
        ###################################################################
        # the transformer phase is over: model-owned expert residency pools
        # drain at this boundary (no-op on every other model)
        self.sd.release_expert_pools()
        self.accelerator.wait_for_everyone()
        if self.progress_bar is not None:
            self.progress_bar.close()
        if self.train_config.free_u:
            self.sd.pipeline.disable_freeu()
        if self.accelerator.is_main_process and not self.save_config.disable_saving:
            self.save(self.step_num)
        if not self.train_config.disable_sampling:
            self.sample(self.step_num)
            self.logger.commit(step=self.step_num)
        print_acc("")
        if self.accelerator.is_main_process:
            self.logger.finish()
        self.accelerator.end_training()

        if self.accelerator.is_main_process:
            # push to hub
            if self.save_config.push_to_hub:
                if("HF_TOKEN" not in os.environ):
                    interpreter_login(new_session=False, write_permission=True)
                self.push_to_hub(
                    repo_id=self.save_config.hf_repo_id,
                    private=self.save_config.hf_private
                )
        del (
            self.sd,
            unet,
            noise_scheduler,
            optimizer,
            self.network,
            tokenizer,
            text_encoder,
        )

        flush()
        self.done_hook()

    def push_to_hub(
    self,
    repo_id: str,
    private: bool = False,
    ):  
        if not self.accelerator.is_main_process:
            return
        readme_content = self._generate_readme(repo_id)
        readme_path = os.path.join(self.save_root, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)
        
        api = HfApi()

        api.create_repo(
            repo_id,
            private=private,
            exist_ok=True
        )

        api.upload_folder(
            repo_id=repo_id,
            folder_path=self.save_root,
            ignore_patterns=["*.yaml", "*.pt"],
            repo_type="model",
        )


    def _generate_readme(self, repo_id: str) -> str:
        """Generates the content of the README.md file."""

        # Gather model info
        base_model = self.model_config.name_or_path
        instance_prompt = self.trigger_word if hasattr(self, "trigger_word") else None
        if base_model == "black-forest-labs/FLUX.1-schnell":
            license = "apache-2.0"
        elif base_model == "black-forest-labs/FLUX.1-dev":
            license = "other"
            license_name = "flux-1-dev-non-commercial-license"
            license_link = "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md"
        else:
            license = "creativeml-openrail-m"
        tags = [
            "text-to-image",
        ]
        if self.model_config.is_xl:
            tags.append("stable-diffusion-xl")
        if self.model_config.is_flux:
            tags.append("flux")
        if self.model_config.is_lumina2:
            tags.append("lumina2")
        if self.model_config.is_v3:
            tags.append("sd3")
        if self.network_config:
            tags.extend(
                [
                    "lora",
                    "diffusers",
                    "template:sd-lora",
                    "ai-toolkit",
                ]
            )

        # Generate the widget section
        widgets = []
        sample_image_paths = []
        samples_dir = os.path.join(self.save_root, "samples")
        if os.path.isdir(samples_dir):
            for filename in os.listdir(samples_dir):
                #The filenames are structured as 1724085406830__00000500_0.jpg
                #So here we capture the 2nd part (steps) and 3rd (index the matches the prompt)
                match = re.search(r"__(\d+)_(\d+)\.jpg$", filename)
                if match:
                    steps, index = int(match.group(1)), int(match.group(2))
                    #Here we only care about uploading the latest samples, the match with the # of steps
                    if steps == self.train_config.steps:
                        sample_image_paths.append((index, f"samples/{filename}"))

            # Sort by numeric index
            sample_image_paths.sort(key=lambda x: x[0])

            # Create widgets matching prompt with the index 
            for i, prompt in enumerate(self.sample_config.prompts):
                if i < len(sample_image_paths):
                    # Associate prompts with sample image paths based on the extracted index
                    _, image_path = sample_image_paths[i]
                    widgets.append(
                        {
                            "text": prompt,
                            "output": {
                                "url": image_path
                            },
                        }
                    )
        dtype = "torch.bfloat16" if self.model_config.is_flux else "torch.float16"
        # Construct the README content
        readme_content = f"""---
tags:
{yaml.dump(tags, indent=4).strip()}
{"widget:" if os.path.isdir(samples_dir) else ""}
{yaml.dump(widgets, indent=4).strip() if widgets else ""}
base_model: {base_model}
{"instance_prompt: " + instance_prompt if instance_prompt else ""}
license: {license}
{'license_name: ' + license_name if license == "other" else ""}
{'license_link: ' + license_link if license == "other" else ""}
---

# {self.job.name}
Model trained with [AI Toolkit by Ostris](https://github.com/ostris/ai-toolkit)
<Gallery />

## Trigger words

{"You should use `" + instance_prompt + "` to trigger the image generation." if instance_prompt else "No trigger words defined."}

## Download model and use it with ComfyUI, AUTOMATIC1111, SD.Next, Invoke AI, etc.

Weights for this model are available in Safetensors format.

[Download](/{repo_id}/tree/main) them in the Files & versions tab.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import AutoPipelineForText2Image
import torch

pipeline = AutoPipelineForText2Image.from_pretrained('{base_model}', torch_dtype={dtype}).to('cuda')
pipeline.load_lora_weights('{repo_id}', weight_name='{self.job.name}.safetensors')
image = pipeline('{instance_prompt if not widgets else self.sample_config.prompts[0]}').images[0]
image.save("my_image.png")
```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)

"""
        return readme_content
