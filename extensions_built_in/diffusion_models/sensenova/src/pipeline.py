"""SenseNova preview sampler (steps:0 jobs / sample rounds).

Eager-only: the port ships no CUDA-graph capture path. The sigma grid comes
from the shared sample contract (``toolkit/samplers/sigma_grids.make_grid``
on the job's ``sample.scheduler``/``sample.shift``; the vendor ladder is
``simple`` at the data-table shift 3.0, equal to the shifted-uniform grid
``shift*s/(1+(shift-1)*s)`` over linspace(1, 0, steps+1)), a noise start
scaled by the resolution law (train-time ``add_noise`` twin, keeping the
two distributions symmetric), Euler on the velocity derived from the
predicted clean image with the denominator clamped at the config floor,
and CFG on that velocity.

Conditioning rides the phase-2 caches: the prefix K/V arrives inside the
embeds the harness hands over (fixed-store entries written with the same
controls), the holder's cached-prefix reader builds the batched prefix once
per image -- cond and uncond as one batch -- and every step replays it. No
prefix encoder load or encode pass happens on this path.
"""

import math

import torch
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.samplers.sigma_grids import make_grid, schedule_names

from .model import resolution_noise_scale


class SenseNovaPipeline:
    """Lightweight sampler used by ai-toolkit's preview generation."""

    def __init__(self, model):
        # the SenseNovaModel holder: transformer, cached-prefix reader,
        # device and the config-read numerics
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
        height: int,
        width: int,
        num_inference_steps: int,
        guidance_scale: float,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        **kwargs,
    ) -> list[Image.Image]:
        model = self.model
        device = model.device_torch
        transformer = unwrap_model(model.model)
        p = transformer.params
        # the sampling schedule comes from the job config; the velocity
        # denominator floor from the holder's numerics config
        settings = model.get_sample_settings()
        sampler = settings.get("sampler")
        if sampler != "euler":
            raise ValueError(
                f"SenseNova sampling implements the euler integrator only, "
                f"got sampler={sampler!r}; set sample.sampler in the config"
            )
        scheduler = settings.get("scheduler")
        if scheduler is None:
            raise ValueError(
                f"SenseNova requires sample.scheduler in the job config "
                f"(known names: {', '.join(schedule_names())})"
            )
        floor = float(model.sample_t_eps)

        do_cfg = unconditional_embeds is not None and guidance_scale > 1.0
        n_items = 2 if do_cfg else 1
        # cond (+uncond) as one batch: the fixed-store entries already carry
        # this image's control conditioning in their K/V, so the cached-prefix
        # reader serves it -- one prefix for every step. The harness hands
        # over device tensors (base_model run_sample moves them with a dtype
        # cast; the frozen-key contract keeps bf16 K/V and int bookkeeping
        # exact across it).
        if do_cfg:
            embeds = AdvancedPromptEmbeds.concat_prompt_embeds(
                [conditional_embeds, unconditional_embeds]
            )
        else:
            embeds = conditional_embeds
        prefix = model._cached_prefix(embeds, n_items)

        if latents is None:
            latents = randn_tensor(
                (1, 3, height, width),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        else:
            latents = latents.to(device, torch.float32)
        latents = latents * resolution_noise_scale(height, width, p)

        tokens = math.ceil(height / p.token_px) * math.ceil(width / p.token_px)
        ts = make_grid(
            scheduler,
            num_inference_steps,
            shift=settings.get("shift"),
            base_shift=settings.get("base_shift"),
            max_shift=settings.get("max_shift"),
            mu=settings.get("mu"),
            seq_len=tokens,
        )
        sigmas = torch.tensor(ts, dtype=torch.float32, device=device)
        num_inference_steps = len(sigmas) - 1
        print(
            f"SenseNova sampler: sampler=euler, "
            f"scheduler={scheduler}(shift={settings.get('shift')}), "
            f"steps={num_inference_steps} "
            f"sigma[0]={sigmas[0].item():.6f} sigma[1]={sigmas[1].item():.6f} "
            f"sigma[-2]={sigmas[-2].item():.6f} "
            f"velocity floor={floor}"
        )

        for step_index in range(num_inference_steps):
            sigma, sigma_next = sigmas[step_index], sigmas[step_index + 1]
            t = (1.0 - sigma).reshape(1)
            x = latents.to(transformer.dtype).expand(n_items, -1, -1, -1)
            # toolkit direction: velocity = (noisy - clean_hat) / sigma
            velocity = (
                latents - transformer(x, t, prefix).float()
            ) / sigma.clamp_min(floor)
            if do_cfg:
                velocity, velocity_uncond = velocity.chunk(2)
                velocity = velocity_uncond + guidance_scale * (
                    velocity - velocity_uncond
                )
            emit = getattr(model, "_emit_sample_step", None)
            if emit is not None and getattr(model, "sample_step_hook", None) is not None:
                emit(latents - sigma * velocity, step_index, num_inference_steps)
            latents = latents + (sigma_next - sigma) * velocity

        # pixel-space model, [-1, 1] data range (the identity-vae caches are
        # the same convention): clamp, quantise, hand PIL to the harness
        images = latents.float().clamp(-1.0, 1.0)
        images = ((images + 1.0) * 127.5).round().to(torch.uint8)
        images = images.permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(arr) for arr in images]
