"""MAGI-2 preview denoise loop: the joint video+audio sampler.

Transcribed from the producer release ``inference/pipeline/sampler.py``
(``Magi2PreviewSampler.sample/step/cfg_velocity``, :121-500) with the
shipped-preview simplifications: the guidance branches run as separate
single-sample forwards (producer ``MAGI2_CFG_SEQUENTIAL``, packaged
default, ``fork_env.py:20``) so the fork's single-sample packer in
``packing.build_stream_inputs`` serves the loop unchanged; skimmed-CFG,
cfg-rescale, cfg-trick and dynamic-CFG are off in the released preview
config and are not ported (``use_negative_prompt`` is a sampling-prompt
choice, not sampler code). The model output IS the velocity and feeds
``FlowUniPCMultistepScheduler.step`` directly (prediction space matches
the training forward, ``magi2_model.get_noise_prediction``).

CFG combination is the producer's linear guidance per stream
(``sampler.py:449-451, 465-467``): ``v = v_uncond + scale * (v_cond -
v_uncond)`` with independent video/audio scales, applied BEFORE the
scheduler step. The two streams are denoised jointly in one forward per
branch: video, audio and text rows ride one packed sequence with their
own modality tags.
"""

from __future__ import annotations

import torch

from toolkit.basic import flush


class Magi2PreviewSampler:
    def __init__(self, transformer, packing_mod, time_channel_dim: int):
        self.transformer = transformer
        self.packing = packing_mod
        self.time_channel_dim = time_channel_dim
        # optional fn(step_index, total_steps), called before each step
        self.step_callback = None

    @torch.no_grad()
    def _forward_branch(
        self,
        video_latent: torch.Tensor,   # (1, 48, T, h, w) fp32
        audio_latent: torch.Tensor | None,  # (1, L, 64) fp32 or None
        txt_feat: torch.Tensor,       # (St, 5120) rows, St may be 0
        sigma: torch.Tensor,          # scalar fp32, t/1000
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One single-sample packed forward -> (video velocity, audio
        velocity) in latent layout, fp32."""
        cfg = self.transformer.post_adapter.config
        (x, coords, mapping, vh, tts), (Sv, Sa, _St) = (
            self.packing.build_stream_inputs(
                video_latent[0].to(torch.float32),
                None if audio_latent is None else audio_latent[0].to(torch.float32),
                txt_feat.to(torch.float32),
                sigma,
                video_channels=cfg.video_in_channels,
                audio_channels=cfg.audio_in_channels,
                text_channels=cfg.text_in_channels,
                time_channel_dim=self.time_channel_dim,
            )
        )
        _, _, T, h, w = video_latent.shape
        out = self.transformer(x, coords, mapping, vh, tts)
        video_vel = (
            out[:Sv, :cfg.video_in_channels]
            .reshape(T, h, w, cfg.video_in_channels)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(torch.float32)
        )
        audio_vel = None
        if Sa:
            audio_vel = out[Sv:Sv + Sa, :cfg.audio_in_channels].to(torch.float32)
        return video_vel, audio_vel

    def sample(
        self,
        latent: torch.Tensor,                  # (1, 48, T, h, w) fp32
        audio_latent: torch.Tensor | None,  # (1, L, 64) fp32 or None
        txt_feat: torch.Tensor,                # (St, 5120) cond rows
        null_txt_feat: torch.Tensor,           # (Sn, 5120) uncond rows
        video_txt_guidance_scale: float,
        audio_txt_guidance_scale: float,
        video_scheduler,
        audio_scheduler,
        t_list: torch.Tensor,                  # int64 grid from set_timesteps
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Producer ``Magi2PreviewSampler.sample`` (sampler.py:121-172),
        sequential-branch form. Each step runs one forward per guidance
        branch (identical predictions up to fp ordering, half the live
        tokens), combines them with the per-stream linear CFG, then steps
        each stream's own scheduler on the exact int64 ``t``."""
        for step_idx, t in enumerate(t_list):
            if self.step_callback is not None:
                self.step_callback(step_idx, len(t_list))
            # float() then scalar tensor: sigma must stay exact on the
            # 1000 grid the scheduler keyed (index_for_timestep equality)
            sigma = (t.to(torch.float32) / 1000.0).reshape(())

            v_cond, a_cond = self._forward_branch(
                latent, audio_latent, txt_feat, sigma)
            # branch boundary: the cond trunk's GiB-scale fp32 transients
            # are dead here -- return them to the allocator before the
            # uncond branch repeats them, and before the engine's raw
            # slabs compete with torch's cached segments (desktop 1MP
            # forensics 2026-12-10)
            flush()
            v_uncond, a_uncond = self._forward_branch(
                latent, audio_latent, null_txt_feat, sigma)
            flush()

            v_cfg = v_uncond + video_txt_guidance_scale * (v_cond - v_uncond)
            latent = video_scheduler.step(v_cfg, t, latent, return_dict=False)[0]

            if audio_latent is not None and a_cond is not None:
                a_cfg = a_uncond + audio_txt_guidance_scale * (a_cond - a_uncond)
                audio_latent = audio_scheduler.step(
                    a_cfg, t, audio_latent, return_dict=False)[0]

        return latent, audio_latent
