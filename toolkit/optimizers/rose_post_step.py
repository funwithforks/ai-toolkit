import torch


class RosePostStepMixin:
    def set_step_scale(self, scale: float) -> None:
        if scale < 0.0:
            raise ValueError(f"Invalid Rose step scale: {scale}")
        self._rose_step_scale = float(scale)

    def capture_update_stats(self, enabled: bool) -> None:
        self._rose_capture_update_stats = bool(enabled)
        self._rose_update_stats = {} if enabled else None

    def _rose_begin_step(self) -> float:
        self._rose_update_stats = (
            {} if getattr(self, "_rose_capture_update_stats", False) else None
        )
        return getattr(self, "_rose_step_scale", 1.0)

    def _rose_record_update_stats(self, param, rms, max_abs) -> None:
        stats = getattr(self, "_rose_update_stats", None)
        if stats is None:
            return
        if not torch.is_tensor(rms):
            rms = torch.tensor(rms, device=param.device, dtype=torch.float32)
        if not torch.is_tensor(max_abs):
            max_abs = torch.tensor(max_abs, device=param.device, dtype=torch.float32)
        stats[id(param)] = (rms.detach(), max_abs.detach())

    @torch.no_grad()
    def correct_dop(
        self,
        *,
        bleed: float,
        max_ratio: float = 0.25,
        bleed_ref: float = 0.05,
        bleed_skip: float = 1e-3,
        budget_scale: float = 1.0,
    ) -> int:
        stats = getattr(self, "_rose_update_stats", None)
        if not stats or bleed < bleed_skip or max_ratio <= 0.0 or budget_scale <= 0.0:
            return 0
        if bleed_ref <= 0.0:
            raise ValueError(f"Invalid Rose bleed reference: {bleed_ref}")
        gate = min(1.0, bleed / bleed_ref)
        scale = max_ratio * gate * budget_scale
        if scale <= 0.0:
            return 0

        corrected = 0
        for group in self.param_groups:
            bf16_sr = bool(group.get("bf16_sr", True))
            gen = getattr(self, "bf16_sr_gen", None)
            for p in group["params"]:
                if p.grad is None:
                    continue
                entry = stats.get(id(p))
                if entry is None:
                    continue
                last_rms, last_max = entry
                work_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                g = p.grad.to(work_dtype)
                g_rms = g.square().mean().sqrt().clamp_min(1e-12)
                target_rms = last_rms.to(work_dtype) * scale
                update = g.mul(-(target_rms / g_rms))
                cap = last_max.to(work_dtype) * scale
                update.clamp_(-cap, cap)
                if p.dtype == torch.bfloat16 and bf16_sr:
                    new_p = p.float().add_(update)
                    p.copy_(
                        torch.empty_like(p, dtype=torch.int32)
                        .random_(0, 0x10000, generator=gen)
                        .add_(new_p.view(dtype=torch.int32))
                        .bitwise_and_(-0x10000)
                        .view(dtype=torch.float32)
                    )
                elif p.dtype in (torch.float32, torch.float64):
                    p.add_(update)
                else:
                    p.copy_(p.to(work_dtype).add_(update).to(p.dtype))
                corrected += 1
        return corrected
