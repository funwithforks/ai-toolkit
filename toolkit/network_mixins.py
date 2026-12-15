import json
import os
from collections import OrderedDict
from typing import Optional, Union, List, Type, TYPE_CHECKING, Dict, Any, Literal

import torch
from optimum.quanto import QTensor
from torch import nn
import weakref

from tqdm import tqdm

from toolkit.config_modules import NetworkConfig
from toolkit.lorm import extract_conv, extract_linear, count_parameters
from toolkit.metadata import add_model_hash_to_meta
from toolkit.paths import KEYMAPS_ROOT
from toolkit.saving import get_lora_keymap_from_model_keymap
from optimum.quanto import QBytesTensor

if TYPE_CHECKING:
    from toolkit.lycoris_special import LycorisSpecialNetwork, LoConSpecialModule
    from toolkit.lora_special import LoRASpecialNetwork, LoRAModule
    from toolkit.stable_diffusion_model import StableDiffusion
    from toolkit.models.DoRA import DoRAModule

Network = Union['LycorisSpecialNetwork', 'LoRASpecialNetwork']
Module = Union['LoConSpecialModule', 'LoRAModule', 'DoRAModule']

LINEAR_MODULES = [
    'Linear',
    'LoRACompatibleLinear',
    'QLinear',
    'OstrisLinear',
    # 'GroupNorm',
]
CONV_MODULES = [
    'Conv2d',
    'LoRACompatibleConv'
]

ExtractMode = Union[
    'existing'
    'fixed',
    'threshold',
    'ratio',
    'quantile',
    'percentage'
]

printed_messages = []

# Row->sample index maps for PACKED ragged streams, published by the model
# around a packed forward (see MOSS-Image get_noise_prediction). The LoRA
# multiplier is (B,)-indexed; a packed stream is ragged, so interleave-by-B
# cannot express it and the module expands per row instead. Module-level
# registry (not a network attribute): LoRA modules reach the multiplier via
# weakrefs that may point at a pre-prepare instance, so object identity is
# not dependable here. Empty outside packed forwards -> every other model
# takes the original uniform-interleave path byte-for-byte unchanged.
_MULTIPLIER_ROWS: tuple = ()


def set_multiplier_rows(rows):
    """Publish/clear the row->sample maps ((N_rows,) long tensors) for the
    duration of a packed forward. Single training thread by contract."""
    global _MULTIPLIER_ROWS
    _MULTIPLIER_ROWS = tuple(rows)


def print_once(msg):
    global printed_messages
    if msg not in printed_messages:
        print(msg)
        printed_messages.append(msg)


def broadcast_and_multiply(tensor, multiplier):
    # Determine the number of dimensions required
    num_extra_dims = tensor.dim() - multiplier.dim()

    # Unsqueezing the tensor to match the dimensionality
    for _ in range(num_extra_dims):
        multiplier = multiplier.unsqueeze(-1)

    try:
        # Multiplying the broadcasted tensor with the output tensor
        result = tensor * multiplier
    except RuntimeError as e:
        print(e)
        print(tensor.size())
        print(multiplier.size())
        raise e

    return result


def add_bias(tensor, bias):
    if bias is None:
        return tensor
    # add batch dim
    bias = bias.unsqueeze(0)
    bias = torch.cat([bias] * tensor.size(0), dim=0)
    # Determine the number of dimensions required
    num_extra_dims = tensor.dim() - bias.dim()

    # Unsqueezing the tensor to match the dimensionality
    for _ in range(num_extra_dims):
        bias = bias.unsqueeze(-1)

    # we may need to swap -1 for -2
    if bias.size(1) != tensor.size(1):
        if len(bias.size()) == 3:
            bias = bias.permute(0, 2, 1)
        elif len(bias.size()) == 4:
            bias = bias.permute(0, 3, 1, 2)

    # Multiplying the broadcasted tensor with the output tensor
    try:
        result = tensor + bias
    except RuntimeError as e:
        print(e)
        print(tensor.size())
        print(bias.size())
        raise e

    return result


class ExtractableModuleMixin:
    def extract_weight(
            self: Module,
            extract_mode: ExtractMode = "existing",
            extract_mode_param: Union[int, float] = None,
    ):
        device = self.lora_down.weight.device
        weight_to_extract = self.org_module[0].weight
        if extract_mode == "existing":
            extract_mode = 'fixed'
            extract_mode_param = self.lora_dim
            
        if isinstance(weight_to_extract, QBytesTensor):
            weight_to_extract = weight_to_extract.dequantize()
        
        weight_to_extract = weight_to_extract.clone().detach().float()

        if self.org_module[0].__class__.__name__ in CONV_MODULES:
            # do conv extraction
            down_weight, up_weight, new_dim, diff = extract_conv(
                weight=weight_to_extract,
                mode=extract_mode,
                mode_param=extract_mode_param,
                device=device
            )

        elif self.org_module[0].__class__.__name__ in LINEAR_MODULES:
            # do linear extraction
            down_weight, up_weight, new_dim, diff = extract_linear(
                weight=weight_to_extract,
                mode=extract_mode,
                mode_param=extract_mode_param,
                device=device,
            )
        else:
            raise ValueError(f"Unknown module type: {self.org_module[0].__class__.__name__}")

        self.lora_dim = new_dim

        # inject weights into the param
        self.lora_down.weight.data = down_weight.to(self.lora_down.weight.dtype).clone().detach()
        self.lora_up.weight.data = up_weight.to(self.lora_up.weight.dtype).clone().detach()

        # copy bias if we have one and are using them
        if self.org_module[0].bias is not None and self.lora_up.bias is not None:
            self.lora_up.bias.data = self.org_module[0].bias.data.clone().detach()

        # set up alphas
        self.alpha = (self.alpha * 0) + down_weight.shape[0]
        self._set_runtime_scale(float(self.alpha.detach().float().item()) / self.lora_dim)

        # assign them

        # handle trainable scaler method locon does
        if hasattr(self, 'scalar'):
            # scaler is a parameter update the value with 1.0
            self.scalar.data = torch.tensor(1.0).to(self.scalar.device, self.scalar.dtype)


class ToolkitModuleMixin:
    def __init__(
            self: Module,
            *args,
            network: Network,
            **kwargs
    ):
        self.network_ref: weakref.ref = weakref.ref(network)
        self.is_checkpointing = False
        self._multiplier: Union[float, list, torch.Tensor] = None

    def _set_runtime_scale(self: Module, value) -> None:
        """Keep float metadata while using a device tensor in compiled math."""
        self.scale = float(value)
        # Host-side identity flag for the fold elision (see _call_forward).
        self._scale_is_one = self.scale == 1.0
        runtime_scale = getattr(self, "_runtime_scale", None)
        if runtime_scale is None:
            reference = next(self.parameters(), None)
            if reference is None:
                runtime_scale = torch.tensor(self.scale, dtype=torch.float32)
            else:
                # match the module dtype so the scale multiply does not
                # promote activations and force a downcast copy
                runtime_scale = reference.new_tensor(self.scale, dtype=reference.dtype)
            self.register_buffer("_runtime_scale", runtime_scale, persistent=False)
        else:
            with torch.no_grad():
                runtime_scale.fill_(self.scale)

    def _call_forward(self: Module, x, batch_scale=None, return_rank=False):
        # module dropout
        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                out = 0.0  # added to original forward
                return (out, False) if return_rank else out

        if hasattr(self, 'lora_mid') and self.lora_mid is not None:
            lx = self.lora_mid(self.lora_down(x))
        else:
            try:
                lx = self.lora_down(x)
            except RuntimeError as e:
                print(f"Error in {self.__class__.__name__} lora_down")
                raise e

        if isinstance(self.dropout, nn.Dropout) or isinstance(self.dropout, nn.Identity):
            lx = self.dropout(lx)
        # normal dropout
        elif self.dropout is not None and self.training:
            lx = torch.nn.functional.dropout(lx, p=self.dropout)

        # rank dropout
        if self.rank_dropout is not None and self.rank_dropout > 0 and self.training:
            mask = torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout
            if len(lx.size()) == 3:
                mask = mask.unsqueeze(1)  # for Text Encoder
            elif len(lx.size()) == 4:
                mask = mask.unsqueeze(-1).unsqueeze(-1)  # for Conv2d
            lx = lx * mask

            # scaling for rank dropout: treat as if the rank is changed
            # maskから計算することも考えられるが、augmentation的な効果を期待してrank_dropoutを用いる
            scale = self._runtime_scale * (1.0 / (1.0 - self.rank_dropout))  # redundant for readability
        else:
            scale = self._runtime_scale

        # Fold the scales (module runtime scale + network batch multiplier)
        # into the narrow rank activation instead of the up-projected
        # output: same bilinear function, (out_features / rank) times less
        # elementwise traffic -- on wide targets (fc1 out=16384) the output-
        # side muls cost ~200ms/step at bs=4 on Blackwell. <=1 bf16 ulp
        # from rounding order. Locon scalar modules keep the output path.
        if lx.dim() == 3 and not hasattr(self, 'scalar'):
            # Identity-scale elision: when every factor that would be folded
            # below is exactly 1.0 on the host (module runtime scale, batch
            # multiplier, no rank-dropout rescale), the fold is a multiply by
            # one -- an exact bf16 identity -- so both muls and their
            # MulBackward0 nodes are skipped outright. The weights are never
            # baked, so save/merge/other readers always see raw values.
            # Flags are maintained at write time by _set_runtime_scale and
            # _update_torch_multiplier; this check never syncs.
            if (
                getattr(self, '_scale_is_one', False)
                and batch_scale is None
                and not (self.rank_dropout is not None and self.rank_dropout > 0
                         and self.training)
            ):
                # same-dtype .to() is a zero-kernel no-op; keep the cast call
                # so mixed down/up dtype networks behave exactly as before
                lx = lx.to(self.lora_up.weight.dtype)
                if return_rank:
                    return (lx, True)
                return self.lora_up(lx)
            if batch_scale is not None:
                scale = batch_scale * scale
            scale = scale.reshape(-1, 1, 1) if scale.dim() else scale
            lx = (lx * scale).to(self.lora_up.weight.dtype)
            if return_rank:
                # caller fuses lora_up into the org layer (convrot epilogue)
                return (lx, True)
            return self.lora_up(lx)

        if return_rank and lx.dim() == 2 and not hasattr(self, 'scalar'):
            # Packed dim-2 stream (the H3 training shape): scale lands on the
            # rank activation so the caller's epilogue fold sees the same
            # bilinear function; the batch multiplier is only offered here
            # when its broadcast is exact without shape games (scalar, or
            # per-row on the same row count) -- any other shape stays on the
            # output path. <=1 ulp, same as the dim-3 fold above.
            if batch_scale is not None:
                if batch_scale.numel() == 1:
                    lx = lx * batch_scale.reshape(())
                else:
                    lx = lx * batch_scale.reshape(-1, 1)
            lx = (lx * scale).to(self.lora_up.weight.dtype)
            return (lx, True)


        if hasattr(self, 'scalar'):
            # trainable scaler (locon): keep the multiply on the output path
            scale = scale * self.scalar

        lx = self.lora_up(lx)

        out = lx * scale
        return (out, False) if return_rank else out

    def lorm_forward(self: Network, x, *args, **kwargs):
        network: Network = self.network_ref()
        if not network.is_active:
            return self.org_forward(x, *args, **kwargs)
        
        orig_dtype = x.dtype
        
        if x.dtype != self.lora_down.weight.dtype:
            x = x.to(self.lora_down.weight.dtype)

        if network.lorm_train_mode == 'local':
            # we are going to predict input with both and do a loss on them
            inputs = x.detach()
            with torch.no_grad():
                # get the local prediction
                target_pred = self.org_forward(inputs, *args, **kwargs).detach()
            with torch.set_grad_enabled(True):
                # make a prediction with the lorm
                lorm_pred = self.lora_up(self.lora_down(inputs.requires_grad_(True)))

                local_loss = torch.nn.functional.mse_loss(target_pred.float(), lorm_pred.float())
                # backpropr
                local_loss.backward()

            network.module_losses.append(local_loss.detach())
            # return the original as we dont want our trainer to affect ones down the line
            return target_pred

        else:
            x = self.lora_up(self.lora_down(x))
            if x.dtype != orig_dtype:
                x = x.to(orig_dtype)

    def forward(self: Module, x, *args, **kwargs):
        skip = False
        network: Network = self.network_ref()
        if network.is_lorm:
            # we are doing lorm
            return self.lorm_forward(x, *args, **kwargs)

        # skip if not active
        if not network.is_active:
            skip = True

        # skip if is merged in
        if network.is_merged_in:
            skip = True

        # skip if multiplier is 0
        if network._multiplier == 0:
            skip = True

        if skip:
            # network is not active, avoid doing anything
            return self.org_forward(x, *args, **kwargs)

        # if self.__class__.__name__ == "DoRAModule":
        #     # return dora forward
        #     return self.dora_forward(x, *args, **kwargs)
        
        if self.__class__.__name__ == "LokrModule":
            return self._call_forward(x)

        x_for_org = x
        if isinstance(x, QTensor):
            x = x.dequantize()
        # compute at the parameter dtype: with train-dtype params (bf16 on
        # Blackwell) this is a no-op and every LoRA GEMM runs bf16 tensor
        # cores; an fp32-param network keeps fp32 compute as before.
        lora_input = x.to(self.lora_down.weight.dtype)
        multiplier = self.network_ref().torch_multiplier

        lora_batch_size = lora_input.size(0)
        multiplier_batch_size = multiplier.size(0)
        if lora_batch_size != multiplier_batch_size:
            # Packed ragged streams (opt-in): pick the published row->sample
            # map matching this module's rows (a packed forward sets these
            # around itself; see set_multiplier_rows). Otherwise the
            # original uniform interleave, byte-for-byte unchanged.
            rows = next(
                (r for r in _MULTIPLIER_ROWS if r.numel() == lora_batch_size),
                None,
            )
            if rows is not None:
                multiplier = multiplier[rows]
            else:
                num_interleaves = lora_batch_size // multiplier_batch_size
                # todo check if this is correct, do we just concat when doing cfg?
                multiplier = multiplier.repeat_interleave(num_interleaves)

        # LoRA outputs a rank activation when dim==3 (no locon scalar):
        # _call_forward folds the multiplier there before lora_up, so the
        # (out_features, batch) broadcast multiply below never runs.
        fold_batch = lora_input.dim() == 3 and not hasattr(self, 'scalar')
        # The packed dim-2 training stream (H3) folds the same way: the rank
        # activation is handed to the convrot dequant epilogue, which deletes
        # the full-width up-projection GEMM and the output-side multiply on
        # every convrot linear. Offered only with an exact-broadcast
        # multiplier (scalar or per-row, checked on host metadata).
        fold_2d = (
            lora_input.dim() == 2
            and not hasattr(self, 'scalar')
            and (multiplier.numel() == 1 or multiplier.size(0) == lora_batch_size)
        )
        # On convrot-int8 STE layers the up-projection itself folds into the
        # dequant epilogue kernel: the rank activation and up weight are passed
        # INTO the org forward (cr8_lora=) so the compiled/checked call has no
        # attribute side channel. The predicate below must equal the wrapper's
        # own fold gate (int8 GEMM branch of OstrisQuantizer.forward +
        # _linear_ste's qdata/rank checks); disagreement raises there, it can
        # never silently drop the LoRA term.
        epilogue_target = (
            (fold_batch or fold_2d)
            and self.__class__.__name__ == "LoRAModule"
            and self.lora_up.bias is None
            and type(self.org_module[0]).__name__ == "OstrisLinear"
        )
        res = self._call_forward(
            lora_input,
            # identity multiplier: hand nothing to the fold paths and let the
            # elision in _call_forward skip the multiply (see _scale_is_one)
            batch_scale=None if getattr(self.network_ref(), "_multiplier_is_one", False)
            else (multiplier if (fold_batch or epilogue_target) else None),
            return_rank=epilogue_target,
        )
        if epilogue_target:
            lora_output, is_rank = res
        else:
            lora_output = res

        org_forwarded = None
        cr8_fold = False
        cr8_handoff = False
        if epilogue_target and is_rank and torch.is_tensor(lora_output):
            rank = lora_output.shape[-1]
            if rank & (rank - 1) == 0 and rank <= 64:
                # the fold may be offered only when the NEXT LINK IN THE CALL
                # CHAIN consumes it: org_forward is the bound method apply_to
                # captured (lora_special.py:133), and a stacked wrapper's link
                # is that same methodref shared with its own org_forward, so
                # re-passing cr8_lora down it raises duplicate-kwarg at
                # OstrisLinear.forward (assistant + training lora on one
                # convrot linear). __self__ is the true recipient; when it is
                # the OstrisLinear itself this is exactly the old predicate.
                next_link = getattr(self.org_forward, "__self__", None)
                from toolkit.util.convrot_quant import _int8_gemm_supported
                if (
                    getattr(next_link, "is_ostris_quantized", False)
                    and getattr(next_link.ostris_quantizer, "accepts_cr8_lora", False)
                ):
                    cr8_fold = (
                        getattr(next_link, "cr8_qdata", None) is not None
                        and x_for_org.requires_grad
                        and _int8_gemm_supported(x_for_org.device)
                    )
                elif (
                    next_link is not None
                    and type(next_link).__name__ == "LoRAModule"
                    and getattr(next_link, "lora_up", None) is not None
                    and next_link.lora_up.bias is None
                ):
                    # stacked on another LoRA (assistant under the training
                    # adapter on the same convrot linear): hand the rank
                    # activation DOWN instead of adding on top. The inner
                    # module folds its own term into the STE epilogue and
                    # forwards ours alongside it as cr8_lora2 (two terms,
                    # one kernel), so this module's up-projection GEMM and
                    # the base_out + delta add both go away. Validity is
                    # verified against the INNER module's own fold predicate
                    # -- one level down must land on the quantized linear;
                    # a deeper stack simply keeps the plain add.
                    inner_link = getattr(
                        getattr(next_link, "org_forward", None), "__self__", None
                    )
                    cr8_handoff = (
                        getattr(inner_link, "is_ostris_quantized", False)
                        and getattr(
                            inner_link.ostris_quantizer, "accepts_cr8_lora2", False
                        )
                        and getattr(inner_link, "cr8_qdata", None) is not None
                        and x_for_org.requires_grad
                        and _int8_gemm_supported(x_for_org.device)
                    )
        if cr8_fold:
            # kwargs may already carry an inherited cr8_lora from a stacked
            # outer module; it becomes the epilogue's SECOND term.
            inherited = kwargs.pop("cr8_lora", None)
            if inherited is not None:
                return self.org_forward(
                    x_for_org,
                    *args,
                    cr8_lora=(lora_output.reshape(-1, rank), self.lora_up.weight),
                    cr8_lora2=inherited,
                    **kwargs,
                )
            return self.org_forward(
                x_for_org,
                *args,
                cr8_lora=(lora_output.reshape(-1, rank), self.lora_up.weight),
                **kwargs,
            )
        if cr8_handoff:
            # the inner module's own fold return merges this into cr8_lora2;
            # if the inner fold ever degrades, kwargs keep flowing so the
            # outer term still reaches the STE epilogue as cr8_lora.
            return self.org_forward(
                x_for_org,
                *args,
                cr8_lora=(lora_output.reshape(-1, rank), self.lora_up.weight),
                **kwargs,
            )

        org_forwarded = self.org_forward(x_for_org, *args, **kwargs)

        if not torch.is_tensor(lora_output):
            return org_forwarded + lora_output

        if epilogue_target and is_rank:
            lora_output = self.lora_up(lora_output)

        if fold_batch or (epilogue_target and is_rank):
            # multiplier and scale already landed (on the rank activation in
            # _call_forward) for every rank-return path; re-applying them
            # here would double-count
            scaled_lora_output = lora_output
        else:
            scaled_lora_output = broadcast_and_multiply(lora_output, multiplier)
        scaled_lora_output = scaled_lora_output.to(org_forwarded.dtype)

        if self.__class__.__name__ == "DoRAModule":
            # ref https://github.com/huggingface/peft/blob/1e6d1d73a0850223b0916052fd8d2382a90eae5a/src/peft/tuners/lora/layer.py#L417
            # x = dropout(x)
            # todo this wont match the dropout applied to the lora
            if isinstance(self.dropout, nn.Dropout) or isinstance(self.dropout, nn.Identity):
                lx = self.dropout(x)
            # normal dropout
            elif self.dropout is not None and self.training:
                lx = torch.nn.functional.dropout(x, p=self.dropout)
            else:
                lx = x
            lora_weight = self.lora_up.weight @ self.lora_down.weight
            # scale it here
            # todo handle our batch split scalers for slider training. For now take the mean of them
            scale = multiplier.mean()
            scaled_lora_weight = lora_weight * scale
            scaled_lora_output = scaled_lora_output + self.apply_dora(lx, scaled_lora_weight).to(org_forwarded.dtype)

        try:
            if not org_forwarded.requires_grad:
                # sampling path: the linear's fresh output is this add's only
                # live reference to it, so accumulate in place. Otherwise the
                # m×n result needs a third full-size block coexisting with
                # the org and lora_up outputs (GB-scale at fl2va video row
                # counts). A graph-tracked tensor (training) keeps the out-
                # of-place add; autograd owns that memory's contract.
                org_forwarded.add_(scaled_lora_output.to(org_forwarded.dtype))
                x = org_forwarded
            else:
                x = org_forwarded + scaled_lora_output
        except RuntimeError as e:
            print(e)
            print(org_forwarded.size())
            print(scaled_lora_output.size())
            raise e
        return x

    def enable_gradient_checkpointing(self: Module):
        self.is_checkpointing = True

    def disable_gradient_checkpointing(self: Module):
        self.is_checkpointing = False

    def _get_base_qtype(self: Module):
        # the qtype string the base model was quantized with (so we can re-quantize after merging), or None
        network = self.network_ref()
        base_ref = getattr(network, 'base_model_ref', None)
        base = base_ref() if base_ref is not None else None
        return getattr(getattr(base, 'model_config', None), 'qtype', None)

    @torch.no_grad()
    def merge_out(self: Module, merge_out_weight=1.0):
        # make sure it is positive
        merge_out_weight = abs(merge_out_weight)
        # merging out is just merging in the negative of the weight
        self.merge_in(merge_weight=-merge_out_weight)

    @torch.no_grad()
    def merge_in(self: Module, merge_weight=1.0):
        if not self.can_merge_in:
            return
        # get up/down weight
        if self.full_rank:
            up_weight = None
        else:
            up_weight = self.lora_up.weight.clone().float()
        down_weight = self.lora_down.weight.clone().float()

        # a zero delta merges to identity: skip entirely. On quantized bases a
        # "merge" is dequantize -> add -> requantize, which is not lossless (the
        # scales resample), so an untrained module merging zero would still
        # perturb the base weights the first time.
        if self.full_rank:
            if not down_weight.any():
                return
        elif not up_weight.any() or not down_weight.any():
            return

        weight_key = "weight"
        from toolkit.util.quantize import is_quantized_tensor
        om = self.org_module[0]
        org_sd = None
        if not getattr(om, "is_ostris_quantized", False):
            # extract weight from org_module (also dequantizes OstrisLinear, so
            # only fetched on the non-ostris paths that actually use it)
            org_sd = om.state_dict()
            # todo find a way to merge in weights when doing quantized model
            if 'weight._data' in org_sd:
                # quantized weight
                return
        if getattr(om, "is_ostris_quantized", False):
            # fp32 dequant straight from the backend. The bf16 weight property
            # would re-round the reconstruction, and requantizing that resamples
            # every row scale with bf16 error — repeated merge cycles walk the
            # weights (~0.1% output drift per cycle per layer)
            is_ao_quantized = True
            orig_dtype = om.ostris_orig_dtype
            weight = om.ostris_quantizer.dequantize(om)
        else:
            org_weight = om.weight
            is_ao_quantized = is_quantized_tensor(org_weight)
            orig_dtype = org_weight.dtype
            # dequantize torchao weights so the delta can be merged in full precision
            weight = (org_weight.dequantize() if is_ao_quantized else org_weight).float()

        multiplier = merge_weight
        scale = self.scale
        # handle trainable scaler method locon does
        if hasattr(self, 'scalar'):
            scale = scale * self.scalar

        weight_device = weight.device
        if weight.device != down_weight.device:
            weight = weight.to(down_weight.device)
        if isinstance(scale, torch.Tensor) and scale.device != down_weight.device:
            scale = scale.to(down_weight.device)
        # merge weight
        if self.full_rank:
            weight = weight + multiplier * down_weight * scale
        elif len(weight.size()) == 2:
            # linear
            weight = weight + multiplier * (up_weight @ down_weight) * scale
        elif down_weight.size()[2:4] == (1, 1):
            # conv2d 1x1
            weight = (
                    weight
                    + multiplier
                    * (up_weight.squeeze(3).squeeze(2) @ down_weight.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                    * scale
            )
        else:
            # conv2d 3x3
            conved = torch.nn.functional.conv2d(down_weight.permute(1, 0, 2, 3), up_weight).permute(1, 0, 2, 3)
            # print(conved.size(), weight.size(), module.stride, module.padding)
            weight = weight + multiplier * conved * scale

        # write the merged weight back, re-quantizing if the original was torchao quantized so the
        # model stays quantized across continuous merge/reset cycles
        if is_ao_quantized:
            from toolkit.util.quantize import get_torchao_config, requantize_module_weight
            config = get_torchao_config(self._get_base_qtype())
            if config is None and not getattr(self.org_module[0], "is_ostris_quantized", False):
                # ostris-quantized layers re-quantize through their own backend
                # (requantize_module_weight) and need no torchao config
                print_once(f"Warning: merging into quantized layer {getattr(self, 'lora_name', '?')} "
                           f"without a known qtype; it will be left dequantized")
            requantize_module_weight(self.org_module[0], weight.to(weight_device), orig_dtype, config)
        else:
            org_sd[weight_key] = weight.to(weight_device, orig_dtype)
            self.org_module[0].load_state_dict(org_sd)

    def reset_weights(self: Module):
        # reset the weights to zero
        org_sd = self.state_dict()
        for key in org_sd.keys():
            # only reset lora up
            if 'lora_up' in key:
                org_sd[key] = torch.zeros_like(org_sd[key])
        self.load_state_dict(org_sd)

    def setup_lorm(self: Module, state_dict: Optional[Dict[str, Any]] = None):
        # LoRM (Low Rank Middle) is a method reduce the number of parameters in a module while keeping the inputs and
        # outputs the same. It is basically a LoRA but with the original module removed

        # if a state dict is passed, use those weights instead of extracting
        # todo load from state dict
        network: Network = self.network_ref()
        lorm_config = network.network_config.lorm_config.get_config_for_module(self.lora_name)

        extract_mode = lorm_config.extract_mode
        extract_mode_param = lorm_config.extract_mode_param
        parameter_threshold = lorm_config.parameter_threshold
        self.extract_weight(
            extract_mode=extract_mode,
            extract_mode_param=extract_mode_param
        )


class ToolkitNetworkMixin:
    def __init__(
            self: Network,
            *args,
            train_text_encoder: Optional[bool] = True,
            train_unet: Optional[bool] = True,
            is_sdxl=False,
            is_v2=False,
            is_ssd=False,
            is_vega=False,
            network_config: Optional[NetworkConfig] = None,
            is_lorm=False,
            **kwargs
    ):
        self.train_text_encoder = train_text_encoder
        self.train_unet = train_unet
        self.is_checkpointing = False
        self._multiplier: float = 1.0
        self.is_active: bool = False
        self.is_sdxl = is_sdxl
        self.is_ssd = is_ssd
        self.is_vega = is_vega
        self.is_v2 = is_v2
        self.is_v1 = not is_v2 and not is_sdxl and not is_ssd and not is_vega
        self.is_merged_in = False
        self.is_lorm = is_lorm
        self.network_config: NetworkConfig = network_config
        self.module_losses: List[torch.Tensor] = []
        self.lorm_train_mode: Literal['local', None] = None
        self.can_merge_in = not is_lorm
        # will prevent optimizer from loading as it will have double states
        self.did_change_weights = False

    def get_keymap(self: Network, force_weight_mapping=False):
        use_weight_mapping = False

        if self.is_ssd:
            keymap_tail = 'ssd'
            use_weight_mapping = True
        elif self.is_vega:
            keymap_tail = 'vega'
            use_weight_mapping = True
        elif self.is_sdxl:
            keymap_tail = 'sdxl'
        elif self.is_v2:
            keymap_tail = 'sd2'
        else:
            keymap_tail = 'sd1'
            # todo double check this
            # use_weight_mapping = True

        if force_weight_mapping:
            use_weight_mapping = True

        # load keymap
        keymap_name = f"stable_diffusion_locon_{keymap_tail}.json"
        if use_weight_mapping:
            keymap_name = f"stable_diffusion_{keymap_tail}.json"

        keymap_path = os.path.join(KEYMAPS_ROOT, keymap_name)

        keymap = None
        # check if file exists
        if os.path.exists(keymap_path):
            with open(keymap_path, 'r') as f:
                keymap = json.load(f)['ldm_diffusers_keymap']

        if use_weight_mapping and keymap is not None:
            # get keymap from weights
            keymap = get_lora_keymap_from_model_keymap(keymap)

        # upgrade keymaps for DoRA
        if self.network_type.lower() == 'dora':
            if keymap is not None:
                new_keymap = {}
                for ldm_key, diffusers_key in keymap.items():
                    ldm_key = ldm_key.replace('.alpha', '.magnitude')
                    # ldm_key = ldm_key.replace('.lora_down.weight', '.lora_down')
                    # ldm_key = ldm_key.replace('.lora_up.weight', '.lora_up')

                    diffusers_key = diffusers_key.replace('.alpha', '.magnitude')
                    # diffusers_key = diffusers_key.replace('.lora_down.weight', '.lora_down')
                    # diffusers_key = diffusers_key.replace('.lora_up.weight', '.lora_up')

                    new_keymap[ldm_key] = diffusers_key

                keymap = new_keymap

        return keymap
    
    def get_state_dict(self: Network, extra_state_dict=None, dtype=torch.float16):
        keymap = self.get_keymap()

        save_keymap = {}
        if keymap is not None:
            for ldm_key, diffusers_key in keymap.items():
                #  invert them
                save_keymap[diffusers_key] = ldm_key

        state_dict = self.state_dict()
        save_dict = OrderedDict()

        for key in list(state_dict.keys()):
            v = state_dict[key]
            v = v.detach().clone().to("cpu").to(dtype)
            save_key = save_keymap[key] if key in save_keymap else key
            save_dict[save_key] = v
            del state_dict[key]

        if extra_state_dict is not None:
            # add extra items to state dict
            for key in list(extra_state_dict.keys()):
                v = extra_state_dict[key]
                v = v.detach().clone().to("cpu").to(dtype)
                save_dict[key] = v

        if self.peft_format:
            # lora_down = lora_A
            # lora_up = lora_B
            # no alpha

            new_save_dict = {}
            for key, value in save_dict.items():
                # lokr needs alpha
                if key.endswith('.alpha') and self.network_type.lower() != "lokr":
                    continue
                new_key = key
                new_key = new_key.replace('lora_down', 'lora_A')
                new_key = new_key.replace('lora_up', 'lora_B')
                # replace all $$ with .
                new_key = new_key.replace('$$', '.')
                new_save_dict[new_key] = value

            save_dict = new_save_dict
        
                
        if self.network_type.lower() == "lokr" and self.use_old_lokr_format:
            new_save_dict = {}
            for key, value in save_dict.items():
                # lora_transformer_transformer_blocks_7_attn_to_v.lokr_w1 to lycoris_transformer_blocks_7_attn_to_v.lokr_w1
                new_key = key
                new_key = new_key.replace('lora_transformer_', 'lycoris_')
                new_save_dict[new_key] = value

            save_dict = new_save_dict
        
        if self.base_model_ref is not None:
            save_dict = self.base_model_ref().convert_lora_weights_before_save(save_dict)
        return save_dict

    def save_weights(
            self: Network,
            file, dtype=torch.float16,
            metadata=None,
            extra_state_dict: Optional[OrderedDict] = None
    ):
        save_dict = self.get_state_dict(extra_state_dict=extra_state_dict, dtype=dtype)
        
        if metadata is not None and len(metadata) == 0:
            metadata = None

        if metadata is None:
            metadata = OrderedDict()
        metadata = add_model_hash_to_meta(save_dict, metadata)
        # let the model handle the saving
        
        if self.base_model_ref is not None and hasattr(self.base_model_ref(), 'save_lora'):
            # call the base model save lora method
            self.base_model_ref().save_lora(save_dict, file, metadata)
            return
        
        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import save_file
            save_file(save_dict, file, metadata)
        else:
            torch.save(save_dict, file)

    def load_weights(self: Network, file, force_weight_mapping=False):
        # allows us to save and load to and from ldm weights
        keymap = self.get_keymap(force_weight_mapping)
        keymap = {} if keymap is None else keymap

        if isinstance(file, str):
            if self.base_model_ref is not None and hasattr(self.base_model_ref(), 'load_lora'):
                # call the base model load lora method
                weights_sd = self.base_model_ref().load_lora(file)
            else:
                if os.path.splitext(file)[1] == ".safetensors":
                    from safetensors.torch import load_file
                    weights_sd = load_file(file)
                else:
                    weights_sd = torch.load(file, map_location="cpu")
        else:
            # probably a state dict
            weights_sd = file
        
        if self.base_model_ref is not None:
            weights_sd = self.base_model_ref().convert_lora_weights_before_load(weights_sd)

        load_sd = OrderedDict()
        for key, value in weights_sd.items():
            load_key = keymap[key] if key in keymap else key
            # replace old double __ with single _
            if self.is_pixart:
                load_key = load_key.replace('__', '_')

            if self.peft_format:
                # lora_down = lora_A
                # lora_up = lora_B
                # no alpha
                if load_key.endswith('.alpha') and self.network_type.lower() != "lokr":
                    continue
                load_key = load_key.replace('lora_A', 'lora_down')
                load_key = load_key.replace('lora_B', 'lora_up')
                # replace all . with $$
                load_key = load_key.replace('.', '$$')
                load_key = load_key.replace('$$lora_down$$', '.lora_down.')
                load_key = load_key.replace('$$lora_up$$', '.lora_up.')
                # full weight modules store their delta as `.diff` / `.diff_b` (anchored at the
                # end so this is a no-op for any non-full-weight key)
                if load_key.endswith('$$diff'):
                    load_key = load_key[:-len('$$diff')] + '.diff'
                elif load_key.endswith('$$diff_b'):
                    load_key = load_key[:-len('$$diff_b')] + '.diff_b'

                # patch lokr, not sure why we need to but whatever
                if self.network_type.lower() == "lokr":
                    load_key = load_key.replace('$$lokr_w1', '.lokr_w1')
                    load_key = load_key.replace('$$lokr_w2', '.lokr_w2')
                    if load_key.endswith('$$alpha'):
                        load_key = load_key[:-7] + '.alpha'
            
            if self.network_type.lower() == "lokr":
                # lora_transformer_transformer_blocks_7_attn_to_v.lokr_w1 to lycoris_transformer_blocks_7_attn_to_v.lokr_w1
                load_key = load_key.replace('lycoris_', 'lora_transformer_')

            load_sd[load_key] = value

        # extract extra items from state dict
        current_state_dict = self.state_dict()
        extra_dict = OrderedDict()
        to_delete = []
        for key in list(load_sd.keys()):
            if key not in current_state_dict:
                extra_dict[key] = load_sd[key]
                to_delete.append(key)
            elif "lora_down" in key or "lora_up" in key:
                # handle expanding/shrinking LoRA (linear only)
                if len(load_sd[key].shape) == 2:
                    load_value = load_sd[key]                 # from checkpoint
                    blank_val = current_state_dict[key]       # shape we need in the target model
                    tgt_h, tgt_w = blank_val.shape
                    src_h, src_w = load_value.shape

                    if (src_h, src_w) == (tgt_h, tgt_w):
                        # shapes already match: keep original
                        pass

                    elif "lora_down" in key and src_h < tgt_h:
                        print_once(f"Expanding {key} from {load_value.shape} to {blank_val.shape}")
                        new_val = torch.zeros((tgt_h, tgt_w), device=load_value.device, dtype=load_value.dtype)
                        new_val[:src_h, :src_w] = load_value  # src_w should already match
                        load_sd[key] = new_val
                        self.did_change_weights = True

                    elif "lora_up" in key and src_w < tgt_w:
                        print_once(f"Expanding {key} from {load_value.shape} to {blank_val.shape}")
                        new_val = torch.zeros((tgt_h, tgt_w), device=load_value.device, dtype=load_value.dtype)
                        new_val[:src_h, :src_w] = load_value  # src_h should already match
                        load_sd[key] = new_val
                        self.did_change_weights = True

                    elif "lora_down" in key and src_h > tgt_h:
                        print_once(f"Shrinking {key} from {load_value.shape} to {blank_val.shape}")
                        load_sd[key] = load_value[:tgt_h, :tgt_w]
                        self.did_change_weights = True

                    elif "lora_up" in key and src_w > tgt_w:
                        print_once(f"Shrinking {key} from {load_value.shape} to {blank_val.shape}")
                        load_sd[key] = load_value[:tgt_h, :tgt_w]
                        self.did_change_weights = True

                    else:
                        # unexpected mismatch (e.g., both dims differ in a way that doesn't match lora_up/down semantics)
                        raise ValueError(f"Unhandled LoRA shape change for {key}: src={load_value.shape}, tgt={blank_val.shape}")

        for key in to_delete:
            del load_sd[key]

        if to_delete:
            # checkpoint keys the network has no tensor for; they are dropped.
            # (They are not the failure-signal they look like: the tensors
            # that go unfed are counted after the load below.)
            print(f"Ignored checkpoint keys: {to_delete}")
        if len(to_delete) > 0 and self.is_v1 and not force_weight_mapping and not (
                len(to_delete) == 1 and 'emb_params' in to_delete):
            print(" Attempting to load with forced keymap")
            return self.load_weights(file, force_weight_mapping=True)

        info = self.load_state_dict(load_sd, False)
        # strict=False hides the other half: network tensors the file did not
        # cover keep their init values (up-projections are zero-initialised,
        # so those modules contribute exactly nothing, silently). Report
        # coverage by name. Keys routed through extra_dict (emb_params,
        # slider tables) are filled by the caller and are not a gap.
        param_names = {n for n, _ in self.named_parameters()}
        gap = [k for k in info.missing_keys if k in param_names and k not in extra_dict]
        label = os.path.basename(file) if isinstance(file, str) else "state dict"
        print(
            f"LoRA weights loaded from {label}: "
            f"{len(param_names) - len(gap)}/{len(param_names)} weight tensors"
        )
        if gap:
            print(
                f"WARNING: {len(gap)} weight tensors received no data from {label} "
                f"and keep their init values: {gap[:8]}"
            )
        if len(extra_dict.keys()) == 0:
            extra_dict = None
        return extra_dict

    @torch.no_grad()
    def _update_torch_multiplier(self: Network):
        # builds a tensor for fast usage in the forward pass of the network modules
        # without having to set it in every single module every time it changes
        multiplier = self._multiplier
        # get first module
        try:
            first_module = self.get_all_modules()[0]
        except IndexError:
            raise ValueError("There are not any lora modules in this network. Check your config and try again")
        
        if hasattr(first_module, 'lora_down'):
            device = first_module.lora_down.weight.device
            dtype = first_module.lora_down.weight.dtype
            if hasattr(first_module.lora_down, '_memory_management_device'):
                device = first_module.lora_down._memory_management_device
        elif hasattr(first_module, 'lokr_w1'):
            device = first_module.lokr_w1.device
            dtype = first_module.lokr_w1.dtype
            if hasattr(first_module.lokr_w1, '_memory_management_device'):
                device = first_module.lokr_w1._memory_management_device
        elif hasattr(first_module, 'lokr_w1_a'):
            device = first_module.lokr_w1_a.device
            dtype = first_module.lokr_w1_a.dtype
            if hasattr(first_module.lokr_w1_a, '_memory_management_device'):
                device = first_module.lokr_w1_a._memory_management_device
        elif hasattr(first_module, 'diff'):
            # full weight module
            device = first_module.diff.device
            dtype = first_module.diff.dtype
        else:
            raise ValueError("Unknown module type")
        with torch.no_grad():
            tensor_multiplier = None
            if isinstance(multiplier, int) or isinstance(multiplier, float):
                tensor_multiplier = torch.tensor((multiplier,)).to(device, dtype=dtype)
            elif isinstance(multiplier, list):
                tensor_multiplier = torch.tensor(multiplier).to(device, dtype=dtype)
            elif isinstance(multiplier, torch.Tensor):
                tensor_multiplier = multiplier.clone().detach().to(device, dtype=dtype)

            self.torch_multiplier = tensor_multiplier.clone().detach()
            # Host-side identity flag consumed by the module fold elision.
            # The sync float() runs once per multiplier WRITE, never per step.
            if isinstance(multiplier, (int, float)):
                self._multiplier_is_one = float(multiplier) == 1.0
            else:
                tm = self.torch_multiplier
                self._multiplier_is_one = tm.numel() == 1 and float(tm) == 1.0

    @property
    def multiplier(self) -> Union[float, List[float], List[List[float]]]:
        return self._multiplier

    @multiplier.setter
    def multiplier(self, value: Union[float, List[float], List[List[float]]]):
        # it takes time to update all the multipliers, so we only do it if the value has changed
        if self._multiplier == value:
            return
        # if we are setting a single value but have a list, keep the list if every item is the same as value
        self._multiplier = value
        self._update_torch_multiplier()

    # called when the context manager is entered
    # ie: with network:
    def __enter__(self: Network):
        self.is_active = True

    def __exit__(self: Network, exc_type, exc_value, tb):
        self.is_active = False

    def force_to(self: Network, device, dtype):
        self.to(device, dtype)
        loras = []
        if hasattr(self, 'unet_loras'):
            loras += self.unet_loras
        if hasattr(self, 'text_encoder_loras'):
            loras += self.text_encoder_loras
        for lora in loras:
            lora.to(device, dtype)

    def get_all_modules(self: Network) -> List[Module]:
        loras = []
        if hasattr(self, 'unet_loras'):
            loras += self.unet_loras
        if hasattr(self, 'text_encoder_loras'):
            loras += self.text_encoder_loras
        return loras

    def _update_checkpointing(self: Network):
        for module in self.get_all_modules():
            if self.is_checkpointing:
                module.enable_gradient_checkpointing()
            else:
                module.disable_gradient_checkpointing()

    def enable_gradient_checkpointing(self: Network):
        # not supported
        self.is_checkpointing = True
        self._update_checkpointing()

    def disable_gradient_checkpointing(self: Network):
        # not supported
        self.is_checkpointing = False
        self._update_checkpointing()
    
    def reset_weights(self: Network):
        for module in self.get_all_modules():
            module.reset_weights()

    def merge_in(self, merge_weight=1.0):
        if self.network_type.lower() == 'dora':
            return
        self.is_merged_in = True
        for module in self.get_all_modules():
            module.merge_in(merge_weight)

    def merge_out(self: Network, merge_weight=1.0):
        if not self.is_merged_in:
            return
        self.is_merged_in = False
        for module in self.get_all_modules():
            module.merge_out(merge_weight)

    def extract_weight(
            self: Network,
            extract_mode: ExtractMode = "existing",
            extract_mode_param: Union[int, float] = None,
    ):
        if extract_mode_param is None:
            raise ValueError("extract_mode_param must be set")
        for module in tqdm(self.get_all_modules(), desc="Extracting weights"):
            module.extract_weight(
                extract_mode=extract_mode,
                extract_mode_param=extract_mode_param
            )

    def setup_lorm(self: Network, state_dict: Optional[Dict[str, Any]] = None):
        for module in tqdm(self.get_all_modules(), desc="Extracting LoRM"):
            module.setup_lorm(state_dict=state_dict)

    def calculate_lorem_parameter_reduction(self):
        params_reduced = 0
        for module in self.get_all_modules():
            num_orig_module_params = count_parameters(module.org_module[0])
            num_lorem_params = count_parameters(module.lora_down) + count_parameters(module.lora_up)
            params_reduced += (num_orig_module_params - num_lorem_params)

        return params_reduced
