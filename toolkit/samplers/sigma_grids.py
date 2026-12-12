"""Sigma-grid generators and integrator registry for sample-time schedules.

The job's ``sample.sampler`` / ``sample.scheduler`` / ``sample.shift``
settings reach model sampling code through this module. Grids obey one
contract: a strictly decreasing list of floats, first entry 1.0, last
entry 0.0, length ``steps + 1``, where ``steps`` is the number of model
evaluations. Integrators are selected by ``resolve_sampler`` from the
``SAMPLERS`` registry; a model loop calls the returned ``step`` on each
iteration and carries no sampler-name knowledge of its own. Loop-side
details stay per model: the velocity sign convention and the conversion
of sigma into the model's forward timestep space (``t = 1 - sigma`` in
0-1 vs ``sigma * 1000``) differ across the fleet, so ``make_grid``
returns plain python floats and each loop keeps its own conversion.

Adding a schedule or an integrator is one function plus one registry
entry.
"""

from typing import Callable, Dict, List, Optional

import inspect

import torch


def _grid_dtype(dtype) -> torch.dtype:
    # pin float32 rather than torch's global default, which training code
    # may have changed; a schedule grid never wants a reduced precision.
    return torch.float32 if dtype is None else dtype


def shift_sigma(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """The rational timeshift map S*s / (1 + (S-1)*s).

    This is the shared core of every flow-model grid in the repo: it fixes
    0 and 1 and is strictly monotone for S > 0. Models that parameterize
    their shift as a log-shift mu use S = e**mu.
    """
    s = float(shift)
    return (s * sigmas) / (1.0 + (s - 1.0) * sigmas)


def normal_grid(steps: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Uniform ladder from 1.0 to 0.0 with no shift."""
    return torch.linspace(1.0, 0.0, steps + 1, dtype=_grid_dtype(dtype))


# ComfyUI ModelSamplingFlux fixed token endpoints (nodes_model_advanced.py
# and model_sampling.py): mu interpolates linearly in token count between
# (256, base_shift) and (4096, max_shift).
FLUX_SHIFT_BASE_TOKENS = 256
FLUX_SHIFT_MAX_TOKENS = 4096


def flux_shift_grid(
    steps: int,
    base_shift: Optional[float] = None,
    max_shift: Optional[float] = None,
    seq_len: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """ComfyUI ModelSamplingFlux: mu linear in token count between
    (256, base_shift) and (4096, max_shift), then the uniform 1->0 ladder
    through the timeshift map at S = e**mu. The shift values are mu
    (log-shift), matching ComfyUI's flux_time_shift parameterization.
    """
    missing = [
        name for name, v in
        (("base_shift", base_shift), ("max_shift", max_shift), ("seq_len", seq_len))
        if v is None
    ]
    if missing:
        raise ValueError(f"flux_shift grid requires {', '.join(missing)}")
    mm = (float(max_shift) - float(base_shift)) / (
        FLUX_SHIFT_MAX_TOKENS - FLUX_SHIFT_BASE_TOKENS
    )
    b = float(base_shift) - mm * FLUX_SHIFT_BASE_TOKENS
    mu = int(seq_len) * mm + b
    return shifted_grid(steps, mu=mu, dtype=dtype)


def shifted_grid(
    steps: int,
    shift: Optional[float] = None,
    mu: Optional[float] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Uniform ladder through the timeshift map.

    Takes either the shift factor S or its log-shift mu (S = e**mu). The mu
    form is the one the exponential-shift models carry in their checkpoints
    and configs.
    """
    if shift is None and mu is None:
        raise ValueError("shifted grid requires either shift or mu")
    if shift is not None and mu is not None:
        raise ValueError("shifted grid takes shift or mu, not both")
    if mu is not None:
        shift = float(torch.exp(torch.tensor(float(mu))))
    return shift_sigma(normal_grid(steps, dtype=dtype), shift)


def simple_grid(
    steps: int,
    shift: Optional[float] = None,
    table_n: int = 1000,
    dtype: Optional[torch.dtype] = None,
) -> List[float]:
    """ComfyUI ``simple_scheduler``: build the model family's 1000-entry
    shifted-sigma table (``ModelSamplingDiscreteFlow``: time_snr_shift),
    take ``steps`` entries at uniform index spacing, and close with 0.0.

    The table is computed in float64 before sampling, matching the
    reference implementation; the grid values reach loops as python floats.
    """
    if shift is None:
        raise ValueError("simple grid requires shift")
    if table_n < steps:
        raise ValueError(f"table_n ({table_n}) must be >= steps ({steps})")
    n = int(table_n)
    tt = torch.arange(1, n + 1, dtype=torch.float64) / n
    table = shift_sigma(tt, shift)
    ss = n / steps
    grid = [float(table[-(1 + int(x * ss))]) for x in range(steps)]
    grid.append(0.0)
    return grid


SCHEDULES: Dict[str, Callable] = {
    "normal": normal_grid,
    "shifted": shifted_grid,
    "simple": simple_grid,
    "flux_shift": flux_shift_grid,
}


def schedule_names() -> List[str]:
    return sorted(SCHEDULES)


def make_grid(name: str, steps: int, **params) -> List[float]:
    """Build the sigma grid a sampler walks.

    ``name`` selects a generator from ``SCHEDULES``; remaining keyword
    arguments pass through (``shift``, ``mu``, ``dtype``, and any
    schedule-specific parameters). Unknown names raise, listing what is
    available.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")
    fn = SCHEDULES.get(name)
    if fn is None:
        raise ValueError(
            f"Unknown sample scheduler {name!r}. Known schedules: {schedule_names()}"
        )
    # callers pass the whole schedule-settings dict; a generator consumes
    # the fields it declares -- None-valued parameters and keys the
    # generator does not declare are dropped (a schedule ignores fields it
    # does not use), while a missing REQUIRED value still raises inside the
    # generator rather than being silently ignored
    params = {k: v for k, v in params.items() if v is not None}
    sig = inspect.signature(fn)
    if not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        declared = set(sig.parameters) - {"steps"}
        params = {k: v for k, v in params.items() if k in declared}
    grid = fn(steps, **params)
    return [float(v) for v in grid]


# --------------------------------------------------------------------------
# Integrators (the sample.sampler axis)
# --------------------------------------------------------------------------


def euler_step(x, velocity, t, t_next):
    """Explicit Euler on the flow ODE: x + (t_next - t) * velocity.

    The toolkit velocity convention (velocity = (noisy - clean) / sigma,
    time runs 1 -> 0); ``t``/``t_next`` are consecutive grid entries, and
    either python floats or 0-d tensors are acceptable (the loop's dtype
    rules stay with the model).
    """
    return x + (t_next - t) * velocity


def euler_ancestral_step(x, velocity, t, t_next, noise=None):
    """k_diffusion sample_euler_ancestral (eta=1) in the toolkit velocity
    convention: split the step into a deterministic part down to
    sigma_down and add sigma_up * noise, matching ComfyUI's
    EulerAncestral sampler math (comfy/k_diffusion/sampling.py).

    ``noise`` is optional: loops that seed the global RNG per sample get
    deterministic draws from randn_like.
    """
    sigma = float(t) if not torch.is_tensor(t) else t
    sigma_next = float(t_next) if not torch.is_tensor(t_next) else t_next
    sigma_up = (
        sigma_next ** 2 * (sigma ** 2 - sigma_next ** 2) / sigma ** 2
    ) ** 0.5
    sigma_down = (sigma_next ** 2 - sigma_up ** 2) ** 0.5
    x = x + (sigma_down - sigma) * velocity
    if noise is None:
        noise = torch.randn_like(x)
    return x + sigma_up * noise


SAMPLERS: Dict[str, Callable] = {
    "euler": euler_step,
    "euler_ancestral": euler_ancestral_step,
}


def sampler_names() -> List[str]:
    return sorted(SAMPLERS)


def resolve_sampler(name: str):
    """Return the step function for the job's ``sample.sampler``.

    Models call this and use the result each iteration; the name list
    lives only in this registry. Missing or unknown names raise.
    """
    if name is None:
        raise ValueError(
            f"sample.sampler must be set in the config "
            f"(known samplers: {sampler_names()})"
        )
    step = SAMPLERS.get(name)
    if step is None:
        raise ValueError(
            f"Unknown sample sampler {name!r}. Known samplers: {sampler_names()}"
        )
    return step
