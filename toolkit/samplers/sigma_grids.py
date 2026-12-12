"""Sigma-grid generators for sample-time schedules.

The job's ``sample.scheduler`` / ``sample.shift`` settings reach model
sampling code as a grid produced here. Every grid obeys one contract: a
strictly decreasing list of floats, first entry 1.0, last entry 0.0, length
``steps + 1``, where ``steps`` is the number of model evaluations. Loop-side
details stay per model: the velocity sign convention and the conversion of
sigma into the model's forward timestep space (``t = 1 - sigma`` in 0-1 vs
``sigma * 1000``) differ across the fleet, so ``make_grid`` returns plain
python floats and each loop keeps its own conversion.

Adding a schedule is one function plus one ``SCHEDULES`` entry.
"""

from typing import Callable, Dict, List, Optional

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
    # call sites pass the whole schedule-settings dict; parameters the
    # selected generator does not consume (None-valued) are dropped here
    # rather than silently ignored inside a generator.
    params = {k: v for k, v in params.items() if v is not None}
    grid = fn(steps, **params)
    return [float(v) for v in grid]
