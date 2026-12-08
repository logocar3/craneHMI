"""Settings of the bounded, position-dependent ("spatial") cart friction profile.

Every full reset draws a new smooth, nonperiodic rail profile ΔF(x) and keeps it
for the whole episode. The same additive offset is applied to the effective
Coulomb (kinetic) and, by default, static cart friction thresholds of both
directions, *after* ageing, direction multipliers and ``friction_scale``:

    Fc(x, d) = Fc_baseline(d) + ΔF(x)      Fs(x, d) = Fs_baseline(d) + ΔF(x)

The whole spatial variation over the rail is bounded by
``max_peak_to_peak_N`` (≤ 1 N), i.e. |ΔF| ≤ max_peak_to_peak_N / 2. Its
amplitude is ``max_peak_to_peak_N × difficulty × severity`` with the per-episode
plant parameter ``spatial_friction_difficulty`` and a per-rail severity drawn
from ``severity_range``; it is further reduced to keep friction physical
(see ``cartpole_rl.research.spatial_friction``). Viscous friction is unchanged.

This module has no torch import, so configurations load without torch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from numbers import Integral, Real
from typing import Any, Mapping

INTERPOLATIONS = ("smoothstep", "pchip", "linear")
MAX_PEAK_TO_PEAK_N = 1.0
_RANGES = ("severity_range", "bump_lambda_range", "transition_lambda_range", "bump_amplitude_std_range",
           "typical_bump_width_m", "log_width_std_range", "bump_width_limits_m", "trend_std_range",
           "transition_amplitude_std_range", "transition_width_m")
_POSITIVE_RANGES = ("typical_bump_width_m", "bump_width_limits_m", "transition_width_m")
_UNIT_RANGES = ("severity_range",)


@dataclass(frozen=True)
class SpatialFrictionConfig:
    """Hierarchical random rail profile (one draw per environment and full reset)."""

    enabled: bool = False
    max_peak_to_peak_N: float = 1.0          # combined spatial Coulomb variation bound, ≤ 1 N
    grid_points: int = 1024                  # samples per rail, including both rail ends
    interpolation: str = "smoothstep"        # smoothstep (C1), pchip (C1, shape preserving) or linear (C0)
    raw_range_floor: float = 1.0             # tiny raw variations are not amplified to the full budget
    severity_range: tuple[float, float] = (0.0, 1.0)
    bump_lambda_range: tuple[float, float] = (0.0, 15.0)        # expected Gaussian bump count
    transition_lambda_range: tuple[float, float] = (0.0, 5.0)   # expected tanh transition count
    bump_count_cap: int = 48
    transition_count_cap: int = 24
    bump_amplitude_std_range: tuple[float, float] = (0.05, 1.0)
    typical_bump_width_m: tuple[float, float] = (0.03, 0.5)    # log-uniform
    log_width_std_range: tuple[float, float] = (0.1, 1.0)
    bump_width_limits_m: tuple[float, float] = (0.015, 0.8)    # clip of each bump width
    trend_std_range: tuple[float, float] = (0.0, 0.5)
    transition_amplitude_std_range: tuple[float, float] = (0.0, 0.8)
    transition_width_m: tuple[float, float] = (0.03, 0.25)     # log-uniform
    apply_to_static: bool = True             # False: only Coulomb; amplitude then fits below static friction
    resample_on_full_reset: bool = True      # False: each environment keeps its first rail for the run

    def __post_init__(self):
        for name in ("enabled", "apply_to_static", "resample_on_full_reset"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"spatial_friction.{name} must be true or false")
        value = self.max_peak_to_peak_N
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("spatial_friction.max_peak_to_peak_N must be a finite number")
        if not 0.0 <= value <= MAX_PEAK_TO_PEAK_N:
            raise ValueError(f"spatial_friction.max_peak_to_peak_N must be in [0, {MAX_PEAK_TO_PEAK_N:g}] N")
        object.__setattr__(self, "max_peak_to_peak_N", float(value))
        floor = self.raw_range_floor
        if isinstance(floor, bool) or not isinstance(floor, Real) or not math.isfinite(floor) or floor <= 0:
            raise ValueError("spatial_friction.raw_range_floor must be positive and finite")
        object.__setattr__(self, "raw_range_floor", float(floor))
        for name, low, high in (("grid_points", 2, 65536), ("bump_count_cap", 0, 512),
                                ("transition_count_cap", 0, 512)):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, Integral) or not low <= number <= high:
                raise ValueError(f"spatial_friction.{name} must be an integer in [{low}, {high}]")
            object.__setattr__(self, name, int(number))
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"spatial_friction.interpolation must be one of {', '.join(INTERPOLATIONS)}")
        for name in _RANGES:
            pair = getattr(self, name)
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item)
                           for item in pair)):
                raise ValueError(f"spatial_friction.{name} must be two finite numbers [minimum, maximum]")
            low, high = float(pair[0]), float(pair[1])
            if low > high:
                raise ValueError(f"spatial_friction.{name} minimum must not exceed maximum")
            if low < 0 or (name in _POSITIVE_RANGES and low <= 0):
                raise ValueError(f"spatial_friction.{name} must be "
                                 f"{'positive' if name in _POSITIVE_RANGES else 'nonnegative'}")
            if name in _UNIT_RANGES and high > 1:
                raise ValueError(f"spatial_friction.{name} must lie in [0, 1]")
            object.__setattr__(self, name, (low, high))

    @property
    def active(self) -> bool:
        """True when profiles are generated at all."""
        return self.enabled

    def draws_per_rail(self) -> int:
        """Counter-RNG uniforms consumed by one rail (fixed, independent of the drawn counts)."""
        return 12 + 3 * self.bump_count_cap + 4 * self.transition_count_cap

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for name in _RANGES:
            values[name] = list(values[name])
        return values

    @classmethod
    def from_value(cls, value) -> "SpatialFrictionConfig":
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("simulator.spatial_friction must be a mapping")
        known = {item.name for item in fields(cls)}
        unknown = sorted(str(key) for key in value if key not in known)
        if unknown:
            raise ValueError(f"Unknown spatial_friction setting(s): {', '.join(unknown)}")
        return cls(**dict(value))


__all__ = ["INTERPOLATIONS", "MAX_PEAK_TO_PEAK_N", "SpatialFrictionConfig"]
