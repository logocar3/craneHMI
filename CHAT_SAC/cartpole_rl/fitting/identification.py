"""Automatic plant identification from one confirmed recording.

The recorded command is replayed through the same CPU simulator as the manual
comparison (``compare_recording``), and selected physical parameters are
adjusted to minimize the mismatch between measured and simulated outputs.

* Cost: mean squared position and angle residuals, each normalized by the
  spread of its measured signal, so neither unit dominates. Samples lost to an
  early rail contact count as a fixed large error, so a fit cannot improve by
  crashing sooner.
* Search: bounded trust-region least squares on the residual vector, with
  finite-difference Jacobians. Positive parameters move on a log scale (a
  factor range); parameters whose range starts at zero move linearly.
* Stick/slip makes the cost bumpy with several valleys, and the integer delay
  trades off against gain and friction. The search is therefore a
  continuation: every candidate delay is first fitted with the smooth (tanh)
  friction model, whose cost has no stick/slip jumps; the two best results are
  then refined with the exact plant (coarse, then fine finite-difference
  steps), and any remaining budget polishes the best plant.
* Constraints: cart static friction never drops below Coulomb friction (in
  stiction mode); pivot inertia never drops below ``pole_mass * com_length**2``.

This is local, single-recording identification. Parameters that the recording
does not excite (for example pivot friction without pendulum motion) are
poorly determined; results that end on a search bound are reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from types import SimpleNamespace
import math
from typing import Callable, Mapping

import numpy as np

from ..physics import DIRECTIONAL_FIELDS, DIRECTIONS, SimulatorConfig, directional_friction
from .simulation import ComparisonCancelled, FitOptions, compare_recording

# Parameters that may be identified, with a zero-value search ceiling used
# when the current value is zero (a factor range cannot leave zero).
FITTABLE_PARAMETERS = {
    "cart_mass": 10.0, "pole_mass": 2.0, "com_length": 1.0, "pole_inertia": 0.5,
    "force_per_volt": 10.0,
    "cart_static": 10.0, "cart_coulomb": 10.0, "cart_viscous": 50.0,
    "pole_coulomb": 0.05, "pole_viscous": 0.05,
    "cart_positive_scale": 2.0, "cart_negative_scale": 2.0,
    # Per-direction values (unset ones start from shared value x direction scale).
    "cart_static_positive": 10.0, "cart_static_negative": 10.0,
    "cart_coulomb_positive": 10.0, "cart_coulomb_negative": 10.0,
    "cart_viscous_positive": 50.0, "cart_viscous_negative": 50.0,
    "pole_coulomb_positive": 0.05, "pole_coulomb_negative": 0.05,
    "pole_viscous_positive": 0.05, "pole_viscous_negative": 0.05,
}
# Finite-difference steps in the unit search cube (fractions of each range).
# The coarse step smooths over small stick/slip discontinuities and finds the
# right valley; the fine step then converges inside it.
COARSE_STEP = 3e-2
FINE_STEP = 1e-3
DEFAULT_PARAMETERS = ("force_per_volt", "cart_static", "cart_coulomb", "cart_viscous",
                      "pole_coulomb", "pole_viscous")


@dataclass(frozen=True)
class IdentificationSettings:
    parameters: tuple = DEFAULT_PARAMETERS
    relative_range: float = 4.0            # positive values searched in [v / r, v * r]
    bounds: Mapping = field(default_factory=dict)   # explicit {name: (low, high)} overrides
    max_evaluations: int = 1500
    delay_candidates: tuple | None = None  # e.g. (0, 1, 2, 3, 4); None keeps the current delay
    position_weight: float = 1.0
    angle_weight: float = 1.0
    lost_sample_error: float = 10.0        # normalized squared error per sample lost to a rail hit

    def __post_init__(self):
        parameters = tuple(dict.fromkeys(self.parameters))
        unknown = set(parameters) - set(FITTABLE_PARAMETERS)
        if unknown:
            raise ValueError(f"These parameters cannot be identified: {sorted(unknown)}")
        if not parameters and not self.delay_candidates:
            raise ValueError("Select at least one parameter or the input delay to identify")
        object.__setattr__(self, "parameters", parameters)
        if not math.isfinite(self.relative_range) or self.relative_range <= 1:
            raise ValueError("relative_range must be a finite factor > 1")
        if isinstance(self.max_evaluations, bool) or not isinstance(self.max_evaluations, int) or self.max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        if self.delay_candidates is not None:
            delays = tuple(sorted({int(value) for value in self.delay_candidates}))
            if not delays or delays[0] < 0:
                raise ValueError("delay_candidates must be nonnegative integers")
            object.__setattr__(self, "delay_candidates", delays)
        for name in ("position_weight", "angle_weight", "lost_sample_error"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.position_weight == 0 and self.angle_weight == 0:
            raise ValueError("At least one output weight must be positive")


@dataclass(frozen=True)
class ParameterChange:
    name: str
    before: float
    after: float
    low: float
    high: float

    @property
    def at_bound(self):
        span = self.high - self.low
        return span > 0 and min(self.after - self.low, self.high - self.after) <= 1e-3 * span


@dataclass(frozen=True)
class IdentificationResult:
    config: SimulatorConfig
    initial_config: SimulatorConfig
    initial_cost: float
    cost: float
    evaluations: int
    changes: tuple
    delay_before: int
    delay_after: int
    initial_metrics: Mapping
    metrics: Mapping
    history: tuple
    warnings: tuple

    def record(self, recording: str = "") -> dict:
        """JSON-ready provenance for a plant model file (see cartpole_rl.simulators)."""
        def plain(metrics):
            return {key: float(value) for key, value in dict(metrics).items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}
        return {"method": "least-squares trajectory fit (cartpole_rl.fitting)",
                "recordings": [recording] if recording else [],
                "parameters": [change.name for change in self.changes]
                              + (["input_delay_samples"] if self.delay_before != self.delay_after else []),
                "changes": [{"name": c.name, "before": c.before, "after": c.after,
                             "search_range": [c.low, c.high], "at_search_bound": c.at_bound}
                            for c in self.changes],
                "input_delay_samples": {"before": self.delay_before, "after": self.delay_after},
                "cost": {"before": self.initial_cost, "after": self.cost},
                "metrics_before": plain(self.initial_metrics), "metrics_after": plain(self.metrics),
                "evaluations": self.evaluations, "warnings": [str(w) for w in self.warnings]}

    def summary_lines(self):
        lines = [f"Cost {self.initial_cost:.4g} → {self.cost:.4g} after {self.evaluations} simulations"]
        if self.delay_before != self.delay_after:
            lines.append(f"input_delay_samples: {self.delay_before} → {self.delay_after}")
        for change in self.changes:
            flag = "  (at search bound)" if change.at_bound else ""
            lines.append(f"{change.name}: {change.before:.6g} → {change.after:.6g}  "
                         f"[{change.low:.4g}, {change.high:.4g}]{flag}")
        return lines


class _Space:
    """Maps a unit cube to bounded physical values (log scale for positive ranges)."""

    def __init__(self, config, settings):
        self.names, self.low, self.high, self.log = [], [], [], []
        for name in settings.parameters:
            value = _parameter_value(config, name)
            if name in settings.bounds:
                low, high = map(float, settings.bounds[name])
            elif value > 0:
                low, high = value / settings.relative_range, value * settings.relative_range
            else:
                low, high = 0.0, FITTABLE_PARAMETERS[name]
            if name in ("cart_mass", "pole_mass", "com_length", "pole_inertia", "force_per_volt",
                        "cart_positive_scale", "cart_negative_scale"):
                low = max(low, 1e-9)
            if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
                raise ValueError(f"Invalid search range for {name}: [{low}, {high}]")
            self.names.append(name); self.low.append(low); self.high.append(high)
            self.log.append(low > 0)

    def values(self, z):
        result = {}
        for name, value, low, high, log in zip(self.names, np.clip(z, 0, 1), self.low, self.high, self.log):
            result[name] = (math.exp(math.log(low) + value * (math.log(high) - math.log(low))) if log
                            else low + value * (high - low))
        return result

    def unit(self, config):
        z = []
        for name, low, high, log in zip(self.names, self.low, self.high, self.log):
            value = _parameter_value(config, name)
            value = min(max(value, low), high)
            z.append((math.log(value) - math.log(low)) / (math.log(high) - math.log(low)) if log
                     else (value - low) / (high - low))
        return np.asarray(z, dtype=np.float64)


def _apply(config, values):
    values = dict(values)
    if values.get("pole_inertia") is not None:
        mass = values.get("pole_mass", config.pole_mass)
        length = values.get("com_length", config.com_length)
        values["pole_inertia"] = max(values["pole_inertia"], mass * length ** 2)
    elif config.pole_inertia is not None and ("pole_mass" in values or "com_length" in values):
        mass = values.get("pole_mass", config.pole_mass)
        length = values.get("com_length", config.com_length)
        values["pole_inertia"] = max(config.pole_inertia, mass * length ** 2)
    if config.friction_mode == "stiction":
        _static_floor(config, values)
    return replace(config, **values)


def _static_floor(config, values):
    """Raise breakaway forces to the Coulomb level in each direction, in place.

    Shared values stay shared (cart_static is raised to cart_coulomb); when a
    direction uses an explicit value, only that direction's static value moves.
    """
    view = SimpleNamespace(**{**{item.name: getattr(config, item.name) for item in fields(config)}, **values})
    view.cart_static = values["cart_static"] = max(view.cart_static, view.cart_coulomb)
    for direction in DIRECTIONS:
        static = directional_friction(view, "cart_static", direction)
        coulomb = directional_friction(view, "cart_coulomb", direction)
        if static < coulomb:
            values[f"cart_static_{direction}"] = coulomb
    return values


def _parameter_value(config, name):
    if name == "pole_inertia":
        return config.effective_pole_inertia
    if name in DIRECTIONAL_FIELDS:
        friction, direction = name.rsplit("_", 1)
        return directional_friction(config, friction, direction)
    return float(getattr(config, name))


def _scales(recording, options):
    """Measured spread in the comparison window, used to normalize residuals."""
    time = np.asarray(recording.time, dtype=np.float64)
    end = time[-1] if options.end_time is None else options.end_time
    window = (time >= options.start_time) & (time <= end)
    scales = {}
    position = getattr(recording, "position", None)
    angle = getattr(recording, "angle", None)
    scales["position"] = (None if position is None else
                          max(float(np.std(np.asarray(position)[window])), 1e-3))
    scales["angle"] = (None if angle is None else
                       max(float(np.std(np.unwrap(np.asarray(angle))[window])), math.radians(1.0)))
    return scales


def identification_residuals(result, scales, settings, length):
    """Fixed-length normalized residual vector; samples after a rail hit get a fixed error."""
    parts = []
    lost = math.sqrt(settings.lost_sample_error)
    for residual, scale, w in ((result.position_residual, scales["position"], settings.position_weight),
                               (result.angle_residual, scales["angle"], settings.angle_weight)):
        if residual is None or scale is None or w == 0:
            continue
        values = np.full(length, lost, dtype=np.float64)
        compared = np.asarray(residual, dtype=np.float64)[:length] / scale
        values[:len(compared)] = compared
        parts.append(math.sqrt(w) * values)
    if not parts:
        raise ValueError("The recording has no measured output to identify against")
    return np.concatenate(parts)


def identification_cost(result, scales, settings):
    """Normalized squared mismatch; lost samples after a rail hit cost a fixed error."""
    coverage = float(result.metrics["coverage_fraction"])
    total, weight = 0.0, 0.0
    for residual, scale, w in ((result.position_residual, scales["position"], settings.position_weight),
                               (result.angle_residual, scales["angle"], settings.angle_weight)):
        if residual is None or scale is None or w == 0:
            continue
        total += w * (coverage * float(np.mean((np.asarray(residual) / scale) ** 2))
                      + (1.0 - coverage) * settings.lost_sample_error)
        weight += w
    if weight == 0:
        raise ValueError("The recording has no measured output to identify against")
    return total / weight


def identify_parameters(recording, config: SimulatorConfig, options: FitOptions | None = None,
                        settings: IdentificationSettings | None = None, *,
                        cancelled: Callable[[], bool] | None = None,
                        progress: Callable[[float], None] | None = None) -> IdentificationResult:
    """Fit selected simulator parameters to a confirmed recording (see module docstring)."""
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig")
    options = FitOptions() if options is None else options
    settings = IdentificationSettings() if settings is None else settings
    if config.input_delay_range is not None:
        raise ValueError("Identification needs a fixed input delay; turn off the delay range")
    if options.comparison_output != "state":
        options = replace(options, comparison_output="state")  # noise-free, deterministic cost
    scales = _scales(recording, options)
    time = np.asarray(recording.time, dtype=np.float64)
    window_end = float(time[-1]) if options.end_time is None else options.end_time
    length = int(math.floor((window_end - options.start_time) / config.control_dt + 1e-10)) + 1
    weights = sum(w for w, scale in ((settings.position_weight, scales["position"]),
                                     (settings.angle_weight, scales["angle"])) if w and scale is not None)
    budget = settings.max_evaluations
    state = {"count": 0, "best": (math.inf, config, None)}
    history = []

    class _Budget(Exception):
        pass

    def evaluate(candidate):
        """Residual vector and scalar cost of one plant; keeps the best plant seen."""
        if cancelled is not None and cancelled():
            raise ComparisonCancelled("Identification cancelled")
        if state["count"] >= budget:
            raise _Budget
        try:
            result = compare_recording(recording, candidate, options)
            residuals = identification_residuals(result, scales, settings, length)
            cost = float(residuals @ residuals) / (length * weights)
        except ValueError:
            result, cost = None, math.inf  # an invalid or failing plant is simply worse
            residuals = np.full(length * (scales["position"] is not None) + length * (scales["angle"] is not None),
                                math.sqrt(settings.lost_sample_error) * 10)
        state["count"] += 1
        history.append(cost)
        # Smooth-model plants of the continuation pass are never returned.
        if cost < state["best"][0] and candidate.friction_mode == config.friction_mode:
            state["best"] = (cost, candidate, result)
        if progress is not None:
            progress(min(1.0, state["count"] / budget))
        return residuals, cost

    _, initial_cost = evaluate(config)
    initial_metrics = state["best"][2].metrics if state["best"][2] is not None else {}
    if not math.isfinite(initial_cost):
        raise ValueError("The current plant cannot simulate this window; check the mapping and parameters first")

    # Stick/slip makes the cost surface bumpy with several valleys, and delay
    # trades off against gain and friction. The search therefore runs as a
    # continuation:
    #   1. every candidate delay is fitted with the smooth (tanh) friction model,
    #      whose cost is free of stick/slip jumps (stiction plants only);
    #   2. the two best results are refined with the exact plant, first with a
    #      coarse finite-difference step, then a fine one; the better one wins.
    delays = list(settings.delay_candidates or (config.input_delay_samples,))
    space = None
    if settings.parameters:
        from scipy.optimize import least_squares

        def fit(base, stop_at, step):
            """Least-squares fit from ``base``; returns the best plant found in this fit."""
            space = _Space(config, settings)
            local = {"best": (math.inf, base)}

            def residuals(z):
                if state["count"] >= stop_at:
                    raise _Budget
                candidate = _apply(base, space.values(z))
                vector, cost = evaluate(candidate)
                if cost < local["best"][0]:
                    local["best"] = (cost, candidate)
                return vector
            try:
                least_squares(residuals, space.unit(base), bounds=(0.0, 1.0), method="trf",
                              diff_step=step, xtol=1e-6, ftol=1e-8, gtol=1e-8,
                              max_nfev=max(1, stop_at - state["count"]))
            except _Budget:
                pass
            return local["best"]

        continuation = config.friction_mode == "stiction"
        surrogate = replace(config, friction_mode="smooth") if continuation else config
        first_share = max(3 * (len(settings.parameters) + 1), (2 * budget) // (5 * len(delays)))
        first = []
        for delay in delays:
            if state["count"] >= budget:
                break
            first.append(fit(replace(surrogate, input_delay_samples=delay),
                             min(budget, state["count"] + first_share), FINE_STEP if continuation else COARSE_STEP))
        finalists = sorted((item for item in first if math.isfinite(item[0])), key=lambda item: item[0])[:2]
        for index, (_, plant) in enumerate(finalists):
            remaining = budget - state["count"]
            if remaining <= 0:
                break
            stop_at = state["count"] + max(1, remaining // (len(finalists) - index))
            plant = replace(plant, friction_mode=config.friction_mode,
                            **_static_floor(plant, {}))
            middle = state["count"] + max(1, (stop_at - state["count"]) // 2)
            _, plant = fit(plant, middle, COARSE_STEP)
            fit(plant, stop_at, FINE_STEP)
        # A fit can stop on its tolerance with budget left; polish the best plant
        # again while that still improves it.
        while budget - state["count"] >= 3 * (len(settings.parameters) + 1):
            before = state["best"][0]
            middle = state["count"] + (budget - state["count"]) // 2
            _, plant = fit(state["best"][1], middle, COARSE_STEP)
            fit(plant, budget, FINE_STEP)
            if state["best"][0] > 0.99 * before:
                break
        space = _Space(config, settings)
    else:
        for delay in delays:
            candidate = replace(config, input_delay_samples=delay)
            if candidate != config:
                evaluate(candidate)
    cost, best, result = state["best"]
    changes = ()
    warnings = []
    if space is not None:
        changes = tuple(ParameterChange(name, (config.effective_pole_inertia if name == "pole_inertia" else float(getattr(config, name))),
                                        (best.effective_pole_inertia if name == "pole_inertia" else float(getattr(best, name))),
                                        low, high)
                        for name, low, high in zip(space.names, space.low, space.high))
        bounded = [change.name for change in changes if change.at_bound]
        if bounded:
            warnings.append("Ended on a search bound (widen the range or check the data): " + ", ".join(bounded))
    if result is not None and result.metrics.get("rail_hit"):
        warnings.append("The identified plant still reaches a rail inside the window; the fit stops there.")
    if scales["position"] is None or scales["angle"] is None:
        warnings.append("Only one output is measured; parameters that act on the other output are weakly determined.")
    if progress is not None:
        progress(1.0)
    return IdentificationResult(best, config, initial_cost, cost, state["count"], changes,
                                config.input_delay_samples, best.input_delay_samples, initial_metrics,
                                {} if result is None else result.metrics, tuple(history), tuple(warnings))


__all__ = ["FITTABLE_PARAMETERS", "DEFAULT_PARAMETERS", "IdentificationSettings", "IdentificationResult",
           "ParameterChange", "identification_cost", "identify_parameters"]
