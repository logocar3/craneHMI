"""Validated per-episode simulator distributions, independent of Torch.

Stage values use the simulator backend's configuration directly. Only
episode-varying fields belong here: shared integration structure stays fixed
until the next stage rebuild. The parameter catalogue (names, integer/real
kind, which ones may vary per episode) and coupled physical constraints come
from the simulator backend (``cartpole_rl.simulators``), so an exchanged
simulator exposes all its own parameters to randomization.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Mapping

from ..simulators.registry import backend_for, get_backend


# Catalogue of the default (PS600) simulator, kept for existing importers.
_DEFAULT_BACKEND = get_backend()
_SHARED = set(_DEFAULT_BACKEND.fixed_parameters())
_INTEGER = set(_DEFAULT_BACKEND.integer_parameters())
RANDOMIZABLE_PARAMETERS = _DEFAULT_BACKEND.randomizable_parameters()
# The actuator delay may also be drawn continuously ({uniform: [1.0, 3.0]}).
# A fractional delay d = n + f holds u[k-n-1] for the first fraction f of each
# control interval and u[k-n] for the rest (see batched_physics).
CONTINUOUS_DELAY = "input_delay_samples"
# friction_scale ranges may be given relative to the plant (1 = configured friction, the default) or
# absolute: {uniform: [4, 5], unit: newton} is the average cart sliding (Coulomb) friction force in N.
# Absolute ranges become relative ones when a stage is resolved; static, viscous and pivot friction
# scale by the same factor, so static >= kinetic is kept.
FRICTION_UNITS = ("relative", "newton")


def friction_reference_newton(simulator) -> float:
    """Friction force in N that friction_scale 1 means for this plant (average cart Coulomb friction)."""
    value = float(backend_for(simulator).friction_reference_newton(simulator))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Absolute friction ranges need a plant with nonzero cart Coulomb friction; "
                         "use unit: relative")
    return value


def randomizable_parameters(simulator=None):
    """Names that may be drawn per episode for this configuration's simulator."""
    return (_DEFAULT_BACKEND if simulator is None else backend_for(simulator)).randomizable_parameters()


def continuous_delay(mapping) -> bool:
    """True when a canonical randomization draws the delay from a real interval."""
    return bool(mapping) and "uniform" in mapping.get(CONTINUOUS_DELAY, {})


def _plant_values(values):
    """Simulator fields for validation: a real delay bound becomes its integer cover."""
    values = dict(values)
    if isinstance(values.get(CONTINUOUS_DELAY), float):
        values[CONTINUOUS_DELAY] = math.ceil(values[CONTINUOUS_DELAY])
    return values


def _distribution(name, value, backend=_DEFAULT_BACKEND, simulator=None):
    unit = "relative"
    if name == "friction_scale" and isinstance(value, Mapping) and "unit" in value:
        unit = value["unit"]
        if unit not in FRICTION_UNITS:
            raise ValueError("randomization.friction_scale.unit must be relative or newton")
        value = {key: item for key, item in value.items() if key != "unit"}
    if name not in backend.randomizable_parameters():
        if name in backend.fixed_parameters():
            raise ValueError(f"randomization.{name} must be fixed within a stage; set it in simulator")
        raise ValueError(f"Unknown randomized simulator property: {name}")
    if not isinstance(value, Mapping) or len(value) != 1:
        raise ValueError(f"randomization.{name} needs exactly one uniform or integer range")
    kind, pair = next(iter(value.items()))
    expected = "integer" if name in backend.integer_parameters() else "uniform"
    if kind != expected and not (name == CONTINUOUS_DELAY and kind == "uniform"):
        raise ValueError(f"randomization.{name} requires {{{expected}: [minimum, maximum]}}"
                         + (" or {uniform: [minimum, maximum]} for a continuous delay"
                            if name == CONTINUOUS_DELAY else ""))
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"randomization.{name}.{kind} must contain two ordered bounds")
    required_type = Integral if kind == "integer" else Real
    if any(isinstance(number, bool) or not isinstance(number, required_type)
           or not math.isfinite(number) for number in pair):
        raise ValueError(f"randomization.{name}.{kind} needs finite {'integer' if kind == 'integer' else 'numeric'} bounds")
    cast = int if kind == "integer" else float
    low, high = map(cast, pair)
    if low > high:
        raise ValueError(f"randomization.{name} minimum must not exceed maximum")
    if name == "friction_scale" and low < 0:
        raise ValueError("randomization.friction_scale must be nonnegative")
    if unit == "newton":
        if simulator is None:
            raise ValueError("Absolute friction ranges need the stage simulator")
        reference = friction_reference_newton(simulator)
        low, high = low / reference, high / reference
    if name == CONTINUOUS_DELAY and low < 0:
        raise ValueError("randomization.input_delay_samples must be nonnegative")
    return {kind: [low, high]}


def parameter_bounds(simulator, mapping, name):
    """Return the inclusive support bounds (a constant has equal bounds)."""
    if mapping and name in mapping:
        return tuple(next(iter(mapping[name].values())))
    if name == "friction_scale":
        return 1.0, 1.0
    value = getattr(simulator, name)
    return value, value


def maximum_delay(simulator, mapping=None):
    if mapping and "input_delay_samples" in mapping:
        return int(math.ceil(parameter_bounds(simulator, mapping, "input_delay_samples")[1]))
    return simulator.input_delay_range[1] if simulator.input_delay_range else simulator.input_delay_samples


def validate_randomization(simulator, mapping=None):
    """Canonicalize ranges and reject any possible physically invalid draw.

    Independent ranges cannot encode a correlation such as static friction
    always exceeding Coulomb friction. Their most adverse combination must
    therefore be valid. Use friction_scale for one correlated multiplier of
    all cart/pivot friction terms, or explicit fixed stage values instead.
    """
    try:
        backend = backend_for(simulator)
    except TypeError as error:
        raise TypeError(f"simulator must be a simulator configuration: {error}") from None
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise ValueError("randomization must be a mapping of simulator properties")
    if any(not isinstance(name, str) for name in mapping):
        raise ValueError("randomization property names must be strings")
    result = {name: _distribution(name, mapping[name], backend, simulator) for name in sorted(mapping)}
    if "input_delay_samples" in result and simulator.input_delay_range is not None:
        raise ValueError("Set simulator.input_delay_range: null when randomizing input_delay_samples")
    if "friction_scale" in result and not backend.supports_friction_scale:
        raise ValueError(f"The {backend.name} simulator does not support randomization.friction_scale")
    if not result:
        return result

    low = {name: next(iter(value.values()))[0] for name, value in result.items() if name != "friction_scale"}
    high = {name: next(iter(value.values()))[1] for name, value in result.items() if name != "friction_scale"}
    # Validate scalar domains, finite derived values and integer constraints.
    for values in (low, high):
        try:
            backend.replace(simulator, **_plant_values(values))
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Invalid randomized simulator bounds: {error}") from error

    bounds = lambda name: parameter_bounds(simulator, result, name)
    voltage = bounds("force_limit")[1] / bounds("force_per_volt")[0]
    if not math.isfinite(voltage):
        raise ValueError("Randomized force/gain bounds produce a nonfinite voltage limit")
    backend.check_randomized_bounds(simulator, result, bounds)
    return result


def validation_configs(simulator, mapping=None):
    """Representative extrema after full coupled-constraint validation.

    These aid reward probes; they are not a claim to prove arbitrary reward
    expressions over a continuous domain. Runtime finite checks still apply.
    """
    canonical = validate_randomization(simulator, mapping)
    low = {name: next(iter(spec.values()))[0] for name, spec in canonical.items() if name != "friction_scale"}
    high = {name: next(iter(spec.values()))[1] for name, spec in canonical.items() if name != "friction_scale"}
    low, high = _plant_values(low), _plant_values(high)
    replace = backend_for(simulator).replace
    candidates = [simulator, replace(simulator, **low), replace(simulator, **high),
                  replace(simulator, **{**high, "force_per_volt": parameter_bounds(simulator, canonical, "force_per_volt")[0]})]
    unique = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return tuple(unique)


__all__ = ["RANDOMIZABLE_PARAMETERS", "randomizable_parameters", "CONTINUOUS_DELAY", "continuous_delay", "validate_randomization",
           "parameter_bounds", "maximum_delay", "validation_configs"]
