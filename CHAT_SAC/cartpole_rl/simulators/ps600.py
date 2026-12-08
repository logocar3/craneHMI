"""The PS600 cart-pole: delayed actuator, stick/slip friction, quantized sensors.

This backend wraps :class:`cartpole_rl.physics.SimulatorConfig`, the scalar
:class:`cartpole_rl.physics.CartPoleSimulator` and the batched torch
:class:`cartpole_rl.research.batched_physics.BatchedCartPoleSimulator`.
Torch is imported only when a batched simulator is requested.
"""
from __future__ import annotations

from dataclasses import fields
import math

from ..physics import DIRECTIONAL_FRICTION, DIRECTIONS, SimulatorConfig
from .base import ParameterSpec, SimulatorBackend


# name: (unit, group, label, description)
_DETAILS = {
    "cart_mass": ("kg", "Mechanics", "Cart mass", "Moving cart and belt-reflected mass"),
    "pole_mass": ("kg", "Mechanics", "Pole mass", ""),
    "com_length": ("m", "Mechanics", "Pivot to pole centre of mass", ""),
    "pole_length": ("m", "Mechanics", "Pole length", "Geometry only (drawing)"),
    "pole_inertia": ("kg m²", "Mechanics", "Pole inertia about the pivot",
                     "null derives 4/3 · pole_mass · com_length²"),
    "gravity": ("m/s²", "Mechanics", "Gravity", ""),
    "cart_viscous": ("N s/m", "Friction", "Cart viscous friction", ""),
    "cart_coulomb": ("N", "Friction", "Cart Coulomb (kinetic) friction", ""),
    "cart_static": ("N", "Friction", "Cart static (breakaway) friction", "Stiction mode only"),
    "pole_viscous": ("N m s/rad", "Friction", "Pivot viscous friction", ""),
    "pole_coulomb": ("N m", "Friction", "Pivot Coulomb friction", ""),
    "cart_smooth_speed": ("m/s", "Friction", "Cart smoothing speed", "tanh velocity scale of smooth friction"),
    "pole_smooth_speed": ("rad/s", "Friction", "Pivot smoothing speed", ""),
    "friction_mode": ("", "Friction", "Friction model", "stiction: stick/slip; smooth: tanh approximation"),
    "cart_positive_scale": ("", "Friction", "Cart friction multiplier, positive direction", ""),
    "cart_negative_scale": ("", "Friction", "Cart friction multiplier, negative direction", ""),
    "age_years": ("years", "Ageing", "Equipment age", "Interpolates the 20-year friction multipliers"),
    "cart_coulomb_multiplier_20y": ("", "Ageing", "Cart dry friction at 20 years", "Multiplier"),
    "cart_viscous_multiplier_20y": ("", "Ageing", "Cart viscous friction at 20 years", "Multiplier"),
    "pole_friction_multiplier_20y": ("", "Ageing", "Pivot friction at 20 years", "Multiplier"),
    "force_limit": ("N", "Actuator", "Force ceiling", ""),
    "force_per_volt": ("N/V", "Actuator", "Force gain", ""),
    "position_limit": ("m", "Actuator", "Rail half-length", "Contact terminates an episode"),
    "control_dt": ("s", "Timing", "Control period", "Fixed per stage"),
    "integration_substeps": ("", "Timing", "RK4 substeps per control period", "Fixed per stage"),
    "input_delay_samples": ("samples", "Timing", "Actuator delay",
                            "Randomize as {integer: [a, b]} or {uniform: [a, b]} for a fractional delay"),
    "input_delay_range": ("samples", "Timing", "Legacy per-reset delay range",
                          "Prefer randomization.input_delay_samples"),
    "x_quantum": ("m", "Sensors", "Position quantum", ""),
    "angle_bins": ("", "Sensors", "Encoder counts per turn", ""),
    "x_noise_std": ("m", "Sensors", "Position noise (std)", ""),
    "angle_noise_std": ("rad", "Sensors", "Angle noise (std)", ""),
    "spatial_friction_difficulty": ("", "Spatial friction", "Spatial friction difficulty",
                                    "0-1; scales the rail profile amplitude (max p-p × difficulty × severity)"),
    "spatial_friction": ("", "Spatial friction", "Spatial friction profile",
                         "Bounded position-dependent Coulomb/static offset, ≤ 1 N peak-to-peak"),
}
_UNITS = {"cart_static": "N", "cart_coulomb": "N", "cart_viscous": "N s/m",
          "pole_coulomb": "N m", "pole_viscous": "N m s/rad"}
for _name in DIRECTIONAL_FRICTION:
    for _direction in DIRECTIONS:
        _DETAILS[f"{_name}_{_direction}"] = (
            _UNITS[_name], "Friction per direction", f"{_DETAILS[_name][2]}, {_direction}",
            "null keeps the shared value (times the cart direction multiplier for cart terms)")

_FIXED = frozenset(("control_dt", "integration_substeps", "friction_mode", "input_delay_range", "spatial_friction"))
_NONNEGATIVE = frozenset(("gravity", "cart_viscous", "cart_coulomb", "cart_static", "pole_viscous",
                          "pole_coulomb", "age_years", "x_noise_std", "angle_noise_std", "input_delay_samples",
                          "spatial_friction_difficulty",
                          *(f"{n}_{d}" for n in DIRECTIONAL_FRICTION for d in DIRECTIONS)))


def _spec(item) -> ParameterSpec:
    default = item.default
    unit, group, label, description = _DETAILS[item.name]
    if item.name == "spatial_friction":
        return ParameterSpec(item.name, item.default_factory().to_dict(), "mapping", unit, group, label,
                             description, False, False)
    if item.name == "friction_mode":
        kind, choices = "choice", ("stiction", "smooth")
    elif item.name == "input_delay_range":
        kind, choices = "integer_range", ()
    elif isinstance(default, int) and not isinstance(default, bool):
        kind, choices = "integer", ()
    else:
        kind, choices = "real", ()
    optional = "None" in str(item.type)
    return ParameterSpec(item.name, default, kind, unit, group, label, description, optional,
                         item.name not in _FIXED, choices,
                         0.0 if item.name in _NONNEGATIVE else None,
                         1.0 if item.name == "spatial_friction_difficulty" else None)


class PS600Backend(SimulatorBackend):
    name = "ps600"
    title = "PS600 cart-pole (stick/slip friction, delayed actuator)"
    version = "ps600-tensor-1"
    config_type = SimulatorConfig
    supports_friction_scale = True

    def __init__(self):
        self._parameters = tuple(_spec(item) for item in fields(SimulatorConfig))

    def parameters(self):
        return self._parameters

    def scale_friction(self, config, fraction):
        from ..curriculum import scale_friction
        return scale_friction(config, fraction)

    def friction_reference_newton(self, config):
        """Average cart sliding (Coulomb) friction force over both directions, aged, in N."""
        from ..physics import friction_parameters
        values = friction_parameters(config)
        return 0.5 * (values["cart_coulomb_positive"] + values["cart_coulomb_negative"])

    def check_randomized_bounds(self, config, ranges, bounds):
        from ..physics import friction_parameters
        if config.friction_mode == "stiction":
            for direction in DIRECTIONS:
                explicit = lambda name: getattr(config, f"{name}_{direction}") is not None or f"{name}_{direction}" in ranges
                scale = bounds(f"cart_{direction}_scale")
                if not explicit("cart_static") and not explicit("cart_coulomb"):
                    # Both use the same direction scale in every draw: compare shared values.
                    if bounds("cart_static")[0] < bounds("cart_coulomb")[1]:
                        raise ValueError("Independent friction ranges require minimum cart_static >= maximum cart_coulomb; use friction_scale for correlated variation")
                    continue
                static = (bounds(f"cart_static_{direction}")[0] if explicit("cart_static")
                          else bounds("cart_static")[0] * scale[0])
                coulomb = (bounds(f"cart_coulomb_{direction}")[1] if explicit("cart_coulomb")
                           else bounds("cart_coulomb")[1] * scale[1])
                if static < coulomb:
                    raise ValueError(f"Independent friction ranges require the minimum {direction} cart static friction "
                                     f">= the maximum {direction} cart Coulomb friction; use friction_scale for correlated variation")
        if config.pole_inertia is not None or "pole_inertia" in ranges:
            inertia = bounds("pole_inertia")[0]
            required = bounds("pole_mass")[1] * bounds("com_length")[1] ** 2
            if not math.isfinite(required) or inertia < required - 1e-14:
                raise ValueError("Randomized pole_inertia must always be >= pole_mass * com_length**2; widen inertia bounds or use fixed pole_inertia: null")
        scale = bounds("friction_scale")[1]
        high = {name: next(iter(value.values()))[1] for name, value in ranges.items() if name != "friction_scale"}
        if isinstance(high.get("input_delay_samples"), float):
            high["input_delay_samples"] = math.ceil(high["input_delay_samples"])
        highest = self.replace(config, **high)
        if any(not math.isfinite(value * scale) for value in friction_parameters(highest).values()):
            raise ValueError("Randomized friction/age multipliers must remain finite")

    def make_batched(self, config, num_envs=1, device="cpu", dtype=None, seed=0,
                     compile_physics=None, compile_backend="inductor", **kwargs):
        import torch
        from ..research.batched_physics import BatchedCartPoleSimulator
        return BatchedCartPoleSimulator(config, num_envs, device, torch.float32 if dtype is None else dtype,
                                        seed, compile_physics, compile_backend, **kwargs)

    def make_scalar(self, config):
        from ..physics import CartPoleSimulator
        return CartPoleSimulator(config)


BACKEND = PS600Backend()
