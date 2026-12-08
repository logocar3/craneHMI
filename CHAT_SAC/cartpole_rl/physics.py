"""PS600 cart-pole with two sampled sensors and a delayed force actuator.

Angles are zero upright and increase to the right.  ``pole_inertia`` is inertia
ABOUT THE PIVOT, independent of COM distance and drawing length.  The nominal
mechanics and encoders come from the supplied AMIRA PS600 manual; asymmetric
friction, breakaway force, aging and optional sensor noise are explicit model
assumptions. See docs/PARAMETER_SOURCES.md and README.md.

The policy-facing measurements remain exactly [x, phi]. Private velocities,
sticking mode and the command queue are never additional sensor channels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
from numbers import Integral, Real
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from .simulators.spatial_friction import SpatialFrictionConfig


_TAU = 2.0 * math.pi
DIRECTIONS = ("positive", "negative")
# Friction terms that may be set separately for each direction.
DIRECTIONAL_FRICTION = ("cart_static", "cart_coulomb", "cart_viscous", "pole_coulomb", "pole_viscous")
DIRECTIONAL_FIELDS = tuple(f"{name}_{direction}" for name in DIRECTIONAL_FRICTION
                           for direction in DIRECTIONS)


@dataclass(frozen=True)
class SimulatorConfig:
    """SI-unit settings. New defaults describe the PS600 at 500 Hz.

    A multiplier at 20 years is interpolated linearly from 1 at age zero and
    extrapolated beyond 20 years. This is a configurable stress scenario, not
    an identified wear law. ``input_delay_range`` randomizes the delay ONCE per
    reset, inclusively; otherwise ``input_delay_samples`` is fixed.
    """

    cart_mass: float = 4.0
    pole_mass: float = 0.36
    com_length: float = 0.451
    pole_length: float = 0.5
    pole_inertia: float | None = 0.08433
    gravity: float = 9.81
    cart_viscous: float = 10.0
    # Near-breakaway reference: 1.5 V * 2.25 N/V = 3.375 N just moves the cart.
    # Keep kinetic drag close to static drag to avoid a large release jump.
    cart_coulomb: float = 3.15
    cart_static: float = 3.25
    pole_viscous: float = 0.00145
    pole_coulomb: float = 0.0
    cart_smooth_speed: float = 0.02
    pole_smooth_speed: float = 0.05
    friction_mode: str = "stiction"
    cart_positive_scale: float = 1.0
    cart_negative_scale: float = 1.02
    # Optional per-direction friction values at age zero (see
    # DIRECTIONAL_FRICTION). None keeps the shared value, times
    # cart_<direction>_scale for cart terms; a number replaces it for that
    # direction only, without the direction multiplier. Aging still applies.
    # Cart direction = sign of cart velocity (or of the breakaway force); pivot
    # direction = sign of angular velocity (positive: angle increasing).
    cart_static_positive: float | None = None
    cart_static_negative: float | None = None
    cart_coulomb_positive: float | None = None
    cart_coulomb_negative: float | None = None
    cart_viscous_positive: float | None = None
    cart_viscous_negative: float | None = None
    pole_coulomb_positive: float | None = None
    pole_coulomb_negative: float | None = None
    pole_viscous_positive: float | None = None
    pole_viscous_negative: float | None = None
    age_years: float = 0.0
    cart_coulomb_multiplier_20y: float = 2.5
    cart_viscous_multiplier_20y: float = 2.0
    pole_friction_multiplier_20y: float = 2.0
    force_limit: float = 22.5
    force_per_volt: float = 2.25
    position_limit: float = 0.5
    control_dt: float = 0.002
    integration_substeps: int = 4
    input_delay_samples: int = 2
    input_delay_range: tuple[int, int] | None = None
    x_quantum: float = 0.18 / 4096
    angle_bins: int = 16384
    x_noise_std: float = 0.0
    angle_noise_std: float = 0.0
    # Bounded position-dependent cart friction (batched research simulator
    # only; see cartpole_rl/simulators/spatial_friction.py). The difficulty in
    # [0, 1] scales the profile amplitude and may vary per episode/stage.
    spatial_friction_difficulty: float = 0.0
    spatial_friction: SpatialFrictionConfig = field(default_factory=SpatialFrictionConfig)

    def __post_init__(self) -> None:
        positive = (
            "cart_mass", "pole_mass", "com_length", "pole_length",
            "cart_smooth_speed", "pole_smooth_speed", "force_limit", "force_per_volt",
            "position_limit", "control_dt", "x_quantum",
            "cart_positive_scale", "cart_negative_scale",
        )
        nonnegative = (
            "gravity", "cart_viscous", "cart_coulomb", "cart_static",
            "pole_viscous", "pole_coulomb", "age_years",
            "x_noise_std", "angle_noise_std",
        )
        multipliers = (
            "cart_coulomb_multiplier_20y", "cart_viscous_multiplier_20y",
            "pole_friction_multiplier_20y",
        )
        for name in positive + nonnegative + multipliers:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in positive and value <= 0.0:
                raise ValueError(f"{name} must be positive")
            if name in nonnegative and value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            if name in multipliers and value < 1.0:
                raise ValueError(f"{name} must be >= 1")
            object.__setattr__(self, name, value)
        for name, minimum in (("integration_substeps", 1), ("angle_bins", 4),
                              ("input_delay_samples", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        if self.friction_mode not in ("smooth", "stiction"):
            raise ValueError("friction_mode must be 'smooth' or 'stiction'")
        difficulty = self.spatial_friction_difficulty
        if (isinstance(difficulty, bool) or not isinstance(difficulty, Real) or not math.isfinite(difficulty)
                or not 0.0 <= difficulty <= 1.0):
            raise ValueError("spatial_friction_difficulty must be a number in [0, 1]")
        object.__setattr__(self, "spatial_friction_difficulty", float(difficulty))
        object.__setattr__(self, "spatial_friction", SpatialFrictionConfig.from_value(self.spatial_friction))
        for name in DIRECTIONAL_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be a nonnegative finite number, or None")
            object.__setattr__(self, name, float(value))
        if self.friction_mode == "stiction":
            for direction in DIRECTIONS:
                static = directional_friction(self, "cart_static", direction)
                coulomb = directional_friction(self, "cart_coulomb", direction)
                if static >= coulomb - 1e-12:
                    continue
                if (getattr(self, f"cart_static_{direction}") is None
                        and getattr(self, f"cart_coulomb_{direction}") is None):
                    raise ValueError("cart_static must be >= cart_coulomb in stiction mode")
                raise ValueError(
                    f"{direction} cart static friction ({static:g} N) must be >= "
                    f"{direction} cart Coulomb friction ({coulomb:g} N) in stiction mode")
        if self.pole_inertia is not None:
            value = self.pole_inertia
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value <= 0.0):
                raise ValueError("pole_inertia must be positive and finite, or None")
            # J_pivot = J_COM + m*l_COM**2. Equality permits a point mass.
            if value < self.pole_mass * self.com_length**2 - 1e-14:
                raise ValueError("pole_inertia must be >= pole_mass * com_length**2")
            object.__setattr__(self, "pole_inertia", float(value))
        if self.input_delay_range is not None:
            value = self.input_delay_range
            if (not isinstance(value, (tuple, list)) or len(value) != 2
                    or any(isinstance(v, bool) or not isinstance(v, Integral) for v in value)
                    or value[0] < 0 or value[0] > value[1]):
                raise ValueError("input_delay_range must be an inclusive [min, max] integer pair >= 0")
            object.__setattr__(self, "input_delay_range", tuple(map(int, value)))
        # Reject physically/numerically impossible derived settings early.
        inertia = self.effective_pole_inertia
        determinant_min = ((self.cart_mass + self.pole_mass) * inertia
                           - (self.pole_mass * self.com_length)**2)
        if not math.isfinite(determinant_min) or determinant_min <= 0.0:
            raise ValueError("Mechanical mass matrix must be finite and positive definite")
        if any(not math.isfinite(v) for v in friction_parameters(self).values()):
            raise ValueError("Age-scaled friction must remain finite")
        if not math.isfinite(self.input_voltage_limit):
            raise ValueError("Derived input_voltage_limit must remain finite")

    @property
    def effective_pole_inertia(self) -> float:
        """Pivot inertia; None selects the original uniform-rod formula."""
        if self.pole_inertia is not None:
            return self.pole_inertia
        return (4.0 / 3.0) * self.pole_mass * self.com_length**2

    @property
    def sample_rate_hz(self) -> float:
        return 1.0 / self.control_dt

    @property
    def input_voltage_limit(self) -> float:
        """Command full scale in V; defaults are +/-10 V and +/-22.5 N."""
        return self.force_limit / self.force_per_volt

    def voltage_to_force(self, command_volts: float) -> float:
        """Convert a finite command voltage to a saturated cart force in N.

        This is the selected current-servo command calibration, not a motor
        terminal-voltage model. Clip before multiplication to avoid overflow.
        """
        voltage = float(command_volts)
        if not math.isfinite(voltage):
            raise ValueError("command_volts must be finite")
        voltage = max(-self.input_voltage_limit, min(self.input_voltage_limit, voltage))
        return voltage * self.force_per_volt

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if values["input_delay_range"] is not None:
            values["input_delay_range"] = list(values["input_delay_range"])
        # Unset per-direction friction is omitted, so plants without it keep
        # their historical canonical form and configuration hashes.
        for name in DIRECTIONAL_FIELDS:
            if values[name] is None:
                del values[name]
        # Likewise unused spatial friction (the default) is omitted.
        if self.spatial_friction == SpatialFrictionConfig():
            del values["spatial_friction"]
        else:
            values["spatial_friction"] = self.spatial_friction.to_dict()
        if self.spatial_friction_difficulty == 0.0:
            del values["spatial_friction_difficulty"]
        return values

    @classmethod
    def legacy(cls, **overrides: Any) -> "SimulatorConfig":
        """Original 50 Hz plant, for existing checkpoints and regression tests."""
        values = dict(
            cart_mass=1.0, pole_mass=0.25, com_length=0.5, pole_length=1.0,
            pole_inertia=None, gravity=9.81, cart_viscous=2.0,
            cart_coulomb=2.0, cart_static=0.0, pole_viscous=0.06,
            pole_coulomb=0.08, cart_smooth_speed=0.02, pole_smooth_speed=0.05,
            friction_mode="smooth", cart_positive_scale=1.0, cart_negative_scale=1.0,
            age_years=0.0, cart_coulomb_multiplier_20y=1.0,
            cart_viscous_multiplier_20y=1.0, pole_friction_multiplier_20y=1.0,
            force_limit=20.0, force_per_volt=2.25, position_limit=2.4, control_dt=0.02,
            integration_substeps=8, input_delay_samples=0, input_delay_range=None,
            x_quantum=0.02, angle_bins=72, x_noise_std=0.0, angle_noise_std=0.0,
        )
        values.update(overrides)
        if "com_length" in overrides and "pole_length" not in overrides:
            values["pole_length"] = 2.0 * values["com_length"]
        return cls(**values)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any], *, legacy: bool = False) -> "SimulatorConfig":
        """Load modern settings, or explicitly migrate a schema-1 saved plant."""
        values = dict(values)
        return cls.legacy(**values) if legacy else cls(**values)


def wrap_angle(angle: float) -> float:
    """Wrap radians to [-pi, pi)."""
    return (float(angle) + math.pi) % _TAU - math.pi


def directional_friction(config: Any, name: str, direction: str) -> float:
    """Age-zero friction ``name`` (a DIRECTIONAL_FRICTION entry) in ``direction``.

    An explicit ``<name>_<direction>`` value wins; otherwise the shared value,
    times ``cart_<direction>_scale`` for cart terms. ``config`` only needs the
    attributes, so a partially edited namespace can be evaluated too.
    """
    if name not in DIRECTIONAL_FRICTION or direction not in DIRECTIONS:
        raise ValueError(f"Unknown directional friction {name!r}/{direction!r}")
    value = getattr(config, f"{name}_{direction}")
    if value is not None:
        return value
    shared = getattr(config, name)
    if name.startswith("cart_"):
        return shared * getattr(config, f"cart_{direction}_scale")
    return shared


def friction_age_factors(config: Any) -> dict[str, float]:
    """Aging multiplier applied to each DIRECTIONAL_FRICTION term."""
    fraction = config.age_years / 20.0
    dry = 1.0 + (config.cart_coulomb_multiplier_20y - 1.0) * fraction
    pole = 1.0 + (config.pole_friction_multiplier_20y - 1.0) * fraction
    return {"cart_static": dry, "cart_coulomb": dry,
            "cart_viscous": 1.0 + (config.cart_viscous_multiplier_20y - 1.0) * fraction,
            "pole_coulomb": pole, "pole_viscous": pole}


def friction_parameters(config: SimulatorConfig) -> dict[str, float]:
    """Derived (aged) per-direction friction; no simulator state is involved."""
    age = friction_age_factors(config)
    return {f"{name}_{direction}": directional_friction(config, name, direction) * age[name]
            for name in ("cart_viscous", "cart_coulomb", "cart_static", "pole_viscous", "pole_coulomb")
            for direction in DIRECTIONS}


class _Coefficients(NamedTuple):
    total_mass: float
    ml: float
    inertia: float
    mgl: float
    bx_positive: float
    bx_negative: float
    cx_positive: float
    cx_negative: float
    sx_positive: float
    sx_negative: float
    bp: float           # pivot viscous/Coulomb for omega >= 0 (names kept for v4.1 fixtures)
    cp: float
    bp_negative: float  # ... and for omega < 0
    cp_negative: float
    inv_vx: float
    inv_wp: float
    stiction: bool


def _coefficients(config: SimulatorConfig) -> _Coefficients:
    ml = config.pole_mass * config.com_length
    f = friction_parameters(config)
    return _Coefficients(
        config.cart_mass + config.pole_mass, ml, config.effective_pole_inertia,
        ml * config.gravity, f["cart_viscous_positive"], f["cart_viscous_negative"],
        f["cart_coulomb_positive"], f["cart_coulomb_negative"],
        f["cart_static_positive"], f["cart_static_negative"],
        f["pole_viscous_positive"], f["pole_coulomb_positive"],
        f["pole_viscous_negative"], f["pole_coulomb_negative"],
        1.0 / config.cart_smooth_speed, 1.0 / config.pole_smooth_speed,
        config.friction_mode == "stiction",
    )


def cart_friction(velocity: float, config: SimulatorConfig) -> float:
    """Signed kinetic DRAG to subtract from force; zero at zero velocity.

    Static friction is a constraint, not this function's value at v=0. In
    stiction mode rhs/the integrator solve that constraint including coupling.
    """
    velocity = float(velocity)
    if not math.isfinite(velocity):
        raise ValueError("velocity must be finite")
    if velocity == 0.0:
        return 0.0
    c = _coefficients(config)
    b, dry = ((c.bx_positive, c.cx_positive) if velocity > 0.0
              else (c.bx_negative, c.cx_negative))
    sign = math.copysign(1.0, velocity)
    return b * velocity + dry * (sign if c.stiction else math.tanh(velocity * c.inv_vx))


def _pole_rhs(angle: float, omega: float, c: _Coefficients) -> float:
    b, dry = (c.bp, c.cp) if omega >= 0.0 else (c.bp_negative, c.cp_negative)
    return c.mgl * math.sin(angle) - b * omega - dry * math.tanh(omega * c.inv_wp)


def _static_required(angle: float, omega: float, force: float, c: _Coefficients) -> float:
    """Cart drag required for x_ddot=0, including the passive pole reaction."""
    return (force + c.ml * math.sin(angle) * omega * omega
            - c.ml * math.cos(angle) * _pole_rhs(angle, omega, c) / c.inertia)


def _can_stick(angle: float, omega: float, force: float, c: _Coefficients) -> bool:
    required = _static_required(angle, omega, force, c)
    return -c.sx_negative <= required <= c.sx_positive


def _accelerations(velocity: float, angle: float, omega: float, force: float,
                   c: _Coefficients, mode: int | None = None) -> tuple[float, float]:
    """mode=0 locks cart, +/-1 holds sliding sign through an RK4 event trial."""
    pole_rhs = _pole_rhs(angle, omega, c)
    if mode == 0:
        return 0.0, pole_rhs / c.inertia
    if c.stiction:
        if mode is None:
            if velocity == 0.0:
                if _can_stick(angle, omega, force, c):
                    return 0.0, pole_rhs / c.inertia
                mode = 1 if _static_required(angle, omega, force, c) > 0.0 else -1
            else:
                mode = 1 if velocity > 0.0 else -1
        b, dry = ((c.bx_positive, c.cx_positive) if mode > 0
                  else (c.bx_negative, c.cx_negative))
        drag = b * velocity + dry * mode
    else:
        b, dry = ((c.bx_positive, c.cx_positive) if velocity >= 0.0
                  else (c.bx_negative, c.cx_negative))
        drag = b * velocity + dry * math.tanh(velocity * c.inv_vx)
    coupling = c.ml * math.cos(angle)
    cart_rhs = force - drag + c.ml * math.sin(angle) * omega * omega
    inverse_determinant = 1.0 / (c.total_mass * c.inertia - coupling * coupling)
    return ((c.inertia * cart_rhs - coupling * pole_rhs) * inverse_determinant,
            (c.total_mass * pole_rhs - coupling * cart_rhs) * inverse_determinant)


def rhs(state: Sequence[float], force: float, config: SimulatorConfig) -> np.ndarray:
    """Continuous [x, x_dot, phi, phi_dot] derivative, for verification only.

    This function takes instantaneous applied force; the simulator handles
    saturation and sampled delay before integrating. At rest it enforces the
    cart's static-friction constraint when the coupled load permits sticking.
    """
    _, velocity, angle, omega = state
    acceleration, angular_acceleration = _accelerations(
        float(velocity), float(angle), float(omega), float(force), _coefficients(config))
    return np.array([velocity, acceleration, omega, angular_acceleration], dtype=np.float64)


def mechanical_energy(state: Sequence[float], config: SimulatorConfig) -> float:
    """Kinetic plus gravitational energy; potential is zero horizontally."""
    _, velocity, angle, omega = state
    c = _coefficients(config)
    return float(0.5 * c.total_mass * velocity**2
                 + c.ml * math.cos(angle) * velocity * omega
                 + 0.5 * c.inertia * omega**2 + c.mgl * math.cos(angle))


def _rk4(state: tuple[float, float, float, float], force: float, h: float,
         c: _Coefficients, mode: int | None = None) -> tuple[float, float, float, float]:
    x, v, angle, omega = state
    half_h, sixth_h = 0.5 * h, h / 6.0
    a1, b1 = _accelerations(v, angle, omega, force, c, mode)
    a2, b2 = _accelerations(v + half_h * a1, angle + half_h * omega,
                            omega + half_h * b1, force, c, mode)
    a3, b3 = _accelerations(v + half_h * a2,
                            angle + half_h * (omega + half_h * b1),
                            omega + half_h * b2, force, c, mode)
    a4, b4 = _accelerations(v + h * a3, angle + h * (omega + half_h * b2),
                            omega + h * b3, force, c, mode)
    return (x + h * v + h * sixth_h * (a1 + a2 + a3),
            v + sixth_h * (a1 + 2.0 * (a2 + a3) + a4),
            angle + h * omega + h * sixth_h * (b1 + b2 + b3),
            omega + sixth_h * (b1 + 2.0 * (b2 + b3) + b4))


def _contact(previous: tuple, current: tuple, limit: float) -> tuple[tuple, bool]:
    if -limit < current[0] < limit:
        return current, False
    contact_x = limit if current[0] >= limit else -limit
    fraction = (contact_x - previous[0]) / (current[0] - previous[0])
    point = tuple(a + fraction * (b - a) for a, b in zip(previous, current))
    return (contact_x, *point[1:]), True


# Stop/release event localization, shared with the batched simulator.
# A safeguarded Illinois (regula falsi) search on the bracket [lo, hi]: lo is
# still in the current sliding/sticking regime, hi is past the event, and hi is
# returned, exactly as plain bisection did. The event margins are smooth within
# a substep, so this converges superlinearly; it stops once the bracket is
# narrower than EVENT_RESOLUTION_FLOAT64 of the interval (the resolution of the
# former 30 bisections) and never takes more than EVENT_MAX_ITERATIONS trials.
EVENT_RESOLUTION_FLOAT64 = 2.0 ** -30
EVENT_RESOLUTION_FLOAT32 = 2.0 ** -20
EVENT_MAX_ITERATIONS = 30
EVENT_SAFEGUARD = 1.0 / 64.0  # trials stay strictly inside the bracket


def _static_margin(angle: float, omega: float, force: float, c: _Coefficients) -> float:
    """>= 0 exactly when ``_can_stick``: distance to the nearer static threshold."""
    required = _static_required(angle, omega, force, c)
    return min(required + c.sx_negative, c.sx_positive - required)


def _locate_event(margin, remaining: float, start_margin: float, end_margin: float,
                  inclusive: bool) -> float:
    """First time in (0, remaining] where ``margin(t)`` leaves the current regime.

    ``margin(t)`` is positive before the event (``>= 0`` counts as before when
    ``inclusive``) and the caller guarantees the regime holds at 0 and fails at
    ``remaining``. Returns the post-event end of the final bracket.
    """
    lo, hi = 0.0, remaining
    g_lo, g_hi = max(start_margin, 0.0), min(end_margin, 0.0)
    side = 0  # +1: lo moved last, -1: hi moved last
    tolerance = remaining * EVENT_RESOLUTION_FLOAT64
    for _ in range(EVENT_MAX_ITERATIONS):
        width = hi - lo
        if width <= tolerance:
            break
        denominator = g_lo - g_hi
        fraction = g_lo / denominator if denominator > 0.0 else 0.5
        fraction = min(max(fraction, EVENT_SAFEGUARD), 1.0 - EVENT_SAFEGUARD)
        trial_time = lo + fraction * width
        g = margin(trial_time)
        if g >= 0.0 if inclusive else g > 0.0:
            if side > 0:
                g_hi *= 0.5  # Illinois: the retained end repeats
            lo, g_lo, side = trial_time, max(g, 0.0), 1
        else:
            if side < 0:
                g_lo *= 0.5
            hi, g_hi, side = trial_time, min(g, 0.0), -1
    return hi


def _stick_slip_step(state: tuple, force: float, h: float, c: _Coefficients,
                     limit: float) -> tuple[tuple, bool]:
    """RK4 between events, with located stop/release events (``_locate_event``).

    Dry friction is not smoothed into creeping motion. When sliding reaches
    zero, stop exactly there and solve the sticking constraint for the remaining
    substep. During sticking, x and x_dot are held exactly; the passive pole
    keeps moving. A release is localized if the locked end-point load exceeds
    the static bound. Substeps resolve any faster changes in that load.
    """
    remaining = h
    forced_direction = None
    for _ in range(16):
        if remaining <= max(1e-14, h * 1e-12):
            return state, False
        _, velocity, angle, omega = state
        if forced_direction is None and velocity == 0.0 and _can_stick(angle, omega, force, c):
            candidate = _rk4(state, force, remaining, c, 0)
            if _can_stick(candidate[2], candidate[3], force, c):
                return candidate, False

            def locked_margin(t, state=state):
                trial = _rk4(state, force, t, c, 0)
                return _static_margin(trial[2], trial[3], force, c)

            hi = _locate_event(locked_margin, remaining, _static_margin(angle, omega, force, c),
                               _static_margin(candidate[2], candidate[3], force, c), inclusive=True)
            event = _rk4(state, force, hi, c, 0)
            forced_direction = 1 if _static_required(event[2], event[3], force, c) > 0.0 else -1
            state = event
            remaining -= hi
            continue
        if forced_direction is not None:
            direction = forced_direction
            forced_direction = None
        elif velocity != 0.0:
            direction = 1 if velocity > 0.0 else -1
        else:
            direction = 1 if _static_required(angle, omega, force, c) > 0.0 else -1
        candidate = _rk4(state, force, remaining, c, direction)
        if direction * candidate[1] >= 0.0:
            return _contact(state, candidate, limit)
        # Locate the first zero-velocity event within this small substep.
        def sliding_margin(t, state=state, direction=direction):
            return direction * _rk4(state, force, t, c, direction)[1]

        hi = _locate_event(sliding_margin, remaining, direction * velocity, direction * candidate[1],
                           inclusive=False)
        event = _rk4(state, force, hi, c, direction)
        event, hit = _contact(state, event, limit)
        if hit:
            return event, True
        state = (event[0], 0.0, event[2], event[3])
        remaining -= hi
    raise FloatingPointError("Too many stick/slip events; increase integration_substeps")


class CartPoleSimulator:
    """Force-driven plant exposing exactly the current sampled [x, phi].

    At step k, the clipped command u[k] enters a zero-filled FIFO; applied force
    during that step is u[k-d]. For d=1 the first command acts on the SECOND
    call to step. Reset clears the queue. A rail contact ends the episode;
    no impact bounce or recovery is invented.
    """

    def __init__(self, config: SimulatorConfig | None = None, seed: int = 0):
        self.config = SimulatorConfig() if config is None else config
        if not isinstance(self.config, SimulatorConfig):
            raise TypeError("config must be a SimulatorConfig")
        self._coefficients = _coefficients(self.config)
        self._rng = np.random.default_rng(seed)
        self._sensor_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self._state = np.zeros(4, dtype=np.float64)
        self._measurement = np.zeros(2, dtype=np.float32)
        self._rail_hit = False
        self._last_commanded_force = 0.0
        self._last_applied_force = 0.0
        self._input_delay_samples = self.config.input_delay_samples
        self._command_queue: deque[float] = deque()
        self.reset()

    @property
    def rail_hit(self) -> bool:
        return self._rail_hit

    @property
    def last_commanded_force(self) -> float:
        """Last clipped issued command, in N; actuator bookkeeping only."""
        return self._last_commanded_force

    @property
    def last_applied_force(self) -> float:
        """Delayed command held during the last step, for offline diagnostics."""
        return self._last_applied_force

    @property
    def input_delay_samples(self) -> int:
        """This episode's delay; offline metadata, not a policy observation."""
        return self._input_delay_samples

    def get_config(self) -> SimulatorConfig:
        return self.config

    def reset(self, seed: int | None = None,
              initial_state: Sequence[float] | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._sensor_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        if initial_state is None:
            x_spread = min(0.05, 0.1 * self.config.position_limit)
            state = np.array([
                self._rng.uniform(-x_spread, x_spread), self._rng.uniform(-0.02, 0.02),
                math.pi + self._rng.uniform(-0.05, 0.05), self._rng.uniform(-0.02, 0.02),
            ], dtype=np.float64)
        else:
            state = np.asarray(initial_state, dtype=np.float64)
            if state.shape != (4,) or not np.all(np.isfinite(state)):
                raise ValueError("initial_state must contain four finite numbers")
            if abs(float(state[0])) >= self.config.position_limit:
                raise ValueError("initial cart position must be strictly inside the rails")
            state = state.copy()
        self._state = state
        self._rail_hit = False
        delay_range = self.config.input_delay_range
        self._input_delay_samples = (self.config.input_delay_samples if delay_range is None
                                     else int(self._rng.integers(delay_range[0], delay_range[1] + 1)))
        self._command_queue = deque([0.0] * self._input_delay_samples)
        self._last_commanded_force = self._last_applied_force = 0.0
        self._sample_sensors()
        return self.measure()

    def _sample_sensors(self) -> None:
        """One noise draw per sensor tick, then quantize; noise never drives physics."""
        x, _, angle, _ = self._state
        config = self.config
        if config.x_noise_std:
            x += self._sensor_rng.normal(0.0, config.x_noise_std)
        if config.angle_noise_std:
            angle += self._sensor_rng.normal(0.0, config.angle_noise_std)
        # ADC range saturates at the rail; this never clips the actual state.
        x = max(-config.position_limit, min(config.position_limit, float(x)))
        dx, dphi = config.x_quantum, _TAU / config.angle_bins
        quantized_x = round(x / dx) * dx
        quantized_angle = wrap_angle(round(wrap_angle(float(angle)) / dphi) * dphi)
        self._measurement = np.array([quantized_x, quantized_angle], dtype=np.float32)
        if float(self._measurement[1]) < -math.pi:
            self._measurement[1] = np.nextafter(np.float32(-math.pi), np.float32(0.0))
        if float(self._measurement[1]) >= math.pi:
            self._measurement[1] = np.nextafter(np.float32(math.pi), np.float32(0.0))

    def measure(self) -> np.ndarray:
        """Fresh COPY of the same current two-channel sensor sample.

        Repeated reads do not generate new noise or expose intersample states.
        Samples update exactly once at reset and at each completed control step.
        """
        return self._measurement.copy()

    def step_voltage(self, command_volts: float) -> np.ndarray:
        """Issue an input-voltage command through the same delay and mechanics.

        At the selected 2.25 N/V gain, +/-1.5 V means +/-3.375 N. This method
        returns the same two sensors as step(force_newtons); no extra tick,
        noise draw, or actuator delay is introduced by the unit conversion.
        """
        return self.step(self.config.voltage_to_force(command_volts))

    def step(self, force_newtons: float) -> np.ndarray:
        """Queue a bounded force command, integrate one Ts, return only [x, phi]."""
        if self._rail_hit:
            raise RuntimeError("A rail was hit; reset the simulator before stepping again")
        force = float(force_newtons)
        if not math.isfinite(force):
            raise ValueError("force_newtons must be finite")
        config = self.config
        command = max(-config.force_limit, min(config.force_limit, force))
        self._last_commanded_force = command
        self._command_queue.append(command)
        applied = self._command_queue.popleft()
        self._last_applied_force = applied
        h = config.control_dt / config.integration_substeps
        state = tuple(map(float, self._state))
        for _ in range(config.integration_substeps):
            if self._coefficients.stiction:
                state, hit = _stick_slip_step(state, applied, h, self._coefficients, config.position_limit)
            else:
                candidate = _rk4(state, applied, h, self._coefficients)
                state, hit = _contact(state, candidate, config.position_limit)
            if hit:
                self._rail_hit = True
                break
        if not all(map(math.isfinite, state)):
            raise FloatingPointError("Nonfinite physical state; check integration settings")
        self._state[:] = state
        self._sample_sensors()
        return self.measure()
