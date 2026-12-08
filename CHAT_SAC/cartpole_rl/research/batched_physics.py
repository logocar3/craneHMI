"""Batched tensor port of the PS600 reference mechanics.

The public sensor output is still only ``[x_quantized, phi_quantized]``. Full
state and force diagnostics are explicit evaluator-only attributes. Every
tensor has a leading environment dimension; no loop iterates over vehicles.

The reference's discontinuous stop/release events are retained, including its
16-event guard and its event localization: the tensor form of
``physics._locate_event`` (safeguarded Illinois regula falsi, stopping at the
reference resolution in float64). CUDA uses fixed-bound masked tensor loops:
no event predicate is converted to a Python scalar. This portable eager path
does not require a Windows compiler but can be expensive at nonzero friction.
Optional compilation fuses this same fixed graph; it never substitutes a
tensor-conditioned host loop. RK4 stages and event-localization trials share invariant
friction data and their first acceleration. CPU skips event localization when
no row has an event. Float64 is available for reference-parity diagnostics;
float32 is the normal dtype. Actual speed must be benchmarked.
"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import math
from dataclasses import replace
from typing import Any

import torch

from ..physics import (DIRECTIONAL_FIELDS, EVENT_MAX_ITERATIONS, EVENT_RESOLUTION_FLOAT32,
                       EVENT_RESOLUTION_FLOAT64, EVENT_SAFEGUARD, SimulatorConfig, _coefficients)
from .domain_randomization import continuous_delay, maximum_delay, parameter_bounds, validate_randomization
from .spatial_friction import (SPATIAL_INFO_FIELDS, generate_raw, lookup as spatial_lookup, pchip_slopes,
                               scale_profiles, spatial_coefficients)


# Keep equal to cartpole_rl.simulators.ps600.PS600Backend.version (checked by tests).
SIMULATOR_VERSION = "ps600-tensor-1"
RNG_VERSION = "counter32-v1"


def _coefficient_tensor(value, reference):
    """Keep the scalar reference path while allowing one coefficient per row."""
    return value if torch.is_tensor(value) else torch.full_like(reference, value)


def _same(a, b):
    """True when two coefficients are known equal without a tensor comparison."""
    return a is b or (not torch.is_tensor(a) and not torch.is_tensor(b) and a == b)


def _pole_friction(omega, c):
    """Pivot viscous/Coulomb coefficients for the rotation direction of omega."""
    if _same(c.bp, c.bp_negative) and _same(c.cp, c.cp_negative):
        return c.bp, c.cp
    positive = omega >= 0
    return (torch.where(positive, _coefficient_tensor(c.bp, omega), _coefficient_tensor(c.bp_negative, omega)),
            torch.where(positive, _coefficient_tensor(c.cp, omega), _coefficient_tensor(c.cp_negative, omega)))


def _pole_rhs(angle, omega, c, sine=None):
    sine = torch.sin(angle) if sine is None else sine
    b, dry = _pole_friction(omega, c)
    return c.mgl * sine - b * omega - dry * torch.tanh(omega * c.inv_wp)


def _required(angle, omega, force, c):
    sine = torch.sin(angle)
    return (force + c.ml * sine * omega.square()
            - c.ml * torch.cos(angle) * _pole_rhs(angle, omega, c, sine) / c.inertia)


def _within_static(required, c):
    return (required >= -c.sx_negative) & (required <= c.sx_positive)


def _can_stick(angle, omega, force, c):
    return _within_static(_required(angle, omega, force, c), c)


def _sliding_coefficients(reference, c, mode):
    """The sliding direction stays fixed until an exactly located event.

    Selecting these tensors once saves four coefficient allocations, two
    selections and two mode comparisons per acceleration evaluation. They are
    also shared by all event-localization trials from the same state.
    """
    positive = mode > 0
    b = torch.where(positive, _coefficient_tensor(c.bx_positive, reference),
                    _coefficient_tensor(c.bx_negative, reference))
    dry = torch.where(positive, _coefficient_tensor(c.cx_positive, reference),
                      _coefficient_tensor(c.cx_negative, reference))
    return b, dry * mode, mode == 0


def _accelerations(v, angle, omega, force, c, mode=None, friction=None):
    sine = torch.sin(angle)
    pole = _pole_rhs(angle, omega, c, sine)
    if c.stiction:
        b, dry_force, locked = (_sliding_coefficients(v, c, mode)
                                if friction is None else friction)
        drag = b * v + dry_force
    else:
        b = torch.where(v >= 0, _coefficient_tensor(c.bx_positive, v), _coefficient_tensor(c.bx_negative, v))
        dry = torch.where(v >= 0, _coefficient_tensor(c.cx_positive, v), _coefficient_tensor(c.cx_negative, v))
        drag = b * v + dry * torch.tanh(v * c.inv_vx)
    coupling = c.ml * torch.cos(angle)
    cart = force - drag + c.ml * sine * omega.square()
    inverse = 1.0 / (c.total_mass * c.inertia - coupling.square())
    acceleration = (c.inertia * cart - coupling * pole) * inverse
    angular = (c.total_mass * pole - coupling * cart) * inverse
    if c.stiction:
        acceleration = torch.where(locked, 0.0, acceleration)
        angular = torch.where(locked, pole / c.inertia, angular)
    return acceleration, angular


def _prepare_rk4(state, force, c, mode):
    parts = state.unbind(-1)
    _, v, angle, omega = parts
    friction = _sliding_coefficients(v, c, mode) if c.stiction else None
    first = _accelerations(v, angle, omega, force, c, mode, friction)
    return parts, friction, first


def _rk4(state, force, h, c, mode=None, *, prepared=None):
    # Event localization changes only h. Its starting state, force and sliding
    # mode are identical, so both friction selection and k1 are reusable.
    parts, friction, first = _prepare_rk4(state, force, c, mode) if prepared is None else prepared
    x, v, angle, omega = parts
    half, sixth = 0.5 * h, h / 6.0
    a1, b1 = first
    a2, b2 = _accelerations(v + half * a1, angle + half * omega,
                            omega + half * b1, force, c, mode, friction)
    a3, b3 = _accelerations(v + half * a2,
                            angle + half * (omega + half * b1),
                            omega + half * b2, force, c, mode, friction)
    a4, b4 = _accelerations(v + h * a3, angle + h * (omega + half * b2),
                            omega + h * b3, force, c, mode, friction)
    return torch.stack((
        x + h * v + h * sixth * (a1 + a2 + a3),
        v + sixth * (a1 + 2.0 * (a2 + a3) + a4),
        angle + h * omega + h * sixth * (b1 + b2 + b3),
        omega + sixth * (b1 + 2.0 * (b2 + b3) + b4),
    ), dim=-1)


def _contact(previous, current, limit):
    hit = (current[:, 0] <= -limit) | (current[:, 0] >= limit)
    boundary = _coefficient_tensor(limit, current[:, 0])
    contact = torch.where(current[:, 0] >= limit, boundary, -boundary)
    difference = current[:, 0] - previous[:, 0]
    safe_difference = torch.where(difference != 0, difference, torch.ones_like(difference))
    fraction = (contact - previous[:, 0]) / safe_difference
    point = previous + fraction[:, None] * (current - previous)
    point = torch.cat((contact[:, None], point[:, 1:]), dim=-1)
    return torch.where(hit[:, None], point, current), hit


# Event localization: the tensor form of ``physics._locate_event`` (safeguarded
# Illinois regula falsi on the stop/release bracket; constants shared with the
# scalar reference). Float64 stops at the reference resolution; float32 at
# 2^-20 of the interval, already finer than 12 bisections, which were
# indistinguishable from 30 in rollouts.
EVENT_RESOLUTION = {torch.float64: EVENT_RESOLUTION_FLOAT64, torch.float32: EVENT_RESOLUTION_FLOAT32}
EVENT_FIXED_ITERATIONS = 10       # fixed device-control count (no host sync)


def _event_margin(trial, force, c, mode, locked):
    """Continuous event function: positive before the event, nonpositive after.

    Sticking rows: distance of the required holding force to the nearer static
    threshold (``>= 0`` exactly when ``_can_stick``). Sliding rows: ``mode*v``
    (``> 0`` exactly while still sliding in the current direction).
    """
    required = _required(trial[:, 2], trial[:, 3], force, c)
    static_margin = torch.minimum(required + c.sx_negative, c.sx_positive - required)
    return torch.where(locked, static_margin, mode * trial[:, 1])


def _locate_event(state, force, remaining, mode, locked, events, c, device_control, prepared,
                  start_margin, end_margin):
    lo = torch.zeros_like(remaining)
    hi = torch.where(events, remaining, 0.0)
    g_lo = torch.where(events, start_margin.clamp(min=0.0), 0.0)
    g_hi = torch.where(events, end_margin.clamp(max=0.0), 0.0)
    side = torch.zeros_like(remaining)  # +1: lo moved last, -1: hi moved last
    tolerance = hi * EVENT_RESOLUTION.get(remaining.dtype, 2.0 ** -20)
    # On CPU the caller has already skipped a batch with no events, and this
    # loop stops once every bracket is resolved. With device control the count
    # is fixed: tensor-conditioned host loops can synchronize.
    iterations = EVENT_FIXED_ITERATIONS if device_control else EVENT_MAX_ITERATIONS
    for _ in range(iterations):
        width = hi - lo
        if not device_control and not bool((width > tolerance).any()):
            break
        denominator = g_lo - g_hi
        fraction = torch.where(denominator > 0, g_lo / torch.where(denominator > 0, denominator, 1.0), 0.5)
        trial_time = lo + fraction.clamp(EVENT_SAFEGUARD, 1.0 - EVENT_SAFEGUARD) * width
        trial = _rk4(state, force, trial_time, c, mode, prepared=prepared)
        g = _event_margin(trial, force, c, mode, locked)
        before = torch.where(locked, g >= 0.0, g > 0.0)
        # Illinois: halve the retained endpoint's value when one side repeats.
        g_hi = torch.where(before & (side > 0), 0.5 * g_hi, g_hi)
        g_lo = torch.where(~before & (side < 0), 0.5 * g_lo, g_lo)
        lo = torch.where(before, trial_time, lo)
        hi = torch.where(before, hi, trial_time)
        g_lo = torch.where(before, g.clamp(min=0.0), g_lo)
        g_hi = torch.where(before, g_hi, g.clamp(max=0.0))
        side = torch.where(before, 1.0, -1.0)
    return hi


def _event_iteration(state, remaining, forced, hit, force, c, limit, tolerance, device_control,
                     frictionless_rows=None):
    active = (remaining > tolerance) & ~hit
    v, angle, omega = state[:, 1], state[:, 2], state[:, 3]
    # Exact zero is an explicit mechanical constraint: zero events below write
    # it exactly. Every nonzero velocity, however tiny, follows the sliding law.
    required = _required(angle, omega, force, c)
    locked = (forced == 0) & (v == 0) & _within_static(required, c)
    if frictionless_rows is not None:
        # A previous zero-friction episode must retain its ordinary full RK4
        # step when other rows adopt friction after an adaptive range update.
        locked = locked & ~frictionless_rows
    direction = torch.where(forced != 0, forced,
                            torch.where(v != 0, torch.sign(v),
                                        torch.where(required > 0, 1.0, -1.0)))
    mode = torch.where(locked, 0.0, direction)
    prepared = _prepare_rk4(state, force, c, mode)
    candidate = _rk4(state, force, remaining, c, mode, prepared=prepared)
    completed = active & torch.where(
        locked, _can_stick(candidate[:, 2], candidate[:, 3], force, c),
        direction * candidate[:, 1] >= 0.0)
    if frictionless_rows is not None:
        completed = completed | (active & frictionless_rows)
    events = active & ~completed
    candidate, candidate_hit = _contact(state, candidate, limit)
    if not device_control and not bool(events.any()):
        # CPU-only branch. No event means no bisection, zero-time RK4, second
        # contact interpolation, release-load calculation or event merging.
        return (torch.where(completed[:, None], candidate, state),
                torch.zeros_like(remaining), torch.zeros_like(forced),
                hit | (completed & candidate_hit))
    start_margin = _event_margin(state, force, c, mode, locked)
    end_margin = _event_margin(candidate, force, c, mode, locked)
    event_time = _locate_event(state, force, remaining, mode, locked, events, c, device_control, prepared,
                               start_margin, end_margin)
    event = _rk4(state, force, event_time, c, mode, prepared=prepared)
    event, event_hit = _contact(state, event, limit)
    stopped_velocity = torch.where(events & ~locked & ~event_hit, 0.0, event[:, 1])
    event = torch.stack((event[:, 0], stopped_velocity, event[:, 2], event[:, 3]), -1)
    next_state = torch.where(completed[:, None], candidate, state)
    next_state = torch.where(events[:, None], event, next_state)
    next_hit = hit | (completed & candidate_hit) | (events & event_hit)
    next_remaining = torch.where(events, remaining - event_time, 0.0)
    next_remaining = torch.where(next_hit, 0.0, next_remaining)
    next_forced = torch.where(events & locked,
                              torch.where(_required(event[:, 2], event[:, 3], force, c) > 0,
                                          torch.ones_like(forced), -torch.ones_like(forced)),
                              0.0)
    return next_state, next_remaining, next_forced, next_hit


def _stick_slip(state, force, h, c, limit, already_hit, device_control, frictionless_rows=None):
    remaining = torch.where(already_hit, 0.0, torch.full_like(force, h))
    forced = torch.zeros_like(force)
    hit = already_hit.clone()
    tolerance = max(1e-14, h * 1e-12)
    if device_control:
        for _ in range(16):
            state, remaining, forced, hit = _event_iteration(
                state, remaining, forced, hit, force, c, limit, tolerance, True, frictionless_rows)
    else:
        for _ in range(16):
            if not bool(((remaining > tolerance) & ~hit).any()):
                break
            state, remaining, forced, hit = _event_iteration(
                state, remaining, forced, hit, force, c, limit, tolerance, False, frictionless_rows)
    overflow = (remaining > tolerance) & ~hit
    return state, hit, overflow


def _integrate(state, force, rail_hit, c, dt, substeps, limit, device_control, frictionless_rows=None,
               previous_force=None, delay_fraction=None, spatial=None):
    """Integrate one control interval.

    With a fractional delay d = n + f, ``previous_force`` (u[k-n-1]) acts for
    the first fraction f of the interval and ``force`` (u[k-n]) afterwards.
    Each substep uses the exact time average of that piecewise-constant force
    over the substep, so f on a substep boundary is reproduced exactly.

    ``spatial`` (optional) returns the coefficients with the spatial friction
    offset at given cart positions. It is evaluated at each substep's starting
    position and held for that substep's RK4 stages and stick/slip events: the
    position changes there by at most |v|*h (1 mm at 2 m/s and 0.5 ms), far
    below the profile's feature widths.
    """
    overflow = torch.zeros_like(rail_hit)
    h = dt / substeps
    applied = force
    base = c
    for index in range(substeps):
        if delay_fraction is not None:
            weight = (delay_fraction * substeps - index).clamp(0.0, 1.0)
            force = applied + weight * (previous_force - applied)
        if spatial is not None:
            c = spatial(base, state[:, 0])
        if c.stiction:
            state, rail_hit, failed = _stick_slip(state, force, h, c, limit, rail_hit,
                                                device_control, frictionless_rows)
            overflow = overflow | failed
        else:
            candidate = _rk4(state, force, h, c)
            candidate, contact = _contact(state, candidate, limit)
            state = torch.where(rail_hit[:, None], state, candidate)
            rail_hit = rail_hit | contact
    return state, rail_hit, overflow


def _validate_range_version(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63:
        raise ValueError("range_version must be a nonnegative int64 integer")
    return value


def _adaptive_envelope(config, current, allowed, range_version):
    """Validate allocation bounds without narrowing existing sampled episodes."""
    _validate_range_version(range_version)
    if allowed is None:
        allowed = {}
    if not isinstance(allowed, Mapping):
        raise ValueError("adaptive_allowed_randomization must be a mapping")
    unknown = set(allowed) - set(current)
    if unknown:
        raise ValueError("Adaptive parameters need current randomization ranges: " +
                         ", ".join(map(str, sorted(unknown, key=str))))
    envelope = validate_randomization(config, {**current, **allowed})
    allowed = {name: deepcopy(envelope[name]) for name in allowed}
    for name, specification in allowed.items():
        kind, bounds = next(iter(specification.items()))
        current_kind, current_bounds = next(iter(current[name].items()))
        if kind != current_kind or not bounds[0] <= current_bounds[0] <= current_bounds[1] <= bounds[1]:
            raise ValueError(f"Current randomization.{name} must lie inside its adaptive allowed range")
    if not allowed and range_version:
        raise ValueError("range_version requires adaptive_allowed_randomization")
    return allowed, envelope


class BatchedCartPoleSimulator:
    """N independent delayed PS600 plants on one torch device.

    ``step`` and ``step_voltage`` freeze already terminated rows until reset.
    A masked reset never changes another row's state, queue, noise stream or
    episode ID. Counter-based RNG deliberately differs from NumPy's algorithm;
    equality tests use matching explicit initial states and noise samples.

    ``friction_scale_range`` scales every friction coefficient relative to the
    configured directional/aged plant, once per episode. ``None`` retains the
    original fixed plant; ``(0, 0)`` disables stiction and all friction entirely.
    ``operating_clearance`` adds an inner termination boundary without moving
    the physical rails. Both kinds of contact freeze a row until reset.
    """

    def __init__(self, config: SimulatorConfig | None = None, num_envs: int = 1,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                 seed: int = 0, compile_physics: bool | None = None,
                 compile_backend: str = "inductor", fixed_control: bool | None = None,
                 *, operating_clearance: float = 0.0,
                 friction_scale_range: tuple[float, float] | None = None,
                 parameter_randomization: dict | None = None,
                 adaptive_allowed_randomization: dict | None = None,
                 range_version: int = 0):
        self.config = config or SimulatorConfig()
        if not isinstance(self.config, SimulatorConfig):
            raise TypeError("config must be a SimulatorConfig")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Simulator dtype must be torch.float32 or torch.float64")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (isinstance(operating_clearance, bool) or not isinstance(operating_clearance, (int, float))
                or not math.isfinite(operating_clearance)
                or not 0 <= operating_clearance < self.config.position_limit):
            raise ValueError("operating_clearance must be finite and in [0, position_limit)")
        self.operating_clearance = float(operating_clearance)
        self.operating_limit = self.config.position_limit - self.operating_clearance
        # Default resets start the cart within +-5 cm (at most 10 % of the operating limit). A float here
        # widens the same uniform draw to +-start_position_range (m); the random stream is unchanged.
        self.start_position_range = None
        # Default resets start the pole within +-0.05 rad of hanging. A float or per-row tensor here (rad)
        # narrows or widens the same uniform draw for the next reset; the random stream is unchanged.
        self.start_angle_spread = None
        self.parameter_randomization = validate_randomization(self.config, parameter_randomization)
        self.adaptive_allowed_randomization, self.randomization_envelope = _adaptive_envelope(
            self.config, self.parameter_randomization, adaptive_allowed_randomization, range_version)
        self.range_version = range_version
        self._adaptive_friction = "friction_scale" in self.adaptive_allowed_randomization
        # A Python fact fixed at construction: the envelope decides the delay kind.
        self.continuous_delay = continuous_delay(self.randomization_envelope)
        minimum_position = parameter_bounds(self.config, self.randomization_envelope, "position_limit")[0]
        if self.operating_clearance >= minimum_position:
            raise ValueError("operating_clearance must be less than every randomized position_limit")
        if "friction_scale" in self.parameter_randomization:
            if friction_scale_range is not None:
                raise ValueError("Specify either randomization.friction_scale or friction_scale_range, not both")
            friction_scale_range = parameter_bounds(self.config, self.parameter_randomization, "friction_scale")
        if friction_scale_range is not None:
            if (not isinstance(friction_scale_range, (tuple, list)) or len(friction_scale_range) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) for value in friction_scale_range)
                    or not 0 <= friction_scale_range[0] <= friction_scale_range[1]):
                raise ValueError("friction_scale_range must be two finite nonnegative ordered numbers")
            friction_scale_range = tuple(float(value) for value in friction_scale_range)
        self.friction_scale_range = friction_scale_range
        # A Python fact about reset history, never a device-tensor predicate.
        # A partial reset can conservatively retain True after contraction.
        self._friction_may_be_nonzero = friction_scale_range is None or friction_scale_range[1] > 0
        self.num_envs, self.device, self.dtype = num_envs, torch.device(device), dtype
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA simulator requested, but CUDA is unavailable in this PyTorch installation")
        self.compile_physics = False if compile_physics is None else bool(compile_physics)
        self._fixed_control = self.device.type == "cuda" if fixed_control is None else bool(fixed_control)
        if self.device.type == "cuda" and not self._fixed_control:
            raise ValueError("CUDA must use fixed tensor control to avoid host synchronization")
        self._base_c = _coefficients(self.config)
        n = self.num_envs
        self.state = torch.zeros((n, 4), device=self.device, dtype=self.dtype)
        self.measurement = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self.rail_hit = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.clearance_violation = torch.zeros_like(self.rail_hit)
        self.minimum_clearance = torch.full((n,), self.config.position_limit,
                                             device=self.device, dtype=self.dtype)
        self.episode_friction_scale = torch.ones(n, device=self.device, dtype=self.dtype)
        self._episode_parameters = {}
        for name, specification in self.parameter_randomization.items():
            if name == "friction_scale":
                continue
            kind, bounds = next(iter(specification.items()))
            nominal = getattr(self.config, name)
            value = bounds[0] if nominal is None else max(bounds[0], min(bounds[1], nominal))
            self._episode_parameters[name] = torch.full((n,), value, device=self.device,
                dtype=torch.int64 if kind == "integer" else self.dtype)
        self._update_coefficients()
        self.last_commanded_force = torch.zeros(n, device=self.device, dtype=self.dtype)
        self.last_applied_force = torch.zeros_like(self.last_commanded_force)
        self.friction_force = torch.zeros_like(self.last_commanded_force)
        self.sticking = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.input_delay_samples = torch.full((n,), self.config.input_delay_samples,
                                               device=self.device, dtype=torch.int64)
        self._sync_delay()
        maximum = maximum_delay(self.config, self.randomization_envelope)
        self._queue = torch.zeros((n, maximum + 1), device=self.device, dtype=self.dtype)
        self._seeds = torch.arange(n, device=self.device, dtype=torch.int64) + seed
        self._reset_counter = torch.zeros(n, device=self.device, dtype=torch.int64)
        self._sensor_counter = torch.zeros(n, device=self.device, dtype=torch.int64)
        self.episode_ids = torch.full((n,), -1, device=self.device, dtype=torch.int64)
        self.episode_range_version = torch.full_like(self.episode_ids, self.range_version)
        self.spatial = self.config.spatial_friction
        self.spatial_enabled = self.spatial.enabled
        self._rows = torch.arange(n, device=self.device)
        if self.spatial_enabled:
            # Hidden rail state: one profile per row, fixed until its next full reset.
            self.spatial_profile = torch.zeros((n, self.spatial.grid_points), device=self.device, dtype=self.dtype)
            self.spatial_slopes = (torch.zeros_like(self.spatial_profile)
                                   if self.spatial.interpolation == "pchip" else None)
            self.spatial_limit = torch.full((n,), float(self.config.position_limit), device=self.device,
                                            dtype=self.dtype)
            self.spatial_info = torch.zeros((n, len(SPATIAL_INFO_FIELDS)), device=self.device, dtype=self.dtype)
            self._rail_counter = torch.zeros(n, device=self.device, dtype=torch.int64)
            self._spatial_generated = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._integrator = self._eager_integrate
        if self.compile_physics:
            self._integrator = torch.compile(self._graph_integrate, fullgraph=True,
                                             dynamic=False, backend=compile_backend)
        self.reset()

    def _eager_integrate(self, state, force, rail, previous=None, fraction=None):
        return _integrate(state, force, rail, self._c, self.config.control_dt,
                          self.config.integration_substeps, self.parameter("position_limit") - self.operating_clearance,
                          self._fixed_control,
                          self.episode_friction_scale == 0 if self._adaptive_friction else None,
                          previous, fraction, self._spatial_function())

    def _graph_integrate(self, state, force, rail, previous=None, fraction=None):
        return _integrate(state, force, rail, self._c, self.config.control_dt,
                          self.config.integration_substeps, self.parameter("position_limit") - self.operating_clearance, True,
                          self.episode_friction_scale == 0 if self._adaptive_friction else None,
                          previous, fraction, self._spatial_function())

    def _spatial_function(self):
        return self._spatial_coefficients if self.spatial_enabled else None

    def spatial_offset(self, x=None):
        """Spatial friction offset dF [N] per row at cart positions ``x`` (default: current)."""
        x = self.state[:, 0] if x is None else x
        if not self.spatial_enabled:
            return torch.zeros_like(x)
        return spatial_lookup(self.spatial_profile, x, self.spatial_limit, self.spatial.interpolation,
                              self.spatial_slopes)

    def _spatial_coefficients(self, c, x):
        return spatial_coefficients(c, self.spatial_offset(x), self.spatial.apply_to_static)

    def _sync_delay(self):
        """Integer delay part from the sampled delay; a continuous draw keeps its fraction."""
        if "input_delay_samples" in self._episode_parameters:
            value = self._episode_parameters["input_delay_samples"]
            self.input_delay_samples = (torch.floor(value).to(torch.int64) if self.continuous_delay
                                        else value)

    @property
    def episode_delay(self):
        """Actual per-row actuator delay in control samples (fractional when continuous)."""
        if self.continuous_delay:
            return self._episode_parameters["input_delay_samples"]
        return self.input_delay_samples.to(self.dtype)

    @property
    def termination_contact(self):
        return self.rail_hit | self.clearance_violation

    def _validated_parameter_ranges(self, randomization):
        if not self.adaptive_allowed_randomization:
            raise ValueError("Changing reset ranges requires adaptive_allowed_randomization at construction")
        checked = validate_randomization(self.config, randomization)
        if set(checked) != set(self.parameter_randomization):
            raise ValueError("Adaptive range updates must retain the same randomized parameter names")
        for name, specification in checked.items():
            kind, bounds = next(iter(specification.items()))
            old_kind = next(iter(self.parameter_randomization[name]))
            if kind != old_kind:
                raise ValueError(f"Adaptive range update cannot change the distribution kind for {name}")
            if name not in self.adaptive_allowed_randomization:
                if specification != self.parameter_randomization[name]:
                    raise ValueError(f"Parameter {name} is not adaptive and its range must remain unchanged")
                continue
            low, high = parameter_bounds(self.config, self.adaptive_allowed_randomization, name)
            if not low <= bounds[0] <= bounds[1] <= high:
                raise ValueError(f"Adaptive range for {name} is outside its allowed envelope")
        return checked

    def update_parameter_ranges(self, randomization, *, range_version):
        """Change future reset distributions; ongoing episodes are untouched.

        Tensor values, coefficients, delays, queues, RNG state and episode
        versions are not changed here. Allocation uses the allowed envelope,
        so widening a delay range never changes history or queue shapes.
        """
        range_version = _validate_range_version(range_version)
        checked = self._validated_parameter_ranges(randomization)
        if range_version < self.range_version or (
                range_version == self.range_version and checked != self.parameter_randomization):
            raise ValueError("Changed adaptive ranges require a newer range_version")
        self.parameter_randomization = checked
        self.range_version = range_version
        if "friction_scale" in checked:
            self.friction_scale_range = parameter_bounds(self.config, checked, "friction_scale")

    def _update_coefficients(self):
        base = self._base_c
        if self._episode_parameters:
            p = self.parameter
            mass, length = p("pole_mass"), p("com_length")
            ml = mass * length
            inertia = p("pole_inertia")
            if inertia is None:
                inertia = (4.0 / 3.0) * mass * length ** 2
            age = p("age_years") / 20.0
            dry_age = 1 + (p("cart_coulomb_multiplier_20y") - 1) * age
            viscous_age = 1 + (p("cart_viscous_multiplier_20y") - 1) * age
            pole_age = 1 + (p("pole_friction_multiplier_20y") - 1) * age
            scales = {"positive": p("cart_positive_scale"), "negative": p("cart_negative_scale")}

            def directional(name, direction, aging):
                # An explicit per-direction value replaces shared * direction scale.
                value = p(f"{name}_{direction}")
                if value is None:
                    value = p(name) * scales[direction] if name.startswith("cart_") else p(name)
                return value * aging

            def pole(name):
                # Shared pivot friction keeps one object, so _pole_friction
                # recognizes symmetry without comparing tensors.
                positive = directional(name, "positive", pole_age)
                shared = p(f"{name}_positive") is None and p(f"{name}_negative") is None
                return positive, positive if shared else directional(name, "negative", pole_age)

            bp, bp_negative = pole("pole_viscous")
            cp, cp_negative = pole("pole_coulomb")
            base = base._replace(
                total_mass=p("cart_mass") + mass, ml=ml, inertia=inertia, mgl=ml * p("gravity"),
                bx_positive=directional("cart_viscous", "positive", viscous_age),
                bx_negative=directional("cart_viscous", "negative", viscous_age),
                cx_positive=directional("cart_coulomb", "positive", dry_age),
                cx_negative=directional("cart_coulomb", "negative", dry_age),
                sx_positive=directional("cart_static", "positive", dry_age),
                sx_negative=directional("cart_static", "negative", dry_age),
                bp=bp, cp=cp, bp_negative=bp_negative, cp_negative=cp_negative,
                inv_vx=1.0 / p("cart_smooth_speed"), inv_wp=1.0 / p("pole_smooth_speed"))
        if self.friction_scale_range is None:
            self._c = base
            return
        low, high = self.friction_scale_range
        # A constant profile needs no random draw or per-row coefficient
        # tensors. In particular, zero friction bypasses event/bisection work.
        scale = (self.episode_friction_scale if self._adaptive_friction else
                 low if low == high else self.episode_friction_scale)
        names = ("bx_positive", "bx_negative", "cx_positive", "cx_negative",
                 "sx_positive", "sx_negative", "bp", "cp", "bp_negative", "cp_negative")
        scaled = {name: getattr(base, name) * scale for name in names}
        for name in ("bp", "cp"):
            if _same(getattr(base, name), getattr(base, f"{name}_negative")):
                scaled[f"{name}_negative"] = scaled[name]
        self._c = base._replace(**scaled, stiction=base.stiction and (
            self._friction_may_be_nonzero if self._adaptive_friction else high > 0))

    def parameter(self, name):
        """A per-row sampled value, or the unchanged fixed scalar setting."""
        if name == "friction_scale":
            return self.episode_friction_scale
        return self._episode_parameters.get(name, getattr(self.config, name))

    @property
    def episode_parameters(self):
        values = dict(self._episode_parameters)
        if "friction_scale" in self.parameter_randomization:
            values["friction_scale"] = self.episode_friction_scale
        return values

    @property
    def voltage_limit(self):
        return self.parameter("force_limit") / self.parameter("force_per_volt")

    def episode_config(self, row: int, *, effective_friction: bool = False):
        """Scalar sampled plant for recording/reference checks outside the hot path."""
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.num_envs:
            raise ValueError("row must identify an existing environment")
        values = {name: tensor[row].item() for name, tensor in self._episode_parameters.items()}
        # A continuous delay is reported here by its integer part; see episode_delay.
        values.update(input_delay_samples=int(self.input_delay_samples[row].item()), input_delay_range=None)
        configuration = replace(self.config, **values)
        if effective_friction:
            scale = float(self.episode_friction_scale[row].item())
            names = ("cart_viscous", "cart_coulomb", "cart_static", "pole_viscous", "pole_coulomb",
                     *DIRECTIONAL_FIELDS)
            values = {name: getattr(configuration, name) * scale for name in names
                      if getattr(configuration, name) is not None}
            if scale == 0:
                values["friction_mode"] = "smooth"
            configuration = replace(configuration, **values)
        return configuration

    def _sample_parameters(self, mask):
        # A sorted, named specification gives deterministic draw order. Draws
        # and updates for unmasked environments remain untouched.
        for name, specification in self.parameter_randomization.items():
            kind, (low, high) = next(iter(specification.items()))
            if name == "friction_scale":
                continue  # The existing correlated friction stream handles it.
            previous = self._episode_parameters[name]
            if low == high:
                value = torch.full_like(previous, low)
            else:
                uniform = self._uniform(1, mask)[:, 0]
                value = (low + torch.floor(uniform * (high - low + 1)).to(torch.int64)
                         if kind == "integer" else low + (high - low) * uniform)
            self._episode_parameters[name] = torch.where(mask, value, previous)
        self._sync_delay()
        self._update_coefficients()

    def _mask(self, mask):
        if mask is None:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        value = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        if value.numel() != self.num_envs:
            raise ValueError("Reset mask must have one entry per environment")
        return value.reshape(self.num_envs)

    def _uniform(self, count: int, mask, *, sensor=False, rail=False):
        # Three independent streams per row: reset draws, sensor noise and rails.
        counter = self._rail_counter if rail else self._sensor_counter if sensor else self._reset_counter
        offsets = counter[:, None] + torch.arange(count, device=self.device, dtype=torch.int64)
        salt = 0x5BD1E995 if rail else 0xA341316C if sensor else 0xC8013EA4
        value = (self._seeds[:, None] ^ (offsets * 0x9E3779B9 + salt)) & 0xFFFFFFFF
        value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        value = value ^ (value >> 16)
        uniform = ((value & 0xFFFFFF).to(self.dtype) + 1.0) / 16777217.0
        epsilon = torch.finfo(self.dtype).eps
        uniform = uniform.clamp(epsilon, 1.0 - epsilon)
        updated = torch.where(mask, counter + count, counter)
        if rail:
            self._rail_counter = updated
        elif sensor:
            self._sensor_counter = updated
        else:
            self._reset_counter = updated
        return uniform

    def _noise(self, mask):
        uniform = self._uniform(4, mask, sensor=True)
        normal = torch.sqrt(-2.0 * torch.log(uniform[:, (0, 2)])) * torch.cos(
            2.0 * math.pi * uniform[:, (1, 3)])
        if "x_noise_std" in self._episode_parameters or "angle_noise_std" in self._episode_parameters:
            scales = torch.stack((_coefficient_tensor(self.parameter("x_noise_std"), normal[:, 0]),
                                  _coefficient_tensor(self.parameter("angle_noise_std"), normal[:, 0])), -1)
        else:
            scales = torch.tensor((self.config.x_noise_std, self.config.angle_noise_std),
                                  device=self.device, dtype=self.dtype)
        return normal * scales

    def _sample_sensors(self, mask, sensor_noise=None):
        measured = self.state[:, (0, 2)]
        if sensor_noise is not None:
            noise = torch.as_tensor(sensor_noise, device=self.device, dtype=self.dtype)
            if noise.shape != (self.num_envs, 2):
                raise ValueError("Explicit sensor noise must have shape [N,2] in meters/radians")
            torch._assert_async(torch.isfinite(noise).all(), "Sensor noise must be finite")
            measured = measured + noise
        elif (parameter_bounds(self.config, self.randomization_envelope, "x_noise_std")[1]
              or parameter_bounds(self.config, self.randomization_envelope, "angle_noise_std")[1]):
            measured = measured + self._noise(mask)
        position_limit = self.parameter("position_limit")
        x = measured[:, 0].clamp(-position_limit, position_limit)
        angle = torch.remainder(measured[:, 1] + math.pi, 2.0 * math.pi) - math.pi
        x_quantum = self.parameter("x_quantum")
        x = torch.round(x / x_quantum) * x_quantum
        bins = self.parameter("angle_bins")
        quantum = 2.0 * math.pi / (bins.to(self.dtype) if torch.is_tensor(bins) else bins)
        angle = torch.round(angle / quantum) * quantum
        angle = torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi
        sample = torch.stack((x, angle), -1).to(torch.float32)
        pi_inside = torch.nextafter(torch.tensor(math.pi, device=self.device, dtype=torch.float32),
                                    torch.zeros((), device=self.device, dtype=torch.float32))
        sample = torch.stack((sample[:, 0], sample[:, 1].clamp(-pi_inside, pi_inside)), -1)
        self.measurement = torch.where(mask[:, None], sample, self.measurement)

    def apply_seeds(self, mask, seeds):
        """Reseed the masked rows and restart their random streams (the first step of a seeded reset)."""
        mask = self._mask(mask)
        seed_values = torch.as_tensor(seeds, device=self.device, dtype=torch.int64)
        if seed_values.numel() == 1:
            seed_values = seed_values.reshape(()) + torch.arange(self.num_envs, device=self.device)
        if seed_values.numel() != self.num_envs:
            raise ValueError("seeds must contain one value per environment or one base seed")
        seed_values = seed_values.reshape(self.num_envs)
        torch._assert_async((seed_values >= 0).all(), "Seeds must be nonnegative")
        self._seeds = torch.where(mask, seed_values, self._seeds)
        self._reset_counter = torch.where(mask, 0, self._reset_counter)
        self._sensor_counter = torch.where(mask, 0, self._sensor_counter)
        if self.spatial_enabled:
            self._rail_counter = torch.where(mask, 0, self._rail_counter)

    def reset(self, mask=None, seeds=None, initial_state=None, *, sensor_noise=None):
        reset_all = mask is None
        mask = self._mask(mask)
        if seeds is not None:
            self.apply_seeds(mask, seeds)
        if self.parameter_randomization:
            self._sample_parameters(mask)
        operating_limit = self.parameter("position_limit") - self.operating_clearance
        if initial_state is None:
            samples = self._uniform(4, mask)
            if self.start_position_range is not None:
                spread = self.start_position_range
            else:
                spread = (torch.minimum(torch.full_like(operating_limit, 0.05), 0.1 * operating_limit)
                          if torch.is_tensor(operating_limit) else min(0.05, 0.1 * operating_limit))
            angle_spread = 0.05 if self.start_angle_spread is None else self.start_angle_spread
            initial = torch.stack(((2.0 * samples[:, 0] - 1.0) * spread,
                                   (2.0 * samples[:, 1] - 1.0) * 0.02,
                                   math.pi + (2.0 * samples[:, 2] - 1.0) * angle_spread,
                                   (2.0 * samples[:, 3] - 1.0) * 0.02), -1)
        else:
            initial = torch.as_tensor(initial_state, device=self.device, dtype=self.dtype)
            if initial.shape == (4,):
                initial = initial.expand(self.num_envs, 4)
            if initial.shape != (self.num_envs, 4):
                raise ValueError("initial_state must have shape [N,4] or [4]")
            valid = torch.isfinite(initial).all(-1) & (initial[:, 0].abs() < operating_limit)
            torch._assert_async((valid | ~mask).all(),
                                "Initial states must be finite and strictly inside the operating boundary")
        self.state = torch.where(mask[:, None], initial, self.state)
        self.rail_hit = self.rail_hit & ~mask
        self.clearance_violation = self.clearance_violation & ~mask
        clearance = self.parameter("position_limit") - initial[:, 0].abs()
        self.minimum_clearance = torch.where(mask, clearance, self.minimum_clearance)
        self.episode_ids = self.episode_ids + mask.to(torch.int64)
        if self.adaptive_allowed_randomization:
            self.episode_range_version = torch.where(mask, self.range_version, self.episode_range_version)
        self._queue = torch.where(mask[:, None], 0.0, self._queue)
        self.last_commanded_force = torch.where(mask, 0.0, self.last_commanded_force)
        self.last_applied_force = torch.where(mask, 0.0, self.last_applied_force)
        self.friction_force = torch.where(mask, 0.0, self.friction_force)
        self.sticking = self.sticking & ~mask
        if self.config.input_delay_range:
            low, high = self.config.input_delay_range
            uniform = self._uniform(1, mask)[:, 0]
            delays = low + torch.floor(uniform * (high - low + 1)).to(torch.int64)
            self.input_delay_samples = torch.where(mask, delays, self.input_delay_samples)
        if self.friction_scale_range is not None:
            low, high = self.friction_scale_range
            scale = (torch.full_like(self.episode_friction_scale, low) if low == high else
                     low + (high - low) * self._uniform(1, mask)[:, 0])
            self.episode_friction_scale = torch.where(mask, scale, self.episode_friction_scale)
            if self._adaptive_friction:
                # A known full reset proves every row now uses this support.
                # A device mask never becomes a Python scalar: partial resets
                # conservatively retain event handling for older friction.
                self._friction_may_be_nonzero = (high > 0 if reset_all else
                                                 self._friction_may_be_nonzero or high > 0)
            self._update_coefficients()
        if self.spatial_enabled:
            self._generate_spatial(mask)
        self._sample_sensors(mask, sensor_noise)
        self._update_friction_diagnostics(mask)
        return self.measure()

    # -- spatial friction ---------------------------------------------------
    def _spatial_amplitude_limit(self, rows):
        """Largest amplitude keeping 0 <= Fc(x) and, when static friction is unchanged, Fc(x) <= Fs."""
        c, reference = self._c, self.spatial_limit
        tensor = lambda value: _coefficient_tensor(value, reference)
        limit = 2.0 * torch.minimum(tensor(c.cx_positive), tensor(c.cx_negative))
        if c.stiction and not self.spatial.apply_to_static:
            headroom = torch.minimum(tensor(c.sx_positive) - tensor(c.cx_positive),
                                     tensor(c.sx_negative) - tensor(c.cx_negative))
            limit = torch.minimum(limit, 2.0 * headroom.clamp_min(0.0))
        return limit if rows is None else limit[rows]

    def _generate_spatial(self, mask):
        """Draw new rails for the masked rows; other rows keep theirs exactly."""
        settings = self.spatial
        target = mask if settings.resample_on_full_reset else mask & ~self._spatial_generated
        uniforms = self._uniform(settings.draws_per_rail(), target, rail=True)
        limit = _coefficient_tensor(self.parameter("position_limit"), self.spatial_limit).to(self.dtype)
        difficulty = _coefficient_tensor(self.parameter("spatial_friction_difficulty"),
                                         self.spatial_limit).to(self.dtype)
        # Generate only the resetting rows. On CUDA, selecting them is one small
        # host read per reset call (about 10 % of a 1024-environment smooth-friction
        # step); regenerating every row at every reset call would cost about 60 %.
        rows = torch.nonzero(target).flatten()
        if rows.numel() == 0:
            return
        pick = lambda value: value[rows]
        amplitude_limit = self._spatial_amplitude_limit(rows)
        self.spatial_limit = torch.where(target, limit, self.spatial_limit)
        raw, draws = generate_raw(pick(uniforms), settings, pick(limit))
        amplitude = settings.max_peak_to_peak_N * pick(difficulty) * draws["severity"]
        amplitude = torch.minimum(amplitude, amplitude_limit).clamp_min(0.0)
        profile, peak_to_peak, maximum = scale_profiles(raw, amplitude, settings.raw_range_floor)
        info = torch.stack((amplitude, draws["severity"], pick(difficulty), draws["bump_count"],
                            draws["transition_count"], draws["typical_bump_width_m"], peak_to_peak, maximum), 1)
        self.spatial_profile = self.spatial_profile.index_copy(0, rows, profile)
        self.spatial_info = self.spatial_info.index_copy(0, rows, info)
        self._spatial_generated = self._spatial_generated | target
        self._refresh_spatial_rows(rows)

    def refresh_spatial(self):
        """Recompute derived interpolation data after profiles change (restore, restart)."""
        if self.spatial_enabled and self.spatial_slopes is not None:
            self.spatial_slopes = pchip_slopes(self.spatial_profile)

    def _refresh_spatial_rows(self, rows):
        if self.spatial_slopes is not None:
            self.spatial_slopes = self.spatial_slopes.index_copy(0, rows, pchip_slopes(self.spatial_profile[rows]))

    @property
    def spatial_restart_fields(self):
        """Per-row rail tensors that a saved-state restart must carry."""
        return ("spatial_profile", "spatial_info", "spatial_limit") if self.spatial_enabled else ()

    def spatial_episode_info(self):
        """Per-row rail metadata ({name: tensor [N]}); empty when disabled."""
        if not self.spatial_enabled:
            return {}
        return {f"spatial_friction_{name}": self.spatial_info[:, index]
                for index, name in enumerate(SPATIAL_INFO_FIELDS)}

    def spatial_friction_profile(self, row: int, points: int | None = None):
        """Diagnostics for one row: positions, dF and effective Fc/Fs per direction (Python lists)."""
        if not self.spatial_enabled:
            raise ValueError("Spatial friction is not enabled")
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.num_envs:
            raise ValueError("row must identify an existing environment")
        limit = float(self.spatial_limit[row])
        count = self.spatial.grid_points if points is None else int(points)
        x = torch.linspace(-limit, limit, count, device=self.device, dtype=self.dtype)
        rows = torch.full((count,), row, device=self.device, dtype=torch.int64)
        offset = spatial_lookup(self.spatial_profile, x, torch.full_like(x, limit), self.spatial.interpolation,
                                self.spatial_slopes, rows)
        c = self._c
        value = lambda coefficient: float(coefficient[row]) if torch.is_tensor(coefficient) else float(coefficient)
        baseline = {"coulomb_positive": value(c.cx_positive), "coulomb_negative": value(c.cx_negative),
                    "static_positive": value(c.sx_positive), "static_negative": value(c.sx_negative)}
        offsets = offset.detach().cpu().tolist()
        result = {"x_m": x.detach().cpu().tolist(), "offset_n": offsets, "baseline_n": baseline,
                  "allowed_half_range_n": self.spatial.max_peak_to_peak_N / 2.0,
                  "apply_to_static": self.spatial.apply_to_static, "stiction": bool(c.stiction),
                  "interpolation": self.spatial.interpolation,
                  "info": {name: float(self.spatial_info[row, index])
                           for index, name in enumerate(SPATIAL_INFO_FIELDS)}}
        for name, base in baseline.items():
            shifted = name.startswith("coulomb") or self.spatial.apply_to_static
            result[f"{name}_n"] = [base + (item if shifted else 0.0) for item in offsets]
        return result

    def _update_friction_diagnostics(self, active):
        c = self._spatial_coefficients(self._c, self.state[:, 0]) if self.spatial_enabled else self._c
        v, angle, omega = self.state[:, 1], self.state[:, 2], self.state[:, 3]
        if c.stiction:
            required = _required(angle, omega, self.last_applied_force, c)
            sticking = (v == 0) & _within_static(required, c)
            if self._adaptive_friction:
                sticking = sticking & (self.episode_friction_scale != 0)
        else:
            sticking = torch.zeros_like(self.rail_hit)
        b = torch.where(v >= 0, _coefficient_tensor(c.bx_positive, v), _coefficient_tensor(c.bx_negative, v))
        dry = torch.where(v >= 0, _coefficient_tensor(c.cx_positive, v), _coefficient_tensor(c.cx_negative, v))
        drag = b * v + dry * (torch.sign(v) if c.stiction else torch.tanh(v * c.inv_vx))
        if c.stiction:
            drag = torch.where(sticking, required, drag)
        self.friction_force = torch.where(active, drag, self.friction_force)
        self.sticking = torch.where(active, sticking, self.sticking)

    def measure(self):
        return self.measurement.clone()

    def step_voltage(self, command_volts, *, sensor_noise=None, active_mask=None):
        value = torch.as_tensor(command_volts, dtype=self.dtype, device=self.device)
        torch._assert_async(torch.isfinite(value).all(), "Voltage commands must be finite")
        value = value.clamp(-self.voltage_limit, self.voltage_limit)
        return self.step(value * self.parameter("force_per_volt"), sensor_noise=sensor_noise, active_mask=active_mask)

    def step(self, force_newtons, *, sensor_noise=None, active_mask=None):
        force = torch.as_tensor(force_newtons, dtype=self.dtype, device=self.device)
        if force.numel() != self.num_envs:
            raise ValueError("A force command is required for every environment")
        force = force.reshape(self.num_envs)
        torch._assert_async(torch.isfinite(force).all(), "Force commands must be finite")
        active = ~self.termination_contact & self._mask(active_mask)
        force_limit = self.parameter("force_limit")
        command = force.clamp(-force_limit, force_limit)
        # Column zero is this tick's command; column d is exactly u[k-d].
        shifted = torch.cat((command[:, None], self._queue[:, :-1]), -1)
        self._queue = torch.where(active[:, None], shifted, self._queue)
        applied = self._queue.gather(1, self.input_delay_samples[:, None]).squeeze(1)
        self.last_commanded_force = torch.where(active, command, self.last_commanded_force)
        if self.continuous_delay:
            # u[k-n-1] for the first fraction of the interval, then u[k-n]. The
            # older column exists whenever the fraction is nonzero (n < max delay).
            older = (self.input_delay_samples + 1).clamp(max=self._queue.shape[1] - 1)
            previous = self._queue.gather(1, older[:, None]).squeeze(1)
            fraction = self._episode_parameters["input_delay_samples"] - self.input_delay_samples.to(self.dtype)
            average = applied + fraction * (previous - applied)
            self.last_applied_force = torch.where(active, average, self.last_applied_force)
            self.state, contacts, overflow = self._integrator(self.state, applied, ~active, previous, fraction)
        else:
            self.last_applied_force = torch.where(active, applied, self.last_applied_force)
            self.state, contacts, overflow = self._integrator(self.state, applied, ~active)
        if self.operating_clearance > 0:
            self.clearance_violation = self.clearance_violation | (active & contacts)
        else:
            self.rail_hit = self.rail_hit | (active & contacts)
        clearance = self.parameter("position_limit") - self.state[:, 0].abs()
        self.minimum_clearance = torch.where(active, torch.minimum(self.minimum_clearance, clearance),
                                             self.minimum_clearance)
        torch._assert_async(~overflow.any(), "Too many stick/slip events; increase integration_substeps")
        torch._assert_async(torch.isfinite(self.state).all(), "Nonfinite physical state; check integration settings")
        self._sample_sensors(active, sensor_noise)
        self._update_friction_diagnostics(active)
        return self.measure()

    def snapshot(self) -> dict[str, Any]:
        """Clone complete simulator state for checkpointing outside the hot path."""
        fields = ("state", "measurement", "rail_hit", "last_commanded_force", "last_applied_force",
                  "friction_force", "sticking", "input_delay_samples", "_queue", "_seeds",
                  "_reset_counter", "_sensor_counter", "episode_ids", "episode_friction_scale",
                  "clearance_violation", "minimum_clearance")
        if self.adaptive_allowed_randomization:
            fields += ("episode_range_version",)
        if self.spatial_enabled:
            fields += ("spatial_profile", "spatial_info", "spatial_limit", "_rail_counter", "_spatial_generated")
        result = {"version": SIMULATOR_VERSION, "rng_version": RNG_VERSION, "config": self.config.to_dict(),
                "dynamics": {"operating_clearance": self.operating_clearance,
                             "friction_scale_range": self.friction_scale_range},
                "tensors": {name: getattr(self, name).clone() for name in fields}}
        if self.parameter_randomization:
            result["dynamics"]["parameter_randomization"] = deepcopy(self.parameter_randomization)
            result["parameters"] = {name: value.clone() for name, value in self._episode_parameters.items()}
        if self.adaptive_allowed_randomization:
            result["dynamics"]["adaptive_allowed_randomization"] = deepcopy(self.adaptive_allowed_randomization)
            result["dynamics"]["range_version"] = self.range_version
            if self._adaptive_friction:
                result["dynamics"]["friction_may_be_nonzero"] = self._friction_may_be_nonzero
        return result

    def restore(self, snapshot: dict[str, Any]) -> None:
        if (snapshot.get("version") != SIMULATOR_VERSION or snapshot.get("rng_version") != RNG_VERSION
                or snapshot.get("config") != self.config.to_dict()):
            raise ValueError("Simulator snapshot version/configuration does not match")
        dynamics = snapshot.get("dynamics", {"operating_clearance": 0.0, "friction_scale_range": None})
        expected_dynamics = self.snapshot()["dynamics"]
        restored_ranges = self.parameter_randomization
        restored_version = self.range_version
        friction_may_be_nonzero = self._friction_may_be_nonzero
        if self.adaptive_allowed_randomization:
            if (dynamics.get("adaptive_allowed_randomization") != self.adaptive_allowed_randomization
                    or set(dynamics) != set(expected_dynamics)):
                raise ValueError("Simulator snapshot adaptive allowed ranges do not match")
            restored_ranges = self._validated_parameter_ranges(dynamics.get("parameter_randomization"))
            restored_version = _validate_range_version(dynamics.get("range_version"))
            expected_dynamics["parameter_randomization"] = restored_ranges
            expected_dynamics["range_version"] = restored_version
            if "friction_scale" in restored_ranges:
                expected_dynamics["friction_scale_range"] = parameter_bounds(
                    self.config, restored_ranges, "friction_scale")
            if self._adaptive_friction:
                friction_may_be_nonzero = dynamics["friction_may_be_nonzero"]
                if not isinstance(friction_may_be_nonzero, bool):
                    raise ValueError("Invalid friction control flag in simulator snapshot")
                expected_dynamics["friction_may_be_nonzero"] = friction_may_be_nonzero
        if dynamics != expected_dynamics:
            raise ValueError("Simulator snapshot randomization/operating boundary does not match")
        expected = self.snapshot()["tensors"]
        tensors = dict(snapshot.get("tensors", {}))
        added = {"episode_friction_scale", "clearance_violation", "minimum_clearance"}
        if "dynamics" not in snapshot and added.isdisjoint(tensors) and "state" in tensors:
            # Pre-randomization snapshots used the unscaled configured plant
            # and physical rail boundary. New diagnostics start at this state.
            tensors.update(episode_friction_scale=torch.ones_like(self.episode_friction_scale),
                           clearance_violation=torch.zeros_like(self.clearance_violation),
                           minimum_clearance=self.config.position_limit - tensors["state"][:, 0].abs())
        if set(tensors) != set(expected):
            raise ValueError("Simulator snapshot fields do not match")
        restored = {}
        for name, old in expected.items():
            value = tensors[name]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(f"Simulator snapshot tensor shape/dtype mismatch: {name}")
            restored[name] = value.to(self.device).clone()
        low, high = (parameter_bounds(self.config, self.adaptive_allowed_randomization, "friction_scale")
                     if self._adaptive_friction else self.friction_scale_range or (1.0, 1.0))
        scale = restored["episode_friction_scale"]
        torch._assert_async((torch.isfinite(scale) & (scale >= low) & (scale <= high)).all(),
                            "Invalid episode friction scale in simulator snapshot")
        if self.adaptive_allowed_randomization:
            versions = restored["episode_range_version"]
            torch._assert_async(((versions >= 0) & (versions <= restored_version)).all(),
                                "Invalid episode range version in simulator snapshot")
            if self._adaptive_friction and not friction_may_be_nonzero:
                torch._assert_async((scale == 0).all(),
                                    "Nonzero episode friction cannot bypass stiction")
        sampled = snapshot.get("parameters", {})
        if set(sampled) != set(self._episode_parameters):
            raise ValueError("Simulator snapshot randomized parameter fields do not match")
        parameters = {}
        for name, old in self._episode_parameters.items():
            value = sampled[name]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(f"Simulator snapshot parameter shape/dtype mismatch: {name}")
            value = value.to(self.device).clone()
            low, high = parameter_bounds(self.config, self.randomization_envelope, name)
            torch._assert_async((torch.isfinite(value) & (value >= low) & (value <= high)).all(),
                                f"Invalid randomized {name} in simulator snapshot")
            parameters[name] = value
        if "input_delay_samples" in parameters:
            whole = parameters["input_delay_samples"]
            whole = torch.floor(whole).to(torch.int64) if self.continuous_delay else whole
            torch._assert_async((whole == restored["input_delay_samples"]).all(),
                                "Snapshot delay differs from randomized delay parameter")
        if self.spatial_enabled:
            bound = self.spatial.max_peak_to_peak_N / 2.0 + 1e-6
            profile = restored["spatial_profile"]
            torch._assert_async((torch.isfinite(profile) & (profile.abs() <= bound)).all(),
                                "Spatial friction profile in simulator snapshot exceeds its bound")
        for name, value in restored.items():
            setattr(self, name, value)
        self.refresh_spatial()
        self._episode_parameters = parameters
        self.parameter_randomization = restored_ranges
        self.range_version = restored_version
        if "friction_scale" in restored_ranges:
            self.friction_scale_range = parameter_bounds(self.config, restored_ranges, "friction_scale")
        self._friction_may_be_nonzero = friction_may_be_nonzero
        self._update_coefficients()
