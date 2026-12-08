"""TorchRL EnvBase adapter with the original measurement/action history.

Two tasks share this environment. ``swingup`` (default) rewards reaching and
holding the upright pole. ``tracking`` starts with the pole hanging and asks the
cart to reach random position references with as little pole swing as possible:
once the cart has stayed within the reference tolerances (position, cart speed,
pole angle from hanging, pole rate) for ``reference_hold_seconds`` the reference
counts as reached and a new one is drawn. The policy additionally observes the
reference and the measured position error, both divided by the rail half-length.

Only the ``observation`` key is a policy input. Episode counters and success
flags are bookkeeping; true velocities, actual delay and force diagnostics stay
inside ``simulator`` for explicit evaluator access. ``reset_done`` is the fast
masked-reset entry point for the collector: it avoids EnvBase's diagnostic
post-reset scalar checks on each CUDA frame while preserving its standard
reset/step interface for external tools.
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from ..physics import SimulatorConfig
from ..simulators.registry import backend_for
from .batched_physics import _adaptive_envelope, _validate_range_version
from .domain_randomization import maximum_delay, parameter_bounds, validate_randomization
from .rewards import (DEFAULT_REWARD_HISTORY_STEPS, REFERENCE_COLUMNS, RewardConfig, RewardFunction,
                      validate_reward)


class TorchRLCartPoleEnv(EnvBase):
    def __init__(self, simulator: SimulatorConfig | None = None, num_envs: int = 1,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                 seed: int = 0, history_length: int = 16, history_stride: int = 10,
                 recent_action_steps: int = 3, episode_seconds: float = 12.0,
                 success_angle_deg: float = 10.0, success_cart_position: float | None = None,
                 success_hold_seconds: float = 2.0, compile_physics: bool | None = None,
                 compile_backend: str = "inductor", reward_config: RewardConfig | dict | None = None,
                 operating_clearance: float = 0.0,
                 friction_scale_range: tuple[float, float] | None = None,
                 parameter_randomization: dict | None = None,
                 reward_history_steps: int = DEFAULT_REWARD_HISTORY_STEPS,
                 include_time: bool = False,
                 adaptive_allowed_randomization: dict | None = None,
                 range_version: int = 0,
                 task: str = "swingup", reference_range: float | None = None,
                 reference_min_step: float = 0.05, reference_position_tolerance: float = 0.02,
                 reference_velocity_tolerance: float = 0.05, reference_angle_tolerance_deg: float = 5.0,
                 reference_angular_velocity_tolerance: float = 0.4, reference_hold_seconds: float = 0.5,
                 reference_success_targets: int = 3, reference_end_on_reach: bool = False,
                 reference_start_range: float | None = None, reward_inputs=None,
                 start_sway_input: int | None = None):
        config = simulator or SimulatorConfig()
        try:
            backend = backend_for(config)
        except TypeError as error:
            raise TypeError(f"simulator must be a simulator configuration: {error}") from None
        backend.check_config(config)
        if not isinstance(include_time, bool):
            raise ValueError("include_time must be boolean")
        for name, value, minimum in (("history_length", history_length, 2),
                                     ("history_stride", history_stride, 1),
                                     ("recent_action_steps", recent_action_steps, 0),
                                     ("reward_history_steps", reward_history_steps, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError("episode_seconds must be finite and positive")
        total_steps = episode_seconds / config.control_dt
        if not math.isclose(total_steps, round(total_steps), abs_tol=1e-8):
            raise ValueError("episode_seconds must be a multiple of control_dt")
        # This is one stage-wide goal in metres, derived from the nominal
        # physical rail if omitted. Sampling a different rail must not change
        # the qualification criterion. Validate it against the tightest draw.
        success_position = (min(0.50, config.position_limit * 0.50 / 2.4)
                            if success_cart_position is None else float(success_cart_position))
        if not (0 < success_angle_deg < 180 and 0 < success_position <= config.position_limit
                and math.isfinite(success_hold_seconds) and success_hold_seconds > 0):
            raise ValueError("Invalid measured success tolerances")
        randomization = validate_randomization(config, parameter_randomization)
        allowed, envelope = _adaptive_envelope(config, randomization, adaptive_allowed_randomization, range_version)
        delay_maximum = maximum_delay(config, envelope)
        if history_stride > 1 and recent_action_steps < delay_maximum:
            raise ValueError("Recent action tail must cover the maximum input delay over the full allowed envelope")
        if history_stride == 1 and max(history_length, recent_action_steps) < delay_maximum:
            raise ValueError("Action history must cover the maximum input delay over the full allowed envelope")
        minimum_position = parameter_bounds(config, envelope, "position_limit")[0]
        if "position_limit" in randomization and success_position > minimum_position - operating_clearance:
            raise ValueError("success_cart_position must fit within every randomized operating boundary")
        if task not in ("swingup", "tracking"):
            raise ValueError("task must be swingup or tracking")
        tracking = {"reference_range": reference_range, "reference_min_step": reference_min_step,
                    "reference_position_tolerance": reference_position_tolerance,
                    "reference_velocity_tolerance": reference_velocity_tolerance,
                    "reference_angle_tolerance_deg": reference_angle_tolerance_deg,
                    "reference_angular_velocity_tolerance": reference_angular_velocity_tolerance,
                    "reference_hold_seconds": reference_hold_seconds,
                    "reference_success_targets": reference_success_targets,
                    "reference_end_on_reach": reference_end_on_reach,
                    "reference_start_range": reference_start_range}
        resolved_range = None
        if task == "tracking":
            operating = minimum_position - operating_clearance
            resolved_range = 0.6 * operating if reference_range is None else float(reference_range)
            for name in ("reference_position_tolerance", "reference_velocity_tolerance",
                         "reference_angle_tolerance_deg", "reference_angular_velocity_tolerance",
                         "reference_hold_seconds"):
                if not (math.isfinite(tracking[name]) and tracking[name] > 0):
                    raise ValueError(f"{name} must be finite and positive")
            if (isinstance(reference_success_targets, bool) or not isinstance(reference_success_targets, int)
                    or reference_success_targets < 1):
                raise ValueError("reference_success_targets must be an integer >= 1")
            if not isinstance(reference_end_on_reach, bool):
                raise ValueError("reference_end_on_reach must be a bool")
            if reference_end_on_reach and reference_success_targets != 1:
                raise ValueError("reference_success_targets must be 1 when reference_end_on_reach is true")
            if reference_start_range is not None and not (
                    isinstance(reference_start_range, (int, float)) and not isinstance(reference_start_range, bool)
                    and math.isfinite(reference_start_range)
                    and 0 <= reference_start_range < operating - 0.01):
                raise ValueError("reference_start_range must be >= 0 and at least 1 cm inside every operating "
                                 "boundary (position_limit - operating_clearance)")
            if not (math.isfinite(resolved_range) and 0 < resolved_range
                    and resolved_range + reference_position_tolerance < operating):
                raise ValueError("reference_range plus reference_position_tolerance must stay inside every "
                                 "operating boundary (position_limit - operating_clearance)")
            if not (math.isfinite(reference_min_step) and reference_position_tolerance < reference_min_step
                    < resolved_range):
                raise ValueError("reference_min_step must exceed reference_position_tolerance and be smaller "
                                 "than reference_range")
        input_ranges = () if reward_inputs is None else tuple(
            (float(pair[0]), float(pair[1])) for pair in reward_inputs)
        if reward_inputs is not None and not (1 <= len(input_ranges) <= 8 and all(
                math.isfinite(low) and math.isfinite(high) and low <= high for low, high in input_ranges)):
            raise ValueError("reward_inputs must be 1 to 8 finite [low, high] pairs with low <= high")
        if start_sway_input is not None:
            if (isinstance(start_sway_input, bool) or not isinstance(start_sway_input, int)
                    or not 1 <= start_sway_input <= len(input_ranges)):
                raise ValueError("start_sway_input must name a configured reward input (1 to the number of "
                                 "reward_inputs)")
            if input_ranges[start_sway_input - 1][0] <= 0:
                raise ValueError(f"start_sway_input: input{start_sway_input} is a sway limit in degrees, so its "
                                 "range must be positive")
        super().__init__(device=torch.device(device), batch_size=torch.Size([num_envs]),
                         run_type_checks=False, allow_done_after_reset=False)
        self.sim_config = config
        self.reward_config = validate_reward(reward_config, config, maximum_steps=int(round(total_steps)),
                                             history_steps=reward_history_steps)
        self.reward_function = RewardFunction(self.reward_config)
        self._check_reward_inputs(self.reward_function, len(input_ranges))
        self.num_envs = num_envs
        self.history_length = history_length
        self.history_stride = history_stride
        self.recent_action_steps = recent_action_steps
        self.reward_history_steps = reward_history_steps
        self.include_time = include_time
        self.episode_seconds = float(episode_seconds)
        self.success_angle_deg = float(success_angle_deg)
        self.success_angle = math.radians(success_angle_deg)
        self.success_cart_position = success_position
        self.success_hold_seconds = float(success_hold_seconds)
        self.task = task
        self.tracking = task == "tracking"
        self.tracking_settings = tracking
        self.reference_range = resolved_range
        if self.tracking:
            self._reference_hold_samples = math.ceil((reference_hold_seconds - 1e-9) / config.control_dt) + 1
            self._sway_tolerance = math.radians(reference_angle_tolerance_deg)
        # Qualify with integer sample counts, preserving the reference's 1 ns
        # comparison tolerance without float32 rounding at e.g. a 2.1 s hold.
        self._required_hold_samples = math.ceil((success_hold_seconds - 1e-9) / config.control_dt) + 1
        self.max_steps = int(round(total_steps))
        self.obs_size = history_length * 4 + recent_action_steps + int(include_time) + 2 * int(self.tracking) + len(input_ranges)
        self.raw_history_length = (history_length - 1) * history_stride + 1
        self._base_seed = int(seed)
        self.simulator_backend = backend
        self.simulator = backend.make_batched(config, num_envs, device, dtype, seed,
                                                  compile_physics, compile_backend,
                                                  operating_clearance=operating_clearance,
                                                  friction_scale_range=friction_scale_range,
                                                  parameter_randomization=randomization,
                                                  adaptive_allowed_randomization=allowed,
                                                  range_version=range_version)
        if task == "tracking" and reference_start_range is not None:
            # Tracking: random start positions over the range (the reference is drawn after the start).
            self.simulator.start_position_range = float(reference_start_range)
        self.operating_clearance = self.simulator.operating_clearance
        self.friction_scale_range = self.simulator.friction_scale_range
        self.parameter_randomization = self.simulator.parameter_randomization
        self.adaptive_allowed_randomization = self.simulator.adaptive_allowed_randomization
        self._has_reward_context = bool(set(self.parameter_randomization) &
                                        {"position_limit", "force_limit", "force_per_volt"})
        self._frames = torch.zeros((num_envs, self.raw_history_length, 4), device=self.device)
        self._actions = torch.zeros((num_envs, recent_action_steps), device=self.device)
        self._history_offsets = torch.arange(history_length, device=self.device) * history_stride
        self._cursor = torch.full((num_envs,), self.raw_history_length - 1,
                                   dtype=torch.int64, device=self.device)
        self._row_indices = torch.arange(num_envs, device=self.device)
        self._steps = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self._hold_steps = torch.zeros_like(self._steps)
        self._maximum_hold_steps = torch.zeros_like(self._steps)
        self._episode_success = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._done = torch.zeros_like(self._episode_success)
        self._terminated = torch.zeros_like(self._done)
        self._truncated = torch.zeros_like(self._done)
        self._episode_return = torch.zeros(num_envs, device=self.device)
        self._balanced_steps = torch.zeros_like(self._steps)
        self._last_action = torch.zeros(num_envs, device=self.device)
        # Full-rate measured reward history is separate from the actor's
        # strided observation. Zero is current; subsequent entries are past.
        self._reward_frames = torch.zeros((num_envs, reward_history_steps + 1, 4), device=self.device)
        self._reward_history_valid = torch.full((num_envs,), reward_history_steps,
                                               dtype=torch.int64, device=self.device)
        # Tracking state (unused for swing-up). _reference is the reference to track from now on;
        # _reference_used/_target_reached describe the last step for its reward.
        self._reference = torch.zeros(num_envs, device=self.device)
        self._reference_used = torch.zeros(num_envs, device=self.device)
        self._target_reached = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # in_x, in_v, in_sway, in_phi_dot of the last step (reward variables), against _reference_used.
        self._goal_flags = torch.zeros((num_envs, 4), device=self.device)
        # One-time tier rewards (first_x, first_v, first_sway, first_phi_dot) of the last step, and which
        # cumulative chain levels have already paid for the current reference (re-armed by a new one).
        self._first_flags = torch.zeros((num_envs, 4), device=self.device)
        self._first_latched = torch.zeros((num_envs, 4), dtype=torch.bool, device=self.device)
        # Enter/leave tier changes (delta_x, delta_v, delta_sway, delta_phi_dot) of the last step, and
        # which cumulative chain levels held on the previous step against the current reference.
        self._delta_flags = torch.zeros((num_envs, 4), device=self.device)
        self._chain_prev = torch.zeros((num_envs, 4), dtype=torch.bool, device=self.device)
        self._targets_reached = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self._reference_counter = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        # Reward inputs: drawn per episode, observed by the policy, used by the reward as input1..inputK.
        self.reward_input_ranges = input_ranges
        self.reward_input_count = len(input_ranges)
        self.fixed_reward_inputs = None      # evaluation/deployment: fixed values instead of random draws
        self._reward_input_low = torch.tensor([low for low, _ in input_ranges], dtype=torch.float32, device=self.device)
        self._reward_input_high = torch.tensor([high for _, high in input_ranges], dtype=torch.float32, device=self.device)
        self._reward_inputs = torch.zeros((num_envs, self.reward_input_count), device=self.device)
        self._reward_input_counter = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        # Optional: reward input (1-based) holding a per-episode sway limit in degrees. Each reset then
        # starts the pole within +-START_SWAY_FRACTION of that limit (and never wider than the default).
        self.start_sway_input = start_sway_input
        if self.reward_input_count:
            self._sample_reward_inputs(torch.ones(num_envs, dtype=torch.bool, device=self.device))
        if self.tracking:
            everything = torch.ones(num_envs, dtype=torch.bool, device=self.device)
            self._sample_reference(everything)
            self._reference_used = self._reference.clone()
            self._goal_flags = self._goal_checks().to(torch.float32)
            self._hold_steps = self._within_goal().to(torch.int64)
            self._maximum_hold_steps = self._hold_steps.clone()
        self._fill_history(torch.ones(num_envs, dtype=torch.bool, device=self.device))
        self._make_specs()

    @property
    def measurement(self):
        return self.simulator.measure()

    @property
    def range_version(self):
        return self.simulator.range_version

    def _make_specs(self):
        maximum_x = (1.0 + parameter_bounds(self.sim_config, self.simulator.randomization_envelope, "x_quantum")[1]
                     / parameter_bounds(self.sim_config, self.simulator.randomization_envelope, "position_limit")[0])
        low = torch.tensor([-maximum_x, -1.0, -1.0, -1.0], device=self.device).repeat(self.history_length)
        high = -low
        if self.recent_action_steps:
            low = torch.cat((low, -torch.ones(self.recent_action_steps, device=self.device)))
            high = torch.cat((high, torch.ones(self.recent_action_steps, device=self.device)))
        if self.include_time:
            low = torch.cat((low, torch.zeros(1, device=self.device)))
            high = torch.cat((high, torch.ones(1, device=self.device)))
        if self.tracking:
            low = torch.cat((low, torch.tensor([-1.0, -2.0 * maximum_x], device=self.device)))
            high = torch.cat((high, torch.tensor([1.0, 2.0 * maximum_x], device=self.device)))
        if self.reward_input_count:
            low = torch.cat((low, -torch.ones(self.reward_input_count, device=self.device)))
            high = torch.cat((high, torch.ones(self.reward_input_count, device=self.device)))
        shape = (self.num_envs, 1)
        specs = {
            "observation": Bounded(low=low.expand(self.num_envs, -1), high=high.expand(self.num_envs, -1),
                                    device=self.device, dtype=torch.float32),
            "rail_hit": Categorical(2, shape=shape, dtype=torch.bool, device=self.device),
            "clearance_violation": Categorical(2, shape=shape, dtype=torch.bool, device=self.device),
            "minimum_clearance": Unbounded(shape=shape, dtype=torch.float32, device=self.device),
            "is_success": Categorical(2, shape=shape, dtype=torch.bool, device=self.device),
            "final_success": Categorical(2, shape=shape, dtype=torch.bool, device=self.device),
            "hold_time": Unbounded(shape=shape, dtype=torch.float32, device=self.device),
            "max_hold_time": Unbounded(shape=shape, dtype=torch.float32, device=self.device),
            "balanced_time": Unbounded(shape=shape, dtype=torch.float32, device=self.device),
            "episode_return": Unbounded(shape=shape, dtype=torch.float32, device=self.device),
            "step_count": Unbounded(shape=shape, dtype=torch.int64, device=self.device),
            "episode_id": Unbounded(shape=shape, dtype=torch.int64, device=self.device),
            "reward_observation": Unbounded(shape=(self.num_envs, 2), dtype=torch.float32, device=self.device),
            "reward_revision": Unbounded(shape=shape, dtype=torch.int64, device=self.device),
            "reward_history": Unbounded(shape=(self.num_envs, self.reward_history_steps, 4),
                                        dtype=torch.float32, device=self.device),
            "reward_history_valid": Unbounded(shape=shape, dtype=torch.int64, device=self.device),
        }
        if self._has_reward_context:
            specs["reward_context"] = Unbounded(shape=(self.num_envs, 3), dtype=torch.float32, device=self.device)
        if self.adaptive_allowed_randomization:
            specs["friction_scale"] = Unbounded(shape=shape, dtype=torch.float32, device=self.device)
            specs["range_version"] = Unbounded(shape=shape, dtype=torch.int64, device=self.device)
        if self.tracking:
            specs["reference"] = Unbounded(shape=shape, dtype=torch.float32, device=self.device)
            specs["targets_reached"] = Unbounded(shape=shape, dtype=torch.int64, device=self.device)
            specs["reward_reference"] = Unbounded(shape=(self.num_envs, len(REFERENCE_COLUMNS)),
                                                  dtype=torch.float32, device=self.device)
        if self.reward_input_count:
            specs["reward_inputs"] = Unbounded(shape=(self.num_envs, self.reward_input_count),
                                               dtype=torch.float32, device=self.device)
        self.observation_spec = Composite(specs, shape=(self.num_envs,), device=self.device)
        self.action_spec = Bounded(low=-1.0, high=1.0, shape=shape, device=self.device, dtype=torch.float32)
        self.reward_spec = Unbounded(shape=shape, device=self.device, dtype=torch.float32)
        self.done_spec = Composite({name: Categorical(2, shape=shape, dtype=torch.bool, device=self.device)
                                   for name in ("done", "terminated", "truncated")},
                                  shape=(self.num_envs,), device=self.device)

    def _set_seed(self, seed: int | None):
        seed = 0 if seed is None else int(seed)
        if seed < 0:
            raise ValueError("Seed must be nonnegative")
        self._base_seed = seed
        self._reset(seeds=seed)
        return seed

    def _frame(self):
        measured = self.simulator.measurement
        return torch.stack((measured[:, 0] / self.simulator.parameter("position_limit"),
                            torch.sin(measured[:, 1]), torch.cos(measured[:, 1]), self._last_action), -1)

    def _fill_history(self, mask):
        frame = self._frame()
        self._frames = torch.where(mask[:, None, None], frame[:, None, :], self._frames)
        self._actions = torch.where(mask[:, None], 0.0, self._actions)
        self._reward_frames = torch.where(mask[:, None, None], self._reward_frame()[:, None, :],
                                          self._reward_frames)
        self._reward_history_valid = torch.where(mask, self.reward_history_steps, self._reward_history_valid)

    def _reward_frame(self):
        measured = self.simulator.measurement
        voltage_limit = self.simulator.voltage_limit
        if torch.is_tensor(voltage_limit):
            voltage_limit = voltage_limit.to(dtype=torch.float32)
        return torch.stack((measured[:, 0], measured[:, 1], self._last_action,
                            self._last_action * voltage_limit), -1)

    def _observation(self):
        indices = (self._history_offsets[None, :] + self._cursor[:, None] + 1) % self.raw_history_length
        selected = self._frames.gather(1, indices[:, :, None].expand(-1, -1, 4)).reshape(
            self.num_envs, self.history_length * 4)
        observation = torch.cat((selected, self._actions), -1) if self.recent_action_steps else selected
        if self.include_time:
            clock = self._steps.to(torch.float32)[:, None] / self.max_steps
            observation = torch.cat((observation, clock), -1)
        if self.tracking:
            limit = self.simulator.parameter("position_limit")
            limit = limit.to(torch.float32) if torch.is_tensor(limit) else float(limit)
            x = self.simulator.measurement[:, 0].to(torch.float32)
            observation = torch.cat((observation, torch.stack((self._reference / limit,
                                                               (x - self._reference) / limit), -1)), -1)
        if self.reward_input_count:
            observation = torch.cat((observation, self.normalized_reward_inputs()), -1)
        return observation

    def normalized_reward_inputs(self, values=None):
        """Reward inputs scaled to [-1, 1] over their ranges (0 for a range with low == high)."""
        values = self._reward_inputs if values is None else values
        span = self._reward_input_high - self._reward_input_low
        scaled = 2.0 * (values - self._reward_input_low) / torch.where(span > 0, span, 1.0) - 1.0
        return torch.where(span > 0, scaled, 0.0)

    def set_fixed_reward_inputs(self, values):
        """Use these input values (one per configured input) at every reset instead of random draws; None = random."""
        if values is None:
            self.fixed_reward_inputs = None
            return
        fixed = torch.as_tensor([float(value) for value in values], dtype=torch.float32, device=self.device)
        if fixed.shape != (self.reward_input_count,) or not bool(torch.isfinite(fixed).all()):
            raise ValueError(f"Give {self.reward_input_count} finite reward input value(s)")
        if bool(((fixed < self._reward_input_low - 1e-9) | (fixed > self._reward_input_high + 1e-9)).any()):
            ranges = ", ".join(f"input{i + 1} in [{low:g}, {high:g}]" for i, (low, high) in enumerate(self.reward_input_ranges))
            raise ValueError(f"Reward input values must stay in their trained ranges ({ranges})")
        self.fixed_reward_inputs = fixed

    def _sample_reward_inputs(self, mask):
        """Per-row, per-input counter-based uniform draws on their own stream."""
        if self.fixed_reward_inputs is not None:
            values = self.fixed_reward_inputs.expand(self.num_envs, -1)
        else:
            count = self.reward_input_count
            offsets = self._reward_input_counter[:, None] * count + torch.arange(count, device=self.device)[None, :]
            value = (self.simulator._seeds[:, None] ^ (offsets * 0x9E3779B9 + 0x1B873593)) & 0xFFFFFFFF
            value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
            value = value ^ (value >> 16)
            u = ((value & 0xFFFFFF).to(torch.float32) + 0.5) / 16777216.0
            values = self._reward_input_low + u * (self._reward_input_high - self._reward_input_low)
            self._reward_input_counter = torch.where(mask, self._reward_input_counter + 1, self._reward_input_counter)
        self._reward_inputs = torch.where(mask[:, None], values, self._reward_inputs)

    def _reference_uniform(self, mask):
        """Per-row counter-based uniform draw on its own stream (reset/sensor/rail draws are unaffected)."""
        offsets = self._reference_counter
        value = (self.simulator._seeds ^ (offsets * 0x9E3779B9 + 0x3C6EF372)) & 0xFFFFFFFF
        value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        value = value ^ (value >> 16)
        self._reference_counter = torch.where(mask, offsets + 1, offsets)
        return ((value & 0xFFFFFF).to(torch.float32) + 0.5) / 16777216.0

    def _sample_reference(self, mask):
        """Uniform over [-range, range] excluding positions closer than reference_min_step to the cart."""
        u = self._reference_uniform(mask)
        r, step = self.reference_range, self.tracking_settings["reference_min_step"]
        x = self.simulator.measurement[:, 0].to(torch.float32)
        low, high = (x - step).clamp(-r, r), (x + step).clamp(-r, r)
        gap = high - low
        value = -r + u * (2 * r - gap)
        value = torch.where(value >= low, value + gap, value)
        self._reference = torch.where(mask, value, self._reference)

    def retarget(self, mask):
        """Draw a new reference for the rows in ``mask`` (tracking only), as a reached one would be.

        The hold count restarts against the new reference. Returns the refreshed
        observation and reference so a caller can replace them in its current tensordict.
        """
        if not self.tracking:
            raise ValueError("retarget is only available for the tracking task")
        mask = mask.to(device=self.device, dtype=torch.bool) & ~self._done
        self._sample_reference(mask)
        self._first_latched = self._first_latched & ~mask[:, None]
        self._chain_prev = self._chain_prev & ~mask[:, None]
        self._hold_steps = torch.where(mask, self._within_goal().to(torch.int64), self._hold_steps)
        return self._observation(), self._reference[:, None].clone()

    def _goal_checks(self):
        """Tracking success checks against the current reference: in_x, in_v, in_sway, in_phi_dot (N, 4)."""
        measured, state = self.simulator.measurement, self.simulator.state
        sway = torch.atan2(-torch.sin(measured[:, 1]), -torch.cos(measured[:, 1]))
        settings = self.tracking_settings
        return torch.stack((
            (measured[:, 0].to(torch.float32) - self._reference).abs() <= settings["reference_position_tolerance"] + 1e-7,
            state[:, 1].abs() <= settings["reference_velocity_tolerance"] + 1e-7,
            sway.abs() <= self._sway_tolerance + 1e-7,
            state[:, 3].abs() <= settings["reference_angular_velocity_tolerance"] + 1e-7), -1)

    def _within_goal(self, checks=None):
        measured = self.simulator.measurement
        if self.tracking:
            checks = self._goal_checks() if checks is None else checks
            return checks.all(-1) & ~self.simulator.termination_contact
        return ((measured[:, 1].abs() <= self.success_angle + 1e-7)
                & (measured[:, 0].abs() <= self.success_cart_position + 1e-7)
                & ~self.simulator.termination_contact)

    def _output(self, reward=None):
        hold = (self._hold_steps - 1).clamp(min=0).to(torch.float32) * self.sim_config.control_dt
        maximum = (self._maximum_hold_steps - 1).clamp(min=0).to(torch.float32) * self.sim_config.control_dt
        if self.tracking:
            # A reached reference may end the episode (reference_end_on_reach); only rail contact is a failure.
            failed = self._terminated & ~self._target_reached
            final = (self._targets_reached >= self.tracking_settings["reference_success_targets"]) & ~failed
        else:
            final = (self._hold_steps >= self._required_hold_samples) & ~self._terminated
        data = {
            "observation": self._observation(),
            "done": self._done[:, None].clone(),
            "terminated": self._terminated[:, None].clone(),
            "truncated": self._truncated[:, None].clone(),
            "rail_hit": self.simulator.rail_hit[:, None].clone(),
            "clearance_violation": self.simulator.clearance_violation[:, None].clone(),
            "minimum_clearance": self.simulator.minimum_clearance[:, None].to(torch.float32).clone(),
            "is_success": self._episode_success[:, None].clone(),
            "final_success": final[:, None],
            "hold_time": hold[:, None], "max_hold_time": maximum[:, None],
            "balanced_time": (self._balanced_steps.to(torch.float32) * self.sim_config.control_dt)[:, None],
            "episode_return": self._episode_return[:, None].clone(),
            "step_count": self._steps[:, None].clone(),
            "episode_id": self.simulator.episode_ids[:, None].clone(),
            "reward_observation": self.simulator.measurement.clone(),
            "reward_revision": torch.full_like(self._steps[:, None], self.reward_config.revision),
            "reward_history": self._reward_frames[:, 1:].clone(),
            "reward_history_valid": self._reward_history_valid[:, None].clone(),
        }
        if self._has_reward_context:
            data["reward_context"] = self.reward_context()
        if self.adaptive_allowed_randomization:
            data["friction_scale"] = self.simulator.episode_friction_scale[:, None].to(torch.float32).clone()
            data["range_version"] = self.simulator.episode_range_version[:, None].clone()
        if self.tracking:
            data["reference"] = self._reference[:, None].clone()
            data["targets_reached"] = self._targets_reached[:, None].clone()
            data["reward_reference"] = self.reward_reference()
        if self.reward_input_count:
            data["reward_inputs"] = self._reward_inputs.clone()
        if reward is not None:
            data["reward"] = reward[:, None]
        return TensorDict(data, batch_size=self.batch_size, device=self.device)

    def reward_reference(self):
        """Per-transition tracking reward inputs (rewards.REFERENCE_COLUMNS): x_ref, target_reached,
        in_x, in_v, in_sway, in_phi_dot, targets_reached (references reached so far, this step included),
        first_x, first_v, first_sway, first_phi_dot (one-time chain tiers for this reference),
        delta_x, delta_v, delta_sway, delta_phi_dot (+1 entering / -1 leaving a chain tier)."""
        return torch.cat((self._reference_used[:, None], self._target_reached.to(torch.float32)[:, None],
                          self._goal_flags, self._targets_reached.to(torch.float32)[:, None],
                          self._first_flags, self._delta_flags), -1)

    def reward_context(self):
        """Raw per-transition physical scalars for truthful reward rescoring.

        These are replay/evaluation bookkeeping and never policy observations.
        Column order is dt, position_limit, command-voltage limit.
        """
        reference = self.simulator.measurement[:, 0]
        def rows(value):
            return value.to(torch.float32) if torch.is_tensor(value) else torch.full_like(reference, value)
        return torch.stack((rows(self.sim_config.control_dt),
                            rows(self.simulator.parameter("position_limit")),
                            rows(self.simulator.voltage_limit)), -1)

    def _reset(self, tensordict: TensorDictBase | None = None, **kwargs):
        requested_mask = None if tensordict is None else tensordict.get("_reset", None)
        mask = self.simulator._mask(requested_mask)
        # Seeds first, then this episode's reward inputs, then the physical reset: the start state may
        # depend on the inputs (start_sway_input). Each draw has its own stream, so the order is free.
        if kwargs.get("seeds") is not None:
            self.simulator.apply_seeds(mask, kwargs["seeds"])
        if self.reward_input_count:
            if kwargs.get("seeds") is not None:
                self._reward_input_counter = torch.where(mask, 0, self._reward_input_counter)
            self._sample_reward_inputs(mask)
        if self.start_sway_input is not None:
            limit = torch.deg2rad(self._reward_inputs[:, self.start_sway_input - 1]).to(self.simulator.dtype)
            self.simulator.start_angle_spread = torch.clamp(self.START_SWAY_FRACTION * limit, max=0.05)
        self.simulator.reset(mask=None if requested_mask is None else mask,
                             initial_state=kwargs.get("initial_state"), sensor_noise=kwargs.get("sensor_noise"))
        self._steps = torch.where(mask, 0, self._steps)
        if self.tracking:
            if kwargs.get("seeds") is not None:
                self._reference_counter = torch.where(mask, 0, self._reference_counter)
            self._sample_reference(mask)
            self._reference_used = torch.where(mask, self._reference, self._reference_used)
            self._target_reached = self._target_reached & ~mask
            self._goal_flags = torch.where(mask[:, None], self._goal_checks().to(torch.float32), self._goal_flags)
            self._first_flags = torch.where(mask[:, None], 0.0, self._first_flags)
            self._first_latched = self._first_latched & ~mask[:, None]
            self._delta_flags = torch.where(mask[:, None], 0.0, self._delta_flags)
            self._chain_prev = self._chain_prev & ~mask[:, None]
            self._targets_reached = torch.where(mask, 0, self._targets_reached)
        self._hold_steps = torch.where(mask, self._within_goal().to(torch.int64), self._hold_steps)
        self._maximum_hold_steps = torch.where(mask, self._hold_steps, self._maximum_hold_steps)
        self._episode_success = self._episode_success & ~mask
        self._done = self._done & ~mask
        self._terminated = self._terminated & ~mask
        self._truncated = self._truncated & ~mask
        self._episode_return = torch.where(mask, 0.0, self._episode_return)
        self._balanced_steps = torch.where(mask, 0, self._balanced_steps)
        self._last_action = torch.where(mask, 0.0, self._last_action)
        self._fill_history(mask)
        return self._output()

    def reset_done(self, next_tensordict: TensorDictBase):
        """Reset only done rows without a host read of the CUDA done mask.

        Call after retaining the terminal transition for experience replay.
        Terminal observations in ``next_tensordict`` are never modified.
        """
        mask = next_tensordict.get("done")
        return self._reset(TensorDict({"_reset": mask}, batch_size=self.batch_size, device=self.device))

    def _step(self, tensordict: TensorDictBase):
        action = tensordict.get("action")
        if action.shape != (self.num_envs, 1):
            raise ValueError("TorchRL action must have shape [N,1]")
        torch._assert_async(torch.isfinite(action).all(), "Normalized actions must be finite")
        action = action[:, 0].clamp(-1.0, 1.0).to(torch.float32)
        active = ~self._done
        self.simulator.step(action.to(self.simulator.dtype) * self.simulator.parameter("force_limit"), active_mask=active)
        self._last_action = torch.where(active, action, self._last_action)
        self._steps = self._steps + active.to(torch.int64)
        # A finished row keeps its end flags until reset. Recomputing them would revive an episode
        # that ended by reaching its reference (no rail contact, horizon not yet reached).
        self._terminated = torch.where(active, self.simulator.termination_contact, self._terminated)
        self._truncated = torch.where(active, (self._steps >= self.max_steps) & ~self._terminated,
                                      self._truncated)
        checks = self._goal_checks() if self.tracking else None
        within = self._within_goal(checks)
        new_hold = torch.where(within, self._hold_steps + 1, 0)
        self._hold_steps = torch.where(active, new_hold, self._hold_steps)
        self._maximum_hold_steps = torch.maximum(self._maximum_hold_steps, self._hold_steps)
        if self.tracking:
            # Reward this step against the reference it tracked; then replace reached references.
            reached = active & (self._hold_steps >= self._reference_hold_samples)
            self._reference_used = torch.where(active, self._reference, self._reference_used)
            self._target_reached = torch.where(active, reached, self._target_reached)
            self._goal_flags = torch.where(active[:, None], checks.to(torch.float32), self._goal_flags)
            # Cumulative chain in_x, in_x&in_v, ...; each level pays once per reference.
            chain = torch.cumprod(checks.to(torch.int64), -1).bool() & active[:, None]
            self._first_flags = torch.where(active[:, None], (chain & ~self._first_latched).to(torch.float32),
                                            self._first_flags)
            self._first_latched = self._first_latched | chain
            # Entering a level pays +1, leaving it -1 (against the previous step and this reference).
            self._delta_flags = torch.where(active[:, None], chain.to(torch.float32)
                                            - self._chain_prev.to(torch.float32), self._delta_flags)
            self._chain_prev = torch.where(active[:, None], chain, self._chain_prev)
            self._targets_reached = self._targets_reached + reached.to(torch.int64)
            self._episode_success = self._episode_success | (
                self._targets_reached >= self.tracking_settings["reference_success_targets"])
            if self.tracking_settings["reference_end_on_reach"]:
                # The goal is a true terminal state (no bootstrapping past it); the next reset draws a new one.
                self._terminated = self._terminated | reached
                self._truncated = self._truncated & ~reached
            else:
                self._sample_reference(reached)
                self._first_latched = self._first_latched & ~reached[:, None]
                self._chain_prev = self._chain_prev & ~reached[:, None]
                self._hold_steps = torch.where(reached, self._within_goal().to(torch.int64), self._hold_steps)
        else:
            self._episode_success = self._episode_success | (self._hold_steps >= self._required_hold_samples)
        self._balanced_steps = self._balanced_steps + (active & within).to(torch.int64)
        measured = self.simulator.measurement
        shifted_reward = torch.cat((self._reward_frame()[:, None, :], self._reward_frames[:, :-1]), 1)
        self._reward_frames = torch.where(active[:, None, None], shifted_reward, self._reward_frames)
        self._reward_history_valid = torch.where(
            active, (self._reward_history_valid + 1).clamp(max=self.reward_history_steps),
            self._reward_history_valid)
        reward = self.reward_function.evaluate_torch(
            x=measured[:, 0], phi=measured[:, 1], action=action, simulator=self.sim_config,
            terminated=self._terminated, truncated=self._truncated, step=self._steps,
            reward_context=self.reward_context() if self._has_reward_context else None,
            reward_reference=self.reward_reference() if self.tracking else None,
            reward_inputs=self._reward_inputs if self.reward_input_count else None,
            reward_history=self._reward_frames[:, 1:], reward_history_valid=self._reward_history_valid)
        reward = torch.where(active, reward, 0.0)
        self._episode_return = self._episode_return + reward
        self._done = self._terminated | self._truncated
        self._cursor = torch.where(active, (self._cursor + 1) % self.raw_history_length, self._cursor)
        frame = self._frame()
        self._frames[self._row_indices, self._cursor, :] = torch.where(
            active[:, None], frame, self._frames[self._row_indices, self._cursor, :])
        if self.recent_action_steps:
            shifted = torch.cat((self._actions[:, 1:], action[:, None]), -1)
            self._actions = torch.where(active[:, None], shifted, self._actions)
        return self._output(reward)

    def set_reward_config(self, reward_config):
        """Install a validated revision at the runner's rollout boundary.

        The runner resets partial episodes when changing rewards so their
        cumulative returns never combine two definitions.
        """
        checked = validate_reward(reward_config, self.sim_config, maximum_steps=self.max_steps,
                                  history_steps=self.reward_history_steps)
        function = RewardFunction(checked)
        self._check_reward_inputs(function, self.reward_input_count)
        self.reward_function = function
        self.reward_config = checked

    @staticmethod
    def _check_reward_inputs(function, count):
        from .rewards import INPUT_VARIABLES
        unknown = function.names & frozenset(INPUT_VARIABLES[count:])
        if unknown:
            raise ValueError(f"The reward uses {', '.join(sorted(unknown))}, but environment.reward_inputs "
                             f"configures {count} input(s)")

    def update_parameter_ranges(self, randomization, *, range_version):
        """Install future episode ranges without touching active histories or returns."""
        self.simulator.update_parameter_ranges(randomization, range_version=range_version)
        self.parameter_randomization = self.simulator.parameter_randomization
        self.friction_scale_range = self.simulator.friction_scale_range

    def simulation_state_dict(self):
        """Exact environment continuation state, separate from network weights."""
        fields = ("_frames", "_actions", "_cursor", "_steps", "_hold_steps", "_maximum_hold_steps",
                  "_episode_success", "_done", "_terminated", "_truncated", "_episode_return",
                  "_balanced_steps", "_last_action", "_reward_frames", "_reward_history_valid")
        if self.tracking:
            fields += self._TRACKING_FIELDS + self._OPTIONAL_TRACKING_FIELDS
        if self.reward_input_count:
            fields += ("_reward_inputs", "_reward_input_counter")
        return {"version": 2, "environment": self.environment_config(),
                "reward_config": self.reward_config.to_dict(),
                "simulator": self.simulator.snapshot(),
                "tensors": {name: getattr(self, name).clone() for name in fields}}

    def load_simulation_state_dict(self, state):
        environment = dict(state.get("environment", {}))
        environment.setdefault("operating_clearance", 0.0)
        environment.setdefault("friction_scale_range", None)
        environment.setdefault("reward_history_steps", DEFAULT_REWARD_HISTORY_STEPS)
        if environment.get("task") == "tracking":
            # Tracking settings added later keep their defaults in older snapshots.
            for name, default in (("reference_end_on_reach", False), ("reference_start_range", None)):
                environment.setdefault(name, default)
        if self.parameter_randomization:
            environment.setdefault("parameter_randomization", {})
        expected_environment = self.environment_config()
        if self.adaptive_allowed_randomization:
            saved_ranges = self.simulator._validated_parameter_ranges(environment.get("parameter_randomization"))
            saved_version = _validate_range_version(environment.get("range_version"))
            expected_environment["parameter_randomization"] = saved_ranges
            expected_environment["range_version"] = saved_version
            simulator_dynamics = state.get("simulator", {}).get("dynamics", {})
            if (simulator_dynamics.get("parameter_randomization") != saved_ranges
                    or simulator_dynamics.get("range_version") != saved_version):
                raise ValueError("Environment and simulator snapshot adaptive ranges differ")
        if state.get("version") not in (1, 2) or environment != expected_environment:
            raise ValueError("Environment snapshot settings do not match")
        saved_reward = RewardConfig.from_dict(state.get("reward_config", RewardConfig().to_dict()))
        if saved_reward != self.reward_config:
            raise ValueError("Environment snapshot reward revision does not match")
        expected = self.simulation_state_dict()["tensors"]
        legacy = state.get("version") == 1
        if legacy:
            expected = {name: value for name, value in expected.items()
                        if name not in ("_reward_frames", "_reward_history_valid")}
        # Checkpoints from before the one-time/enter-leave tier rewards lack their state; restored below.
        missing_optional = [name for name in self._OPTIONAL_TRACKING_FIELDS
                            if name in expected and name not in state.get("tensors", {})]
        expected = {name: value for name, value in expected.items() if name not in missing_optional}
        if set(state.get("tensors", {})) != set(expected):
            raise ValueError("Environment snapshot fields do not match")
        restored = {}
        for name, old in expected.items():
            value = state["tensors"][name]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(f"Environment snapshot tensor shape/dtype mismatch: {name}")
            restored[name] = value.to(self.device).clone()
        self.simulator.restore(state["simulator"])
        self.parameter_randomization = self.simulator.parameter_randomization
        self.friction_scale_range = self.simulator.friction_scale_range
        cursor = restored["_cursor"]
        torch._assert_async(((cursor >= 0) & (cursor < self.raw_history_length)).all(), "Invalid history cursor")
        for name, value in restored.items():
            setattr(self, name, value)
        if missing_optional:
            # Do not pay again for tiers the restored state already holds.
            held = torch.cumprod(self._goal_checks().to(torch.int64), -1).bool()
            if "_first_latched" in missing_optional:
                self._first_flags = torch.zeros_like(self._first_flags)
                self._first_latched = held.clone()
            if "_chain_prev" in missing_optional:
                self._delta_flags = torch.zeros_like(self._delta_flags)
                self._chain_prev = held.clone()
        if legacy:
            # Only the present raw sample is known. Never reconstruct missing
            # exact samples from the normalized/sin-cos actor encoding.
            self._reward_frames = self._reward_frame()[:, None, :].expand(
                -1, self.reward_history_steps + 1, -1).clone()
            self._reward_history_valid = torch.where(self._steps == 0, self.reward_history_steps, 0)
        else:
            torch._assert_async(((self._reward_history_valid >= 0) &
                                 (self._reward_history_valid <= self.reward_history_steps)).all(),
                                "Invalid reward history availability")

    # ------------------------------------------------------------------
    # Per-row simulator-state restarts (training only; see state_restarts.py)
    # ------------------------------------------------------------------
    _RESTART_VERSION = 1
    _RESTART_SIMULATOR_FIELDS = ("state", "measurement", "rail_hit", "clearance_violation",
                                 "friction_force", "sticking", "last_commanded_force",
                                 "last_applied_force", "input_delay_samples", "_queue",
                                 "episode_friction_scale")
    _RESTART_ENV_FIELDS = ("_frames", "_actions", "_cursor", "_last_action", "_reward_frames",
                           "_reward_history_valid", "_steps")
    # start_sway_input: the start angle is drawn within +- this fraction of the episode's sway limit, so
    # the pole's free swing from rest stays inside the limit with room to spare.
    START_SWAY_FRACTION = 0.5
    _TRACKING_FIELDS = ("_reference", "_reference_used", "_target_reached", "_targets_reached",
                        "_reference_counter")
    _OPTIONAL_TRACKING_FIELDS = ("_first_flags", "_first_latched", "_delta_flags", "_chain_prev")

    def _restart_env_fields(self):
        # A restart resumes towards the archived reference; reached-count accounting restarts.
        return (self._RESTART_ENV_FIELDS + (("_reference", "_reference_used") if self.tracking else ())
                + (("_reward_inputs",) if self.reward_input_count else ()))

    def _restart_simulator_fields(self):
        # Spatial friction rails travel with the row: a restart resumes on the same rail.
        return self._RESTART_SIMULATOR_FIELDS + tuple(getattr(self.simulator, "spatial_restart_fields", ()))

    def restart_context(self, external=None):
        """Task-compatibility fingerprint for archived restart states.

        Includes nominal physics, dtype, observation/history layout, horizon,
        success rules, reward definition/revision, fixed randomization and the
        full allowed adaptive envelope. The current adaptive bounds and range
        version are deliberately excluded: they decide eligibility, not
        compatibility. ``external`` is an optional caller-supplied identifier.
        """
        import hashlib, json
        simulator = self.simulator
        adaptive = dict(simulator.adaptive_allowed_randomization or {})
        randomization = {name: (adaptive[name] if name in adaptive else value)
                         for name, value in simulator.parameter_randomization.items()}
        friction_range = (None if "friction_scale" in randomization else simulator.friction_scale_range)
        values = {"version": self._RESTART_VERSION, "simulator": self.sim_config.to_dict(),
                  "dtype": str(simulator.dtype), "history_length": self.history_length,
                  "history_stride": self.history_stride, "recent_action_steps": self.recent_action_steps,
                  "reward_history_steps": self.reward_history_steps, "include_time": self.include_time,
                  "max_steps": self.max_steps, "control_dt": self.sim_config.control_dt,
                  "success": [self.success_angle_deg, self.success_cart_position, self.success_hold_seconds],
                  "operating_clearance": self.operating_clearance, "friction_scale_range": friction_range,
                  "randomization": randomization, "adaptive_envelope": adaptive,
                  "reward": self.reward_config.to_dict(), "external": external}
        if self.tracking:
            values["task"] = {"task": self.task, **self.tracking_settings}
        encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), default=list)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def restart_history_steps(self):
        return max(self.raw_history_length - 1, self.reward_history_steps, 1)

    def restart_eligible(self, *, required_remaining_steps, extra_clearance):
        """Device mask of rows whose current state may be archived.

        Nonterminal, finite, strictly inside the sampled operating boundary
        minus ``extra_clearance``, past synthetic reset-history padding and
        leaving at least ``required_remaining_steps`` before the horizon.
        """
        simulator = self.simulator
        state = simulator.state
        limit = simulator.parameter("position_limit") - self.operating_clearance - float(extra_clearance)
        return (~self._done & ~simulator.termination_contact
                & torch.isfinite(state).all(-1)
                & (state[:, 0].abs() < limit)
                & (self._steps >= self.restart_history_steps())
                & (self._reward_history_valid >= self.reward_history_steps)
                & (self.max_steps - self._steps >= int(required_remaining_steps)))

    def capture_restart_state(self, row: int, *, context=None) -> dict:
        """Detached CPU copy of one row's complete restart state."""
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.num_envs:
            raise ValueError("row must identify an existing environment")
        simulator = self.simulator
        snapshot = {"version": self._RESTART_VERSION,
                    "context": self.restart_context() if context is None else context,
                    "source_episode_id": int(simulator.episode_ids[row].item()),
                    "simulator": {name: getattr(simulator, name)[row].detach().to("cpu", copy=True)
                                  for name in self._restart_simulator_fields()},
                    "parameters": {name: value[row].detach().to("cpu", copy=True)
                                   for name, value in simulator._episode_parameters.items()},
                    "environment": {name: getattr(self, name)[row].detach().to("cpu", copy=True)
                                    for name in self._restart_env_fields()}}
        snapshot["range_version"] = (int(simulator.episode_range_version[row].item())
                                     if simulator.adaptive_allowed_randomization else 0)
        return snapshot

    def _restart_reference(self):
        simulator = self.simulator
        return ({name: getattr(simulator, name)[0] for name in self._restart_simulator_fields()},
                {name: value[0] for name, value in simulator._episode_parameters.items()},
                {name: getattr(self, name)[0] for name in self._restart_env_fields()})

    def _parameter_bounds_ok(self, name, value, randomization):
        bounds = parameter_bounds(self.sim_config, randomization, name)
        low = torch.tensor(bounds[0], dtype=value.dtype)
        high = torch.tensor(bounds[1], dtype=value.dtype)
        return bool(torch.isfinite(value.to(torch.float64)).all()) and bool(((value >= low) & (value <= high)).all())

    def restart_state_problem(self, snapshot, *, require_current_ranges=True, context=None):
        """Return None if ``snapshot`` can be restored here, else a reason.

        Purely inspects the snapshot; never mutates live state.
        """
        if not isinstance(snapshot, dict):
            return "snapshot must be a mapping"
        if set(snapshot) != {"version", "context", "source_episode_id", "simulator", "parameters",
                             "environment", "range_version"}:
            return "snapshot fields differ"
        if snapshot["version"] != self._RESTART_VERSION:
            return "unsupported snapshot version"
        if snapshot["context"] != (self.restart_context() if context is None else context):
            return "snapshot belongs to a different task context"
        source = snapshot["source_episode_id"]
        version = snapshot["range_version"]
        for name, value in (("source_episode_id", source), ("range_version", version)):
            if isinstance(value, bool) or not isinstance(value, int) or value < (-1 if name == "source_episode_id" else 0):
                return f"invalid {name}"
        simulator_ref, parameter_ref, environment_ref = self._restart_reference()
        groups = (("simulator", simulator_ref), ("parameters", parameter_ref), ("environment", environment_ref))
        for group, reference in groups:
            values = snapshot[group]
            if not isinstance(values, dict) or set(values) != set(reference):
                return f"{group} fields differ"
            for name, expected in reference.items():
                value = values[name]
                if not torch.is_tensor(value) or value.device.type != "cpu":
                    return f"{group}.{name} must be a CPU tensor"
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    return f"{group}.{name} has the wrong shape or dtype"
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    return f"{group}.{name} is not finite"
        sim, env, params = snapshot["simulator"], snapshot["environment"], snapshot["parameters"]
        steps = int(env["_steps"])
        if not 0 <= steps < self.max_steps:
            return "elapsed step is outside the horizon"
        cursor = int(env["_cursor"])
        if not 0 <= cursor < self.raw_history_length:
            return "invalid history cursor"
        valid = int(env["_reward_history_valid"])
        if not 0 <= valid <= self.reward_history_steps or valid > steps + self.reward_history_steps:
            return "invalid reward-history validity count"
        if bool(sim["rail_hit"]) or bool(sim["clearance_violation"]):
            return "snapshot is at a boundary contact"
        if "spatial_profile" in sim:
            bound = self.simulator.spatial.max_peak_to_peak_N / 2.0 + 1e-6
            if float(sim["spatial_profile"].abs().max()) > bound:
                return "spatial friction profile exceeds its bound"
        if not -1.0 <= float(env["_last_action"]) <= 1.0:
            return "invalid last action"
        current = self.simulator.parameter_randomization if require_current_ranges else self.simulator.randomization_envelope
        for name, value in params.items():
            if not self._parameter_bounds_ok(name, value, current):
                return f"sampled {name} is outside the {'current' if require_current_ranges else 'allowed'} range"
        position_limit = params.get("position_limit", torch.tensor(self.sim_config.position_limit))
        if not abs(float(sim["state"][0])) < float(position_limit) - self.operating_clearance:
            return "position is outside the operating boundary"
        delay = int(sim["input_delay_samples"])
        if not 0 <= delay < sim["_queue"].shape[0]:
            return "delay does not fit the actuator queue"
        if "input_delay_samples" in params:
            if math.floor(float(params["input_delay_samples"])) != delay:
                return "delay differs from the sampled delay parameter"
        elif self.sim_config.input_delay_range:
            low, high = self.sim_config.input_delay_range
            if not low <= delay <= high:
                return "delay is outside input_delay_range"
        elif delay != self.sim_config.input_delay_samples:
            return "delay differs from the fixed configured delay"
        scale = sim["episode_friction_scale"]
        if "friction_scale" in self.simulator.parameter_randomization:
            ranges = current if "friction_scale" in current else self.simulator.parameter_randomization
            if not self._parameter_bounds_ok("friction_scale", scale, ranges):
                return "friction scale is outside its range"
        elif self.simulator.friction_scale_range is not None:
            low, high = self.simulator.friction_scale_range
            if not low <= float(scale) <= high:
                return "friction scale is outside friction_scale_range"
        if self.simulator.adaptive_allowed_randomization and version > self.simulator.range_version:
            return "source range version is newer than the environment"
        return None

    def validate_restart_state(self, snapshot, *, require_current_ranges=True, context=None) -> bool:
        return self.restart_state_problem(snapshot, require_current_ranges=require_current_ranges,
                                          context=context) is None

    def restore_restart_state(self, row: int, snapshot: dict, *, return_output=True, context=None):
        """Install an archived state into a row that has just been reset.

        The row keeps its new reset's seeds, RNG counters and episode identity.
        The physical/actuator/history state, sampled dynamics and original
        elapsed clock come from the snapshot; per-episode accounting restarts.
        """
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.num_envs:
            raise ValueError("row must identify an existing environment")
        problem = self.restart_state_problem(snapshot, require_current_ranges=True, context=context)
        if problem is not None:
            raise ValueError(f"Cannot restore restart state: {problem}")
        if int(self._steps[row].item()) != 0 or bool(self._done[row].item()):
            raise ValueError("Restart states can only be restored immediately after an ordinary reset")
        simulator = self.simulator
        for name in self._restart_simulator_fields():
            getattr(simulator, name)[row] = snapshot["simulator"][name].to(simulator.state.device)
        if simulator.spatial_enabled:
            simulator._spatial_generated[row] = True
            simulator.refresh_spatial()
        for name, value in snapshot["parameters"].items():
            simulator._episode_parameters[name][row] = value.to(simulator.state.device)
        simulator._sync_delay()
        if simulator.adaptive_allowed_randomization:
            simulator.episode_range_version[row] = int(snapshot["range_version"])
        if simulator._adaptive_friction and float(snapshot["simulator"]["episode_friction_scale"]) > 0:
            simulator._friction_may_be_nonzero = True
        simulator._update_coefficients()
        position_limit = simulator.parameter("position_limit")
        x = simulator.state[row, 0].abs()
        limit = position_limit[row] if torch.is_tensor(position_limit) and position_limit.ndim else position_limit
        simulator.minimum_clearance[row] = limit - x
        for name in self._restart_env_fields():
            getattr(self, name)[row] = snapshot["environment"][name].to(self.device)
        # Fresh accounting: the archived episode's return/success are not inherited.
        self._targets_reached[row] = 0
        self._target_reached[row] = False
        if self.tracking:
            self._goal_flags[row] = self._goal_checks()[row].to(torch.float32)
            self._first_flags[row] = 0.0
            self._first_latched[row] = False
            self._delta_flags[row] = 0.0
            self._chain_prev[row] = False
        self._episode_return[row] = 0.0
        self._balanced_steps[row] = 0
        self._episode_success[row] = False
        self._done[row] = False
        self._terminated[row] = False
        self._truncated[row] = False
        within = self._within_goal()[row].to(torch.int64)
        self._hold_steps[row] = within
        self._maximum_hold_steps[row] = within
        return self._output() if return_output else None

    def current_output(self):
        """Current observation/bookkeeping without stepping or resampling."""
        return self._output()

    def environment_config(self):
        result = {name: getattr(self, name) for name in
                ("history_length", "history_stride", "recent_action_steps", "reward_history_steps", "episode_seconds",
                 "success_angle_deg", "success_cart_position", "success_hold_seconds",
                 "operating_clearance", "friction_scale_range")}
        result["friction_scale_range"] = self.simulator.friction_scale_range
        if self.include_time:
            result["include_time"] = True
        if self.tracking:
            result.update(task=self.task, **self.tracking_settings)
        if self.reward_input_count:
            result["reward_inputs"] = [list(pair) for pair in self.reward_input_ranges]
        if self.start_sway_input is not None:
            result["start_sway_input"] = self.start_sway_input
        if self.simulator.parameter_randomization:
            result["parameter_randomization"] = deepcopy(self.simulator.parameter_randomization)
            if "friction_scale" in self.simulator.parameter_randomization:
                # Serialize constructor inputs, not the derived duplicate of
                # randomization.friction_scale. The mapping owns this range.
                result["friction_scale_range"] = None
        if self.adaptive_allowed_randomization:
            result["adaptive_allowed_randomization"] = deepcopy(self.adaptive_allowed_randomization)
            result["range_version"] = self.range_version
        return result
