"""RL interface and measurement history, without privileged simulator state.

The simulator returns only current [x, phi]. This environment adds the reward
and episode flags required by RL. Neither reward nor success reads velocities.
The history wrapper encodes only sensor readings and the controller's issued
commands. Delayed actuator diagnostics are available to evaluation only.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .physics import CartPoleSimulator, SimulatorConfig


def measurement_reward(measurement, normalized_action, position_limit, rail_hit,
                       sample_dt=0.02):
    """Dense swing-up reward using ONLY quantized positions and known action.

    Angle phi=0 is upright. The height-like reward is 0 at the bottom and 1 at
    the top. Cart displacement and motor effort have soft costs. Rail failure
    is terminal and adds -10. The running reward is scaled by sample_dt/0.02,
    preserving its physical-time weight at 500 Hz. No hidden true angle or
    velocity enters here. This does not make SAC learning rate-invariant.
    """
    x_q, phi_q = np.asarray(measurement, dtype=float)
    upright = 0.5 * (1.0 + math.cos(float(phi_q)))
    center = 1.0 - 0.5 * min((float(x_q) / position_limit) ** 2, 1.0)
    return float((sample_dt / 0.02) *
                 (upright * center - 0.01 * float(normalized_action) ** 2)
                 - (10.0 if rail_hit else 0.0))


class CartPoleMeasurementEnv(gym.Env):
    """Gymnasium environment whose observation is exactly [x_q, phi_q].

    The action is normalized command voltage in [-1,1]. With the hardware
    defaults it denotes [-10,10] V and maps to cart force at 2.25 N/V. In
    general U_cmd = action * input_voltage_limit and F_cmd = action *
    force_limit. This is the drive command, not the motor terminal voltage;
    motor electrical dynamics are not modeled. A rail contact terminates;
    the time limit truncates.
    Reaching upright does not terminate: the policy must keep controlling it.
    """

    metadata = {"render_modes": []}

    def __init__(self, sim_config=None, episode_seconds=12.0, seed=0,
                 success_angle_deg=10.0, success_cart_position=None,
                 success_hold_seconds=2.0):
        super().__init__()
        self.sim_config = sim_config or SimulatorConfig()
        if not np.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive and finite.")
        steps = episode_seconds / self.sim_config.control_dt
        if not np.isclose(steps, round(steps), atol=1e-8):
            raise ValueError("episode_seconds must be a multiple of control_dt.")
        self.max_steps = int(round(steps))
        if success_cart_position is None:
            # Preserve the previous fraction of the usable half-travel.
            success_cart_position = min(0.50, self.sim_config.position_limit * (0.50 / 2.4))
        if not (0 < success_angle_deg < 180 and 0 < success_cart_position <= self.sim_config.position_limit
                and success_hold_seconds > 0):
            raise ValueError("Invalid measured success tolerances.")
        self.success_angle = math.radians(success_angle_deg)
        self.success_cart_position = float(success_cart_position)
        self.success_hold_seconds = float(success_hold_seconds)
        self._simulator = CartPoleSimulator(self.sim_config, seed=seed)
        self._initial_seed = int(seed)
        self._has_reset = False
        self._ended = False
        self._steps = 0
        self._hold_steps = 0
        self._maximum_hold_steps = 0
        self._episode_success = False
        self._last_measurement = np.zeros(2, dtype=np.float32)
        self.last_action = 0.0
        max_sensor_x = self.sim_config.position_limit + self.sim_config.x_quantum
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-max_sensor_x, -np.pi], dtype=np.float32),
            high=np.array([max_sensor_x, np.pi], dtype=np.float32), dtype=np.float32)

    @property
    def last_measurement(self):
        """Return a fresh copy of the same TWO sensor values seen by the agent."""
        return self._last_measurement.copy()

    @property
    def last_applied_force(self):
        """Delayed actuator command for offline logging, not a policy input."""
        return self._simulator.last_applied_force

    @property
    def input_delay_samples(self):
        """Episode actuator setting for diagnostics, not a policy input."""
        return self._simulator.input_delay_samples

    def _info(self):
        # These are episode bookkeeping, not additional physical sensors.
        return {
            "rail_hit": bool(self._simulator.rail_hit),
            "is_success": bool(self._episode_success),
            "hold_time": float(max(0, self._hold_steps - 1) * self.sim_config.control_dt),
            "max_hold_time": float(max(0, self._maximum_hold_steps - 1) * self.sim_config.control_dt),
        }

    def reset(self, *, seed=None, options=None):
        if seed is None and not self._has_reset:
            seed = self._initial_seed
        super().reset(seed=seed)
        options = options or {}
        unknown = set(options) - {"initial_state"}
        if unknown:
            raise ValueError(f"Unknown reset options: {sorted(unknown)}")
        # initial_state is an explicit test/setup input, never an observation.
        self._last_measurement = self._simulator.reset(
            seed=seed, initial_state=options.get("initial_state"))
        self._steps = self._hold_steps = self._maximum_hold_steps = 0
        if (abs(float(self._last_measurement[1])) <= self.success_angle + 1e-7
                and abs(float(self._last_measurement[0])) <= self.success_cart_position + 1e-7):
            self._hold_steps = self._maximum_hold_steps = 1
        self._episode_success = False
        self.last_action = 0.0
        self._ended = False
        self._has_reset = True
        if seed is not None:
            self.action_space.seed(seed)
        return self.last_measurement, self._info()

    def step(self, action):
        if not self._has_reset or self._ended:
            raise RuntimeError("Call reset() before stepping a new/ended episode.")
        values = np.asarray(action, dtype=float)
        if values.size != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Action must contain one finite normalized command voltage.")
        a = float(np.clip(values.reshape(-1)[0], -1.0, 1.0))
        # Equivalent to U_cmd * force_per_volt; keep the force API so original
        # checkpoints retain exactly their original configured force scale.
        self._last_measurement = self._simulator.step(a * self.sim_config.force_limit)
        self.last_action = a
        self._steps += 1
        terminated = bool(self._simulator.rail_hit)
        truncated = bool(self._steps >= self.max_steps and not terminated)
        x_q, phi_q = self._last_measurement
        within_goal = (abs(float(phi_q)) <= self.success_angle + 1e-7
                       and abs(float(x_q)) <= self.success_cart_position + 1e-7
                       and not terminated)
        self._hold_steps = self._hold_steps + 1 if within_goal else 0
        self._maximum_hold_steps = max(self._maximum_hold_steps, self._hold_steps)
        self._episode_success |= (max(0, self._hold_steps - 1) * self.sim_config.control_dt
                                  >= self.success_hold_seconds - 1e-9)
        reward = measurement_reward(self._last_measurement, a,
                                    self.sim_config.position_limit, terminated,
                                    sample_dt=self.sim_config.control_dt)
        self._ended = terminated or truncated
        return self.last_measurement, reward, terminated, truncated, self._info()


class MeasurementHistory(gym.Wrapper):
    """A finite sensor/action history for standard feed-forward SAC.

    Frame t is [x_q(t)/x_limit, sin(phi_q(t)), cos(phi_q(t)), a(t-1)], where a is
    the issued normalized command voltage, even when the actuator has not
    received it yet.
    Select every history_stride-th frame, always including the current frame.
    Ordering is oldest -> newest, flattened. Append recent_action_steps issued
    commands at consecutive sample times, also oldest -> newest. At 500 Hz the
    defaults retain 0.30 s of measurements plus the last three commands, using
    67 floats rather than a full 151-frame observation. Both actor and critics
    use this exact vector. Reset padding repeats the first reading, with all
    commands zero. The delay setting itself is never exposed to the policy.
    A finite history helps infer motion but cannot remove all partial
    observability caused by coarse quantization.
    """

    def __init__(self, env, history_length=16, history_stride=10,
                 recent_action_steps=3):
        super().__init__(env)
        if isinstance(history_length, bool) or int(history_length) != history_length or history_length < 2:
            raise ValueError("history_length must be an integer >= 2.")
        if isinstance(history_stride, bool) or int(history_stride) != history_stride or history_stride < 1:
            raise ValueError("history_stride must be an integer >= 1.")
        if (isinstance(recent_action_steps, bool) or int(recent_action_steps) != recent_action_steps
                or recent_action_steps < 0):
            raise ValueError("recent_action_steps must be a nonnegative integer.")
        self.history_length = int(history_length)
        self.history_stride = int(history_stride)
        self.recent_action_steps = int(recent_action_steps)
        sim_config = env.unwrapped.sim_config
        maximum_delay = (sim_config.input_delay_range[1] if sim_config.input_delay_range
                         else sim_config.input_delay_samples)
        if self.history_stride > 1 and self.recent_action_steps < maximum_delay:
            raise ValueError("With spaced sensor frames, recent_action_steps must cover the maximum input delay.")
        if self.history_stride == 1 and max(self.history_length, self.recent_action_steps) < maximum_delay:
            raise ValueError("The issued-command history must cover the maximum input delay.")
        self._raw_history_length = (self.history_length - 1) * self.history_stride + 1
        self._frames = deque(maxlen=self._raw_history_length)
        self._recent_actions = deque(maxlen=self.recent_action_steps)
        max_x = 1.0 + env.unwrapped.sim_config.x_quantum / env.unwrapped.sim_config.position_limit
        low = np.tile(np.array([-max_x, -1, -1, -1], dtype=np.float32), self.history_length)
        high = np.tile(np.array([max_x, 1, 1, 1], dtype=np.float32), self.history_length)
        if self.recent_action_steps:
            low = np.concatenate((low, -np.ones(self.recent_action_steps, dtype=np.float32)))
            high = np.concatenate((high, np.ones(self.recent_action_steps, dtype=np.float32)))
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def _encode(self, measurement, issued_action):
        # Trigonometric encoding happens AFTER quantization. Never use true phi.
        x_q, phi_q = measurement
        return np.array([x_q / self.env.unwrapped.sim_config.position_limit,
                         np.sin(float(phi_q)), np.cos(float(phi_q)), issued_action],
                        dtype=np.float32)

    def _observation(self):
        frames = tuple(self._frames)[::self.history_stride]
        pieces = list(frames)
        if self.recent_action_steps:
            pieces.append(np.asarray(self._recent_actions, dtype=np.float32))
        return np.concatenate(pieces).astype(np.float32, copy=True)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        frame = self._encode(observation, 0.0)
        self._frames.clear()
        self._frames.extend(frame.copy() for _ in range(self._raw_history_length))
        self._recent_actions.clear()
        self._recent_actions.extend(0.0 for _ in range(self.recent_action_steps))
        return self._observation(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(self._encode(observation, self.env.unwrapped.last_action))
        self._recent_actions.append(self.env.unwrapped.last_action)
        return self._observation(), reward, terminated, truncated, info


def make_env(sim_config=None, history_length=16, episode_seconds=12.0, seed=0,
             history_stride=10, recent_action_steps=3):
    """Construct the identical measurement interface for training/evaluation."""
    return MeasurementHistory(CartPoleMeasurementEnv(sim_config=sim_config,
                              episode_seconds=episode_seconds, seed=seed), history_length,
                              history_stride, recent_action_steps)
