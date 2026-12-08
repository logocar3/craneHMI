"""Headless, fixed-sample-time session used by the desktop simulator.

Manual and sine operation import neither Gymnasium nor PyTorch. Policy loading
is explicit and lazy. The session never reads a simulator's hidden physical
state: displays receive the same sampled position and angle as a controller.

Call ``load_policy_bundle`` in a worker if loading must not block a UI, then
``attach_policy`` on the UI thread. Session mutations themselves are intended
for one owner thread; no Tk or other GUI toolkit is imported here.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .physics import CartPoleSimulator, SimulatorConfig


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class SessionConfig:
    """Simulator and observation settings, loaded without training imports.

``to_dict`` preserves unrelated settings from an input preset, including its
training section, while updating the simulator and observation configuration.
"""

    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    history_length: int = 16
    history_stride: int = 10
    recent_action_steps: int = 3
    episode_seconds: float = 12.0
    source_path: str | None = field(default=None, compare=False)
    _document: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.simulator, SimulatorConfig):
            raise TypeError("simulator must be a SimulatorConfig")
        for name, minimum in (("history_length", 2), ("history_stride", 1),
                              ("recent_action_steps", 0)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        duration = _finite(self.episode_seconds, "episode_seconds")
        count = duration / self.simulator.control_dt
        if duration <= 0.0 or not math.isclose(count, round(count), abs_tol=1e-8, rel_tol=0.0):
            raise ValueError("episode_seconds must be a positive multiple of control_dt")
        object.__setattr__(self, "episode_seconds", duration)
        maximum_delay = (self.simulator.input_delay_range[1] if self.simulator.input_delay_range
                         else self.simulator.input_delay_samples)
        if self.history_stride > 1 and self.recent_action_steps < maximum_delay:
            raise ValueError("recent_action_steps must cover the delay with spaced history")
        if self.history_stride == 1 and max(self.history_length, self.recent_action_steps) < maximum_delay:
            raise ValueError("The issued-command history must cover the input delay")
        object.__setattr__(self, "_document", deepcopy(self._document))

    @property
    def observation_dimension(self) -> int:
        return 4 * self.history_length + self.recent_action_steps

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, source_path: str | None = None) -> "SessionConfig":
        if not isinstance(raw, Mapping):
            raise ValueError("Configuration must be a JSON object")
        raw = deepcopy(dict(raw))
        legacy = raw.get("schema_version") == 1
        simulator = raw.get("simulator", {})
        if not isinstance(simulator, dict):
            raise ValueError("simulator must be a JSON object")
        names = ("history_length", "history_stride", "recent_action_steps", "episode_seconds")
        values = {name: raw[name] for name in names if name in raw}
        # Match the loader used by training: environment overrides training,
        # and both override top-level convenience settings.
        for section in ("training", "environment"):
            part = raw.get(section, {})
            if not isinstance(part, dict):
                raise ValueError(f"{section} must be a JSON object")
            values.update({name: part[name] for name in names if name in part})
        if legacy:
            values.setdefault("history_stride", 1)
            values.setdefault("recent_action_steps", 0)
        return cls(simulator=SimulatorConfig.from_dict(simulator, legacy=legacy),
                   source_path=source_path, _document=raw, **values)

    @classmethod
    def load(cls, path: str | Path) -> "SessionConfig":
        path = Path(path).expanduser().resolve()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), source_path=str(path))

    def to_dict(self) -> dict[str, Any]:
        values = deepcopy(self._document)
        values.setdefault("schema_version", 2)
        values.setdefault("algorithm", "Stable-Baselines3 SAC")
        values["simulator"] = self.simulator.to_dict()
        environment = values.setdefault("environment", {})
        for name in ("history_length", "history_stride", "recent_action_steps", "episode_seconds"):
            environment[name] = getattr(self, name)
        normalization = values.setdefault("observation_normalization", {})
        normalization["dimension"] = self.observation_dimension
        normalization["history_span_seconds"] = (
            (self.history_length - 1) * self.history_stride * self.simulator.control_dt)
        actuator = values.setdefault("actuator_command", {})
        actuator.update(input_voltage_limit_V=self.simulator.input_voltage_limit,
                        force_per_volt_N_per_V=self.simulator.force_per_volt)
        return values

    def with_simulator(self, **overrides: Any) -> "SessionConfig":
        """Return an independently validated copy, preserving training settings."""
        return replace(self, simulator=replace(self.simulator, **overrides))


def _session_config(value: SessionConfig | SimulatorConfig | str | Path | Mapping | None) -> SessionConfig:
    if value is None:
        return SessionConfig()
    if isinstance(value, SessionConfig):
        return value
    if isinstance(value, SimulatorConfig):
        return SessionConfig(simulator=value)
    if isinstance(value, (str, Path)):
        return SessionConfig.load(value)
    if isinstance(value, Mapping):
        return SessionConfig.from_dict(value)
    raise TypeError("config must be a SessionConfig, SimulatorConfig, JSON path, or mapping")


@dataclass(frozen=True)
class SessionSnapshot:
    """Two physical sensor channels plus command and session bookkeeping."""

    time_s: float
    step_count: int
    x: float
    phi: float
    command_voltage: float
    applied_voltage: float
    rail_hit: bool
    running: bool
    mode: str
    episode_ended: bool
    termination_reason: str | None


@dataclass(frozen=True)
class PolicyBundle:
    """Prepared policy and its saved plant/history settings; contains no UI."""

    model: Any
    config: SessionConfig
    checkpoint_path: str
    deterministic: bool = True


def _make_policy_env(config: SessionConfig, seed: int):
    from .env import make_env  # Gymnasium is needed only for policy operation.

    return make_env(config.simulator, history_length=config.history_length,
                    history_stride=config.history_stride,
                    recent_action_steps=config.recent_action_steps,
                    episode_seconds=config.episode_seconds, seed=seed)


def _validate_model_spaces(model: Any, env: Any) -> None:
    if not callable(getattr(model, "predict", None)):
        raise ValueError("A loaded policy must provide predict(observation, deterministic=...)")
    for name in ("observation_space", "action_space"):
        actual, expected = getattr(model, name, None), getattr(env, name)
        if actual != expected:
            raise ValueError(f"Policy {name} does not match its saved simulator/history configuration")


def load_policy_bundle(model_path: str | Path, config_path: str | Path | None = None,
                       *, device: str = "cpu", deterministic: bool = True) -> PolicyBundle:
    """Load SAC lazily, honoring the checkpoint's saved configuration.

    This function is safe to call from a GUI worker because it touches no GUI
    objects or live session. An explicit config_path is available for exported
    checkpoints whose companion config.json was stored separately.
    """
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_file() and model_path.suffix != ".zip":
        candidate = model_path.with_suffix(".zip")
        if candidate.is_file():
            model_path = candidate
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    if config_path is None:
        candidates = (model_path.parent / "config.json", model_path.parent.parent / "config.json")
        config_path = next((path for path in candidates if path.is_file()), None)
        if config_path is None:
            raise FileNotFoundError("No config.json beside this checkpoint; select its saved configuration")
    config = SessionConfig.load(config_path)
    from stable_baselines3 import SAC  # Deliberately not imported for manual control.

    model = SAC.load(str(model_path), device=device)
    checkpoint = getattr(model, "curriculum_checkpoint", None)
    if isinstance(checkpoint, dict):
        environment = {name: getattr(config, name) for name in
                       ("history_length", "history_stride", "recent_action_steps", "episode_seconds")}
        if checkpoint.get("active_simulator") != config.simulator.to_dict() or checkpoint.get("environment") != environment:
            raise ValueError("Curriculum checkpoint and companion configuration refer to different friction stages or observation settings.")
    env = _make_policy_env(config, seed=0)
    try:
        _validate_model_spaces(model, env)
    finally:
        env.close()
    return PolicyBundle(model, config, str(model_path), bool(deterministic))


class SimulatorSession:
    """Fixed-dt simulation independent of wall-clock redraw frequency.

    ``advance_steps`` performs bounded work while running. ``step`` performs
    exactly one sample even when paused. The caller decides how many samples
    fit each UI tick; display frequency never changes the physical timestep.

    Manual and sine modes share a raw simulator. Policy mode uses exactly the
    training history wrapper. Crossing that boundary resets and pauses the
    episode, preventing stale histories or transfer of hidden simulator state.
    """

    def __init__(self, config: SessionConfig | SimulatorConfig | str | Path | Mapping | None = None,
                 *, seed: int = 0, max_batch_steps: int = 250):
        self.config = _session_config(config)
        self.seed = _integer(seed, "seed")
        self.max_batch_steps = _integer(max_batch_steps, "max_batch_steps", 1)
        self._policy_bundle: PolicyBundle | None = None
        self._policy_env = None
        self._policy_observation = None
        self._simulator = CartPoleSimulator(self.config.simulator, seed=self.seed)
        self._mode = "manual"
        self._running = False
        self._manual_voltage = 0.0
        self.sine_amplitude = 1.5
        self.sine_frequency = 1.0
        self.sine_offset = 0.0
        self._steps = 0
        self._measurement = np.zeros(2, dtype=np.float32)
        self._command_voltage = self._applied_voltage = 0.0
        self._rail_hit = self._episode_ended = False
        self._termination_reason: str | None = None
        self.reset(initial_state=[0.0, 0.0, math.pi, 0.0])

    @property
    def sim_config(self) -> SimulatorConfig:
        return self.config.simulator

    @property
    def input_voltage_limit(self) -> float:
        return self.sim_config.input_voltage_limit

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def running(self) -> bool:
        return self._running

    @property
    def policy_loaded(self) -> bool:
        return self._policy_bundle is not None

    @property
    def policy_path(self) -> str | None:
        return None if self._policy_bundle is None else self._policy_bundle.checkpoint_path

    @property
    def manual_voltage(self) -> float:
        return self._manual_voltage

    @property
    def applied_force(self) -> float:
        return self._applied_voltage * self.sim_config.force_per_volt

    @property
    def latest_measurement(self) -> np.ndarray:
        return self._measurement.copy()

    @property
    def time_s(self) -> float:
        return self._steps * self.sim_config.control_dt

    def snapshot(self) -> SessionSnapshot:
        return SessionSnapshot(self.time_s, self._steps,
                               float(self._measurement[0]), float(self._measurement[1]),
                               self._command_voltage, self._applied_voltage,
                               self._rail_hit, self._running, self._mode,
                               self._episode_ended, self._termination_reason)

    def set_voltage(self, volts: float) -> float:
        volts = _finite(volts, "command voltage")
        self._manual_voltage = float(np.clip(volts, -self.input_voltage_limit, self.input_voltage_limit))
        return self._manual_voltage

    def set_sine(self, amplitude_V: float = 1.5, frequency_hz: float = 1.0,
                 offset_V: float = 0.0) -> None:
        amplitude = _finite(amplitude_V, "sine amplitude")
        frequency = _finite(frequency_hz, "sine frequency")
        offset = _finite(offset_V, "sine offset")
        if amplitude < 0.0 or frequency <= 0.0:
            raise ValueError("Sine amplitude must be nonnegative and frequency positive")
        self.sine_amplitude, self.sine_frequency, self.sine_offset = amplitude, frequency, offset

    def set_mode(self, mode: str) -> SessionSnapshot:
        if mode not in ("manual", "sine", "policy"):
            raise ValueError("mode must be manual, sine, or policy")
        if mode == "policy" and self._policy_bundle is None:
            raise RuntimeError("Load a policy before selecting policy mode")
        if mode != self._mode:
            crosses_policy = "policy" in (mode, self._mode)
            self._mode = mode
            if crosses_policy:
                initial = None if mode == "policy" else [0.0, 0.0, math.pi, 0.0]
                return self.reset(initial_state=initial)
        return self.snapshot()

    def configure(self, config: SessionConfig | SimulatorConfig | str | Path | Mapping,
                  *, seed: int | None = None) -> SessionSnapshot:
        """Apply a preset, unload any policy, and reset at downward rest."""
        new_config = _session_config(config)
        new_seed = self.seed if seed is None else _integer(seed, "seed")
        simulator = CartPoleSimulator(new_config.simulator, seed=new_seed)
        self.close()
        self.config, self.seed, self._simulator = new_config, new_seed, simulator
        self._policy_bundle = None
        self._policy_env = self._policy_observation = None
        self._mode = "manual"
        return self.reset(initial_state=[0.0, 0.0, math.pi, 0.0])

    def attach_policy(self, bundle: PolicyBundle) -> SessionSnapshot:
        """Adopt the policy's saved plant/history settings, then reset paused."""
        if not isinstance(bundle, PolicyBundle):
            raise TypeError("bundle must be a PolicyBundle")
        env = _make_policy_env(bundle.config, self.seed)
        try:
            _validate_model_spaces(bundle.model, env)
            observation, _ = env.reset(seed=self.seed)
        except Exception:
            env.close()
            raise
        self.close()
        self.config = bundle.config
        self._policy_bundle, self._policy_env = bundle, env
        self._policy_observation = observation
        self._simulator = CartPoleSimulator(self.sim_config, seed=self.seed)
        self._mode = "policy"
        self._clear_clock_and_commands()
        self._measurement = env.unwrapped.last_measurement
        return self.snapshot()

    def _clear_clock_and_commands(self) -> None:
        self._running = False
        self._steps = 0
        self._manual_voltage = self._command_voltage = self._applied_voltage = 0.0
        self._rail_hit = self._episode_ended = False
        self._termination_reason = None

    def reset(self, *, seed: int | None = None,
              initial_state: Sequence[float] | None = None) -> SessionSnapshot:
        """Reset and pause; None requests the simulator's seeded random pose.

        For exact downward rest, pass initial_state=[0, 0, pi, 0]. This is an
        experiment setup input; no hidden initial state is returned to the UI.
        """
        if seed is not None:
            self.seed = _integer(seed, "seed")
        if self._mode == "policy":
            self._policy_observation, _ = self._policy_env.reset(
                seed=self.seed, options={"initial_state": initial_state})
            self._measurement = self._policy_env.unwrapped.last_measurement
        else:
            self._measurement = self._simulator.reset(seed=self.seed, initial_state=initial_state)
        self._clear_clock_and_commands()
        return self.snapshot()

    def start(self) -> SessionSnapshot:
        if self._episode_ended:
            raise RuntimeError("This episode ended; reset before starting again")
        self._running = True
        return self.snapshot()

    def pause(self) -> SessionSnapshot:
        self._running = False
        return self.snapshot()

    def step(self) -> SessionSnapshot:
        if self._episode_ended:
            raise RuntimeError("This episode ended; reset before stepping again")
        if self._mode == "policy":
            action, _ = self._policy_bundle.model.predict(
                self._policy_observation.copy(), deterministic=self._policy_bundle.deterministic)
            observation, _, terminated, truncated, info = self._policy_env.step(action)
            self._policy_observation = observation
            self._measurement = self._policy_env.unwrapped.last_measurement
            self._command_voltage = self._policy_env.unwrapped.last_action * self.input_voltage_limit
            self._applied_voltage = self._policy_env.unwrapped.last_applied_force / self.sim_config.force_per_volt
            self._rail_hit = bool(info.get("rail_hit", False))
            self._episode_ended = bool(terminated or truncated)
            self._termination_reason = ("rail_limit" if self._rail_hit else
                                        "episode_limit" if truncated else
                                        "terminated" if terminated else None)
        else:
            volts = (self._manual_voltage if self._mode == "manual" else
                     self.sine_offset + self.sine_amplitude *
                     math.sin(2.0 * math.pi * self.sine_frequency * self.time_s))
            self._measurement = self._simulator.step_voltage(volts)
            self._command_voltage = self._simulator.last_commanded_force / self.sim_config.force_per_volt
            self._applied_voltage = self._simulator.last_applied_force / self.sim_config.force_per_volt
            self._rail_hit = self._simulator.rail_hit
            self._episode_ended = self._rail_hit
            self._termination_reason = "rail_limit" if self._rail_hit else None
        self._steps += 1
        if self._episode_ended:
            self._running = False
        return self.snapshot()

    def advance_steps(self, count: int) -> list[SessionSnapshot]:
        """Advance at most max_batch_steps while running; return each sample.

        The caller can subtract len(result) from its pending step budget. A
        paused or ended session returns an empty list. No wall-clock sleeping
        or GUI redraws occur here.
        """
        count = _integer(count, "step count")
        result = []
        for _ in range(min(count, self.max_batch_steps)):
            if not self._running:
                break
            result.append(self.step())
        return result

    def close(self) -> None:
        self._running = False
        if self._policy_env is not None:
            self._policy_env.close()

