"""NumPy policy bundles and the observation builder for running trained actors on hardware.

A policy bundle is a ``.npz`` file (no pickle) with the actor's linear layers
``W0, b0, W1, b1, ...`` and one JSON ``meta`` string. It carries everything the
100 Hz controller needs to reproduce, step by step, what the TorchRL training
environment fed the actor: the observation layout, the normalized-action to
volt scale, the control period and the tracking reference range.

Importing this module needs only NumPy. Exporting a bundle from a research
snapshot (``export_snapshot``) needs the torch research stack, imported lazily.

Contract reproduced here (verified against ``TorchRLCartPoleEnv`` and the torch
actors to < 1e-5; see ``tests/test_hardware_policy.py``):

- A frame is ``[x/L, sin(phi), cos(phi), a_prev]`` in float32 with
  ``L = position_limit``; ``a_prev`` is the normalized action applied on the
  tick before the measurement was taken.
- The observation is ``H`` frames, oldest first, ``S`` ticks apart (ages
  ``(H-1)S .. 0``), then the last ``A`` applied actions (oldest first), then
  ``steps/max_steps`` if ``include_time``, then ``[ref/L, (x-ref)/L]`` for
  tracking policies, then the fixed normalized reward inputs.
- At reset every raw frame is the reset measurement with action 0 and the action
  tail is zero.
- SAC-family actors (SAC, TQC, PPO, lexicographic SAC) output
  ``clip(tanh(loc), +-(1-1e-6))`` where ``loc`` is the first output half; TD3
  outputs ``tanh``. The action is the command voltage divided by
  ``voltage_limit``; there is no observation normalization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BUNDLE_SCHEMA = 1
SAC_ARCHITECTURES = ("torchrl_tanh_normal_mlp_v1", "torchrl_tanh_normal_mlp_v2")
TD3_ARCHITECTURE = "deterministic_tanh_mlp_v1"
ARCHITECTURES = SAC_ARCHITECTURES + (TD3_ARCHITECTURE,)
# TorchRL's SafeTanhTransform clamps float32 actions to +-(1 - finfo(float32).resolution).
SAFE_TANH_LIMIT = np.float32(1.0) - np.float32(1e-6)
# Randomized simulator parameters a deployed policy cannot observe; exporting such
# an actor works but the bundle records a warning.
_UNOBSERVED_RANDOMIZATION = {
    "position_limit": "position_limit was randomized in training; the bundle normalizes x by the nominal value",
    "force_limit": "force_limit was randomized in training; the bundle uses the nominal voltage_limit",
    "force_per_volt": "force_per_volt was randomized in training; the bundle uses the nominal voltage_limit",
    "input_delay_samples": "the input delay was randomized in training; input_delay_samples is the nominal value",
}


def _finite_float(name: str, value, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a finite{' positive' if positive else ''} number")
    return value


def _int_at_least(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ObservationLayout:
    """Everything that determines the actor's observation vector."""

    history_length: int
    history_stride: int
    recent_action_steps: int
    include_time: bool
    max_steps: int
    tracking: bool
    position_limit: float
    reward_inputs: tuple[float, ...] = ()   # already normalized to [-1, 1], fixed for deployment

    def __post_init__(self):
        _int_at_least("history_length", self.history_length, 1)
        _int_at_least("history_stride", self.history_stride, 1)
        _int_at_least("recent_action_steps", self.recent_action_steps, 0)
        _int_at_least("max_steps", self.max_steps, 1)
        for name in ("include_time", "tracking"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false")
        _finite_float("position_limit", self.position_limit, positive=True)
        if isinstance(self.reward_inputs, (str, bytes)) or not isinstance(self.reward_inputs, Sequence):
            raise ValueError("reward_inputs must be a sequence of normalized values")
        values = tuple(_finite_float("reward input", value) for value in self.reward_inputs)
        if any(abs(value) > 1.0 + 1e-6 for value in values):
            raise ValueError("Normalized reward inputs must lie in [-1, 1]")
        object.__setattr__(self, "reward_inputs", values)
        object.__setattr__(self, "position_limit", float(self.position_limit))

    @property
    def raw_history_length(self) -> int:
        """Raw frames that must be kept: (H - 1) * S + 1."""
        return (self.history_length - 1) * self.history_stride + 1

    @property
    def observation_dim(self) -> int:
        """Length of the observation vector the actor expects."""
        return (4 * self.history_length + self.recent_action_steps + int(self.include_time)
                + 2 * int(self.tracking) + len(self.reward_inputs))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary (inverse of ``from_dict``)."""
        return {"history_length": self.history_length, "history_stride": self.history_stride,
                "recent_action_steps": self.recent_action_steps, "include_time": self.include_time,
                "max_steps": self.max_steps, "tracking": self.tracking,
                "position_limit": self.position_limit, "reward_inputs": list(self.reward_inputs)}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ObservationLayout":
        """Build a layout from ``to_dict`` output, rejecting unknown or missing keys."""
        if not isinstance(values, Mapping):
            raise ValueError("Observation layout must be an object")
        expected = {"history_length", "history_stride", "recent_action_steps", "include_time",
                    "max_steps", "tracking", "position_limit", "reward_inputs"}
        if set(values) != expected:
            missing, extra = expected - set(values), set(values) - expected
            raise ValueError(f"Observation layout keys differ (missing {sorted(missing)}, unknown {sorted(extra)})")
        return cls(**{**values, "reward_inputs": tuple(values["reward_inputs"])})


class ObservationBuilder:
    """Rebuild the training observation from live measurements, one control tick at a time.

    Tick semantics (identical to ``TorchRLCartPoleEnv``: ``env.reset()`` returns
    ``obs_0`` from the reset measurement, and each ``env.step(a_k)`` returns
    ``obs_{k+1}`` built from the measurement taken after ``a_k`` was applied)::

        builder.reset(x0, phi0)                 # arm; nothing is sent yet
        while running:                          # one iteration per control tick k = 0, 1, ...
            x, phi = read_sensors()             # tick 0: the same reading given to reset()
            obs = builder.observe(x, phi, ref)  # obs_k
            volts = clip(policy.act(obs) * voltage_limit)
            write(volts)
            builder.commit(volts / voltage_limit)   # the normalized action actually sent

    - ``reset`` fills all ``raw_history_length`` frames with
      ``frame(x0, phi0, 0.0)``, zeroes the action tail and the step counter.
    - The first ``observe`` after ``reset`` is tick 0. It does **not** append a
      frame: the reset measurement *is* tick 0. If its ``(x, phi)`` differ from
      the ones given to ``reset`` the history is re-filled from them, which is
      the same as resetting at that measurement (never a duplicated frame).
    - Every later ``observe`` appends ``frame(x, phi, a)`` with the action ``a``
      committed on the previous tick, appends ``a`` to the action tail and
      increments ``steps``. It requires exactly one ``commit`` since the previous
      ``observe`` and raises ``RuntimeError`` otherwise.
    - ``commit`` takes the normalized command actually sent (after any voltage
      cap); it is clipped to [-1, 1] like the environment's action clamp.
    - The reference only enters the two tracking terms of the observation it is
      passed to, so changing it mid-run takes effect on that very tick.
    - ``steps`` counts committed-and-observed ticks since reset (the
      environment's step counter); time-aware policies observe
      ``steps / max_steps``.
    """

    def __init__(self, layout: ObservationLayout):
        if not isinstance(layout, ObservationLayout):
            raise TypeError("ObservationBuilder needs an ObservationLayout")
        self.layout = layout
        self._limit = np.float32(layout.position_limit)
        self._raw = layout.raw_history_length
        self._frames = np.zeros((self._raw, 4), dtype=np.float32)
        self._actions = np.zeros(layout.recent_action_steps, dtype=np.float32)
        self._offsets = np.arange(layout.history_length, dtype=np.int64) * layout.history_stride
        self._reward = np.asarray(layout.reward_inputs, dtype=np.float32)
        self._cursor = self._raw - 1         # index of the newest frame, as in the environment
        self._steps = 0
        self._armed = False
        self._first = False                  # next observe() is tick 0
        self._pending: np.float32 | None = None   # action committed since the last observe()
        self._observed = False               # observe() ran since the last commit()

    # ------------------------------------------------------------------ state
    @property
    def steps(self) -> int:
        """Environment step counter: ticks observed after a committed action since reset."""
        return self._steps

    @property
    def armed(self) -> bool:
        """True after ``reset`` (the builder can produce observations)."""
        return self._armed

    @property
    def last_action(self) -> float:
        """The newest action in the history (0.0 right after reset)."""
        return float(self._frames[self._cursor, 3])

    def history(self) -> np.ndarray:
        """Copy of the raw frames, oldest first (``raw_history_length x 4``)."""
        order = (np.arange(self._raw) + self._cursor + 1) % self._raw
        return self._frames[order].copy()

    # ------------------------------------------------------------ operation
    def _frame(self, x: float, phi: float, action) -> np.ndarray:
        phi32 = np.float32(phi)
        return np.array([np.float32(x) / self._limit, np.sin(phi32), np.cos(phi32), action], dtype=np.float32)

    @staticmethod
    def _measurement(x, phi) -> tuple[float, float]:
        x, phi = _finite_float("x", x), _finite_float("phi", phi)
        return x, phi

    def reset(self, x: float, phi: float) -> None:
        """Start an episode at measurement (x [m], phi [rad]); the next ``observe`` is tick 0."""
        x, phi = self._measurement(x, phi)
        self._fill(x, phi)
        self._armed, self._first = True, True
        self._pending, self._observed = None, False

    def _fill(self, x: float, phi: float) -> None:
        self._frames[:] = self._frame(x, phi, np.float32(0.0))
        self._actions[:] = 0.0
        self._cursor = self._raw - 1
        self._steps = 0

    def observe(self, x: float, phi: float, reference: float | None = None) -> np.ndarray:
        """Return this tick's float32 observation from the measurement just read (see class docstring)."""
        if not self._armed:
            raise RuntimeError("Call reset() with the initial measurement before observe()")
        x, phi = self._measurement(x, phi)
        if self.layout.tracking:
            if reference is None:
                raise ValueError("This tracking policy needs a reference position (m)")
            reference = _finite_float("reference", reference)
        if self._first:
            self._fill(x, phi)               # tick 0: the reset measurement, never a duplicate frame
            self._first = False
        else:
            if self._pending is None:
                raise RuntimeError("commit() the action sent on the previous tick before the next observe()")
            self._cursor = (self._cursor + 1) % self._raw
            self._frames[self._cursor] = self._frame(x, phi, self._pending)
            if self.layout.recent_action_steps:
                self._actions[:-1] = self._actions[1:]
                self._actions[-1] = self._pending
            self._steps += 1
            self._pending = None
        self._observed = True
        return self._observation(x, reference)

    #: Alias of :meth:`observe` for controller code that reads as ``obs = builder.step(...)``.
    step = observe

    def commit(self, action: float) -> float:
        """Record the normalized action actually sent this tick; returns the stored float32 value."""
        if not self._observed:
            raise RuntimeError("commit() must follow exactly one observe() on the same tick")
        value = _finite_float("action", action)
        stored = np.float32(min(1.0, max(-1.0, value)))
        self._pending, self._observed = stored, False
        return float(stored)

    @property
    def reward_inputs(self) -> tuple[float, ...]:
        """The normalized reward inputs appended to every observation."""
        return tuple(float(value) for value in self._reward)

    def set_reward_inputs(self, normalized: Sequence[float]) -> None:
        """Replace the normalized reward inputs (each in [-1, 1]); the next ``observe`` uses them.

        Training holds them constant for an episode, so a change during a run is
        a step the policy never saw; it is allowed, as a live tuning knob.
        """
        if isinstance(normalized, (str, bytes)) or not isinstance(normalized, Sequence):
            raise ValueError("reward inputs must be a sequence of normalized values")
        values = [_finite_float("reward input", value) for value in normalized]
        if len(values) != self._reward.size:
            raise ValueError(f"This policy observes {self._reward.size} reward input(s), got {len(values)}")
        if any(abs(value) > 1.0 + 1e-6 for value in values):
            raise ValueError("Normalized reward inputs must lie in [-1, 1]")
        self._reward = np.asarray(values, dtype=np.float32)

    def _observation(self, x: float, reference: float | None) -> np.ndarray:
        indices = (self._offsets + self._cursor + 1) % self._raw
        parts = [self._frames[indices].reshape(-1)]
        if self.layout.recent_action_steps:
            parts.append(self._actions)
        if self.layout.include_time:
            parts.append(np.array([np.float32(self._steps) / np.float32(self.layout.max_steps)], dtype=np.float32))
        if self.layout.tracking:
            ref = np.float32(reference)
            parts.append(np.array([ref / self._limit, (np.float32(x) - ref) / self._limit], dtype=np.float32))
        if self._reward.size:
            parts.append(self._reward)
        return np.concatenate(parts).astype(np.float32, copy=False)


class NumpyPolicy:
    """Deterministic NumPy forward pass of an exported actor (Linear/ReLU MLP + tanh)."""

    def __init__(self, architecture: str, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray]):
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported actor architecture {architecture!r}; expected one of {', '.join(ARCHITECTURES)}")
        if len(weights) != len(biases) or len(weights) < 2:
            raise ValueError("A policy needs matching weights/biases for at least one hidden and one output layer")
        layers = []
        width = None
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            weight = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
            bias = np.ascontiguousarray(np.asarray(bias, dtype=np.float32))
            if weight.ndim != 2 or bias.shape != (weight.shape[0],):
                raise ValueError(f"Layer {index}: weight must be (out, in) and bias (out,)")
            if width is not None and weight.shape[1] != width:
                raise ValueError(f"Layer {index} expects {weight.shape[1]} inputs but the previous layer gives {width}")
            if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
                raise ValueError(f"Layer {index} contains non-finite parameters")
            layers.append((weight, bias))
            width = weight.shape[0]
        expected = 1 if architecture == TD3_ARCHITECTURE else 2
        if width != expected:
            raise ValueError(f"{architecture} must end in {expected} output(s) for a single actuator, got {width}")
        self.architecture = architecture
        self._layers = tuple(layers)

    @property
    def hidden(self) -> list[int]:
        """Hidden layer widths."""
        return [weight.shape[0] for weight, _ in self._layers[:-1]]

    @property
    def observation_dim(self) -> int:
        """Input width the actor expects."""
        return int(self._layers[0][0].shape[1])

    @property
    def weights(self) -> list[np.ndarray]:
        """Read-only views of the layer weights (out x in)."""
        return [_readonly(weight) for weight, _ in self._layers]

    @property
    def biases(self) -> list[np.ndarray]:
        """Read-only views of the layer biases."""
        return [_readonly(bias) for _, bias in self._layers]

    def forward(self, observation) -> np.ndarray:
        """Raw network output (before tanh): ``[loc, raw_scale]`` for SAC, ``[pre_tanh]`` for TD3."""
        hidden = np.asarray(observation, dtype=np.float32)
        if hidden.shape != (self.observation_dim,):
            raise ValueError(f"Observation must have shape ({self.observation_dim},), got {hidden.shape}")
        if not np.isfinite(hidden).all():
            raise ValueError("Observation contains non-finite values")
        last = len(self._layers) - 1
        for index, (weight, bias) in enumerate(self._layers):
            hidden = weight @ hidden + bias
            if index < last:
                hidden = np.maximum(hidden, np.float32(0.0))
        return hidden

    def act(self, observation) -> float:
        """Deterministic normalized action in [-1, 1] (command volts / voltage_limit)."""
        squashed = np.tanh(self.forward(observation)[0])
        if self.architecture != TD3_ARCHITECTURE:
            squashed = np.clip(squashed, -SAFE_TANH_LIMIT, SAFE_TANH_LIMIT)
        return float(squashed)


def _readonly(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


def weights_digest(weights: Sequence[np.ndarray], biases: Sequence[np.ndarray]) -> str:
    """SHA-256 over the float32 little-endian layer parameters and their shapes."""
    digest = hashlib.sha256()
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        for name, array in ((f"W{index}", weight), (f"b{index}", bias)):
            array = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
            digest.update(f"{name}:{array.shape};".encode("ascii"))
            digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PolicyBundle:
    """A loaded, validated policy bundle."""

    policy: NumpyPolicy
    layout: ObservationLayout
    voltage_limit: float                 # volts for action 1.0 (force_limit / force_per_volt of the trained plant)
    control_dt: float                    # the period the policy was trained at (s)
    reference_range: float | None        # tracking: training references were within +-this (m)
    reference_min_step: float            # tracking: references were drawn at least this far from the cart (m)
    input_delay_samples: int             # plant input delay of the training model (informational)
    metadata: dict = field(default_factory=dict)

    def observation_builder(self) -> ObservationBuilder:
        """A fresh builder for this bundle's layout."""
        return ObservationBuilder(self.layout)

    @property
    def reward_input_ranges(self) -> tuple[tuple[float, float], ...] | None:
        """Trained [low, high] range of each reward input (None if the bundle does not record them)."""
        if not self.layout.reward_inputs:
            return ()
        info = self.metadata.get("reward_inputs") or {}
        ranges = info.get("ranges")
        if not isinstance(ranges, list) or len(ranges) != len(self.layout.reward_inputs):
            return None
        try:
            result = tuple((float(low), float(high)) for low, high in ranges)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(low) and math.isfinite(high) and low <= high for low, high in result):
            return None
        return result

    def default_reward_inputs(self) -> tuple[float, ...]:
        """Raw reward-input values baked in at export (decoded from the normalized layout values)."""
        ranges = self.reward_input_ranges
        if not ranges:
            return ()
        return tuple(low + (value + 1.0) * 0.5 * (high - low)
                     for value, (low, high) in zip(self.layout.reward_inputs, ranges))

    def summary(self) -> dict[str, Any]:
        """Short JSON-ready description for logs and GUIs."""
        return {
            "architecture": self.policy.architecture, "hidden": self.policy.hidden,
            "observation_dim": self.layout.observation_dim, "layout": self.layout.to_dict(),
            "voltage_limit": self.voltage_limit, "control_dt": self.control_dt,
            "reference_range": self.reference_range, "reference_min_step": self.reference_min_step,
            "input_delay_samples": self.input_delay_samples,
            **{key: self.metadata.get(key) for key in ("algorithm", "run_id", "checkpoint_id", "stage_index",
                                                       "created_utc", "weights_sha256", "warnings")
               if key in self.metadata},
        }


def _json_ready(value):
    """Round-trip through JSON so the stored metadata is exactly what a reader sees."""
    def default(item):
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating,)):
            return float(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"{type(item).__name__} is not JSON serializable")
    try:
        return json.loads(json.dumps(value, allow_nan=False, default=default))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Bundle metadata must be finite JSON data: {error}") from error


def _reject_constant(value):
    raise ValueError(f"Non-finite number {value} in the policy bundle metadata")


def save_policy_bundle(path: str | Path, *, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray],
                       architecture: str, layout: ObservationLayout, voltage_limit: float, control_dt: float,
                       reference_range: float | None = None, reference_min_step: float = 0.0,
                       input_delay_samples: int = 0, metadata: Mapping[str, Any] | None = None) -> Path:
    """Validate and write a bundle atomically (temporary sibling + replace); returns the resolved path."""
    from cartpole_rl.research.atomic_io import cleanup_temporary, replace_file, temporary_sibling

    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".npz":
        raise ValueError("A policy bundle path must end in .npz")
    policy = NumpyPolicy(architecture, weights, biases)
    if not isinstance(layout, ObservationLayout):
        raise TypeError("layout must be an ObservationLayout")
    if policy.observation_dim != layout.observation_dim:
        raise ValueError(f"The actor takes {policy.observation_dim} inputs but the layout builds "
                         f"{layout.observation_dim}")
    if layout.tracking and reference_range is None:
        raise ValueError("A tracking policy bundle needs reference_range")
    meta = {
        "bundle_schema": BUNDLE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": architecture,
        "hidden": policy.hidden,
        "layers": len(policy.weights),
        "observation_dim": layout.observation_dim,
        "layout": layout.to_dict(),
        "voltage_limit": _finite_float("voltage_limit", voltage_limit, positive=True),
        "control_dt": _finite_float("control_dt", control_dt, positive=True),
        "reference_range": None if reference_range is None else _finite_float(
            "reference_range", reference_range, positive=True),
        "reference_min_step": _finite_float("reference_min_step", reference_min_step),
        "input_delay_samples": _int_at_least("input_delay_samples", input_delay_samples, 0),
        "weights_sha256": weights_digest(policy.weights, policy.biases),
        "metadata": _json_ready(dict(metadata or {})),
    }
    arrays = {"meta": np.array([json.dumps(meta, allow_nan=False, sort_keys=True)])}
    for index, (weight, bias) in enumerate(zip(policy.weights, policy.biases)):
        arrays[f"W{index}"], arrays[f"b{index}"] = np.asarray(weight), np.asarray(bias)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("xb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            import os
            os.fsync(handle.fileno())
        replace_file(temporary, path)
    finally:
        cleanup_temporary(temporary)
    return path


def load_policy_bundle(path: str | Path) -> PolicyBundle:
    """Load and fully validate a bundle written by ``save_policy_bundle`` (never unpickles)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Policy bundle not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name} is not a readable policy bundle (.npz without pickled objects): {error}") from error
    if "meta" not in arrays or arrays["meta"].shape != (1,) or arrays["meta"].dtype.kind != "U":
        raise ValueError(f"{path.name} has no bundle metadata; export it with hardware_export.py")
    meta = json.loads(str(arrays["meta"][0]), parse_constant=_reject_constant)
    if not isinstance(meta, dict) or meta.get("bundle_schema") != BUNDLE_SCHEMA:
        raise ValueError(f"Unsupported policy bundle schema {meta.get('bundle_schema') if isinstance(meta, dict) else None}"
                         f" (this controller reads schema {BUNDLE_SCHEMA})")
    count = _int_at_least("layers", meta.get("layers"), 2)
    try:
        weights = [arrays[f"W{index}"] for index in range(count)]
        biases = [arrays[f"b{index}"] for index in range(count)]
    except KeyError as error:
        raise ValueError(f"{path.name} is missing layer array {error.args[0]}") from None
    if weights_digest(weights, biases) != meta.get("weights_sha256"):
        raise ValueError(f"{path.name}: weight checksum differs from its metadata (corrupt or edited file)")
    policy = NumpyPolicy(meta.get("architecture"), weights, biases)
    layout = ObservationLayout.from_dict(meta.get("layout"))
    if policy.observation_dim != layout.observation_dim or meta.get("observation_dim") != layout.observation_dim:
        raise ValueError(f"{path.name}: actor input width {policy.observation_dim} differs from the layout "
                         f"({layout.observation_dim})")
    reference_range = meta.get("reference_range")
    if layout.tracking and reference_range is None:
        raise ValueError(f"{path.name}: a tracking policy bundle needs reference_range")
    details = dict(meta.get("metadata") or {})
    details.update(bundle_schema=BUNDLE_SCHEMA, created_utc=meta.get("created_utc"),
                   weights_sha256=meta["weights_sha256"], bundle_path=str(path.resolve()))
    return PolicyBundle(
        policy=policy, layout=layout,
        voltage_limit=_finite_float("voltage_limit", meta.get("voltage_limit"), positive=True),
        control_dt=_finite_float("control_dt", meta.get("control_dt"), positive=True),
        reference_range=None if reference_range is None else _finite_float(
            "reference_range", reference_range, positive=True),
        reference_min_step=_finite_float("reference_min_step", meta.get("reference_min_step")),
        input_delay_samples=_int_at_least("input_delay_samples", meta.get("input_delay_samples"), 0),
        metadata=details)


# --------------------------------------------------------------------------- export
def normalize_reward_inputs(ranges: Sequence[Sequence[float]] | None,
                            values: Sequence[float] | None) -> tuple[float, ...]:
    """Map raw reward-input values into [-1, 1] over their trained ranges (0 for a zero-width range).

    Mirrors ``TorchRLCartPoleEnv.normalized_reward_inputs`` in float32 and its
    range check in ``set_fixed_reward_inputs``.
    """
    ranges = () if ranges is None else tuple((float(low), float(high)) for low, high in ranges)
    if not ranges:
        if values:
            raise ValueError("This policy has no reward inputs (environment.reward_inputs is not configured)")
        return ()
    described = ", ".join(f"input{i + 1} in [{low:g}, {high:g}]" for i, (low, high) in enumerate(ranges))
    if values is None:
        raise ValueError(f"This policy observes {len(ranges)} reward input(s); give a fixed value for each "
                         f"({described}) with --reward-inputs")
    values = [_finite_float(f"reward input {i + 1}", value) for i, value in enumerate(values)]
    if len(values) != len(ranges):
        raise ValueError(f"Give exactly {len(ranges)} reward input value(s) ({described})")
    result = []
    for value, (low, high) in zip(values, ranges):
        if value < low - 1e-9 or value > high + 1e-9:
            raise ValueError(f"Reward input values must stay in their trained ranges ({described})")
        low32, high32, value32 = np.float32(low), np.float32(high), np.float32(value)
        span = high32 - low32
        scaled = np.float32(2.0) * (value32 - low32) / span - np.float32(1.0) if span > 0 else np.float32(0.0)
        result.append(float(scaled))
    return tuple(result)


def layout_from_environment(environment, simulator, *, reward_inputs: Sequence[float] | None = None) -> ObservationLayout:
    """Observation layout of a resolved ``EnvironmentConfig`` on its active ``SimulatorConfig``."""
    steps = environment.episode_seconds / simulator.control_dt
    if not math.isclose(steps, round(steps), abs_tol=1e-7, rel_tol=0):
        raise ValueError("episode_seconds must be a multiple of control_dt")
    return ObservationLayout(
        history_length=int(environment.history_length), history_stride=int(environment.history_stride),
        recent_action_steps=int(environment.recent_action_steps), include_time=bool(environment.include_time),
        max_steps=int(round(steps)), tracking=environment.task == "tracking",
        position_limit=float(simulator.position_limit),
        reward_inputs=normalize_reward_inputs(environment.reward_inputs, reward_inputs))


def actor_layers(actor_spec: Mapping[str, Any], state_dict: Mapping[str, Any]) -> tuple[str, list, list]:
    """Return ``(architecture, weights, biases)`` as float32 arrays from an actor state dict, by explicit key."""
    architecture = actor_spec.get("architecture", "torchrl_tanh_normal_mlp_v1")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported actor architecture {architecture!r}; expected one of {', '.join(ARCHITECTURES)}")
    if int(actor_spec.get("action_dim", 1)) != 1:
        raise ValueError("Only single-actuator actors (action_dim 1) can drive the cart")
    if architecture == "torchrl_tanh_normal_mlp_v2" and actor_spec.get("scale_mode") != "bounded_log_std":
        raise ValueError("Unsupported v2 actor scale mode")
    prefix = "module.0." if architecture == TD3_ARCHITECTURE else "module.0.module.0."
    hidden = [int(size) for size in actor_spec["hidden_sizes"]]
    expected_in = int(actor_spec["observation_dim"])
    outputs = hidden + [1 if architecture == TD3_ARCHITECTURE else 2]
    weights, biases = [], []
    linear_keys = set()
    for index, width in enumerate(outputs):
        names = (f"{prefix}{2 * index}.weight", f"{prefix}{2 * index}.bias")
        missing = [name for name in names if name not in state_dict]
        if missing:
            raise ValueError(f"Actor state dict is missing {', '.join(missing)} for {architecture}")
        weight, bias = (_to_numpy(state_dict[name]) for name in names)
        if weight.shape != (width, expected_in) or bias.shape != (width,):
            raise ValueError(f"Actor layer {index} has shape {weight.shape}, expected {(width, expected_in)}")
        weights.append(weight)
        biases.append(bias)
        linear_keys.update(names)
        expected_in = width
    unexpected = [key for key in state_dict if key not in linear_keys and key.endswith((".weight", ".bias"))]
    if unexpected:
        raise ValueError(f"Actor has parameters this exporter does not understand: {', '.join(unexpected)}")
    return architecture, weights, biases


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().to("cpu").float().numpy()
    return np.ascontiguousarray(np.asarray(value, dtype=np.float32))


_SNAPSHOT_KEYS = ("checkpoint_id", "run_id", "algorithm", "stage_index", "transitions", "gradient_updates",
                  "friction_scale", "config_hash", "reward_hash", "active_dynamics", "checkpoint_path",
                  "created_at", "created_utc", "sha256")


def export_actor_payload(payload: Mapping[str, Any], info: Mapping[str, Any], config, output: str | Path, *,
                         reward_inputs: Sequence[float] | None = None, source: str | None = None) -> Path:
    """Export ``(payload, info, config)`` as returned by ``load_actor_payload`` to a bundle.

    ``payload`` needs ``actor_spec`` and ``actor_state_dict``; ``info`` is the
    snapshot metadata (at least ``stage_index`` for scheduled runs). Layout comes
    from ``environment_settings(config, snapshot_metadata=info)`` and the plant
    limits from ``active_environment`` -- never from a run's ``deploy/`` block,
    which is built from the base environment and can disagree with the stage.
    """
    from cartpole_rl.research.environment_factory import active_environment, environment_settings

    spec = payload["actor_spec"]
    architecture, weights, biases = actor_layers(spec, payload["actor_state_dict"])
    environment = environment_settings(config, snapshot_metadata=info)
    simulator, extras = active_environment(config, snapshot_metadata=info)
    if reward_inputs is None and environment.reward_inputs:
        # Default: the middle of each trained range. The hardware controller can retune them live.
        reward_inputs = [0.5 * (float(low) + float(high)) for low, high in environment.reward_inputs]
    layout = layout_from_environment(environment, simulator, reward_inputs=reward_inputs)
    if layout.observation_dim != int(spec["observation_dim"]):
        raise ValueError(f"The actor takes {spec['observation_dim']} inputs but its stage environment builds "
                         f"{layout.observation_dim}; this snapshot does not match its configuration")
    randomized = dict(extras.get("parameter_randomization") or {})
    warnings = [message for name, message in _UNOBSERVED_RANDOMIZATION.items() if name in randomized]
    if simulator.input_delay_range is not None:
        warnings.append(_UNOBSERVED_RANDOMIZATION["input_delay_samples"])
    tracking = layout.tracking
    metadata = {
        "source": None if source is None else str(source),
        **{key: info[key] for key in _SNAPSHOT_KEYS if key in info},
        "algorithm": info.get("algorithm", getattr(config, "algorithm", None)),
        "actor_spec": dict(spec),
        "environment": {
            "task": environment.task, "episode_seconds": environment.episode_seconds,
            "operating_clearance": environment.operating_clearance,
            **({"reference_end_on_reach": environment.reference_end_on_reach,
                "reference_start_range": environment.reference_start_range,
                "reference_position_tolerance": environment.reference_position_tolerance,
                "reference_velocity_tolerance": environment.reference_velocity_tolerance,
                "reference_angle_tolerance_deg": environment.reference_angle_tolerance_deg,
                "reference_angular_velocity_tolerance": environment.reference_angular_velocity_tolerance,
                "reference_hold_seconds": environment.reference_hold_seconds} if tracking else {}),
        },
        "reward_inputs": None if environment.reward_inputs is None else {
            "ranges": [list(pair) for pair in environment.reward_inputs],
            "values": None if reward_inputs is None else [float(value) for value in reward_inputs],
            "normalized": list(layout.reward_inputs)},
        "plant": {
            "force_limit": simulator.force_limit, "force_per_volt": simulator.force_per_volt,
            "position_limit": simulator.position_limit, "control_dt": simulator.control_dt,
            "input_delay_samples": simulator.input_delay_samples,
            "input_delay_range": None if simulator.input_delay_range is None else list(simulator.input_delay_range),
            "randomization": randomized,
        },
        "warnings": warnings,
    }
    return save_policy_bundle(
        output, weights=weights, biases=biases, architecture=architecture, layout=layout,
        voltage_limit=simulator.input_voltage_limit, control_dt=simulator.control_dt,
        reference_range=environment.tracking_range(simulator) if tracking else None,
        reference_min_step=environment.reference_min_step if tracking else 0.0,
        input_delay_samples=simulator.input_delay_samples, metadata=metadata)


def export_snapshot(snapshot: str | Path, output: str | Path, *, reward_inputs: Sequence[float] | None = None) -> Path:
    """Export a run directory, snapshot pointer ``.json`` or actor ``.pt`` to a NumPy bundle (needs torch)."""
    from cartpole_rl.research.checkpoints import load_actor_payload

    payload, info, config = load_actor_payload(snapshot, "cpu")
    return export_actor_payload(payload, info, config, output, reward_inputs=reward_inputs,
                                source=str(Path(snapshot).expanduser().resolve()))


__all__ = [
    "ARCHITECTURES", "BUNDLE_SCHEMA", "NumpyPolicy", "ObservationBuilder", "ObservationLayout", "PolicyBundle",
    "SAC_ARCHITECTURES", "SAFE_TANH_LIMIT", "TD3_ARCHITECTURE", "actor_layers", "export_actor_payload",
    "export_snapshot", "layout_from_environment", "load_policy_bundle", "normalize_reward_inputs",
    "save_policy_bundle", "weights_digest",
]
