"""Complete episode archives and deterministic playback, separate from SAC replay.

Nothing in this module runs physics while playing a recording. Each row stores
the resulting sensor/state sample; for row k > 0 its command/reward belongs to
the interval ending at that sample. Row zero is the reset sample with zero
command/reward. This convention keeps delays and terminal samples unambiguous.

NumPy is the only required dependency. Pillow/imageio are imported only for
optional frame/video export. Archives contain no pickled Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping
import uuid

import numpy as np

from .atomic_io import cleanup_temporary, replace_file, temporary_sibling


SCHEMA_VERSION = 1
REQUIRED_ARRAYS = (
    "t", "state", "observation", "history", "action_voltage", "force_applied",
    "friction_force", "reward", "terminated", "truncated",
)
REQUIRED_METADATA = ("simulator_version", "config_hash", "policy_checkpoint_id", "seed", "friction_profile")
FLAG_ARRAYS = {"terminated", "truncated", "sticking", "rail_hit", "clearance_violation", "boundary_violation"}
UNITS = {
    "t": "s", "state": ["m", "m/s", "rad", "rad/s"],
    "observation": ["m", "rad"], "history": "normalized measured-state/action history",
    "action_voltage": "V drive command", "applied_voltage": "V delayed drive command",
    "normalized_action": "normalized drive command [-1, 1]", "force_applied": "N",
    "friction_force": "N signed drag subtracted from the cart force", "reward": "reward",
    "terminated": "bool", "truncated": "bool", "sticking": "bool", "rail_hit": "bool",
    "clearance_violation": "bool", "boundary_violation": "bool", "minimum_clearance": "m from physical rail",
    "friction_scale": "fraction of target", "input_delay_samples": "control samples",
    "reference": "m cart position reference (tracking task)",
    "reward_inputs": "reward input values input1, input2, ... (environment.reward_inputs)",
    "reward_reference": ["m reference used by the step's reward", "1 if the step reached its reference",
                         "1 within reference_position_tolerance", "1 within reference_velocity_tolerance",
                         "1 within reference_angle_tolerance_deg", "1 within reference_angular_velocity_tolerance",
                         "references reached so far in the episode, this step included",
                         "1 the first step in_x held for this reference",
                         "1 the first step in_x and in_v held for this reference",
                         "1 the first step in_x, in_v and in_sway held for this reference",
                         "1 the first step all tolerances held for this reference",
                         "+1 entering / -1 leaving in_x", "+1 entering / -1 leaving in_x and in_v",
                         "+1 entering / -1 leaving in_x, in_v and in_sway",
                         "+1 entering / -1 leaving all tolerances"],
}


def configuration_hash(config: Mapping[str, Any]) -> str:
    """Stable content hash used to identify the experiment configuration."""
    serialized = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validated_arrays(values: Mapping[str, Any]) -> dict[str, np.ndarray]:
    missing = set(REQUIRED_ARRAYS) - set(values)
    if missing:
        raise ValueError(f"Episode is missing arrays: {', '.join(sorted(missing))}")
    arrays = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Episode array names must be simple identifiers")
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise ValueError(f"{name} must contain numeric or boolean values, not Python objects")
        if array.ndim < 1:
            raise ValueError(f"{name} must have a leading sample dimension")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains nonfinite values")
        if name in FLAG_ARRAYS:
            if not np.all((array == 0) | (array == 1)):
                raise ValueError(f"{name} must contain boolean flags")
            array = array.astype(np.bool_, copy=False)
        arrays[name] = np.ascontiguousarray(array).copy()
    count = arrays["t"].shape[0]
    if count == 0 or arrays["t"].shape != (count,):
        raise ValueError("t must be a nonempty one-dimensional time array")
    if arrays["t"][0] < 0 or (count > 1 and not np.all(np.diff(arrays["t"]) > 0)):
        raise ValueError("Recorded sample times must be nonnegative and strictly increasing")
    for name, array in arrays.items():
        if array.shape[0] != count:
            raise ValueError(f"{name} has {array.shape[0]} samples; expected {count}")
    for name, width in (("state", 4), ("observation", 2)):
        if arrays[name].shape != (count, width):
            raise ValueError(f"{name} must have shape (samples, {width})")
    if arrays["history"].ndim != 2 or arrays["history"].shape[1] < 1:
        raise ValueError("history must have shape (samples, observation_features)")
    for name in ("action_voltage", "force_applied", "friction_force", "reward", *FLAG_ARRAYS):
        if name in arrays and arrays[name].shape != (count,):
            raise ValueError(f"{name} must be one-dimensional")
    # A full episode cannot silently contain extra steps after its final flag.
    endings = arrays["terminated"] | arrays["truncated"]
    if endings[:-1].any():
        raise ValueError("An episode archive cannot continue after termination or truncation")
    return arrays


def _json_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    record = json.loads(json.dumps(dict(metadata), allow_nan=False))
    missing = set(REQUIRED_METADATA) - set(record)
    if missing:
        raise ValueError(f"Episode metadata is missing: {', '.join(sorted(missing))}")
    for field in ("simulator_version", "config_hash", "policy_checkpoint_id"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
    if isinstance(record["seed"], bool) or not isinstance(record["seed"], int) or record["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    return record


def save_episode(path: str | Path, arrays: Mapping[str, Any], metadata: Mapping[str, Any], *,
                 overwrite: bool = False) -> Path:
    """Atomically publish a complete NPZ and its checksum-bearing JSON sidecar.

    The JSON is the publication marker. Readers reject a missing sidecar, a
    mismatched checksum, or incompatible shapes and keep their current replay.
    Filenames are immutable by default, avoiding accidental snapshot reuse.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".npz":
        raise ValueError("Episode path must end in .npz")
    sidecar = path.with_suffix(".json")
    if not overwrite and (path.exists() or sidecar.exists()):
        raise FileExistsError(f"Episode already exists: {path}")
    checked = _validated_arrays(arrays)
    record = _json_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    metadata_tmp = temporary_sibling(sidecar)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **checked)
            handle.flush()
            os.fsync(handle.fileno())
        record.update(
            schema_version=SCHEMA_VERSION,
            data_file=path.name,
            data_sha256=hashlib.sha256(temporary.read_bytes()).hexdigest(),
            samples=int(checked["t"].size),
            units={**UNITS, **record.get("units", {})},
            alignment="Row 0 is reset; row k>0 is the resulting sample with the action/reward for its preceding interval.",
            arrays={name: {"shape": list(array.shape), "dtype": str(array.dtype)} for name, array in checked.items()},
        )
        with metadata_tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary, path)
        replace_file(metadata_tmp, sidecar)
    finally:
        cleanup_temporary(temporary)
        cleanup_temporary(metadata_tmp)
    return path


@dataclass(frozen=True)
class EpisodeReplay:
    """Validated, read-only sample arrays; seek never integrates dynamics."""

    path: Path
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]

    @property
    def sample_count(self) -> int:
        return int(self.arrays["t"].size)

    @property
    def duration(self) -> float:
        return float(self.arrays["t"][-1] - self.arrays["t"][0])

    @cached_property
    def cumulative_reward(self) -> np.ndarray:
        """Saved rewards accumulated in float64, including the selected row.

        This is an undiscounted sum of the recorded reward channel, with no
        extra time scaling, entropy term or reevaluation. Every saved value
        contributes, including terminal penalties and any nonzero reset row
        in an older/imported recording. Cache once so seeking is O(1).

        A nonrepresentable cumulative result is explicitly unavailable rather
        than an infinity or a fabricated zero. Computing this optional view
        never changes the source samples or prevents loading a recording.
        """
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.cumsum(self.arrays["reward"], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Recorded cumulative reward exceeds the finite float64 range")
        values.flags.writeable = False
        return values

    @property
    def total_reward(self) -> float:
        """Undiscounted reward of the whole recording, independent of seek."""
        return float(self.cumulative_reward[-1])

    @property
    def reward_per_second(self) -> float | None:
        """Whole-recording return divided by its observed duration, if nonzero."""
        if self.duration == 0:
            return None
        value = self.total_reward / self.duration
        if not math.isfinite(value):
            raise ValueError("Recorded reward per second exceeds the finite float64 range")
        return value

    def index_at(self, time_s: float) -> int:
        if not math.isfinite(float(time_s)):
            raise ValueError("Replay seek time must be finite")
        return int(np.clip(np.searchsorted(self.arrays["t"], time_s, side="right") - 1, 0, self.sample_count - 1))

    def sample(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < self.sample_count:
            raise IndexError("Replay index is outside the recorded episode")
        return {name: value[index] for name, value in self.arrays.items()}

    def export_csv(self, path: str | Path, *, include_history: bool = True) -> Path:
        """Export recorded samples with SI-unit and history column names."""
        path = Path(path).expanduser().resolve()
        columns, names = [], []
        explicit = {
            "t": ["t_s"], "state": ["true_x_m", "true_xdot_m_per_s", "true_phi_rad", "true_phidot_rad_per_s"],
            "observation": ["measured_x_m", "measured_phi_rad"], "action_voltage": ["command_voltage_V"],
            "applied_voltage": ["applied_voltage_V"], "force_applied": ["applied_force_N"],
            "friction_force": ["friction_drag_N"],
        }
        for name, array in self.arrays.items():
            if name == "history" and not include_history:
                continue
            flattened = array.reshape(self.sample_count, -1)
            columns.append(flattened)
            names.extend(explicit.get(name, [name] if flattened.shape[1] == 1 else
                                      [f"{name}_{i:03d}" for i in range(flattened.shape[1])]))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.concatenate(columns, axis=1), delimiter=",", header=",".join(names),
                   comments="", fmt="%.17g")
        return path


def load_episode(path: str | Path) -> EpisodeReplay:
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".npz":
        raise ValueError("Select an episode .npz file")
    with path.with_suffix(".json").open(encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported episode archive schema")
    _json_metadata(record)
    if record.get("data_file") != path.name:
        raise ValueError("Episode metadata does not name its adjacent NPZ")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record.get("data_sha256"):
        raise ValueError("Episode data checksum differs from its metadata; keep the previous replay")
    with np.load(path, allow_pickle=False) as source:
        arrays = _validated_arrays({name: source[name] for name in source.files})
    if record.get("samples") != arrays["t"].size:
        raise ValueError("Episode sample count differs from its metadata")
    expected = record.get("arrays", {})
    for name, array in arrays.items():
        if expected.get(name) != {"shape": list(array.shape), "dtype": str(array.dtype)}:
            raise ValueError(f"Episode array {name} differs from its declared shape/dtype")
        array.flags.writeable = False
    return EpisodeReplay(path, arrays, record)


_REWARD_HISTORY_CHUNK_BYTES = 32 * 1024 * 1024


def _episode_simulator(episode, simulator=None):
    from ..simulators.registry import is_simulator_config, simulator_from_dict
    if simulator is None:
        stored = episode.metadata.get("simulator")
        if not isinstance(stored, Mapping):
            raise ValueError("Recorded episode has no simulator settings; supply them explicitly")
        return simulator_from_dict(stored)
    return simulator if is_simulator_config(simulator) else simulator_from_dict(simulator)


def evaluate_episode_rewards(source, reward, *, simulator=None) -> np.ndarray:
    """Read-only shared reward calculation for previews and derived archives.

    Histories use every measured control sample and issued command. Row zero
    is reset; later rows contain the result and command of the ending interval.
    Missing interior samples are errors for temporal rewards, never guessed.
    """
    from .rewards import RewardFunction, validate_reward
    episode = source if isinstance(source, EpisodeReplay) else load_episode(source)
    simulator = _episode_simulator(episode, simulator)
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    history_steps = function.required_history_steps
    bytes_per_history = history_steps * 4 * np.dtype(np.float64).itemsize
    if bytes_per_history > _REWARD_HISTORY_CHUNK_BYTES:
        raise ValueError("Requested reward history is too large to evaluate a recorded episode; reduce the past-sample lag")
    validate_reward(function, simulator, history_steps=history_steps,
                    maximum_steps=max(1, int(round(episode.duration / simulator.control_dt))))
    return _evaluate_recorded(episode, function, simulator)


def _evaluate_recorded(episode, function, simulator) -> np.ndarray:
    """Evaluate a parsed reward on recorded inputs; row zero (reset) is zero."""
    history_steps = function.required_history_steps
    bytes_per_history = history_steps * 4 * np.dtype(np.float64).itemsize
    samples = episode.arrays
    measured = samples["observation"]
    context = samples.get("reward_context")
    if context is not None:
        context = np.asarray(context)
        if context.shape != (episode.sample_count, 3):
            raise ValueError("Recorded reward_context must have shape (samples, 3)")
    inputs = samples.get("reward_inputs")
    if inputs is not None and (np.asarray(inputs).ndim != 2 or np.asarray(inputs).shape[0] != episode.sample_count):
        raise ValueError("Recorded reward_inputs must have shape (samples, inputs)")
    reference = samples.get("reward_reference")
    # Older tracking recordings have 2, 6, 7 or 11 of the reward_reference columns.
    from .rewards import REFERENCE_WIDTHS
    if reference is not None and np.asarray(reference).shape not in tuple(
            (episode.sample_count, width) for width in REFERENCE_WIDTHS):
        raise ValueError("Recorded reward_reference must have shape (samples, N) with N in "
                         + ", ".join(str(width) for width in REFERENCE_WIDTHS))
    action = samples.get("normalized_action")
    if action is None:
        voltage_limit = simulator.input_voltage_limit if context is None else context[:, 2]
        action = samples["action_voltage"] / voltage_limit
    action = np.asarray(action).reshape(episode.sample_count)
    elapsed = (samples["t"] - samples["t"][0]) / simulator.control_dt
    steps = np.rint(elapsed).astype(np.int64)
    if not np.allclose(elapsed, steps, rtol=0, atol=1e-5):
        raise ValueError("Recorded sample times do not align with the saved control_dt")
    if history_steps:
        if not np.isclose(samples["t"][0], 0., rtol=0, atol=1e-12):
            raise ValueError("History-dependent rewards require a complete episode beginning at the reset sample (t=0)")
        if not np.all(np.diff(steps) == 1):
            raise ValueError("History-dependent rewards require every control sample; this recording has missing samples")
        if context is not None and not np.allclose(context[:, 0], simulator.control_dt, rtol=1e-6, atol=0):
            raise ValueError("History-dependent rewards require recorded reward_context dt to match the control-sample timebase")
    count = episode.sample_count
    chunk_size = count if not history_steps else max(1, _REWARD_HISTORY_CHUNK_BYTES // bytes_per_history)
    values = np.empty(count, dtype=np.float64)
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        history = None
        if history_steps:
            indices = np.arange(start, stop)[:, None] - np.arange(1, history_steps + 1)[None, :]
            previous = np.maximum(indices, 0)
            history = np.empty((stop - start, history_steps, 4), dtype=np.float64)
            history[..., :2] = measured[previous]
            history[..., 2] = np.where(indices > 0, action[previous], 0.)
            history[..., 3] = np.where(indices > 0, samples["action_voltage"][previous], 0.)
        values[start:stop] = function.evaluate_numpy(
            x=measured[start:stop, 0], phi=measured[start:stop, 1], action=action[start:stop],
            terminated=samples["terminated"][start:stop].reshape(-1),
            truncated=samples["truncated"][start:stop].reshape(-1), step=steps[start:stop], simulator=simulator,
            reward_context=None if context is None else context[start:stop], reward_history=history,
            reward_reference=None if reference is None else np.asarray(reference)[start:stop],
            reward_inputs=None if inputs is None else np.asarray(inputs)[start:stop])
    values[0] = 0.0
    return values


@dataclass(frozen=True)
class RewardBreakdown:
    """Per-sample values of each additive reward term of a recording."""
    terms: tuple            # RewardTerm, in expression order
    values: np.ndarray      # (terms, samples), signed contributions
    total: np.ndarray       # recomputed reward (sum of the terms)
    residual: np.ndarray    # recorded reward minus the recomputed reward


def evaluate_episode_reward_terms(source, reward=None, *, simulator=None) -> RewardBreakdown:
    """Contribution of every additive term of a reward at each recorded sample.

    ``reward`` defaults to the recording's own reward definition, so the terms
    explain the saved reward. Uses the same recorded inputs as
    :func:`evaluate_episode_rewards`; the recording is not modified.
    """
    from .reward_terms import split_reward_terms
    from .rewards import RewardConfig, RewardFunction
    episode = source if isinstance(source, EpisodeReplay) else load_episode(source)
    if reward is None:
        stored = episode.metadata.get("reward")
        if not isinstance(stored, Mapping) or not isinstance(stored.get("expression"), str):
            raise ValueError("This recording does not store its reward expression")
        reward = RewardConfig.from_dict(stored)
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    simulator = _episode_simulator(episode, simulator)
    total = evaluate_episode_rewards(episode, function, simulator=simulator)
    terms = tuple(split_reward_terms(function.config))
    values = np.empty((len(terms), episode.sample_count), dtype=np.float64)
    for index, term in enumerate(terms):
        try:
            part = RewardFunction(RewardConfig(expression=term.expression))
            values[index] = term.sign * _evaluate_recorded(episode, part, simulator)
        except ValueError as error:
            raise ValueError(f"Reward term {term.signed_text!r} cannot be evaluated: {error}") from error
    recorded = np.asarray(episode.arrays["reward"], dtype=np.float64).reshape(episode.sample_count)
    return RewardBreakdown(terms, values, total, recorded - total)


def recompute_episode_rewards(source, reward, output, *, simulator=None) -> Path:
    """Save rescored measured data in a new archive, preserving the source."""
    from .rewards import RewardFunction, REWARD_ENGINE_VERSION
    episode = source if isinstance(source, EpisodeReplay) else load_episode(source)
    output = Path(output).expanduser().resolve()
    if output == episode.path.resolve():
        raise ValueError("Recomputed rewards must be saved to a new episode file")
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    config = function.config
    values = evaluate_episode_rewards(episode, function, simulator=simulator)
    samples = episode.arrays
    arrays = dict(samples)
    arrays["reward"] = values.astype(np.float32)
    arrays["reward_revision"] = np.full(episode.sample_count, config.revision, dtype=np.int64)
    original_return = float(np.sum(samples["reward"], dtype=np.float64))
    new_return = float(np.sum(arrays["reward"], dtype=np.float64))
    metadata = dict(episode.metadata)
    metadata.update(
        reward=config.to_dict(), reward_revision=config.revision,
        reward_hash=config.digest, reward_engine_version=REWARD_ENGINE_VERSION,
        reward_recomputed_utc=datetime.now(timezone.utc).isoformat(),
        recorded_return=new_return,
        reward_recomputation={
            "source_path": str(episode.path), "source_data_sha256": episode.metadata["data_sha256"],
            "source_config_hash": episode.metadata["config_hash"],
            "source_reward": episode.metadata.get("reward"),
            "source_return": original_return, "recomputed_return": new_return,
            "method": "Recorded measurements and issued commands; no dynamics or policy rerun",
            "required_past_samples": function.required_history_steps,
            "history_source": "Every measured control sample and issued command; reset pose and zero command before reset",
        },
    )
    metrics = metadata.get("metrics")
    if isinstance(metrics, Mapping):
        metrics = dict(metrics)
        metrics["return"] = new_return
        metrics["reward_revision"] = config.revision
        metadata["metrics"] = metrics
    return save_episode(output, arrays, metadata)


class EpisodeRecorder:
    """Small evaluation-side collector. It is never used by the hot training loop."""

    def __init__(self) -> None:
        self._rows: list[dict[str, np.ndarray]] = []
        self._keys: set[str] | None = None

    def append(self, **sample: Any) -> None:
        if self._keys is None:
            self._keys = set(sample)
        elif set(sample) != self._keys:
            raise ValueError("Every recorded sample must contain the same channels")
        self._rows.append({name: np.asarray(value).copy() for name, value in sample.items()})

    def arrays(self) -> dict[str, np.ndarray]:
        if not self._rows:
            raise ValueError("No episode samples were recorded")
        return {name: np.stack([row[name] for row in self._rows]) for name in self._rows[0]}

    def save(self, path: str | Path, metadata: Mapping[str, Any]) -> Path:
        return save_episode(path, self.arrays(), metadata)


def comparison_conditions(first: EpisodeReplay, second: EpisodeReplay, *, include_reward: bool = True) -> dict[str, bool]:
    """Report controls explicitly rather than silently calling unlike tests fair.

    Set include_reward=False when using the stricter tri-state reward check in
    replay_summary; optional reward metadata is then neither parsed nor assumed.
    The default retains the legacy comparison API and missing-reward convention.
    """
    from .rewards import RewardConfig

    sim_a, sim_b = first.metadata.get("simulator", {}), second.metadata.get("simulator", {})
    # Archives before editable rewards used the one built-in expression. New
    # archives carry their semantic digest so differing scores cannot appear
    # controlled merely because their recorded physics/seed match.
    def reward_digest(episode):
        digest = episode.metadata.get("reward_hash")
        return digest or RewardConfig.from_dict(episode.metadata.get("reward", {})).digest

    def episode_parameter(episode, name):
        recorded = episode.metadata.get("episode_dynamics", {})
        if isinstance(recorded, Mapping) and name in recorded:
            return recorded[name]
        samples = episode.arrays.get(name)
        if samples is not None:
            return float(samples[0]) if bool(np.all(samples == samples[0])) else None
        if name == "friction_scale":
            profile = episode.metadata["friction_profile"]
            return profile.get("fraction_of_target", profile.get("scale")) if isinstance(profile, Mapping) else None
        if name in episode.metadata:
            return episode.metadata[name]
        simulator = episode.metadata.get("simulator", {})
        delay_range = simulator.get("input_delay_range")
        if delay_range:
            # Older randomized archives did not save their actual draw. The
            # same range/seed alone does not prove an equal realized delay.
            return delay_range[0] if delay_range[0] == delay_range[1] else None
        return simulator.get("input_delay_samples")

    def operating_boundary(episode):
        metadata = episode.metadata
        physical_limit = metadata.get("simulator", {}).get("position_limit")
        if physical_limit is None:
            return None
        clearance = metadata.get("operating_clearance", metadata.get("environment", {}).get("operating_clearance", 0.0))
        return physical_limit, clearance, metadata.get("operating_limit", physical_limit - clearance)

    friction_a, friction_b = (episode_parameter(episode, "friction_scale") for episode in (first, second))
    delay_a, delay_b = (episode_parameter(episode, "input_delay_samples") for episode in (first, second))
    same_friction = friction_a is not None and friction_b is not None and friction_a == friction_b
    same_delay = delay_a is not None and delay_b is not None and delay_a == delay_b
    boundary_a, boundary_b = (operating_boundary(episode) for episode in (first, second))
    same_boundary = boundary_a is not None and boundary_a == boundary_b
    def simulator_parameters(episode):
        # New schedules may randomize any numeric plant/sensor parameter. A
        # matching delay and friction draw alone cannot establish equal plants.
        parameters = episode.metadata.get("episode_dynamics", {}).get(
            "simulator_parameters", episode.metadata.get("simulator"))
        if not isinstance(parameters, Mapping) or not parameters:
            return None
        # Actual delays are checked separately, including legacy archives whose
        # simulator metadata only records the configured distribution.
        return {key: value for key, value in parameters.items()
                if key not in {"input_delay_samples", "input_delay_range"}}

    parameters_a, parameters_b = (simulator_parameters(episode) for episode in (first, second))
    same_parameters = parameters_a is not None and parameters_a == parameters_b
    conditions = {
        "same_seed": first.metadata["seed"] == second.metadata["seed"],
        "same_initial_state": bool(np.allclose(first.arrays["state"][0], second.arrays["state"][0], rtol=0, atol=1e-10)),
        "same_time_base": (first.metadata.get("sample_dt", sim_a.get("control_dt")) is not None and
                           first.metadata.get("sample_dt", sim_a.get("control_dt")) == second.metadata.get("sample_dt", sim_b.get("control_dt"))),
        "same_sensor_noise": all(k in sim_a and k in sim_b and sim_a[k] == sim_b[k]
                                 for k in ("x_noise_std", "angle_noise_std", "x_quantum", "angle_bins")),
        "same_friction_profile": same_friction and first.metadata["friction_profile"] == second.metadata["friction_profile"],
        "same_input_delay": same_delay,
        "same_operating_boundary": same_boundary,
        "same_simulator_parameters": same_parameters,
        "same_episode_dynamics": same_friction and same_delay and same_boundary and same_parameters,
    }
    if include_reward:
        conditions["same_reward_function"] = reward_digest(first) == reward_digest(second)
    return conditions


def policy_slice_histories(x: np.ndarray, phi: np.ndarray, *, position_limit: float,
                           history_length: int, recent_action_steps: int,
                           fixed_history: np.ndarray | None = None) -> np.ndarray:
    """Build an explicit measurement-history slice; never invent hidden velocities.

    Without fixed_history each query repeats its measured pose with zero issued
    actions, as at reset. With one, all older history/actions remain fixed and
    only the newest measured x/sin(phi)/cos(phi) is replaced. Neither mode is a
    complete description of a moving, history-dependent policy.
    """
    if not math.isfinite(position_limit) or position_limit <= 0 or history_length < 1 or recent_action_steps < 0:
        raise ValueError("Invalid history layout or position limit")
    x, phi = np.broadcast_arrays(np.asarray(x, dtype=np.float32), np.asarray(phi, dtype=np.float32))
    if not np.isfinite(x).all() or not np.isfinite(phi).all():
        raise ValueError("Slice coordinates must be finite")
    if np.any(np.abs(x) > position_limit + 1e-7):
        raise ValueError("Slice positions must lie inside the configured rails")
    count, width = x.size, history_length * 4 + recent_action_steps
    if fixed_history is None:
        frame = np.stack((x.ravel() / position_limit, np.sin(phi.ravel()), np.cos(phi.ravel()), np.zeros(count)), axis=-1)
        result = np.concatenate((np.tile(frame, (1, history_length)), np.zeros((count, recent_action_steps))), axis=-1)
    else:
        fixed = np.asarray(fixed_history, dtype=np.float32)
        if fixed.shape != (width,) or not np.isfinite(fixed).all():
            raise ValueError("Recorded history differs from this snapshot's observation layout")
        result = np.tile(fixed, (count, 1))
        offset = (history_length - 1) * 4
        result[:, offset:offset + 3] = np.stack((x.ravel() / position_limit, np.sin(phi.ravel()), np.cos(phi.ravel())), axis=-1)
    return result.astype(np.float32, copy=False)


def render_episode_frame(episode: EpisodeReplay, index: int, *, width: int = 960, height: int = 600) -> np.ndarray:
    """Draw a diagnostic video frame from recorded arrays, with no simulator call."""
    from PIL import Image, ImageDraw, ImageFont

    if width < 320 or height < 240:
        raise ValueError("Video frame must be at least 320 x 240")
    sample = episode.sample(index)
    image = Image.new("RGB", (int(width), int(height)), "#111827")
    draw = ImageDraw.Draw(image)
    font_size = max(12, width // 70)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
    sim = episode.metadata.get("simulator", {})
    limit = float(sim.get("position_limit", 0.5))
    left, right, y0 = 50, width - 50, int(height * 0.34)
    x, _, angle, _ = sample["state"]
    cart_x = left + (float(x) + limit) / (2 * limit) * (right - left)
    rod = min(height * .20, width * .18)
    tip = (cart_x + rod * math.sin(float(angle)), y0 - rod * math.cos(float(angle)))
    draw.text((22, 16), f"RECORDED EPISODE  {episode.metadata.get('episode_id', episode.path.stem)}", fill="#e5e7eb", font=font)
    draw.text((22, 38), f"t={float(sample['t']):.3f} s   x={float(x):+.4f} m   phi={math.degrees(float(angle)):+.1f} deg", fill="#66ddd0", font=font)
    draw.line((left, y0 + 15, right, y0 + 15), fill="#718096", width=3)
    for rail in (left, right):
        draw.line((rail, y0 - 9, rail, y0 + 28), fill="#94a3b8", width=5)
    draw.rectangle((cart_x - 20, y0 - 12, cart_x + 20, y0 + 12), fill="#57cdbc")
    draw.line((cart_x, y0, *tip), fill="#7eb6ff", width=5)
    draw.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill="#7eb6ff")
    mode = "STICK" if bool(sample.get("sticking", False)) else "SLIDE / FREE"
    draw.text((22, int(height * .58)), f"command {float(sample['action_voltage']):+.3f} V   applied {float(sample['force_applied']):+.3f} N   drag {float(sample['friction_force']):+.3f} N   {mode}", fill="#e5e7eb", font=font)
    for row, (name, color, title) in enumerate((("action_voltage", "#ffcc78", "Command V"), ("force_applied", "#66ddd0", "Applied N"), ("friction_force", "#a5b4fc", "Friction N"))):
        top = int(height * .64 + row * height * .10)
        bottom = top + int(height * .07)
        series = episode.arrays[name]
        amplitude = max(1e-6, float(np.max(np.abs(series))))
        times = episode.arrays["t"]
        span = max(1e-9, float(times[-1] - times[0]))
        stride = max(1, len(times) // max(1, width - 150))
        points = [(130 + (float(times[k]) - float(times[0])) / span * (width - 155),
                   (top + bottom) / 2 - float(series[k]) / amplitude * (bottom - top) / 2)
                  for k in range(0, len(times), stride)]
        draw.text((22, top), title, fill=color, font=font)
        draw.line((130, (top + bottom) / 2, width - 25, (top + bottom) / 2), fill="#334155")
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        cursor = 130 + (float(sample["t"]) - float(times[0])) / span * (width - 155)
        draw.line((cursor, top - 2, cursor, bottom + 2), fill="#f1f5f9")
    return np.asarray(image)


def export_video(episode: EpisodeReplay, path: str | Path, *, fps: int = 30,
                 speed: float = 1.0, width: int = 960, height: int = 600) -> Path:
    """Export recorded samples through optional imageio/FFmpeg; never resimulate."""
    import imageio.v2 as imageio

    if not 1 <= fps <= 120 or not math.isfinite(speed) or not .25 <= speed <= 4:
        raise ValueError("Use 1..120 fps and playback speed 0.25..4")
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in {".mp4", ".gif"}:
        raise ValueError("Video export supports .mp4 or .gif")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path, path.suffix)
    count = max(1, int(math.ceil(episode.duration / speed * fps)) + 1)
    options = {"fps": fps}
    if path.suffix.lower() == ".mp4":
        options.update(codec="libx264", quality=8, macro_block_size=1)
    else:
        options = {"duration": 1 / fps, "loop": 0}
    try:
        with imageio.get_writer(str(temporary), **options) as writer:
            for frame in range(count):
                time_s = float(episode.arrays["t"][0]) + min(episode.duration, frame * speed / fps)
                writer.append_data(render_episode_frame(episode, episode.index_at(time_s), width=width, height=height))
        replace_file(temporary, path)
    finally:
        cleanup_temporary(temporary)
    return path
