"""Every plottable per-sample signal of a recorded episode, labelled and grouped.

Pure NumPy; the signal plot window (``replay_signals_gui``) only draws what
this module lists. Keys are stable across recordings, so a plot selection made
for one episode carries over to the next and matches a comparison recording.
Nothing here modifies the recording or reruns the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ReplaySignal:
    key: str                # stable identifier, e.g. "state.x" or "reward_term.2"
    group: str              # tree group shown in the picker
    label: str              # short name shown in the picker and legends
    unit: str               # "" for dimensionless
    values: np.ndarray      # float64, one value per recorded sample
    step: bool = False      # value belongs to the control interval ending at its sample
    description: str = ""


def phi_degrees(phi: Any, *, hanging_zero: bool) -> np.ndarray:
    """Angle in degrees: 0 = upright (as measured) or 0 = hanging (wrapped to +-180)."""
    phi = np.asarray(phi, dtype=np.float64)
    if hanging_zero:
        phi = np.arctan2(-np.sin(phi), -np.cos(phi))   # the reward's `sway`
    return np.degrees(phi)


FLAG_DESCRIPTIONS = {
    "terminated": "1 at the sample that ended the episode (rail, boundary or reached reference)",
    "truncated": "1 at the sample where the time limit ended the episode",
    "sticking": "1 while static friction holds the cart",
    "rail_hit": "1 when the cart hit the physical rail",
    "clearance_violation": "1 when the cart entered the operating clearance",
    "boundary_violation": "1 when the cart touched the termination boundary",
}

REFERENCE_DESCRIPTIONS = {
    "x_ref": ("m", "reference used by the step's reward"),
    "target_reached": ("", "1 if the step reached its reference"),
    "in_x": ("", "1 within reference_position_tolerance"),
    "in_v": ("", "1 within reference_velocity_tolerance"),
    "in_sway": ("", "1 within reference_angle_tolerance_deg"),
    "in_phi_dot": ("", "1 within reference_angular_velocity_tolerance"),
    "targets_reached": ("", "references reached so far in the episode, this step included"),
}


def _column(array, index=None) -> np.ndarray:
    values = np.asarray(array if index is None else np.asarray(array)[:, index])
    return values.astype(np.float64, copy=False).reshape(values.shape[0])


def history_feature_names(environment: Mapping[str, Any] | None, width: int) -> list[tuple[str, str]] | None:
    """(label, description) for each policy observation column, or None if the layout is unknown.

    Layout (torchrl_env._observation): history_length frames of
    (x/limit, sin phi, cos phi, last action), oldest first and spaced
    history_stride control steps apart; then the recent actions (newest last);
    then the optional episode clock, tracking features and reward inputs.
    """
    if not isinstance(environment, Mapping):
        return None
    try:
        frames = int(environment["history_length"])
        stride = int(environment.get("history_stride", 1))
        actions = int(environment.get("recent_action_steps", 0))
        clock = bool(environment.get("include_time", False))
        tracking = environment.get("task") == "tracking"
        inputs = environment.get("reward_inputs")
        input_count = 0 if inputs is None else len(inputs)
    except (KeyError, TypeError, ValueError):
        return None
    if frames * 4 + actions + int(clock) + 2 * int(tracking) + input_count != width:
        return None
    names = []
    for frame in range(frames):
        lag = (frames - 1 - frame) * stride
        when = "now" if lag == 0 else f"t−{lag}"
        for feature, text in (("x/limit", "measured x divided by the position limit"),
                              ("sin φ", "sine of the measured angle"), ("cos φ", "cosine of the measured angle"),
                              ("action", "previous normalized action")):
            names.append((f"{feature} [{when}]", f"{text}, {lag} control steps before the newest sample"))
    for index in range(actions):
        lag = actions - 1 - index
        names.append((f"recent action [t−{lag}]", f"normalized action issued {lag} steps before the newest one"))
    if clock:
        names.append(("episode clock", "control step divided by the episode length"))
    if tracking:
        names.append(("reference/limit", "reference position divided by the position limit"))
        names.append(("(x − reference)/limit", "tracking error divided by the position limit"))
    for index in range(input_count):
        names.append((f"input{index + 1} (scaled)", f"reward input {index + 1} scaled to [-1, 1] over its range"))
    return names


def replay_signals(episode, *, breakdown=None, hanging_zero: bool = False) -> list[ReplaySignal]:
    """Every recorded per-sample value of ``episode`` plus a few direct derivations.

    ``breakdown`` (a replay.RewardBreakdown) adds one signal per additive reward
    term. Angles are in degrees with the same zero convention as the replay's
    φ plot. Unknown arrays still appear under "Other recorded arrays".
    """
    arrays = episode.arrays
    count = int(arrays["t"].size)
    signals: list[ReplaySignal] = []
    used = {"t"}

    def add(key, group, label, unit, values, *, step=False, description=""):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == count:
            signals.append(ReplaySignal(key, group, label, unit, values, step, description))

    zero = "hanging" if hanging_zero else "upright"
    if "state" in arrays:
        used.add("state")
        state = arrays["state"]
        group = "True state (simulator)"
        add("state.x", group, "x", "m", _column(state, 0), description="True cart position")
        add("state.x_dot", group, "ẋ", "m/s", _column(state, 1), description="True cart velocity")
        add("state.phi", group, "φ", "deg", phi_degrees(_column(state, 2), hanging_zero=hanging_zero),
            description=f"True pole angle, 0 = {zero}")
        add("state.phi_dot", group, "φ̇", "deg/s", np.degrees(_column(state, 3)), description="True pole angular velocity")
    if "observation" in arrays:
        used.add("observation")
        observation = arrays["observation"]
        group = "Measured (sensor)"
        add("observation.x", group, "measured x", "m", _column(observation, 0), description="Measured cart position")
        add("observation.phi", group, "measured φ", "deg",
            phi_degrees(_column(observation, 1), hanging_zero=hanging_zero),
            description=f"Measured pole angle, 0 = {zero}")
        if "state" in arrays:
            add("observation.x_error", group, "x measurement error", "m",
                _column(observation, 0) - _column(arrays["state"], 0), description="Measured minus true cart position")
            error = np.arctan2(np.sin(_column(observation, 1) - _column(arrays["state"], 2)),
                               np.cos(_column(observation, 1) - _column(arrays["state"], 2)))
            add("observation.phi_error", group, "φ measurement error", "deg", np.degrees(error),
                description="Measured minus true pole angle, wrapped to ±180°")

    group = "Drive"
    for name, label, unit, description in (
            ("action_voltage", "command voltage", "V", "Drive command issued by the policy"),
            ("applied_voltage", "applied voltage", "V", "Delayed drive command that reached the motor"),
            ("normalized_action", "normalized action", "", "Policy action in [-1, 1]"),
            ("force_applied", "applied force", "N", "Motor force on the cart"),
            ("friction_force", "friction drag", "N", "Signed drag subtracted from the cart force")):
        if name in arrays:
            used.add(name)
            add(name, group, label, unit, _column(arrays[name]), step=name != "friction_force",
                description=description)

    group = "Reward"
    if "reward" in arrays:
        used.add("reward")
        reward = _column(arrays["reward"])
        add("reward", group, "reward", "", reward, step=True, description="Recorded reward of each control interval")
        with np.errstate(over="ignore", invalid="ignore"):
            add("reward.cumulative", group, "cumulative reward", "", np.cumsum(reward),
                description="Undiscounted sum of the recorded rewards up to each sample")
    if breakdown is not None:
        for index, term in enumerate(breakdown.terms):
            add(f"reward_term.{index}", group, f"term {index + 1}: {term.signed_text}", "", breakdown.values[index],
                step=True, description="Signed contribution of one additive term of the recording's reward")
        add("reward.residual", group, "recorded − recomputed", "", breakdown.residual, step=True,
            description="Recorded reward minus the sum of the recomputed terms")
    if "reward_revision" in arrays:
        used.add("reward_revision")
        add("reward_revision", group, "reward revision", "", _column(arrays["reward_revision"]), step=True)

    group = "Tracking reference"
    if "reference" in arrays:
        used.add("reference")
        add("reference", group, "reference", "m", _column(arrays["reference"]), description="Cart position reference")
    if "reward_reference" in arrays and np.asarray(arrays["reward_reference"]).ndim == 2:
        used.add("reward_reference")
        from .rewards import REFERENCE_COLUMNS
        reference = arrays["reward_reference"]
        for index in range(reference.shape[1]):
            name = REFERENCE_COLUMNS[index] if index < len(REFERENCE_COLUMNS) else f"column {index}"
            unit, description = REFERENCE_DESCRIPTIONS.get(name, ("", "reward tracking input " + name))
            add(f"reward_reference.{name}", group, name, unit, _column(reference, index), step=unit == "",
                description=description)

    if "reward_inputs" in arrays and np.asarray(arrays["reward_inputs"]).ndim == 2:
        used.add("reward_inputs")
        inputs = arrays["reward_inputs"]
        for index in range(inputs.shape[1]):
            add(f"reward_inputs.{index}", "Reward inputs", f"input{index + 1}", "", _column(inputs, index),
                description="Reward input value (environment.reward_inputs)")

    if "reward_context" in arrays and np.asarray(arrays["reward_context"]).shape[1:] == (3,):
        used.add("reward_context")
        for index, (name, unit) in enumerate((("dt", "s"), ("position limit", "m"), ("voltage limit", "V"))):
            add(f"reward_context.{index}", "Reward context", name, unit, _column(arrays["reward_context"], index),
                description="Value the reward saw for " + name)

    group = "Episode dynamics"
    for name, label, unit, description in (
            ("friction_scale", "friction scale", "", "Friction as a fraction of the target coefficients"),
            ("input_delay_samples", "input delay", "samples", "Drive input delay in control samples"),
            ("minimum_clearance", "minimum clearance", "m", "Smallest distance to the physical rail so far"),
            ("range_version", "range version", "", "Adaptive curriculum range version")):
        if name in arrays:
            used.add(name)
            add(name, group, label, unit, _column(arrays[name]), description=description)

    for name, description in FLAG_DESCRIPTIONS.items():
        if name in arrays:
            used.add(name)
            add(f"flag.{name}", "Flags (0/1)", name.replace("_", " "), "", _column(arrays[name]), step=True,
                description=description)

    if "history" in arrays and np.asarray(arrays["history"]).ndim == 2:
        used.add("history")
        history = arrays["history"]
        names = history_feature_names(episode.metadata.get("environment"), history.shape[1])
        for index in range(history.shape[1]):
            label, description = names[index] if names else (f"feature {index}", "")
            add(f"history.{index}", "Policy observation", f"{index:03d} {label}", "", _column(history, index),
                description=(description + ". " if description else "") + "Observation column the actor saw")

    for name, array in arrays.items():
        if name in used:
            continue
        array = np.asarray(array)
        flattened = array.reshape(count, -1)
        for index in range(flattened.shape[1]):
            label = name if flattened.shape[1] == 1 else f"{name}[{index}]"
            add(f"other.{name}.{index}", "Other recorded arrays", label, "", flattened[:, index])
    return signals
