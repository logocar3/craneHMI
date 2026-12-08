"""Which configuration values a running learner can change, and how such a change is described.

Shared by the live configuration editor (GUI) and the learner, without Qt or Torch.
A change is a mapping from a dotted path to its new value, for example
``{"environment.episode_seconds": 8.0, "sac.learning_rate": 1e-4,
"learning_schedule.stages.0.environment.reference_range": 0.2}``. A removed
optional override (a stage setting that falls back to its default again) has
the value ``REMOVED``.

Live: optimization settings of the run's algorithm, the reward, episode and
success settings (not the observation layout), learning-schedule stage contents
(environment, plant changes, randomization, reward, gate), and the periodic
training settings. Everything else (network, observation layout, plant,
environment count, seed, evaluation worker, protection state, ...) is fixed for
a run; ``live_field_status`` gives the reason.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping

from .algorithm_configs import ALGORITHM_NAMES, optimization_fields

REMOVED = {"$removed": True}

# Fields that change the policy's input or the stored replay layout.
LAYOUT_ENVIRONMENT_FIELDS = frozenset(("history_length", "history_stride", "recent_action_steps",
                                       "reward_history_steps", "include_time", "task", "reward_inputs"))
LIVE_TRAINING_FIELDS = frozenset(("total_transitions", "snapshot_every", "checkpoint_every", "log_every_seconds",
                                  "updates_per_batch", "rollout_steps", "save_replay",
                                  "best_checkpoint_include_replay", "keep_best_training_checkpoints"))
# Provenance or learner-assigned values: never a user change.
IGNORED_PREFIXES = ("simulator_source", "schema_version", "reward.revision", "learning_schedule.defaults.reward.revision")

_LAYOUT = "Changes the policy's input (observation layout); fixed for a run."
LOCKED_SECTIONS = {
    "simulator": "The plant is fixed for a run. Per-stage plant changes and randomization are live in the "
                 "learning schedule.",
    "evaluation": "The evaluation worker reads these when it starts; fixed for a run.",
    "logging": "Logging is set up when the learner starts; fixed for a run.",
    "curriculum": "The friction curriculum keeps progress built from these settings; fixed for a run.",
    "staged_curriculum": "The staged curriculum keeps progress built from these settings; fixed for a run.",
    "multiobjective": "Constraint and objective state is built from these settings; fixed for a run.",
    "state_restarts": "The restart archive is built from these settings; fixed for a run.",
    "policy_protection": "Protected policies, suites and replay are built from these settings; fixed for a run.",
}


def is_ignored(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + ".") for prefix in IGNORED_PREFIXES)


def live_field_status(path: str, algorithm: str) -> str | None:
    """None if ``path`` can change in a running learner, otherwise the reason it cannot."""
    parts = path.split(".")
    head = parts[0]
    if head == "algorithm":
        return "The algorithm is fixed for a run."
    if head in ALGORITHM_NAMES:
        if head != algorithm:
            return f"Not used by this run's algorithm ({algorithm})."
        if len(parts) == 2 and parts[1] in optimization_fields(algorithm):
            return None
        return "Network structure, policy parameterisation and replay layout are fixed for a run."
    if head == "environment":
        return _LAYOUT if len(parts) > 1 and parts[1] in LAYOUT_ENVIRONMENT_FIELDS else None
    if head == "reward":
        return None
    if head == "training":
        if len(parts) == 2 and parts[1] in LIVE_TRAINING_FIELDS:
            return None
        return "Used when the learner starts (environment count, seed, device, warm-up, replay); fixed for a run."
    if head == "learning_schedule":
        if len(parts) < 2:
            return "The schedule type is fixed for a run."
        if parts[1] == "continue_after_complete":
            return None
        if parts[1] == "stages":
            if len(parts) < 4 or not parts[2].isdigit():
                return "The number and order of stages are fixed for a run."
            inner = parts[3:]
        elif parts[1] == "defaults":
            inner = parts[2:]
        else:
            return "The schedule type and adaptive-schedule settings are fixed for a run (use the Schedule box)."
        if inner and inner[0] == "environment" and len(inner) > 1 and inner[1] in LAYOUT_ENVIRONMENT_FIELDS:
            return _LAYOUT
        return None
    if head in LOCKED_SECTIONS:
        return LOCKED_SECTIONS[head]
    return "Not editable while training."


def flatten(values: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted leaves; dictionaries and lists of dictionaries (stages) are expanded."""
    if isinstance(values, Mapping) and values:
        result = {}
        for key, item in values.items():
            result.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return result
    if (isinstance(values, list) and values and prefix.endswith("stages")
            and all(isinstance(item, Mapping) for item in values)):
        result = {}
        for index, item in enumerate(values):
            result.update(flatten(item, f"{prefix}.{index}"))
        return result
    return {prefix: values}


def _same(old, new) -> bool:
    if isinstance(old, bool) or isinstance(new, bool):
        return old is new or old == new and type(old) is type(new)
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return old == new or (math.isfinite(old) and math.isfinite(new)
                              and abs(old - new) <= 1e-12 * max(1.0, abs(old), abs(new)))
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(_same(a, b) for a, b in zip(old, new))
    return old == new


def _stage_count(values: Mapping) -> int | None:
    schedule = values.get("learning_schedule")
    stages = schedule.get("stages") if isinstance(schedule, Mapping) else None
    return len(stages) if isinstance(stages, list) else None


def config_changes(old: Mapping, new: Mapping) -> dict[str, Any]:
    """Changed dotted paths from one serialized configuration to another (``REMOVED`` for dropped keys)."""
    if _stage_count(old) != _stage_count(new):
        return {"learning_schedule.stages": copy.deepcopy(new.get("learning_schedule", {}).get("stages"))}
    before, after = flatten(old), flatten(new)
    changes = {}
    for path in sorted(set(before) | set(after)):
        if is_ignored(path):
            continue
        if path not in after:
            # A whole dictionary may have become empty; its parent then exists as a {} leaf.
            changes[path] = copy.deepcopy(REMOVED)
        elif path not in before or not _same(before[path], after[path]):
            changes[path] = copy.deepcopy(after[path])
    return changes


def locked_changes(changes: Mapping[str, Any], algorithm: str) -> dict[str, str]:
    """The changed paths that a running learner cannot apply, with the reason for each."""
    result = {}
    for path in changes:
        reason = live_field_status(path, algorithm)
        if reason is not None:
            result[path] = reason
    return result


def apply_changes(values: Mapping, changes: Mapping[str, Any]) -> dict:
    """A deep copy of serialized ``values`` with ``changes`` applied."""
    result = copy.deepcopy(dict(values))
    for path, value in changes.items():
        parts = path.split(".")
        node = result
        for index, part in enumerate(parts[:-1]):
            following = parts[index + 1]
            if isinstance(node, list):
                node = node[int(part)]
                continue
            if part not in node or not isinstance(node[part], (dict, list)):
                if value == REMOVED:
                    node = None
                    break
                node[part] = [] if following.isdigit() else {}
            node = node[part]
        if node is None:
            continue
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = copy.deepcopy(value)
        elif value == REMOVED:
            node.pop(last, None)
            _prune_empty(result, parts[:-1])
        else:
            node[last] = copy.deepcopy(value)
    return result


def _prune_empty(root, parts):
    """Drop dictionaries that a removal left empty (a stage without overrides omits the section)."""
    while parts:
        parent = root
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        key = parts[-1]
        if isinstance(parent, dict) and parent.get(key) == {}:
            parent.pop(key)
            parts = parts[:-1]
        else:
            return


def describe_change(path: str, value: Any) -> str:
    return f"{path} removed" if value == REMOVED else f"{path} = {value!r}"
