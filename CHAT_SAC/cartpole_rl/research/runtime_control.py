"""Versioned, atomic requests between the GUI and a running learner.

The GUI owns request creation; only the learner owns applying a request and
acknowledging it. Requests target both a run and a particular learner process,
so an old GUI or a queued request cannot change a resumed process. No function
in this module imports Torch or loads a policy.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping
import uuid

from .atomic_io import write_text_atomic
from .algorithm_configs import ALGORITHM_NAMES, SAC_RUNTIME_FIELDS, optimization_fields


MAX_COMMAND_BYTES = 65536
OPTIMIZATION_FIELDS = frozenset().union(*(optimization_fields(name) for name in ALGORITHM_NAMES))
_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,96}\Z")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must be a nonempty identifier containing letters, digits, '_' or '-'")
    return value


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _encode(value: Mapping[str, Any]) -> str:
    try:
        result = json.dumps(dict(value), indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError("Runtime commands must contain finite JSON values") from error
    if len(result.encode("utf-8")) > MAX_COMMAND_BYTES:
        raise ValueError(f"Runtime command exceeds {MAX_COMMAND_BYTES} bytes")
    return result


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    write_text_atomic(path, _encode(value))


def _read_bounded(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = handle.read(MAX_COMMAND_BYTES + 1)
    if len(data) > MAX_COMMAND_BYTES:
        raise ValueError(f"Runtime file exceeds {MAX_COMMAND_BYTES} bytes")
    def reject_nonfinite(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    try:
        value = json.loads(data.decode("utf-8"), parse_constant=reject_nonfinite)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Runtime file is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Runtime file must contain a JSON object")
    return value


def validate_runtime_command(command: Mapping[str, Any], *, run_id: str,
                             current_revision: int, session_id: str,
                             algorithm: str | None = None) -> dict[str, Any]:
    """Check routing and payload shape without changing any learner state.

    The runner must also validate *all* optimization and reward values before
    applying either part of a combined request. This function returns a plain
    copy of the command and rejects stale versions with an actionable message.
    """
    if not isinstance(command, Mapping):
        raise ValueError("Runtime command must be an object")
    if command.get("_read_error"):
        raise ValueError(str(command["_read_error"]))
    expected_fields = {"schema_version", "command_id", "run_id", "session_id",
                       "expected_revision", "created_at", "optimization", "reward"}
    # "schedule" and "config" are optional so commands written before them stay valid.
    if set(command) - {"schedule", "config"} != expected_fields or command.get("schema_version") != 1:
        raise ValueError("Unsupported or incomplete runtime command")
    _identifier(command["command_id"], "command_id")
    _identifier(command["run_id"], "run_id")
    _identifier(command["session_id"], "session_id")
    _nonnegative_integer(command["expected_revision"], "expected_revision")
    if command["run_id"] != run_id:
        raise ValueError("This request belongs to a different training run")
    if command["session_id"] != session_id:
        raise ValueError("The learner restarted; refresh its active settings before submitting again")
    if command["expected_revision"] != current_revision:
        raise ValueError(f"Settings changed since this editor was loaded (expected revision "
                         f"{command['expected_revision']}, current revision {current_revision}); "
                         "reload active settings and submit again")
    try:
        created = datetime.fromisoformat(command["created_at"])
    except (TypeError, ValueError) as error:
        raise ValueError("created_at must be an ISO timestamp") from error
    if created.tzinfo is None:
        raise ValueError("created_at must include its timezone")
    optimization, reward = command["optimization"], command["reward"]
    if optimization is not None:
        if not isinstance(optimization, Mapping) or not optimization:
            raise ValueError("optimization must be a nonempty mapping or null")
        allowed = OPTIMIZATION_FIELDS if algorithm is None else optimization_fields(algorithm)
        unknown = set(optimization) - allowed
        if unknown:
            target = "" if algorithm is None else f" for {algorithm.upper()}"
            raise ValueError(f"These settings cannot be changed online{target}: {sorted(unknown)}")
        if "updates_per_batch" in optimization:
            updates = _nonnegative_integer(optimization["updates_per_batch"], "updates_per_batch")
            if updates == 0:
                raise ValueError("updates_per_batch must be at least 1")
    if reward is not None and (not isinstance(reward, Mapping) or not reward):
        raise ValueError("reward must be a nonempty mapping or null")
    schedule = command.get("schedule")
    if schedule is not None:
        if not isinstance(schedule, Mapping) or not schedule or set(schedule) - {"stage", "phase", "ranges"}:
            raise ValueError("schedule must contain stage, phase and/or ranges")
        if optimization is not None or reward is not None:
            raise ValueError("Apply a schedule change on its own, separately from optimization or reward edits")
        for key in ("stage", "phase"):
            if key in schedule:
                _nonnegative_integer(schedule[key], f"schedule {key}")
        ranges = schedule.get("ranges")
        if ranges is not None and (not isinstance(ranges, Mapping) or any(
                not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in ranges.values())):
            raise ValueError("schedule ranges must map parameter names to [lower, upper]")
    config = command.get("config")
    if config is not None:
        # Dotted configuration paths -> new values (see live_config); applied on their own.
        if (not isinstance(config, Mapping) or not config
                or any(not isinstance(path, str) or not path for path in config)):
            raise ValueError("config must map dotted setting paths to new values")
        if optimization is not None or reward is not None or schedule is not None:
            raise ValueError("Apply a configuration change on its own, separately from other edits")
    if optimization is None and reward is None and schedule is None and config is None:
        raise ValueError("The request contains no settings to apply")
    _encode(command)
    return dict(command)


def submit_runtime_command(run_dir: str | Path, *, run_id: str, session_id: str,
                           expected_revision: int, optimization: Mapping[str, Any] | None = None,
                           reward: Mapping[str, Any] | None = None,
                           schedule: Mapping[str, Any] | None = None,
                           config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Atomically enqueue an explicit Apply action; return its receipt identity."""
    command_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "_" + uuid.uuid4().hex
    command = {
        "schema_version": 1, "command_id": command_id, "run_id": run_id,
        "session_id": session_id, "expected_revision": expected_revision,
        "created_at": _utc(),
        "optimization": None if optimization is None else dict(optimization),
        "reward": None if reward is None else dict(reward),
    }
    if schedule is not None:
        command["schedule"] = dict(schedule)
    if config is not None:
        command["config"] = dict(config)
    validate_runtime_command(command, run_id=run_id, current_revision=expected_revision,
                             session_id=session_id)
    _atomic_json(Path(run_dir) / "control" / "commands" / f"{command_id}.json", command)
    return command


def pending_runtime_commands(run_dir: str | Path, *, limit: int = 16) -> list[tuple[Path, dict[str, Any]]]:
    """Read a bounded batch in creation order, skipping acknowledged requests.

    Malformed requests become rejectable entries with ``_read_error`` so they
    do not terminate the learner or block later requests. Temporary files from
    an unfinished atomic write are never considered.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 256:
        raise ValueError("limit must be an integer within 1..256")
    root = Path(run_dir) / "control"
    result = []
    for path in sorted((root / "commands").glob("*.json")):
        if not _IDENTIFIER.fullmatch(path.stem) or (root / "acks" / path.name).exists():
            continue
        try:
            value = _read_bounded(path)
            if value.get("command_id") != path.stem:
                raise ValueError("Request filename and command_id do not match")
        except (OSError, ValueError) as error:
            value = {"command_id": path.stem, "_read_error": str(error)}
        result.append((path, value))
        if len(result) >= limit:
            break
    return result


def read_runtime_ack(run_dir: str | Path, command_id: str) -> dict[str, Any] | None:
    """Return a complete acknowledgement, or None while it is unpublished."""
    _identifier(command_id, "command_id")
    try:
        value = _read_bounded(Path(run_dir) / "control" / "acks" / f"{command_id}.json")
    except (OSError, ValueError):
        return None
    if value.get("schema_version") != 1 or value.get("command_id") != command_id:
        return None
    return value


def acknowledge_runtime_command(run_dir: str | Path, command: Mapping[str, Any], *,
                                status: str, revision: int, transitions: int,
                                gradient_updates: int, applied: Mapping[str, Any] | None = None,
                                error: str | None = None) -> dict[str, Any]:
    """Publish one immutable learner acknowledgement for a request.

    ``applied_at`` is a wall-clock UTC timestamp; counters identify the exact
    rollout boundary. A duplicate acknowledgement returns the existing record.
    """
    command_id = _identifier(command.get("command_id"), "command_id")
    if status not in ("applied", "rejected"):
        raise ValueError("Runtime acknowledgement status must be applied or rejected")
    for name, value in (("revision", revision), ("transitions", transitions),
                        ("gradient_updates", gradient_updates)):
        _nonnegative_integer(value, name)
    existing = read_runtime_ack(run_dir, command_id)
    if existing is not None:
        return existing
    result = {
        "schema_version": 1, "command_id": command_id,
        "run_id": command.get("run_id"), "session_id": command.get("session_id"),
        "status": status, "revision": revision, "transitions": transitions,
        "gradient_updates": gradient_updates, "applied_at": _utc(),
        "applied": None if applied is None else dict(applied), "error": error,
    }
    _atomic_json(Path(run_dir) / "control" / "acks" / f"{command_id}.json", result)
    return result


__all__ = ["SAC_RUNTIME_FIELDS", "OPTIMIZATION_FIELDS", "MAX_COMMAND_BYTES",
           "submit_runtime_command", "pending_runtime_commands", "validate_runtime_command",
           "acknowledge_runtime_command", "read_runtime_ack"]
