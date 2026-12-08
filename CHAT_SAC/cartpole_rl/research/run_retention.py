"""Disk retention for finished runs: a "saved" flag (with folder rename) and pruning.

A run that finished at least ``FINISHED_RUN_RETENTION_HOURS`` ago and is not
flagged as saved loses its *full learner checkpoints* (``checkpoints/**.pt``
and ``protection/stable/*.pt``: actor, critics, optimizers and the replay
buffer).  Everything needed to inspect the result stays: actor snapshots,
best manifests, metrics, evaluations, logs and deployment files.  A pruned run
can be replayed and compared, but no longer resumed.

Only runs inside the registry root (``runs/``) are ever touched, and never a
run with an active or unverifiable learner.  This module imports neither Torch
nor Qt.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from .atomic_io import write_json_atomic


FINISHED_RUN_RETENTION_HOURS = 6.0
SAVED_MARKER = "SAVED.json"
PRUNED_RECORD = "PRUNED.json"
_ACTIVITY_FILES = ("status.json", "metadata.json", "learner.log", "evaluator.log", "LEARNER_LOCK.json")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,119}")
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


# ----------------------------------------------------------------------
# Saved flag
# ----------------------------------------------------------------------
def saved_info(run_dir):
    """The saved marker of a run, or None when the run is not flagged as saved."""
    value = _read(Path(run_dir) / SAVED_MARKER)
    return value if value.get("kind") == "saved_run" else None


def validate_run_name(name):
    """A portable folder name (Windows and POSIX); returns it stripped."""
    if not isinstance(name, str):
        raise ValueError("The run name must be text")
    name = name.strip()
    if not _NAME.fullmatch(name) or name.endswith((".", " ")):
        raise ValueError("Use 1-120 letters, digits, spaces or . _ - ( ) +, starting with a letter or digit "
                         "and not ending in a dot or space")
    if name.split(".")[0].upper() in _RESERVED:
        raise ValueError(f"'{name}' is a reserved Windows device name")
    return name


def flag_saved(run_dir, note=""):
    """Mark a run as saved (never auto-pruned). Keeps earlier names and the first save time."""
    run = Path(run_dir).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run}")
    previous = saved_info(run) or {}
    names = list(previous.get("previous_names", []))
    record = {"schema_version": 1, "kind": "saved_run", "name": run.name, "note": str(note or ""),
              "saved_utc": previous.get("saved_utc", _utc()), "updated_utc": _utc(),
              "previous_names": names}
    write_json_atomic(run / SAVED_MARKER, record)
    return record


def unflag_saved(run_dir):
    """Remove the saved flag; the run becomes eligible for pruning again."""
    (Path(run_dir).expanduser().resolve() / SAVED_MARKER).unlink(missing_ok=True)


def save_run(registry, run_dir, name, note=""):
    """Flag a run as saved and, when ``name`` differs, rename its folder.

    The rename happens first (it is refused while a learner uses the run), so
    a failure leaves the run exactly as it was. Returns the run's new path.
    """
    run = Path(run_dir).expanduser().resolve()
    name = validate_run_name(name)
    old_name = run.name
    if name != old_name:
        run = registry.rename_run(run, name)
    record = flag_saved(run, note)
    if name != old_name and old_name not in record["previous_names"]:
        record["previous_names"].append(old_name)
        write_json_atomic(run / SAVED_MARKER, record)
    return run


# ----------------------------------------------------------------------
# Pruning
# ----------------------------------------------------------------------
def last_activity(run_dir):
    """Epoch seconds of the run's newest status/metadata/log write (None if unknown)."""
    times = []
    for name in _ACTIVITY_FILES:
        try:
            times.append((Path(run_dir) / name).stat().st_mtime)
        except OSError:
            pass
    return max(times) if times else None


def heavy_files(run_dir):
    """Full learner checkpoint files of a run, with their sidecars: (path, bytes) pairs."""
    run = Path(run_dir)
    found = []
    for folder in (run / "checkpoints", run / "protection" / "stable"):
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.pt"):
            if not path.is_file():
                continue
            found.append(path)
            sidecar = path.with_suffix(".json")
            if sidecar.is_file() and _read(sidecar).get("kind") == "training":
                found.append(sidecar)
    result = []
    for path in found:
        try:
            result.append((path, path.stat().st_size))
        except OSError:
            pass
    return result


def _inside(root, run):
    return run != root and run.is_relative_to(root) and ".research_run_manager" not in run.relative_to(root).parts


def retention_state(row, root, *, now=None, min_age_hours=FINISHED_RUN_RETENTION_HOURS):
    """A short human-readable retention label for a registry row."""
    run = Path(row["run_dir"])
    if row.get("blocks_start") or row.get("active") or row.get("uncertain"):
        return "In use"
    if saved_info(run) is not None:
        return "Saved"
    if not _inside(Path(root).resolve(), run.resolve()):
        return "Outside runs/ (never pruned)"
    if not any(True for _ in heavy_files(run)):
        return "Pruned" if (run / PRUNED_RECORD).is_file() else "No full checkpoints"
    activity = last_activity(run)
    if activity is None:
        return "Unknown age"
    remaining = min_age_hours * 3600 - ((now or time.time()) - activity)
    if remaining <= 0:
        return "Prunable"
    return f"Auto-prune in {remaining / 3600:.1f} h" if remaining >= 3600 else f"Auto-prune in {remaining / 60:.0f} min"


def prunable_runs(registry, *, now=None, min_age_hours=FINISHED_RUN_RETENTION_HOURS, exclude=()):
    """Finished, unsaved runs inside the registry root whose full checkpoints may be removed."""
    root = registry.root.resolve()
    now = time.time() if now is None else now
    excluded = [Path(path).expanduser().resolve() for path in exclude if path]
    result = []
    for row in registry.list_runs():
        run = Path(row["run_dir"]).resolve()
        if not run.is_dir() or not _inside(root, run):
            continue
        if row.get("blocks_start") or row.get("active") or row.get("uncertain"):
            continue
        # A run that a new learner resumes from (or writes to) is never pruned.
        if any(path == run or path.is_relative_to(run) for path in excluded):
            continue
        if saved_info(run) is not None:
            continue
        activity = last_activity(run)
        if activity is None or now - activity < min_age_hours * 3600:
            continue
        files = heavy_files(run)
        if files:
            result.append({"run_dir": str(run), "files": [str(path) for path, _ in files],
                           "bytes": sum(size for _, size in files), "last_activity": activity})
    return result


def prune_run(run_dir, files, *, reason):
    """Delete the given heavy files of one run and record what was removed."""
    run = Path(run_dir).resolve()
    removed, freed = [], 0
    for value in files:
        path = Path(value).resolve()
        if not path.is_relative_to(run):
            continue
        try:
            size = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        removed.append(path.relative_to(run).as_posix())
        freed += size
    if removed:
        record = _read(run / PRUNED_RECORD)
        record.update(schema_version=1, kind="pruned_run", pruned_utc=_utc(), reason=reason,
                      removed=sorted(set(record.get("removed", [])) | set(removed)),
                      bytes_freed=int(record.get("bytes_freed", 0)) + freed)
        write_json_atomic(run / PRUNED_RECORD, record)
    return removed, freed


def prune_finished_runs(registry, *, now=None, min_age_hours=FINISHED_RUN_RETENTION_HOURS, exclude=(),
                        dry_run=False):
    """Prune every eligible run (see ``prunable_runs``). Returns per-run results."""
    reason = f"finished at least {min_age_hours:g} h ago and not flagged as saved"
    results = []
    for item in prunable_runs(registry, now=now, min_age_hours=min_age_hours, exclude=exclude):
        if dry_run:
            results.append({**item, "freed": item["bytes"]})
            continue
        try:
            removed, freed = prune_run(item["run_dir"], item["files"], reason=reason)
            results.append({**item, "files": removed, "freed": freed})
        except OSError as error:
            results.append({**item, "files": [], "freed": 0, "error": f"{type(error).__name__}: {error}"})
    return results


def prune_before_launch(registry, output, resume=None):
    """Best effort at learner start: free space held by old, unsaved runs in the same runs folder.

    Also forgets registry entries of run folders that no longer exist.
    """
    try:
        registry.forget_missing_runs()
    except Exception as error:  # noqa: BLE001 - registry hygiene must never prevent training
        print(f"[run manager] Forgetting deleted runs was skipped: {type(error).__name__}: {error}", flush=True)
    try:
        output = Path(output).expanduser().resolve()
        if not output.is_relative_to(registry.root.resolve()):
            return []  # e.g. tests or runs elsewhere: never touch a runs folder we do not write to
        results = prune_finished_runs(registry, exclude=(output, resume))
    except Exception as error:  # noqa: BLE001 - retention must never prevent training
        print(f"[disk] Pruning finished runs was skipped: {type(error).__name__}: {error}", flush=True)
        return []
    freed = sum(item["freed"] for item in results)
    if freed:
        print(f"[disk] Pruned full learner checkpoints of {sum(bool(item['files']) for item in results)} "
              f"finished, unsaved run(s) older than {FINISHED_RUN_RETENTION_HOURS:g} h: "
              f"{freed / 2**30:.2f} GB freed. Flag a run as saved in Run manager to keep it resumable.",
              flush=True)
    for item in results:
        if item.get("error"):
            print(f"[disk] Could not prune {Path(item['run_dir']).name}: {item['error']}", flush=True)
    return results


__all__ = ["FINISHED_RUN_RETENTION_HOURS", "SAVED_MARKER", "PRUNED_RECORD", "saved_info", "flag_saved",
           "unflag_saved", "save_run", "validate_run_name", "heavy_files", "last_activity",
           "retention_state", "prunable_runs", "prune_run", "prune_finished_runs", "prune_before_launch"]
