"""Independent Qt research dashboard, recorded replay and policy inspection.

The learner is a detached process with file-based telemetry. Closing this
window never signals it. Recorded episodes are rendered from saved samples,
and policy slices are computed on immutable snapshots in isolated processes.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import html
import json
import re
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Sequence
import uuid

import numpy as np

from ..simulators.registry import simulator_to_dict
from .checkpoint_refs import best_checkpoint_reference
from .algorithm_configs import ALGORITHM_NAMES, algorithm_label, optimization_fields
from .run_manager import RunRegistry, RunConflict
from .training_metrics import (
    METRIC_HISTORY_CAPACITY, append_training_metric_sample, metric_plot_data,
    read_training_metric_history, training_metric_sample,
)
from .replay import (
    EpisodeReplay, comparison_conditions, export_video, load_episode,
    policy_slice_histories,
)
from .replay_summary import reward_comparison_conditions
from .replay_signals import phi_degrees, replay_signals


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LIVE_FIELD_LABELS = {
    "actor_learning_rate": "Actor learning rate", "critic_learning_rate": "Critic / value learning rate",
    "alpha_learning_rate": "Entropy learning rate", "gamma": "Discount gamma",
    "tau": "Target update tau", "max_grad_norm": "Gradient norm limit / none",
    "batch_size": "Minibatch size", "updates_per_batch": "Updates per rollout",
    "policy_update_interval": "Actor update interval", "target_update_interval": "Target update interval",
    "target_entropy": "Target entropy / auto", "gae_lambda": "GAE lambda",
    "clip_epsilon": "Policy ratio clip", "value_clip": "Value clip / none",
    "value_coefficient": "Value loss coefficient", "entropy_coefficient": "Entropy coefficient",
    "target_kl": "Target KL / none", "epochs": "Epochs per fresh rollout",
    "rollout_steps": "PPO rollout steps per environment",
    "exploration_noise": "Exploration noise (normalized)",
    "target_policy_noise": "Target policy noise (normalized)",
    "target_noise_clip": "Target noise clip (normalized)",
    "top_quantiles_to_drop_per_net": "Dropped top quantiles / critic",
    "quantile_huber_kappa": "Quantile Huber kappa",
    "lr_schedule": "LR schedule: constant / plateau", "lr_plateau_factor": "Plateau rate multiplier",
    "lr_plateau_patience": "Plateau patience", "lr_plateau_cooldown": "Plateau cooldown",
    "lr_plateau_min_delta": "Plateau minimum improvement", "lr_min_factor": "Minimum LR fraction",
    "lr_plateau_grace_evaluations": "Plateau grace evaluations",
    "diversity_coefficient": "D3PO diversity weight λ_div", "diversity_scale": "D3PO diversity scale α",
    "preference_noise": "D3PO nearby-preference noise", "preference_concentration": "D3PO preference concentration",
    "advantage_scale": "D3PO advantage scale: advantage / return",
}
LIVE_BOOL_LABELS = {
    "normalize_advantage": "Normalize PPO advantages",
    "lr_schedule_alpha": "Schedule entropy learning rate",
    "lr_restart_on_stage_change": "Restore base rates on a new stage",
}


def new_run_configuration(config, algorithm):
    """Apply a start-only algorithm choice without replacing the user's plant."""
    if algorithm == "sac_lexicographic":
        config = replace(config, environment=replace(config.environment, include_time=True))
    return replace(config, algorithm=algorithm).validate()


def recorded_algorithm(metadata, default="sac"):
    """Read the run's declared algorithm; pre-selection archives are SAC."""
    if not isinstance(metadata, dict):
        return default
    runtime = metadata.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    value = runtime.get("algorithm", metadata.get("algorithm", default))
    return value.lower() if isinstance(value, str) and value.lower() in ALGORITHM_NAMES else default


@dataclass
class DetachedJob:
    process: subprocess.Popen
    log_path: Path
    kind: str

    @property
    def pid(self) -> int:
        return self.process.pid


def launch_detached(arguments: Sequence[str | Path], *, project_root: Path,
                    log_path: Path, kind: str) -> DetachedJob:
    """Launch literal Python arguments with no GUI pipe or shutdown hook.

    Windows uses a detached process group; POSIX uses a new session. Standard
    streams belong to a log file/DEVNULL, so a closed GUI cannot break a pipe
    in the learner. The returned Popen is for status inspection only.
    """
    if isinstance(arguments, (str, bytes)) or not arguments:
        raise ValueError("Use a nonempty argument sequence, never a shell command")
    project_root = Path(project_root).expanduser().resolve()
    log_path = Path(log_path).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = dict(cwd=project_root, stdin=subprocess.DEVNULL,
                                  stderr=subprocess.STDOUT, shell=False, close_fds=True)
    if os.name == "nt":
        # CREATE_NO_WINDOW (not DETACHED_PROCESS): the child gets its own hidden
        # console, so neither it nor any console grandchild (e.g. a venv
        # launcher's real interpreter) pops up a CMD window.
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    with log_path.open("ab", buffering=0) as handle:
        kwargs["stdout"] = handle
        process = subprocess.Popen([sys.executable, "-u", *(os.fspath(arg) for arg in arguments)], **kwargs)
    return DetachedJob(process, log_path, kind)


def read_complete_json(path: str | Path, previous: dict | None = None) -> dict | None:
    """A partial/missing publication never replaces a valid displayed state."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else previous
    except (OSError, UnicodeError, ValueError):
        return previous


def read_log_tail(path: str | Path, offset: int | None, *, maximum_bytes: int = 131072) -> tuple[str, int]:
    """Read a bounded append-only log chunk, handling rotation/truncation."""
    path = Path(path)
    try:
        size = path.stat().st_size
        position = max(0, size - maximum_bytes) if offset is None or offset > size else offset
        omitted = size - position > maximum_bytes
        if omitted:
            position = size - maximum_bytes
        with path.open("rb") as handle:
            handle.seek(position)
            data = handle.read(maximum_bytes)
            next_offset = handle.tell()
        prefix = "[Earlier console text omitted from this view.]\n" if omitted or (offset is None and position > 0) else ""
        return prefix + data.decode("utf-8", errors="replace"), next_offset
    except OSError:
        return "", 0 if offset is None else offset


def recorded_task(episode: Any) -> str:
    """'tracking' or 'swingup' for a recorded episode (older recordings: from their arrays)."""
    metadata = getattr(episode, "metadata", {}) or {}
    environment = metadata.get("environment") if isinstance(metadata.get("environment"), dict) else {}
    task = environment.get("task")
    if task in ("tracking", "swingup"):
        return task
    return "tracking" if "reference" in getattr(episode, "arrays", {}) else "swingup"


def reached_reference(sample: Any) -> bool:
    """True when a recorded tracking sample reached its reference (reward_reference column 1)."""
    reference = sample.get("reward_reference") if isinstance(sample, dict) else None
    if reference is None:
        return False
    values = np.asarray(reference).reshape(-1)
    return values.size > 1 and float(values[1]) > 0.5


def episode_steps(status: Any) -> float | None:
    """Control steps per full episode of the active stage (episode_seconds / control_dt), or None."""
    if not isinstance(status, dict):
        return None
    profile = status.get("active_dynamics")
    profile = profile if isinstance(profile, dict) else {}
    environment = profile.get("environment") if isinstance(profile.get("environment"), dict) else {}
    simulator = profile.get("simulator") if isinstance(profile.get("simulator"), dict) else {}
    seconds = environment.get("episode_seconds")
    dt = simulator.get("control_dt", status.get("control_dt"))
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
           for value in (seconds, dt)):
        return round(seconds / dt)
    return None


def read_metric_history(path: str | Path, *, limit: int = METRIC_HISTORY_CAPACITY) -> list[tuple[float, float, float]]:
    """Compatibility reader for the original critic/actor three-column view."""
    return [(sample.transitions, sample.values["critic_loss"], sample.values["actor_loss"])
            for sample in read_training_metric_history(path, limit=limit)]


def learning_rate_values(status: dict) -> dict[str, float | None]:
    """Extract current optimizer rates, including legacy metrics-only status."""
    schedule = status.get("learning_rate_schedule")
    schedule = schedule if isinstance(schedule, dict) else {}
    rates = schedule.get("current_rates")
    rates = rates if isinstance(rates, dict) else {}
    metrics = status.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    result = {}
    for name in ("actor", "critic", "alpha"):
        value = rates.get(name, rates.get("lr_" + name, metrics.get("lr_" + name)))
        result[name] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
    return result


def learning_rate_summary(status: dict) -> str:
    """Human-readable observer status; never infer a schedule for old runs."""
    rates = learning_rate_values(status)
    visible = ("actor", "critic", "alpha") if "alpha_learning_rate" in optimization_fields(recorded_algorithm(status)) else ("actor", "critic")
    rate_text = " · ".join(f"{name} {rates[name]:.3g}" if rates[name] is not None else f"{name} —"
                           for name in visible)
    schedule = status.get("learning_rate_schedule")
    if not isinstance(schedule, dict):
        return ("Learning rates: " + rate_text + " | Schedule not reported by this run."
                if any(value is not None for value in rates.values())
                else "Learning-rate telemetry is not reported by this run.")
    mode = schedule.get("mode", "unknown")
    details = ["Plateau schedule" if mode == "plateau" else "Constant learning rates" if mode == "constant" else f"Schedule: {mode}"]
    if mode == "plateau":
        stage = schedule.get("stage_index", schedule.get("stage"))
        if isinstance(stage, int):
            details.append(f"stage {stage + 1}")
        labels = (("evaluations", "evaluations"), ("grace_remaining", "grace remaining"),
                  ("num_bad_evals", "bad evaluations"), ("cooldown_remaining", "cooldown"),
                  ("reductions", "total reductions"))
        for key, label in labels:
            if schedule.get(key) is not None:
                details.append(f"{label} {schedule[key]}")
        best = schedule.get("best")
        if isinstance(best, (int, float)) and math.isfinite(best):
            details.append(f"best mean return {best:.5g}")
    return "Learning rates: " + rate_text + "\n" + " · ".join(details)


def active_dynamics_summary(status: dict) -> str:
    """Show the actual episode distributions without inferring missing values."""
    profile = status.get("active_dynamics")
    if not isinstance(profile, dict):
        return "Active delay, friction range and clearance are not reported by this run."
    phases = {"base": "Swing-up without friction or delay", "delay": "Variable delay",
              "friction": "Variable friction", "penalty": "Edge and input penalties"}
    phase = profile.get("phase")
    phase = phase if isinstance(phase, str) else ""
    schedule_mode = profile.get("mode") in {"schedule", "adaptive"}
    prefix = "Adaptive: " if profile.get("mode") == "adaptive" else "Stage: "
    details = [(prefix + str(profile.get("name", "unnamed"))) if schedule_mode
               else "Phase: " + phases.get(phase, str(profile.get("name", phase or "unknown")))]

    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    for field, label, factor, unit in (("delay_range", "delay", 1, "samples"),
                                       ("friction_range", "friction", 100, "% of target")):
        bounds = profile.get(field)
        if isinstance(bounds, (tuple, list)) and len(bounds) == 2 and all(finite(v) for v in bounds):
            low, high = (value * factor for value in bounds)
            span = f"{low:g}" if low == high else f"{low:g}–{high:g}"
            details.append(f"{label} {span} {unit}")
    fraction = profile.get("penalty_fraction")
    if finite(fraction) and not schedule_mode:
        details.append(f"extra penalties {100 * fraction:g}%")
    if schedule_mode:
        simulator = profile.get("simulator")
        if isinstance(simulator, dict):
            force, gain, dt = (simulator.get(key) for key in ("force_limit", "force_per_volt", "control_dt"))
            if finite(force):
                details.append(f"configured force ±{force:g} N")
            if finite(gain): details.append(f"{gain:g} N/V")
            if finite(dt) and dt > 0: details.append(f"{1 / dt:g} Hz")
            x_noise, angle_noise = simulator.get("x_noise_std"), simulator.get("angle_noise_std")
            if finite(x_noise): details.append(f"position noise σ={1000 * x_noise:g} mm")
            if finite(angle_noise): details.append(f"angle noise σ={math.degrees(angle_noise):g}°")
        randomization = profile.get("randomization")
        if isinstance(randomization, dict) and randomization:
            entries = []
            for key, spec in randomization.items():
                if isinstance(spec, dict):
                    entries.append(f"{key}={json.dumps(spec, ensure_ascii=False, separators=(',', ':'))}")
            if entries: details.append("per-episode draws: " + "; ".join(entries))
    clearance, limit = profile.get("operating_clearance"), profile.get("operating_limit")
    if finite(clearance):
        guard = f"clearance ≥{100 * clearance:g} cm"
        if finite(limit):
            guard += f" (|x| ≤{limit:g} m)"
        details.append(guard)
    return " · ".join(details)


def _published_files(directory: Path, suffix: str, *, recursive: bool = False) -> list[tuple[int, str, Path]]:
    """(mtime_ns, name, path) of visible ``*suffix`` files that have a ``.json`` sibling.

    One directory listing per folder: the viewer polls this every second, and
    per-file stat calls grow slow on Windows as a long run fills its folders.
    """
    found = []
    pending = [str(directory)]
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            continue
        files = {entry.name for entry in entries if entry.is_file()}
        for entry in entries:
            name = entry.name
            if recursive and entry.is_dir(follow_symlinks=False):
                pending.append(entry.path)
            elif (name.endswith(suffix) and not name.startswith(".") and name in files
                  and name[:-len(suffix)] + ".json" in files):
                try:
                    found.append((entry.stat().st_mtime_ns, name, Path(entry.path)))
                except OSError:
                    continue  # removed after the listing
    return found


def available_snapshots(run: Path) -> list[Path]:
    return [path for *_, path in sorted(_published_files(Path(run) / "snapshots", ".pt"))]


def latest_published_snapshot(run: Path) -> Path:
    """Resolve only fully published immutable snapshots, including pointer races."""
    choices = available_snapshots(Path(run))
    pointer = read_complete_json(Path(run) / "snapshots" / "latest.json") or {}
    name = Path(str(pointer.get("checkpoint", ""))).name
    for path in choices:
        if path.name == name:
            return path
    if choices:
        return choices[-1]
    raise ValueError("This run has not published a complete policy yet")


def best_feasible_snapshot(run: Path) -> Path:
    """Resolve the accepted feasible actor only; never fall back to latest."""
    directory = Path(run) / "snapshots"
    pointer = read_complete_json(directory / "best_feasible.json") or {}
    name = pointer.get("checkpoint")
    if isinstance(name, str) and name and Path(name).name == name:
        actor = directory / name
        if actor.suffix == ".pt" and actor.is_file() and actor.with_suffix(".json").is_file():
            return actor
    raise ValueError("This run has not published an accepted feasible policy yet. Latest policies can still be unvalidated.")


# Order in which "best policy" pointers are trusted for hardware export:
# independently verified > accepted feasible (multiobjective) > best evaluation score.
BEST_POLICY_ROLES = ("best_verified", "best_feasible", "best")


def best_policy_snapshot(run: Path) -> tuple[Path, str]:
    """Resolve the run's best actor to its immutable .pt file and name the pointer used."""
    directory = Path(run) / "snapshots"
    for role in BEST_POLICY_ROLES:
        pointer = read_complete_json(directory / f"{role}.json") or {}
        name = Path(str(pointer.get("checkpoint", ""))).name
        actor = directory / name
        if name and actor.suffix == ".pt" and actor.is_file() and actor.with_suffix(".json").is_file():
            return actor, role
    raise ValueError("This run has no best policy yet (snapshots/best_verified.json, best_feasible.json or best.json)")


def hardware_export_path(project_root: Path, run: Path, snapshot: Path) -> Path:
    """Default bundle path: hardware_policies/<run>_<actor>.npz (the exact actor, never a moving pointer)."""
    return Path(project_root) / "hardware_policies" / f"{Path(run).name}_{Path(snapshot).stem}.npz"


def unused_run_path(current: Path, *, now: datetime | None = None, suffix: str | None = None) -> Path:
    """A new sibling run keeps the selected configuration and all previous data."""
    current = Path(current).expanduser().resolve()
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    stem = f"research_{stamp}_{suffix or uuid.uuid4().hex[:6]}"
    candidate = current.parent / stem
    count = 1
    while candidate.exists():
        candidate = current.parent / f"{stem}_{count}"
        count += 1
    return candidate


def progress_label(metadata: dict, *, episode=False) -> str:
    """Compact explicit sample counts; wall and simulated time stay distinct."""
    steps = metadata.get("policy_transitions" if episode else "transitions")
    if steps is None and episode:
        steps = metadata.get("snapshot_transitions", metadata.get("transitions"))
    pieces = [f"policy step {int(steps):,}" if episode else f"step {int(steps):,}"] if isinstance(steps, (int, float)) and math.isfinite(steps) else []
    seconds = metadata.get("simulated_seconds_per_env")
    if isinstance(seconds, (int, float)) and math.isfinite(seconds):
        pieces.append(f"{seconds:.2f} s/env")
    profile = metadata.get("active_dynamics")
    adaptive = profile.get("adaptive_range") if isinstance(profile, dict) else None
    if isinstance(adaptive, dict) and isinstance(adaptive.get("range_version"), int):
        pieces.append(f"range v{adaptive['range_version']}")
    created = metadata.get("policy_created_utc" if episode else "created_utc") or metadata.get("created_at") or metadata.get("saved_utc") or metadata.get("recorded_utc")
    if created:
        try:
            when = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
            if when.tzinfo is not None:
                when = when.astimezone(timezone.utc)
            pieces.append(when.strftime("%m-%d %H:%M:%S UTC"))
        except ValueError:
            pieces.append(str(created))
    return " · ".join(pieces)


def available_episodes(run: Path) -> list[Path]:
    found = []
    for folder in ("replays", "inspection", "evaluation"):
        found.extend(_published_files(Path(run) / folder, ".npz", recursive=True))
    return [path for *_, path in sorted(found)]


def snapshot_roles(run: Path) -> dict[str, list[str]]:
    """Read mutable role pointers separately from immutable actor filenames."""
    roles: dict[str, list[str]] = {}
    directory = Path(run) / "snapshots"
    pointers = [directory / f"{role}.json" for role in ("latest", "best", "best_feasible", "qualified", "complete")]
    pointers += sorted(directory.glob("best_stage_*.json")) + sorted(directory.glob("qualified_stage_*.json"))
    for path in pointers:
        role = path.stem.replace("_", " ")
        pointer = read_complete_json(path) or {}
        if isinstance(pointer.get("checkpoint"), str):
            roles.setdefault(Path(pointer["checkpoint"]).name, []).append(role)
    return roles


# Categorical slots (dark surface) in fixed order; further terms share one neutral color.
REWARD_TERM_COLORS = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767")
REWARD_OTHER_COLOR = "#8a96a8"


def reward_term_color(index: int) -> str:
    return REWARD_TERM_COLORS[index] if index < len(REWARD_TERM_COLORS) else REWARD_OTHER_COLOR


def reward_terms_legend_html(breakdown, episode, index: int, highlight: int | None = None) -> str:
    """Colour key with each term's contribution at one replay sample.

    Row 0 is the recorded total and row ``k + 1`` is term ``k``; ``highlight``
    lights up the row of the term currently hovered (here or on its bars).
    """
    def number(value):
        return f"{float(value) + 0.0:+.4g}"  # + 0.0 turns -0.0 into 0

    recorded = float(np.asarray(episode.arrays["reward"]).reshape(-1)[index])
    rows = [f"<tr><td></td><td align='right'><b>{number(recorded)}</b></td><td><b>reward at cursor</b></td></tr>"]
    for term_index, (term, values) in enumerate(zip(breakdown.terms, breakdown.values)):
        value, label = number(values[index]), html.escape(term.label)
        if term_index == highlight:
            lit = " bgcolor='#2b3b55'"
            rows.append(f"<tr><td{lit} style='color:{reward_term_color(term_index)}'>&#9632;</td>"
                        f"<td{lit} align='right' style='color:#ffffff'><b>{value}</b></td>"
                        f"<td{lit} style='color:#ffffff'><b>{label}</b></td></tr>")
        else:
            rows.append(f"<tr><td style='color:{reward_term_color(term_index)}'>&#9632;</td>"
                        f"<td align='right'>{value}</td><td style='color:#9fb0c6'>{label}</td></tr>")
    residual = float(breakdown.residual[index])
    if abs(residual) > 1e-4 * max(1., abs(recorded)):
        rows.append(f"<tr><td></td><td align='right'>{number(residual)}</td>"
                    "<td style='color:#9fb0c6'>unexplained (recorded − terms)</td></tr>")
    return "<table cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>"


def friction_label(profile: Any) -> str:
    value = profile.get("fraction_of_target", profile.get("scale")) if isinstance(profile, dict) else profile
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return f"{100 * value:g}% of target"
    return "recorded profile"


def policy_friction_label(metadata: dict) -> str:
    """Explicit schedules report their range, never the legacy scalar sentinel."""
    profile = metadata.get("active_dynamics")
    if isinstance(profile, dict) and profile.get("mode") in {"schedule", "adaptive"}:
        bounds = profile.get("friction_range")
        if (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value >= 0 for value in bounds)
                and bounds[0] <= bounds[1]):
            low, high = (100 * value for value in bounds)
            span = f"{low:g}" if low == high else f"{low:g}–{high:g}"
            return f"{span}% of target"
        return "configured stage friction (range not reported)"
    return friction_label(metadata.get("friction_scale"))


MAX_TEST_FRICTION = 5.0     # friction boxes: fraction of target, above 1 = more friction than target


def stage_friction_midpoint(status: Any) -> float | None:
    """Middle of the current stage's friction range (fraction of target), or None if not reported."""
    if not isinstance(status, dict):
        return None
    profile = status.get("active_dynamics")
    bounds = profile.get("friction_range") if isinstance(profile, dict) else None
    if (isinstance(bounds, (list, tuple)) and len(bounds) == 2
            and all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                    for value in bounds)):
        value = (float(bounds[0]) + float(bounds[1])) / 2
    else:
        value = status.get("friction_scale")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            return None
    return min(MAX_TEST_FRICTION, max(0.0, float(value)))


def compute_policy_slice(snapshot: Path, *, points: int = 51,
                         fixed_history: np.ndarray | None = None,
                         history_metadata: dict | None = None,
                         time_fraction: float = 0.0) -> dict[str, Any]:
    """Evaluate a declared measurement-history slice on CPU, independently."""
    import torch
    from .checkpoints import load_actor_snapshot
    from .inspection_context import inspection_context
    from .algorithms import actor_action

    if not 11 <= points <= 201:
        raise ValueError("Use 11..201 points per axis")
    actor, metadata, config = load_actor_snapshot(snapshot, device="cpu")
    if fixed_history is not None and history_metadata is None:
        raise ValueError("Recorded history requires its replay metadata; choose a matching replay")
    context = inspection_context(config, snapshot_metadata=metadata,
                                 replay_metadata=history_metadata if fixed_history is not None else None)
    environment, simulator = context.environment, context.simulator
    if isinstance(time_fraction, bool) or not isinstance(time_fraction, (int, float)) or not math.isfinite(time_fraction) or not 0 <= time_fraction <= 1:
        raise ValueError("Episode time fraction must be finite and within 0..1")
    fixed = None if fixed_history is None else np.asarray(fixed_history, dtype=np.float32)
    # Reward inputs are the last observation columns (scaled to [-1, 1]); held at the recorded
    # values, or at the middle of their ranges (0) without a recorded history.
    input_count = getattr(environment, "reward_input_count", 0)
    input_columns = None
    if input_count:
        input_columns = np.zeros(input_count, dtype=np.float32)
        if fixed is not None:
            if fixed.shape != (environment.observation_dim,):
                raise ValueError("Recorded history differs from this snapshot's reward-input observation layout")
            input_columns, fixed = fixed[-input_count:].copy(), fixed[:-input_count]
    tracking_reference = None
    if getattr(environment, "task", "swingup") == "tracking":
        # Tracking inputs come next: reference/position_limit, (x - reference)/position_limit.
        tracking_reference = 0.0
        if fixed is not None:
            if fixed.shape != (environment.observation_dim - input_count,):
                raise ValueError("Recorded history differs from this snapshot's tracking observation layout")
            tracking_reference = float(fixed[-2]) * simulator.position_limit
            fixed = fixed[:-2]
    clock = None
    if environment.include_time:
        if fixed is not None:
            saved_environment = history_metadata.get("environment", {})
            expected = environment.observation_dim - (2 if tracking_reference is not None else 0) - input_count
            if not saved_environment.get("include_time", False) or fixed.shape != (expected,):
                raise ValueError("Recorded history differs from this snapshot's clock observation layout")
            clock = float(fixed[-1])
            if not math.isfinite(clock) or not 0 <= clock <= 1:
                raise ValueError("Recorded episode time fraction is invalid")
            fixed = fixed[:-1]
        else:
            clock = float(time_fraction)
    torch.set_num_threads(config.training.torch_threads)
    # Stay inside the contact boundary and query quantized sensor values.
    x_axis = np.linspace(-.95 * simulator.position_limit, .95 * simulator.position_limit, points)
    x_axis = np.rint(x_axis / simulator.x_quantum) * simulator.x_quantum
    phi_axis = np.linspace(-np.pi, np.pi, points, endpoint=False)
    quantum = 2 * np.pi / simulator.angle_bins
    phi_axis = (np.rint(phi_axis / quantum) * quantum + np.pi) % (2 * np.pi) - np.pi
    xx, pp = np.meshgrid(x_axis, phi_axis)
    history = policy_slice_histories(xx, pp, position_limit=simulator.position_limit,
                                    history_length=environment.history_length,
                                    recent_action_steps=environment.recent_action_steps,
                                    fixed_history=fixed)
    if clock is not None:
        history = np.column_stack((history, np.full(history.shape[0], clock, dtype=np.float32)))
    if tracking_reference is not None:
        limit = simulator.position_limit
        history = np.column_stack((history, np.full(history.shape[0], tracking_reference / limit, dtype=np.float32),
                                   ((xx.ravel() - tracking_reference) / limit).astype(np.float32)))
    if input_columns is not None:
        history = np.column_stack((history, np.tile(input_columns, (history.shape[0], 1))))
    if history.shape[1] != environment.observation_dim:
        raise ValueError("Policy slice observation width differs from this actor's configuration")
    with torch.inference_mode():
        actions = actor_action(actor, torch.as_tensor(history, dtype=torch.float32), deterministic=True)
        action_voltage = actions.detach().cpu().numpy().reshape(points, points) * simulator.input_voltage_limit
    return {"x": x_axis, "phi": phi_axis, "action_voltage": action_voltage,
            "voltage_limit": simulator.input_voltage_limit,
            "snapshot": str(snapshot), "metadata": metadata,
            "simulator": simulator_to_dict(simulator), "parameter_source": context.source,
            "time_fraction": clock,
            "context": context.label + " " + (
                "Older measured history and issued actions held fixed; only newest x and phi varied."
                if fixed_history is not None else "Repeated measured pose with zero issued actions, as at reset.") +
                (f" Episode clock held at {100 * clock:g}%" + (" (episode start)." if clock == 0 else
                 " (from the recorded frame)." if fixed_history is not None else " (user-selected time).")
                 if clock is not None else "") +
                (f" Tracking reference held at {tracking_reference:+.3f} m." if tracking_reference is not None else "") +
                ((" Reward inputs held at their recorded values." if fixed_history is not None else
                  " Reward inputs held at the middle of their ranges.") if input_columns is not None else "")}


DENSITIES = ("auto", "compact", "comfortable")
PREFERRED_WINDOW_SIZE = (1320, 920)
# Logical (DPI-scaled) screens at most this tall get the compact layout. This covers
# 1080p panels at 100 % (about 1030 px usable), 125 % (about 816 px) and 150 % (about 680 px).
COMPACT_SCREEN_HEIGHT = 1100


def resolve_density(requested: str | None, available_height: int | None) -> str:
    """'compact' or 'comfortable' from a request ('auto'/None uses PS600_GUI_DENSITY, then the screen height)."""
    requested = (requested or os.environ.get("PS600_GUI_DENSITY") or "auto").strip().lower()
    if requested not in DENSITIES:
        raise ValueError(f"GUI density must be one of {', '.join(DENSITIES)}")
    if requested != "auto":
        return requested
    return "compact" if available_height is not None and available_height <= COMPACT_SCREEN_HEIGHT else "comfortable"


def research_stylesheet(density: str) -> str:
    """Dark research theme; compact density trims padding and margins, never the font size."""
    compact = density == "compact"
    tab = "6px 14px" if compact else "10px 18px"
    group = "margin-top:10px; padding:10px 8px 5px;" if compact else "margin-top:12px; padding:14px 10px 8px;"
    field = "3px" if compact else "5px"
    button = "4px 10px" if compact else "7px 12px"
    header = "3px" if compact else "5px"
    return f"""
        QMainWindow, QWidget {{ background:#0e1624; color:#dbe6f3; font-size:12px; }}
        QLabel#brand {{ font-size:{16 if compact else 24}px; font-weight:700; color:#f3f7ff; }}
        QLabel#muted {{ color:#91a3ba; }}
        QTabWidget::pane {{ border:1px solid #304158; }}
        QTabBar::tab {{ background:#18263a; padding:{tab}; border:1px solid #304158; }}
        QTabBar::tab:selected {{ background:#24443e; color:#76e3cd; }}
        QGroupBox {{ border:1px solid #304158; border-radius:5px; {group} font-weight:600; }}
        QGroupBox::title {{ subcontrol-origin:margin; left:12px; padding:0 5px; }}
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QListWidget, QTreeWidget, QTableWidget {{ background:#152236; border:1px solid #3a4d67; border-radius:3px; padding:{field}; selection-background-color:#315b6c; }}
        QPushButton {{ background:#253c54; border:1px solid #3d5974; border-radius:4px; padding:{button}; }}
        QPushButton:hover {{ background:#31516e; }}
        QPushButton:checked {{ background:#24443e; border-color:#4abfa8; color:#76e3cd; }}
        QPushButton:disabled {{ color:#6d7e91; background:#172536; }}
        QPushButton#primary {{ background:#4abfa8; border-color:#4abfa8; color:#071e22; font-weight:700; }}
        QPushButton#primary:disabled {{ background:#223936; border-color:#324a47; color:#718782; }}
        QHeaderView::section {{ background:#203247; color:#cbd8e7; border:0; padding:{header}; }}
        QSlider::groove:horizontal {{ height:6px; background:#344760; }}
        QSlider::handle:horizontal {{ background:#62d3bd; width:15px; margin:-5px 0; border-radius:5px; }}
        QSplitter::handle:vertical {{ background:#1b2a3f; height:5px; }}
    """


try:
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
    QT_AVAILABLE = True
    QT_IMPORT_ERROR = ""
except ImportError as error:
    QtCore = QtGui = QtWidgets = pg = None
    QT_AVAILABLE = False
    QT_IMPORT_ERROR = str(error)


if QT_AVAILABLE:
    class _DashboardContents(QtWidgets.QWidget):
        def heightForWidth(self, width):
            # A scroll area's resizable widget uses this as its lower bound.
            # The ordinary preferred height includes the plots' generous size
            # hints; using it here would force unnecessary scrolling even when
            # every control and a compact chart fit in the viewport.
            layout = self.layout()
            if layout is not None and layout.hasHeightForWidth():
                return layout.minimumHeightForWidth(width)
            return super().heightForWidth(width)


    # Every tab page scrolls like the dashboard: sized to the viewport, never below its minimum.
    _ScrollPage = _DashboardContents


    class _MinimumHeightPage(QtWidgets.QWidget):
        """A scroll page holding nested tab widgets.

        A stacked layout answers height-for-width with the preferred height of its
        tallest page, hidden ones included, which would make the page scroll on any
        smaller screen. This page asks only for its plain minimum height.
        """
        def heightForWidth(self, width):
            return self.minimumSizeHint().height()


    class _Task(QtCore.QThread):
        result = QtCore.Signal(object)
        failed = QtCore.Signal(str)

        def __init__(self, function: Callable[[], Any], parent=None):
            super().__init__(parent)
            self.function = function

        def run(self):
            try:
                self.result.emit(self.function())
            except Exception as error:
                self.failed.emit(f"{type(error).__name__}: {error}")


    class CartPoleCanvas(QtWidgets.QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setMinimumSize(240, 110)
            self.state = np.array([0., 0., np.pi, 0.])
            self.comparison_state = None
            self.limit = .5
            self.caption = "Open a recorded episode"
            self.reference = None

        def set_sample(self, state, limit, caption, comparison_state=None, reference=None):
            self.state = np.asarray(state, dtype=float)
            self.comparison_state = comparison_state
            self.limit, self.caption = float(limit), str(caption)
            self.reference = None if reference is None else float(reference)
            self.update()

        def paintEvent(self, event):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), QtGui.QColor("#121d2e"))
            width, height = self.width(), self.height()
            left, right, baseline = 42., width - 42., height * .53
            painter.setPen(QtGui.QColor("#b8c6d9"))
            painter.drawText(18, 25, self.caption)
            painter.setPen(QtGui.QPen(QtGui.QColor("#55657e"), 3))
            painter.drawLine(QtCore.QPointF(left, baseline + 14), QtCore.QPointF(right, baseline + 14))
            for rail in (left, right):
                painter.drawLine(QtCore.QPointF(rail, baseline - 8), QtCore.QPointF(rail, baseline + 28))
            rod = min(height * .34, width * .20)
            if self.reference is not None:
                # Tracking task: the cart position reference as a dashed marker on the rail.
                target = left + (self.reference + self.limit) / (2 * self.limit) * (right - left)
                painter.setPen(QtGui.QPen(QtGui.QColor("#f2c14e"), 2, QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QPointF(target, baseline - rod - 10), QtCore.QPointF(target, baseline + 28))
                painter.setBrush(QtGui.QColor("#f2c14e"))
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(target - 7, baseline + 38),
                                                     QtCore.QPointF(target + 7, baseline + 38),
                                                     QtCore.QPointF(target, baseline + 28)]))

            def draw_pose(state, color, opaque):
                cart_x = left + (float(state[0]) + self.limit) / (2 * self.limit) * (right - left)
                angle = float(state[2])
                tip = QtCore.QPointF(cart_x + rod * math.sin(angle), baseline - rod * math.cos(angle))
                painter.setOpacity(opaque)
                painter.setBrush(QtGui.QColor(color))
                painter.setPen(QtGui.QPen(QtGui.QColor(color), 3))
                painter.drawRoundedRect(QtCore.QRectF(cart_x - 18, baseline - 11, 36, 22), 3, 3)
                painter.setPen(QtGui.QPen(QtGui.QColor(color), 5))
                painter.drawLine(QtCore.QPointF(cart_x, baseline), tip)
                painter.drawEllipse(tip, 5, 5)
                painter.setOpacity(1.)

            if self.comparison_state is not None:
                draw_pose(self.comparison_state, "#fb9d80", .48)
            draw_pose(self.state, "#5dd5bf", 1.)
            painter.setPen(QtGui.QColor("#899bb2"))
            reference = ("" if self.reference is None else
                         f"   |   reference {self.reference:+.3f} m (error {self.state[0] - self.reference:+.4f} m)")
            painter.drawText(18, height - 13, f"Rails +/-{self.limit:g} m   |   phi = 0 is upright   |   {self.state[0]:+.4f} m, {math.degrees(self.state[2]):+.1f} deg" + reference)


    class LazyHost(QtWidgets.QWidget):
        """Runs ``factory`` once, when the widget is first shown."""

        def __init__(self, factory, parent=None):
            super().__init__(parent)
            self._factory = factory

        def showEvent(self, event):
            super().showEvent(event)
            factory, self._factory = self._factory, None
            if factory is not None:
                factory()

    class ResearchViewer(QtWidgets.QMainWindow):
        def __init__(self, *, run: str | Path | None = None, episode: str | Path | None = None,
                     project_root: Path = PROJECT_ROOT, run_manager_root: Path | None = None,
                     density: str | None = None):
            super().__init__()
            screen = QtGui.QGuiApplication.primaryScreen()
            self._available = screen.availableGeometry() if screen is not None else None
            self.density = resolve_density(density, None if self._available is None else self._available.height())
            self.compact = self.density == "compact"
            self._pages: dict = {}                     # page widget -> the scroll area shown as its tab
            self.project_root = Path(project_root).resolve()
            self.run_registry = RunRegistry(run_manager_root or self.project_root / "runs")
            self._run_manager_dialog = None
            self._search_setup_dialog = None
            self._manager_runs = []
            # The per-second start guard lists runs on this worker so a large
            # runs folder never stalls the window (see _poll_start_guard).
            self._guard_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="run-manager-poll")
            self._guard_future = None
            self._guard_generation = 0
            self._learner_launches = {}
            self.run = Path(run).expanduser().resolve() if run else None
            self.episode: EpisodeReplay | None = None
            self.comparison: EpisodeReplay | None = None
            self.index, self.playing = 0, False
            self.play_time, self.last_play_tick = 0., time.perf_counter()
            self.last_status: dict = {}
            self._last_lr_signature = None
            self._snapshot_files = []
            self._snapshot_roles = {}
            self._pending_snapshot_choices = None
            self._episode_files = []
            self._pending_replay = None
            self._replay_reward_cumulative = {}
            self._log_offsets: dict[Path, int] = {}
            self._jobs: list[DetachedJob] = []
            self._job_context: dict[int, dict] = {}
            self._view_generation = 0
            self._tasks: set[_Task] = set()
            self._closing = False
            self._plots_closed = False
            self._disposed = False
            self._slice = None
            self._slice_task = None
            # The whole run: beyond METRIC_HISTORY_CAPACITY samples, neighbours are merged (never dropped).
            self._metric_history = []
            self._episode_steps = None
            self._runtime_pending = None
            self._runtime_loaded = False
            self._active_reward = None
            self._draft_objectives = []    # the live draft's vector reward (reward.objectives)
            self._live_algorithm = "sac"
            self._metric_algorithm = None
            self._starting_algorithm = None
            self._manual_episode = None
            self._manual_episode_index = 0
            self._manual_episode_snapshot = None
            self._auto_policy_snapshot = None
            self.manual_sim = None
            self.manual_running = False
            self.manual_time = 0.
            self.manual_accumulator = 0.
            self.manual_last_tick = time.perf_counter()
            self.setWindowTitle("PS600 Research · " + " / ".join(algorithm_label(name) for name in ALGORITHM_NAMES))
            self._build()
            self._fit_to_screen()
            self._load_start_algorithm_from_config()
            self._update_algorithm_lock()
            self.close_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Q"), self)
            self.close_shortcut.activated.connect(self.close)
            self.poll_timer = QtCore.QTimer(self)
            self.poll_timer.timeout.connect(self._poll_run)
            self.poll_timer.start(1000)
            self.play_timer = QtCore.QTimer(self)
            self.play_timer.timeout.connect(self._play_tick)
            self.play_timer.start(16)
            if self.run:
                self.run_edit.setText(str(self.run))
                self._attach_run()
            if episode:
                self.open_episode(Path(episode))
            self._manual_reset()
            self._refresh_start_guard()

        def _build(self):
            pg.setConfigOptions(antialias=True, background="#111b2b", foreground="#c9d5e6")
            self.setStyleSheet(research_stylesheet(self.density))
            body = QtWidgets.QWidget()
            self.setCentralWidget(body)
            layout = QtWidgets.QVBoxLayout(body)
            if self.compact:
                layout.setContentsMargins(6, 4, 6, 2)
                layout.setSpacing(4)
            brand = QtWidgets.QLabel("PS600 / RL RESEARCH")
            brand.setObjectName("brand")
            description = QtWidgets.QLabel("Independent learner · immutable snapshots · recorded replay")
            description.setObjectName("muted")
            self.tabs = QtWidgets.QTabWidget()
            if self.compact:
                # The title shares the tab-bar row instead of taking a row of its own.
                corner = QtWidgets.QWidget()
                header = QtWidgets.QHBoxLayout(corner)
                header.setContentsMargins(8, 0, 4, 2)
                description.setToolTip(description.text())
                description.setText("Independent learner · recorded replay")
                header.addWidget(description)
                header.addSpacing(10)
                header.addWidget(brand)
                self.tabs.setCornerWidget(corner, QtCore.Qt.Corner.TopRightCorner)
            else:
                header = QtWidgets.QHBoxLayout()
                header.addWidget(brand)
                header.addStretch()
                header.addWidget(description)
                layout.addLayout(header)
            layout.addWidget(self.tabs, 1)
            self._build_dashboard()
            self._build_replay()
            self._build_inspector()
            self._build_runtime()
            self._build_manual()
            self._training_controls.ensurePolished()
            self._training_controls.setFixedHeight(self._training_controls.sizeHint().height())
            self._training_controls.parentWidget().layout().invalidate()
            self.statusBar().showMessage("Ready. Closing this window leaves detached training running.")

        def _fit_to_screen(self):
            """Default 1320 x 920, shrunk to the screen's free area; small screens may then maximize (see main)."""
            width, height = PREFERRED_WINDOW_SIZE
            minimum_width, minimum_height = 960, 560
            if self._available is not None:
                # Leave room for the window frame and title bar.
                width = min(width, self._available.width() - 16)
                height = min(height, self._available.height() - 40)
                minimum_width = min(minimum_width, width)
                minimum_height = min(minimum_height, height)
            self.setMinimumSize(minimum_width, minimum_height)
            self.resize(max(width, minimum_width), max(height, minimum_height))

        def fits_preferred_size(self) -> bool:
            """True when the screen has room for the default window size."""
            if self._available is None:
                return True
            width, height = PREFERRED_WINDOW_SIZE
            return self._available.width() >= width + 16 and self._available.height() >= height + 40

        def _add_page(self, page, title):
            """Add a tab whose page scrolls when the window is smaller than the page's minimum size.

            Without this, one dense page sets the minimum height of the whole window,
            which then no longer fits a 1080p screen at 125-150 % scaling.
            """
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self._pages[page] = scroll
            return self.tabs.addTab(scroll, title)

        def _show_page(self, page):
            self.tabs.setCurrentWidget(self._pages.get(page, page))

        def _button(self, text, function, primary=False):
            button = QtWidgets.QPushButton(text)
            # Dense dashboard grids can shrink a styled QPushButton below its
            # padded text height. Keep labels readable after adding selection.
            button.setMinimumHeight(26 if self.compact else 30)
            button.clicked.connect(function)
            if primary:
                button.setObjectName("primary")
            return button

        def _build_dashboard(self):
            tab = _DashboardContents()
            # Diagnostic pages contribute their real minimum heights even
            # while another page is selected. If those minima exceed the
            # available window height, Qt compresses a plain box layout below
            # its fixed control heights and labels can overlap the buttons.
            # Let smaller windows scroll the dashboard instead of violating
            # those minima; larger windows use the available space normally.
            self._dashboard_scroll = QtWidgets.QScrollArea()
            self._dashboard_scroll.setWidgetResizable(True)
            self._dashboard_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            self._dashboard_scroll.setWidget(tab)
            self.tabs.addTab(self._dashboard_scroll, "Training && evaluation")
            outer = QtWidgets.QVBoxLayout(tab)
            outer.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
            self._training_controls = QtWidgets.QWidget()
            top = QtWidgets.QHBoxLayout(self._training_controls)
            top.setContentsMargins(0, 0, 0, 0)
            train = QtWidgets.QGroupBox("Learner")
            train.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Minimum)
            form = QtWidgets.QGridLayout(train)
            self.config_edit = QtWidgets.QLineEdit(str(self.project_root / "configs/research_schedule.yaml"))
            self.config_edit.setToolTip("Default: an explicit YAML sequence for 100 million transitions. Edit / validate schedule previews every effective stage. Older presets remain available through Browse.")
            self.run_edit = QtWidgets.QLineEdit(str(self.project_root / "runs" / datetime.now().strftime("research_%Y%m%d_%H%M%S")))
            self.resume_edit = QtWidgets.QLineEdit()
            self.resume_edit.setToolTip("Resume uses the settings embedded in the full checkpoint, including applied live edits. Device and additional transitions may still be overridden.")
            for row, (title, field, callback) in enumerate((("Configuration", self.config_edit, self._browse_config),
                                                           ("Run directory", self.run_edit, self._browse_run),
                                                           ("Resume checkpoint", self.resume_edit, self._browse_resume))):
                form.addWidget(QtWidgets.QLabel(title), row, 0)
                form.addWidget(field, row, 1, 1, 3)
                form.addWidget(self._button("Browse", callback), row, 4)
            self.device_combo = QtWidgets.QComboBox(); self.device_combo.addItems(["cuda", "cpu", "auto"])
            self.device_combo.setToolTip("Simulator device, and the learner's when Learner is 'same'.")
            self.learner_device_combo = QtWidgets.QComboBox(); self.learner_device_combo.addItems(["same", "cuda", "cpu"])
            self.learner_device_combo.setToolTip(
                "SAC learner device (networks, optimizers, replay). 'same' uses Device. "
                "Device = cpu with Learner = cuda runs the simulator on the CPU and CUDA-graph "
                "updates on the GPU: the fastest setup for ~100-200 environments. SAC and TD3 only; "
                "also applies when resuming.")
            self.algorithm_combo = QtWidgets.QComboBox()
            for name in ALGORITHM_NAMES:
                self.algorithm_combo.addItem(algorithm_label(name), name)
            self.algorithm_combo.setToolTip("Choose before starting a new run. SAC lexicographic adds the known elapsed episode fraction to observations. Attached runs and resumed checkpoints keep their saved algorithm.")
            self.algorithm_combo.setPlaceholderText("Defined by checkpoint")
            self.algorithm_combo.setMinimumContentsLength(4)
            self.algorithm_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.algorithm_combo.currentIndexChanged.connect(self._new_algorithm_selected)
            self.resume_edit.textChanged.connect(self._update_algorithm_lock)
            self.run_edit.editingFinished.connect(self._update_algorithm_lock)
            self.config_edit.editingFinished.connect(self._load_start_algorithm_from_config)
            self.steps_spin = QtWidgets.QSpinBox(); self.steps_spin.setRange(1, 2_000_000_000); self.steps_spin.setValue(100_000_000)
            self.steps_spin.setGroupSeparatorShown(True)
            self.steps_spin.setToolTip("Additional training transitions to collect after starting or resuming.")
            choices = QtWidgets.QHBoxLayout()
            choices.addWidget(QtWidgets.QLabel("Algorithm")); choices.addWidget(self.algorithm_combo, 1)
            choices.addWidget(QtWidgets.QLabel("Device")); choices.addWidget(self.device_combo, 1)
            choices.addWidget(QtWidgets.QLabel("Learner")); choices.addWidget(self.learner_device_combo, 1)
            choices.addWidget(QtWidgets.QLabel("Steps")); choices.addWidget(self.steps_spin, 2)
            form.addLayout(choices, 3, 0, 1, 5)
            self.start_training_button = self._button("Start learner", self._start_training, True)
            form.addWidget(self.start_training_button, 4, 0)
            form.addWidget(self._button("New experiment", self._new_experiment), 4, 1)
            form.addWidget(self._button("Run manager…", self._show_run_manager), 4, 2)
            self.stop_training_button = self._button("Stop attached learner", self._stop_training)
            form.addWidget(self.stop_training_button, 4, 3, 1, 2)
            self.best_checkpoint_button = self._button("Use best checkpoint in new run", self._use_best_checkpoint)
            self.best_checkpoint_button.setToolTip("Select the full checkpoint paired with the latest evaluated best actor and prepare a new sibling run. Start learner launches the branch; the original run keeps running.")
            self.best_checkpoint_button.setEnabled(False)
            form.addWidget(self.best_checkpoint_button, 5, 0, 1, 3)
            self.schedule_editor_button = self._button("Edit / validate schedule…", self._edit_schedule)
            self.schedule_editor_button.setToolTip("Edit a YAML draft, inspect every resolved stage and save a new configuration for the next experiment. A running learner is unaffected.")
            form.addWidget(self.schedule_editor_button, 5, 3, 1, 2)
            note = self.run_manager_note = QtWidgets.QLabel("One learner at a time. Run manager shows active processes and saved runs.")
            # A wrapped label makes Qt's height-for-width calculation compress
            # this dense nested grid below its styled button heights.
            note.setObjectName("muted")
            self.search_setup_button = self._button("Automatic tuning…", self._show_search_setup)
            self.search_setup_button.setToolTip("Preview and run a sequential TPE study with fixed benchmarks, pruning and held-out confirmation. Uses the same single-learner run manager.")
            form.addWidget(self.search_setup_button, 6, 0, 1, 2)
            self.network_editor_button = self._button("Networks and state restarts…", self._edit_networks)
            self.network_editor_button.setToolTip("Choose actor/critic widths and the prioritized restart distribution "
                                                  "for a NEW experiment, preview parameter counts and save a new configuration. "
                                                  "Locked for launched, saved or resumed destinations.")
            form.addWidget(self.network_editor_button, 7, 0, 1, 2)
            self.config_editor_button = self._button("Edit configuration…", self._edit_configuration)
            self.config_editor_button.setToolTip("Edit every setting of the selected configuration with dropdowns, "
                                                 "autocompletion and live validation, then save it as a NEW file for the "
                                                 "next experiment. A running learner is unaffected.")
            form.addWidget(self.config_editor_button, 7, 2, 1, 3)
            note.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            form.addWidget(note, 6, 2, 1, 3)
            top.addWidget(train, 1)
            evaluate = QtWidgets.QGroupBox("Independent tests")
            evaluate.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Minimum)
            ef = QtWidgets.QGridLayout(evaluate)
            self.snapshot_combo = QtWidgets.QComboBox(); self.snapshot_combo.setMinimumContentsLength(24)
            self.snapshot_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            ef.addWidget(QtWidgets.QLabel("Actor snapshot"), 0, 0); ef.addWidget(self.snapshot_combo, 0, 1, 1, 3)
            self.eval_seed = QtWidgets.QSpinBox(); self.eval_seed.setRange(0, 2_000_000_000); self.eval_seed.setValue(2_000_000)
            self.eval_episodes = QtWidgets.QSpinBox(); self.eval_episodes.setRange(1, 10000); self.eval_episodes.setValue(20)
            ef.addWidget(QtWidgets.QLabel("First seed"), 1, 0); ef.addWidget(self.eval_seed, 1, 1)
            ef.addWidget(QtWidgets.QLabel("Episodes"), 1, 2); ef.addWidget(self.eval_episodes, 1, 3)
            self.override_friction = QtWidgets.QCheckBox("Use test friction")
            self.test_friction = QtWidgets.QDoubleSpinBox(); self.test_friction.setRange(0., MAX_TEST_FRICTION); self.test_friction.setDecimals(3); self.test_friction.setSingleStep(.1); self.test_friction.setValue(1.)
            self.test_friction.setEnabled(False)
            self.override_friction.toggled.connect(self.test_friction.setEnabled)
            ef.addWidget(self.override_friction, 2, 0, 1, 2); ef.addWidget(self.test_friction, 2, 2, 1, 2)
            ef.addWidget(self._button("New test (selected policy)", self._evaluate_snapshot, True), 3, 0, 1, 2)
            ef.addWidget(self._button("Compare snapshots", self._compare_snapshots), 3, 2, 1, 2)
            ef.addWidget(self._button("Start TensorBoard", self._start_tensorboard), 4, 0, 1, 2)
            self.follow_snapshot = QtWidgets.QCheckBox("Follow latest snapshot")
            self.follow_snapshot.setChecked(False)
            self.follow_snapshot.toggled.connect(lambda enabled: self.snapshot_combo.setCurrentIndex(self.snapshot_combo.count() - 1) if enabled else None)
            ef.addWidget(self.follow_snapshot, 4, 2, 1, 2)
            self.snapshot_combo.activated.connect(lambda: self.follow_snapshot.setChecked(False))
            self.replay_latest_button = self._button("Replay latest policy", self._replay_latest_policy, True)
            self.replay_latest_button.setToolTip("Replay a frozen copy of the most recent actor. It may not have passed validation yet.")
            ef.addWidget(self.replay_latest_button, 5, 0, 1, 2)
            ef.addWidget(self._button("Refresh policies", self._refresh_policies), 5, 2, 1, 2)
            self.replay_feasible_button = self._button("Replay best feasible", self._replay_best_feasible_policy)
            self.replay_feasible_button.setEnabled(False)
            self.replay_feasible_button.setToolTip("Replay the accepted actor that passed the configured validation requirements. No fallback to an unvalidated latest actor.")
            ef.addWidget(self.replay_feasible_button, 6, 0, 1, 2)
            fitting = self._button("Fit simulator to MAT data…", self._open_fitting_gui)
            fitting.setToolTip("Open the independent parameter/data comparison workbench. Signal mapping requires confirmation; learning is unaffected.")
            ef.addWidget(fitting, 6, 2, 1, 2)
            export_selected = self._button("Export selected for hardware…", lambda: self._export_for_hardware(best=False))
            export_selected.setToolTip("Write the actor chosen in 'Actor snapshot' as a torch-free bundle (.npz) for "
                                       "hardware_gui.py / hardware_controller.py (PoKeys57U rig).")
            ef.addWidget(export_selected, 7, 0, 1, 2)
            export_best = self._button("Export best for hardware…", lambda: self._export_for_hardware(best=True))
            export_best.setToolTip("Export this run's best actor: best verified, else best feasible, else best "
                                   "evaluation score. The file is named after the exact actor it resolved to.")
            ef.addWidget(export_best, 7, 2, 1, 2)
            top.addWidget(evaluate, 1)
            outer.addWidget(self._training_controls)
            if self.compact:
                outer.setContentsMargins(6, 4, 6, 4)
                outer.setSpacing(4)
                for box in (train, evaluate):
                    box.layout().setVerticalSpacing(4)
            summary_row = QtWidgets.QHBoxLayout()
            self.controls_toggle = QtWidgets.QPushButton("Hide controls")
            self.controls_toggle.setCheckable(True)
            self.controls_toggle.setToolTip("Hide the Learner and Independent tests boxes so the graphs get the "
                                            "height. The run keeps going; click again to show them.")
            self.controls_toggle.toggled.connect(self._set_controls_hidden)
            summary_row.addWidget(self.controls_toggle, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            self.run_summary = QtWidgets.QLabel("Attach a run to see learner progress and curriculum gates.")
            self.run_summary.setWordWrap(True)
            self.run_summary.setStyleSheet(f"color:#66ddc6; font-size:{13 if self.compact else 14}px; "
                                           f"padding:{2 if self.compact else 5}px;")
            summary_row.addWidget(self.run_summary, 1)
            outer.addLayout(summary_row)
            self.active_dynamics_label = QtWidgets.QLabel("Phase, episode delay/friction ranges and operating clearance appear here.")
            self.active_dynamics_label.setWordWrap(True); self.active_dynamics_label.setObjectName("muted")
            outer.addWidget(self.active_dynamics_label)
            self.learning_rate_label = QtWidgets.QLabel("Learning-rate telemetry appears when the learner publishes it.")
            self.learning_rate_label.setWordWrap(True); self.learning_rate_label.setObjectName("muted")
            outer.addWidget(self.learning_rate_label)
            mid = QtWidgets.QHBoxLayout()
            self.metrics_table = QtWidgets.QTableWidget(0, 2)
            self.metrics_table.setHorizontalHeaderLabels(["Metric", "Current value"])
            self.metrics_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.metrics_table.verticalHeader().hide()
            self.metrics_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.metrics_table.setMinimumHeight(145); self.metrics_table.setMaximumWidth(390)
            mid.addWidget(self.metrics_table)
            diagnostics = QtWidgets.QWidget()
            diagnostic_layout = QtWidgets.QVBoxLayout(diagnostics)
            diagnostic_layout.setContentsMargins(0, 0, 0, 0)
            self.training_plot_tabs = QtWidgets.QTabWidget()
            diagnostic_layout.addWidget(self.training_plot_tabs, 1)
            reward_entropy = QtWidgets.QWidget()
            reward_entropy_layout = QtWidgets.QVBoxLayout(reward_entropy)
            self.reward_cost_view = QtWidgets.QCheckBox("Show negative episode return as cost")
            self.reward_cost_view.setToolTip("Display −sum(reward) per completed episode. This only changes the graph's sign.")
            reward_entropy_layout.addWidget(self.reward_cost_view)
            reward_entropy_plots = QtWidgets.QHBoxLayout()
            self.return_plot = pg.PlotWidget(title="Accumulated task reward per episode")
            self.return_plot.setLabel("left", "Mean return")
            self.return_curve = self.return_plot.plot(pen=pg.mkPen("#66ddc6", width=2), symbol="o", symbolSize=4)
            # Every log interval: mean reward per step x steps per episode. Long episodes end in
            # bursts, so completed-episode returns can be missing for many intervals.
            self.projected_return_curve = self.return_plot.plot(
                pen=pg.mkPen("#f2c14e", width=1.5, style=QtCore.Qt.PenStyle.DashLine))
            legend = self.return_plot.addLegend(offset=(-10, 10))
            legend.addItem(self.return_curve, "Completed episodes")
            legend.addItem(self.projected_return_curve, "Reward per step × episode length")
            self.entropy_plot = pg.PlotWidget(title="Policy entropy H = −mean log π")
            self.entropy_plot.setLabel("left", "Entropy", units="nat")
            self.entropy_plot.getAxis("left").enableAutoSIPrefix(False)
            self.entropy_curve = self.entropy_plot.plot(pen=pg.mkPen("#d3a8ff", width=2))
            reward_entropy_plots.addWidget(self.return_plot, 1)
            reward_entropy_plots.addWidget(self.entropy_plot, 1)
            reward_entropy_layout.addLayout(reward_entropy_plots, 1)
            self.training_plot_tabs.addTab(reward_entropy, "Reward && entropy")
            self.actor_objective_plot = pg.PlotWidget(title="Actor objective: Q component and entropy component")
            self.actor_objective_plot.setLabel("left", "Actor objective")
            self.actor_objective_plot.addLegend()
            self.actor_curve = self.actor_objective_plot.plot(pen=pg.mkPen("#ffbc72", width=2), name="Total actor loss")
            self.actor_q_curve = self.actor_objective_plot.plot(pen=pg.mkPen("#7caaff", width=2), name="−mean soft Q")
            self.actor_entropy_curve = self.actor_objective_plot.plot(pen=pg.mkPen("#d3a8ff", width=2), name="α mean log π")
            self.training_plot_tabs.addTab(self.actor_objective_plot, "Actor objective")
            self.loss_plot = pg.PlotWidget(title="Critic regression loss")
            self.loss_plot.setLabel("left", "Critic loss")
            self.critic_curve = self.loss_plot.plot(pen=pg.mkPen("#7caaff", width=2))
            self.training_plot_tabs.addTab(self.loss_plot, "Critic loss")
            self.multiobjective_tab = QtWidgets.QWidget()
            multiobjective_layout = QtWidgets.QVBoxLayout(self.multiobjective_tab)
            self.multiobjective_label = QtWidgets.QLabel("Waiting for constrained multi-objective telemetry.")
            self.multiobjective_label.setWordWrap(True)
            multiobjective_layout.addWidget(self.multiobjective_label)
            self.multiobjective_table = QtWidgets.QTableWidget(0, 3)
            self.multiobjective_table.setHorizontalHeaderLabels(["Constraint / objective", "Latest evaluation", "Protected cost limit"])
            self.multiobjective_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.multiobjective_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            self.multiobjective_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            self.multiobjective_table.horizontalHeader().setFixedHeight(26)
            self.multiobjective_table.verticalHeader().setMinimumSectionSize(20)
            self.multiobjective_table.verticalHeader().setDefaultSectionSize(20)
            self.multiobjective_table.verticalHeader().hide()
            self.multiobjective_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            multiobjective_layout.addWidget(self.multiobjective_table, 1)
            self.multiobjective_tab_index = self.training_plot_tabs.addTab(self.multiobjective_tab, "Constraints && objectives")
            self.training_plot_tabs.setTabVisible(self.multiobjective_tab_index, False)
            from .adaptive_gui import AdaptivePanel
            from .hpo_gui import SearchProgressPanel
            self.adaptive_panel = AdaptivePanel()
            self.adaptive_panel.configuration_requested.connect(self._edit_schedule)
            self.adaptive_panel.comparison_requested.connect(self._compare_adaptive_policies)
            self.adaptive_tab_index = self.training_plot_tabs.addTab(self.adaptive_panel, "Adaptive curriculum")
            self.training_plot_tabs.setTabVisible(self.adaptive_tab_index, False)
            self.search_panel = SearchProgressPanel()
            self.search_panel.configuration_selected.connect(self._use_schedule_configuration)
            self.search_tab_index = self.training_plot_tabs.addTab(self.search_panel, "Automatic tuning")
            self.training_plot_tabs.setTabVisible(self.search_tab_index, False)
            from .new_run_gui import RestartDiagnosticsPanel
            self.restart_panel = RestartDiagnosticsPanel()
            self.restart_tab_index = self.training_plot_tabs.addTab(self.restart_panel, "State restarts")
            self.training_plot_tabs.setTabVisible(self.restart_tab_index, False)
            for plot in (self.return_plot, self.entropy_plot, self.actor_objective_plot, self.loss_plot):
                plot.setLabel("bottom", "Training transitions")
                plot.showGrid(x=True, y=True, alpha=.15)
            self.training_plot_note = QtWidgets.QLabel(
                "Return sums environment rewards only, then averages completed episodes in each log interval. "
                "SAC/TQC entropy is separate and can be negative. Actor Q is a soft value, including future entropy. "
                "Lines break at stage/reward changes; unavailable metrics are gaps.")
            self.training_plot_note.setObjectName("muted")
            # Explicit lines prevent Qt's height-for-width calculation from
            # treating a graph's preferred height as its minimum height.
            self.training_plot_note.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                                 QtWidgets.QSizePolicy.Policy.Fixed)
            self.training_plot_note.setFixedHeight(2 * self.training_plot_note.fontMetrics().lineSpacing())
            diagnostic_layout.addWidget(self.training_plot_note)
            self.reward_cost_view.toggled.connect(self._update_metric_plots)
            mid.addWidget(diagnostics, 1)
            outer.addLayout(mid, 1)
            console_top = QtWidgets.QHBoxLayout()
            console_top.addWidget(QtWidgets.QLabel("CONSOLE"))
            self.log_combo = QtWidgets.QComboBox(); self.log_combo.addItems(["learner.log", "evaluator.log"])
            console_top.addWidget(self.log_combo)
            self.follow_log = QtWidgets.QCheckBox("Follow output"); self.follow_log.setChecked(True)
            console_top.addWidget(self.follow_log); console_top.addStretch()
            self.console_toggle = QtWidgets.QPushButton("Hide console")
            self.console_toggle.setCheckable(True)
            self.console_toggle.setToolTip("Hide the log view to give the graphs its height; output is still collected.")
            self.console_toggle.toggled.connect(self._set_console_hidden)
            console_top.addWidget(self.console_toggle)
            self.console_clear_button = self._button("Clear view", lambda: self.console.clear())
            console_top.addWidget(self.console_clear_button)
            outer.addLayout(console_top)
            self.console = QtWidgets.QPlainTextEdit(); self.console.setReadOnly(True)
            self.console.document().setMaximumBlockCount(1800)
            console_height = 84 if self.compact else 110
            self.console.setMinimumHeight(console_height)
            self.console.setMaximumHeight(console_height)
            self.console.setFont(QtGui.QFont("Consolas", 9))
            outer.addWidget(self.console, 1)

        def _set_controls_hidden(self, hidden):
            self._training_controls.setVisible(not hidden)
            self.controls_toggle.setText("Show controls" if hidden else "Hide controls")

        def _set_console_hidden(self, hidden):
            self.console.setVisible(not hidden)
            self.console_clear_button.setVisible(not hidden)
            self.console_toggle.setText("Show console" if hidden else "Hide console")

        def _set_metric_algorithm(self, algorithm):
            self.training_plot_tabs.setTabVisible(self.multiobjective_tab_index, algorithm == "sac_lexicographic")
            if algorithm == self._metric_algorithm:
                return
            self._metric_algorithm = algorithm
            self.entropy_plot.setVisible(algorithm != "td3")
            self.actor_entropy_curve.setVisible(algorithm != "td3")
            self.actor_q_curve.setVisible(algorithm != "td3")
            self.training_plot_tabs.setTabText(0, "Task reward" if algorithm == "td3" else "Reward && entropy")
            legend = self.actor_objective_plot.plotItem.legend
            legend.clear()
            if algorithm in ("ppo", "d3po"):
                self.actor_objective_plot.setTitle(f"{algorithm.upper()} actor objective: policy surrogate and entropy")
                legend.addItem(self.actor_curve, "Total actor loss")
                legend.addItem(self.actor_q_curve, "Clipped policy surrogate")
                legend.addItem(self.actor_entropy_curve, "−entropy coefficient × H")
                self.loss_plot.setTitle("State-value regression loss")
                self.loss_plot.setLabel("left", "Value loss")
                self.training_plot_tabs.setTabText(2, "Value loss")
                explanation = "PPO optimizes fresh rollouts. Actor loss combines its clipped policy surrogate and entropy term; the value loss is separate."
            elif algorithm == "td3":
                self.actor_objective_plot.setTitle("TD3 actor objective: −mean Q1")
                legend.addItem(self.actor_curve, "−mean Q1 (actor loss)")
                self.loss_plot.setTitle("Twin-critic regression loss")
                self.loss_plot.setLabel("left", "Critic loss")
                self.training_plot_tabs.setTabText(2, "Critic loss")
                explanation = "TD3 has a deterministic actor and no entropy objective. Exploration noise is applied only while collecting training experience."
            else:
                self.actor_objective_plot.setTitle(f"{algorithm_label(algorithm)} actor objective: Q and entropy components")
                legend.addItem(self.actor_curve, "Total actor loss")
                legend.addItem(self.actor_q_curve, "Primary objective loss (without entropy)"
                               if algorithm == "sac_lexicographic" else "−mean soft Q")
                legend.addItem(self.actor_entropy_curve, "α mean log π")
                self.loss_plot.setTitle("Quantile-critic regression loss" if algorithm == "tqc" else "Critic regression loss")
                self.loss_plot.setLabel("left", "Critic loss")
                self.training_plot_tabs.setTabText(2, "Critic loss")
                explanation = f"{algorithm_label(algorithm)} entropy is separate and can be negative. Actor Q is a soft value, including future entropy."
                if algorithm == "sac_lexicographic":
                    explanation = "Training return is progress feedback. Mandatory feasibility and protected costs appear separately in Constraints & objectives."
            self.training_plot_note.setText("Episode return: mean sum of rewards of completed episodes; dashed: mean reward per step × steps per episode, every log. Lines break at stage/reward changes.\n"
                                           + explanation)

        def _update_multiobjective_status(self, status):
            report = status.get("multiobjective")
            if not isinstance(report, dict):
                self.multiobjective_label.setText("Waiting for constrained multi-objective telemetry.")
                self.multiobjective_table.setRowCount(0)
                return
            self.training_plot_tabs.setTabVisible(self.multiobjective_tab_index, True)
            phase = report.get("phase", "feasibility")
            label = {"feasibility": "Satisfy mandatory requirements", "x": "Minimize cart displacement",
                     "phi": "Minimize angular error", "u": "Minimize control effort"}.get(phase, str(phase))
            evaluation = report.get("last_evaluation")
            evaluation = evaluation if isinstance(evaluation, dict) else {}
            rate = evaluation.get("feasible_rate")
            rate_text = f"{100 * rate:g}%" if isinstance(rate, (int, float)) and math.isfinite(rate) else "—"
            self.multiobjective_label.setText(
                f"Phase: {label} · qualifying checks {report.get('qualified_checks', 0)} · "
                f"feasible {rate_text} · rollbacks {report.get('rollback_count', 0)}" +
                (" · schedule complete" if report.get("complete") else "") +
                "\nFinal-window validation covers the tested episodes; latest actors may still be unvalidated. " +
                ("Accepted feasible policy saved." if report.get("best_feasible") else "No accepted feasible policy yet."))
            self.multiobjective_label.setToolTip(f"Stalled checks in this phase: {report.get('stalled_checks', 0)}")
            objectives = evaluation.get("objective_means")
            objectives = objectives if isinstance(objectives, dict) else {}
            costs = evaluation.get("mean_episode_costs")
            costs = costs if isinstance(costs, dict) else {}
            protected = report.get("protected_cost_limits")
            protected = protected if isinstance(protected, dict) else {}
            rows = [
                ("Mandatory: every validation episode feasible", evaluation.get("all_feasible"), None),
                ("Constraint cost: angular violation", costs.get("angle"), protected.get("angle")),
                ("Constraint cost: position violation", costs.get("position"), protected.get("position")),
                ("Objective x: normalized mean |x|", objectives.get("x"), protected.get("x")),
                ("Objective φ: normalized mean |wrap(φ)|", objectives.get("phi"), protected.get("phi")),
                ("Objective u: normalized mean squared input", objectives.get("u"), protected.get("u")),
            ]
            self.multiobjective_table.setRowCount(len(rows))
            for index, values in enumerate(rows):
                for column, value in enumerate(values):
                    text = ("—" if value is None else "Yes" if value is True else "No" if value is False else
                            f"{value:.6g}" if isinstance(value, (int, float)) and math.isfinite(value) else str(value))
                    item = self.multiobjective_table.item(index, column)
                    if item is None:
                        item = QtWidgets.QTableWidgetItem(); self.multiobjective_table.setItem(index, column, item)
                    item.setText(text)

        def _update_metric_plots(self, *_):
            """Draw observer-only telemetry without recomputing learner values."""
            cost = self.reward_cost_view.isChecked()
            self.return_plot.setTitle("Negative accumulated task reward per episode" if cost
                                      else "Accumulated task reward per episode")
            self.return_plot.setLabel("left", "Mean cost (−return)" if cost else "Mean return")
            component = "actor_policy_loss" if self._metric_algorithm in ("ppo", "d3po") else "actor_q_loss"
            for curve, key in ((self.return_curve, "episode_return"), (self.entropy_curve, "entropy"),
                               (self.actor_curve, "actor_loss"), (self.actor_q_curve, component),
                               (self.actor_entropy_curve, "actor_entropy_loss"), (self.critic_curve, "critic_loss")):
                x, y = metric_plot_data(self._metric_history, key, negate=cost and key == "episode_return",
                                        skip_missing=key == "episode_return")
                if np.isfinite(y).any():
                    curve.setData(x, y, connect="finite")
                else:
                    # A wholly missing series is blank. Passing only NaNs to
                    # a scatter curve makes pyqtgraph's bounds emit warnings.
                    curve.clear()
            x, y = metric_plot_data(self._metric_history, "step_reward", negate=cost)
            if self._episode_steps and np.isfinite(y).any():
                self.projected_return_curve.setData(x, y * self._episode_steps, connect="finite")
            else:
                self.projected_return_curve.clear()

        def _record_metric_sample(self, metrics, status):
            runtime = status.get("runtime")
            runtime = runtime if isinstance(runtime, dict) else {}
            reward = runtime.get("reward")
            reward = reward if isinstance(reward, dict) else {}
            sample = training_metric_sample(metrics, transitions=status.get("transitions"),
                                            stage_index=status.get("stage_index"),
                                            reward_revision=reward.get("revision"))
            steps = episode_steps(status)
            if steps:
                self._episode_steps = steps
            if sample is None:
                return
            append_training_metric_sample(self._metric_history, sample, capacity=METRIC_HISTORY_CAPACITY)
            self._update_metric_plots()

        def _build_replay(self):
            tab = _ScrollPage(); self._add_page(tab, "Episode replay")
            outer = QtWidgets.QHBoxLayout(tab)
            side = QtWidgets.QVBoxLayout()
            side.addWidget(QtWidgets.QLabel("RECORDED EPISODES"))
            self.episode_list = QtWidgets.QListWidget(); self.episode_list.setMinimumWidth(205); self.episode_list.setMaximumWidth(290)
            self.episode_list.itemActivated.connect(self._select_episode_item)
            self.episode_list.itemClicked.connect(self._select_episode_item)
            side.addWidget(self.episode_list, 1)
            self.follow_replay = QtWidgets.QCheckBox("Follow completed evaluations"); self.follow_replay.setChecked(True)
            self.follow_replay.toggled.connect(self._follow_replay_changed)
            side.addWidget(self.follow_replay)
            self.auto_latest_replay = QtWidgets.QCheckBox("Simulate every new policy")
            self.auto_latest_replay.setToolTip(
                "Simulate every newly published policy (the learner publishes one every training.snapshot_every "
                "transitions) in a separate CPU process. Each episode is listed in the Episode replay tab, with its "
                "reward and signal graphs, and followed there like evaluations. The Simulator tab plays each new episode "
                "after the current one has finished. Each episode uses the policy's training simulator (friction and "
                "delay drawn from its stage, training episode length), never the Simulator tab's Friction box, and the "
                "same first seed each time, so successive policies are directly comparable. Only the newest 30 "
                "automatic episodes are kept.")
            self.auto_latest_replay.toggled.connect(self._auto_latest_toggled)
            side.addWidget(self.auto_latest_replay)
            side.addWidget(self._button("Open episode…", self._open_episode_dialog))
            replay_latest = self._button("Replay latest policy", lambda: self._replay_latest_policy(training=True))
            replay_latest.setToolTip("Simulate the most recent actor in its training simulator (friction and delay "
                                     "drawn from its stage). The Simulator tab's Friction box does not apply here.")
            side.addWidget(replay_latest)
            side.addWidget(self._button("Recompute this episode reward", self._rescore_selected))
            side.addWidget(self._button("Add comparison…", self._open_comparison_dialog))
            side.addWidget(self._button("Clear comparison", self._clear_comparison))
            self.comparison_label = QtWidgets.QLabel(""); self.comparison_label.setWordWrap(True); self.comparison_label.setObjectName("muted")
            side.addWidget(self.comparison_label)
            outer.addLayout(side)
            right = QtWidgets.QVBoxLayout(); outer.addLayout(right, 1)
            # One vertical splitter: episode info / drawing / playback controls and time plots. Drag the
            # handles to share the height; the info pane can be collapsed completely on short screens.
            self.replay_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
            info = QtWidgets.QWidget()
            info_layout = QtWidgets.QVBoxLayout(info)
            info_layout.setContentsMargins(0, 0, 0, 0)
            self.replay_meta = QtWidgets.QLabel("Playback displays recorded samples. It never reruns the simulator.")
            self.replay_meta.setWordWrap(True); self.replay_meta.setObjectName("muted"); info_layout.addWidget(self.replay_meta)
            self.replay_reward_table = QtWidgets.QTableWidget(4, 3)
            self.replay_reward_table.setHorizontalHeaderLabels(["Recorded reward", "Primary", "Comparison"])
            self.replay_reward_table.verticalHeader().hide()
            self.replay_reward_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.replay_reward_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
            self.replay_reward_table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            self.replay_reward_table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.replay_reward_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.replay_reward_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            for column in (1, 2):
                self.replay_reward_table.horizontalHeader().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.Stretch)
            for row, text in enumerate(("Total recorded reward", "Reward to cursor", "Duration / control steps", "Source / reward revision")):
                self.replay_reward_table.setItem(row, 0, QtWidgets.QTableWidgetItem(text))
                for column in (1, 2):
                    self.replay_reward_table.setItem(row, column, QtWidgets.QTableWidgetItem("—"))
                self.replay_reward_table.setRowHeight(row, 24 if row < 3 else 38)
            self.replay_reward_table.setFixedHeight(147)
            self.replay_reward_table.setToolTip("Total recorded reward is the undiscounted sum of saved rewards, including any terminal penalty. No extra time scaling, reward reevaluation or entropy bonus is added. The full total stays fixed while the cursor moves.")
            info_layout.addWidget(self.replay_reward_table)
            self.replay_reward_difference = QtWidgets.QLabel("Total stays fixed during playback; reward to cursor follows the selected recorded time.")
            self.replay_reward_difference.setWordWrap(True); self.replay_reward_difference.setObjectName("muted")
            info_layout.addWidget(self.replay_reward_difference)
            self.replay_splitter.addWidget(info)
            self.canvas = CartPoleCanvas(); self.replay_splitter.addWidget(self.canvas)
            lower = QtWidgets.QWidget()
            lower_layout = QtWidgets.QVBoxLayout(lower)
            lower_layout.setContentsMargins(0, 0, 0, 0)
            self.replay_splitter.addWidget(lower)
            self.replay_splitter.setChildrenCollapsible(False)
            self.replay_splitter.setCollapsible(0, True)
            self.replay_splitter.setStretchFactor(0, 0)
            self.replay_splitter.setStretchFactor(1, 1)
            self.replay_splitter.setStretchFactor(2, 3 if self.compact else 2)
            right.addWidget(self.replay_splitter, 1)
            self.sample_label = QtWidgets.QLabel("No episode selected"); self.sample_label.setWordWrap(True); lower_layout.addWidget(self.sample_label)
            controls = QtWidgets.QHBoxLayout()
            self.play_button = self._button("Play", self._toggle_play, True); controls.addWidget(self.play_button)
            controls.addWidget(self._button("Previous frame", lambda: self._step_replay(-1)))
            controls.addWidget(self._button("Next frame", lambda: self._step_replay(1)))
            self.speed_combo = QtWidgets.QComboBox(); self.speed_combo.addItems(["0.25x", "0.5x", "1x", "2x", "4x"]); self.speed_combo.setCurrentText("1x")
            controls.addWidget(self.speed_combo)
            self.phi_flip = QtWidgets.QCheckBox("Flip φ zero")
            self.phi_flip.setToolTip("The measured φ plot puts 0 at the task's goal: upright for swing-up, hanging "
                                     "straight down for tracking. Tick to measure from the other position instead.")
            self.phi_flip.toggled.connect(lambda *_: self._update_traces())
            controls.addWidget(self.phi_flip)
            self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.seek_slider.setRange(0, 0)
            self.seek_slider.valueChanged.connect(self._seek); controls.addWidget(self.seek_slider, 1)
            lower_layout.addLayout(controls)
            self.trace_plots, self.trace_curves, self.comparison_curves, self.cursors = [], [], [], []
            traces = QtWidgets.QGridLayout(); lower_layout.addLayout(traces, 1)
            for trace_index, (title, unit, color) in enumerate((("Measured x", "m", "#62dcc8"), ("Measured phi", "deg", "#8cb8ff"),
                                       ("Command / applied voltage", "V", "#ffcc81"), ("Reward and its terms", "", "#f0efec"))):
                plot = pg.PlotWidget(); plot.setTitle(title, size="10pt")
                plot.setLabel("left", ("x", "φ", "u", "r")[trace_index], units=unit); plot.setMinimumHeight(90)
                plot.setToolTip(title + ". Solid curves: primary recording; orange dashed curve: comparison recording."
                                + (" Stacked bars split the primary recording's reward into its additive terms: positive "
                                   "contributions stack above zero, negative ones below. Bar colors match the legend."
                                   if trace_index == 3 else ""))
                plot.showGrid(x=True, y=True, alpha=.15)
                plot.setLabel("bottom", "Recorded time", units="s")
                if self.trace_plots:
                    plot.setXLink(self.trace_plots[0])
                curve = plot.plot(pen=pg.mkPen(color, width=1.5))
                compare = plot.plot(pen=pg.mkPen("#f1977a", width=1.4, style=QtCore.Qt.PenStyle.DashLine))
                cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#dbe4f2", width=1))
                plot.addItem(cursor)
                self.trace_plots.append(plot); self.trace_curves.append(curve); self.comparison_curves.append(compare); self.cursors.append(cursor)
                if trace_index == 3:
                    curve.setZValue(10); compare.setZValue(11); cursor.setZValue(12)
                traces.addWidget(plot, trace_index // 2, trace_index % 2)
            # The key sits in its own column so every linked trace keeps the same width
            # (pyqtgraph aligns linked x ranges by screen pixels).
            self.reward_terms_legend = QtWidgets.QLabel("Open an episode to split its reward into terms.")
            self.reward_terms_legend.setWordWrap(True); self.reward_terms_legend.setFixedWidth(260 if self.compact else 320)
            self.reward_terms_legend.setTextFormat(QtCore.Qt.TextFormat.RichText)
            self.reward_terms_legend.setAlignment(QtCore.Qt.AlignmentFlag.AlignBottom | QtCore.Qt.AlignmentFlag.AlignLeft)
            self.reward_terms_legend.setStyleSheet("font-size:11px;")
            # Hovering a term's row lights up that term's bars, and the reverse (eventFilter).
            self.reward_terms_legend.setMouseTracking(True)
            self.reward_terms_legend.installEventFilter(self)
            self._reward_legend_layout = None   # ((html, width, font), QTextDocument) mirror of the key
            # Spanning both rows keeps a long legend from making the reward row taller than the x/phi row.
            traces.addWidget(self.reward_terms_legend, 0, 2, 2, 1)
            traces.setColumnStretch(0, 1); traces.setColumnStretch(1, 1)
            traces.setRowStretch(0, 1); traces.setRowStretch(1, 1)
            self.applied_voltage_curve = self.trace_plots[2].plot(pen=pg.mkPen("#69d6bd", width=1.3))
            self.reward_term_bars, self.reward_breakdown, self.reward_breakdown_error = [], None, None
            self.reward_term_bar_terms, self.reward_term_stack, self.reward_term_hover = [], None, None
            self.trace_plots[3].scene().sigMouseMoved.connect(self._hover_reward_plot)
            self.trace_plots[3].installEventFilter(self)
            exports = QtWidgets.QHBoxLayout(); exports.addStretch()
            self.signals_window = None
            signals = self._button("Signal plots…", self._show_signals_window)
            signals.setToolTip("Open a window that plots any recorded signal (state, measurement, drive, reward "
                               "terms, reference, flags, policy observation) in up to six stacked graphs, "
                               "following this tab's cursor and zoom.")
            exports.addWidget(signals)
            exports.addWidget(self._button("Export CSV", self._export_csv))
            exports.addWidget(self._button("Export video", self._export_video))
            right.addLayout(exports)

        def _build_inspector(self):
            tab = _ScrollPage(); self._add_page(tab, "Policy inspector")
            layout = QtWidgets.QVBoxLayout(tab)
            intro = QtWidgets.QLabel("Inspect a conditional action slice of a saved actor. The policy still uses its full measured history; this map is not the complete control law.")
            intro.setWordWrap(True); layout.addWidget(intro)
            controls = QtWidgets.QHBoxLayout()
            self.inspector_snapshot = QtWidgets.QComboBox()
            self.inspector_snapshot.setMinimumContentsLength(24)
            self.inspector_snapshot.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            controls.addWidget(self.inspector_snapshot, 2)
            self.history_mode = QtWidgets.QComboBox(); self.history_mode.addItems(["Repeated pose / zero commands", "Current replay frame / fixed older history"])
            controls.addWidget(self.history_mode, 1)
            self.slice_time_fraction = QtWidgets.QDoubleSpinBox()
            self.slice_time_fraction.setRange(0., 1.); self.slice_time_fraction.setDecimals(3)
            self.slice_time_fraction.setSingleStep(.05)
            self.slice_time_fraction.setToolTip("Known elapsed episode fraction for clock-enabled actors. Zero means episode start. Recorded-frame mode preserves its recorded clock; actors without a clock ignore this value.")
            self.history_mode.currentIndexChanged.connect(lambda index: self.slice_time_fraction.setEnabled(index == 0))
            controls.addWidget(QtWidgets.QLabel("Time fraction")); controls.addWidget(self.slice_time_fraction)
            self.grid_points = QtWidgets.QSpinBox(); self.grid_points.setRange(11, 201); self.grid_points.setSingleStep(10); self.grid_points.setValue(51)
            controls.addWidget(QtWidgets.QLabel("Grid")); controls.addWidget(self.grid_points)
            self.slice_button = self._button("Compute slice", self._compute_slice, True); controls.addWidget(self.slice_button)
            layout.addLayout(controls)
            self.slice_plot = pg.PlotWidget()
            self.slice_plot.setLabel("bottom", "Measured cart position", units="m")
            self.slice_plot.setLabel("left", "Measured pole angle", units="deg")
            self.slice_image = pg.ImageItem(axisOrder="row-major")
            self.slice_plot.addItem(self.slice_image)
            color_map = pg.ColorMap([0., .5, 1.], ["#4e8cff", "#e0e8f5", "#e16e45"])
            self.colorbar = pg.ColorBarItem(values=(-10., 10.), colorMap=color_map, label="Drive command V", interactive=False)
            self.colorbar.setImageItem(self.slice_image, insert_in=self.slice_plot.getPlotItem())
            layout.addWidget(self.slice_plot, 1)
            self.slice_caption = QtWidgets.QLabel("Select an immutable snapshot. Slice evaluation runs on CPU without interrupting the learner.")
            self.slice_caption.setWordWrap(True); self.slice_caption.setObjectName("muted"); layout.addWidget(self.slice_caption)
            layout.addWidget(self._button("Export slice CSV", self._export_slice))

        def _build_manual(self):
            tab = _ScrollPage(); self.manual_tab = tab; self._add_page(tab, "Simulator / latest policy")
            layout = QtWidgets.QVBoxLayout(tab)
            modes = QtWidgets.QHBoxLayout()
            self.manual_mode = QtWidgets.QComboBox(); self.manual_mode.addItems(["Manual voltage", "Saved policy replay"])
            self.manual_mode.currentIndexChanged.connect(self._manual_mode_changed)
            modes.addWidget(self.manual_mode)
            self.manual_policy_combo = QtWidgets.QComboBox()
            self.manual_policy_combo.setMinimumContentsLength(24)
            self.manual_policy_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.manual_policy_combo.addItem("Latest complete policy (resolved when clicked)", "__latest__")
            modes.addWidget(self.manual_policy_combo, 1)
            self.manual_policy_button = self._button("Simulate selected policy", self._simulate_selected_policy, True)
            modes.addWidget(self.manual_policy_button)
            modes.addWidget(self._button("Replay latest policy", self._replay_latest_policy))
            self.auto_latest_policy = QtWidgets.QCheckBox("Simulate every new policy")
            self.auto_latest_policy.setToolTip(
                "Simulate every newly published policy (the learner publishes one every training.snapshot_every "
                "transitions) in a separate CPU process. Each episode is listed in the Episode replay tab, with its "
                "reward and signal graphs, and followed there like evaluations. The Simulator tab plays each new episode "
                "after the current one has finished. Each episode uses the policy's training simulator (friction and "
                "delay drawn from its stage, training episode length), never the Simulator tab's Friction box, and the "
                "same first seed each time, so successive policies are directly comparable. Only the newest 30 "
                "automatic episodes are kept.")
            self.auto_latest_policy.toggled.connect(self._auto_latest_toggled)
            modes.addWidget(self.auto_latest_policy)
            layout.addLayout(modes)
            self.manual_info = QtWidgets.QLabel("CPU reference simulator · calibrated target · fixed 500 Hz sample clock")
            self.manual_info.setWordWrap(True)
            layout.addWidget(self.manual_info)
            self.manual_canvas = CartPoleCanvas(); layout.addWidget(self.manual_canvas, 1)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Drive command V"))
            self.manual_voltage = QtWidgets.QDoubleSpinBox(); self.manual_voltage.setRange(-10., 10.); self.manual_voltage.setDecimals(3); self.manual_voltage.setSingleStep(.1)
            row.addWidget(self.manual_voltage)
            self.manual_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.manual_slider.setRange(-10000, 10000)
            row.addWidget(self.manual_slider, 1)
            self.manual_slider.valueChanged.connect(lambda value: self.manual_voltage.setValue(value / 1000))
            self.manual_voltage.valueChanged.connect(self._manual_voltage_changed)
            self.manual_zero = self._button("Zero", lambda: self.manual_voltage.setValue(0.)); row.addWidget(self.manual_zero)
            layout.addLayout(row)
            commands = QtWidgets.QHBoxLayout()
            self.manual_start = self._button("Start", self._manual_toggle, True); commands.addWidget(self.manual_start)
            commands.addWidget(self._button("Single sample", self._manual_single))
            commands.addWidget(self._button("Reset / rewind", self._manual_reset))
            commands.addWidget(QtWidgets.QLabel("Friction fraction"))
            self.manual_friction = QtWidgets.QDoubleSpinBox(); self.manual_friction.setRange(0., MAX_TEST_FRICTION); self.manual_friction.setDecimals(3); self.manual_friction.setSingleStep(.1); self.manual_friction.setValue(1.)
            commands.addWidget(self.manual_friction)
            commands.addWidget(QtWidgets.QLabel("Reward inputs"))
            self.manual_reward_inputs = QtWidgets.QLineEdit()
            self.manual_reward_inputs.setPlaceholderText("random per episode")
            self.manual_reward_inputs.setMaximumWidth(170)
            self.manual_reward_inputs.setToolTip(
                "Policies trained with environment.reward_inputs: fixed values input1 input2 … (separated by spaces) "
                "for the simulated policy episodes, e.g. the setting you would deploy. Empty: drawn per episode "
                "from the trained ranges, as in training.")
            commands.addWidget(self.manual_reward_inputs)
            self.manual_apply_model = self._button("Apply model && reset", self._manual_apply_model)
            commands.addWidget(self.manual_apply_model)
            layout.addLayout(commands)
            timing = QtWidgets.QHBoxLayout()
            timing.addWidget(QtWidgets.QLabel("Policy run duration s"))
            self.manual_duration = QtWidgets.QDoubleSpinBox(); self.manual_duration.setRange(0., 600.)
            self.manual_duration.setDecimals(2); self.manual_duration.setSingleStep(5.); self.manual_duration.setValue(0.)
            self.manual_duration.setSpecialValueText("trained length")
            self.manual_duration.setToolTip(
                "Length of the next policy simulation. 'trained length' keeps the saved episode_seconds and end rule. "
                "A set duration runs that long; for the tracking task a reached reference is replaced by a new "
                "one instead of ending the episode, so the target keeps changing. Rail contact still ends it.")
            timing.addWidget(self.manual_duration)
            timing.addWidget(QtWidgets.QLabel("New target every s"))
            self.manual_reference_period = QtWidgets.QDoubleSpinBox(); self.manual_reference_period.setRange(0., 600.)
            self.manual_reference_period.setDecimals(2); self.manual_reference_period.setSingleStep(.5)
            self.manual_reference_period.setValue(0.); self.manual_reference_period.setSpecialValueText("when reached")
            self.manual_reference_period.setToolTip(
                "Tracking task: also draw a new reference at this fixed period, whether or not the current one "
                "was reached. 'when reached' changes the target only after it is reached.")
            timing.addWidget(self.manual_reference_period)
            timing.addStretch(1)
            layout.addLayout(timing)
            self.manual_telemetry = QtWidgets.QLabel("t = 0 s"); self.manual_telemetry.setWordWrap(True); layout.addWidget(self.manual_telemetry)
            self.manual_plot = pg.PlotWidget(title="Measured cart position / last 10 s")
            self.manual_plot.setLabel("left", "Measured x", units="m"); self.manual_plot.setLabel("bottom", "Time", units="s")
            self.manual_curve = self.manual_plot.plot(pen=pg.mkPen("#65ddc9", width=2)); layout.addWidget(self.manual_plot, 1)
            self.manual_samples = deque(maxlen=5001)
            note = QtWidgets.QLabel("Manual input uses the CPU physics reference. A selected policy is simulated in a separate CPU process, then its recorded samples play here. The policy stays frozen; new learner snapshots are never loaded mid-episode. Friction applies to the next simulation, including Replay latest policy; it defaults to the middle of the current stage's friction range until you change it. Keep replaying latest policy simulates each newly published policy (every training.snapshot_every transitions) in its training simulator, ignoring the Friction box, and plays it after the current episode has played to its end.")
            note.setWordWrap(True); note.setObjectName("muted"); layout.addWidget(note)

        def _build_runtime(self):
            tab = _MinimumHeightPage(); self.runtime_tab = tab; self._add_page(tab, "Live tuning")
            outer = QtWidgets.QVBoxLayout(tab)
            self.runtime_status = QtWidgets.QLabel("Attach an active run to apply changes. Editing a field does not change the learner.")
            self.runtime_status.setWordWrap(True); self.runtime_status.setStyleSheet("color:#66ddc6; padding:5px;")
            outer.addWidget(self.runtime_status)
            self.runtime_tabs = QtWidgets.QTabWidget(); outer.addWidget(self.runtime_tabs, 1)
            # The full editor is built when first shown (it holds many widgets).
            self.live_config_editor = None
            self.live_config_host = LazyHost(lambda: self._ensure_live_config_editor(force=True))
            QtWidgets.QVBoxLayout(self.live_config_host).setContentsMargins(0, 0, 0, 0)
            self.runtime_tabs.addTab(self.live_config_host, "All settings")
            quick = QtWidgets.QWidget(); quick_layout = QtWidgets.QVBoxLayout(quick)
            split = QtWidgets.QHBoxLayout(); quick_layout.addLayout(split, 1)
            quick_layout.addWidget(self._build_schedule_editor())
            self.runtime_tabs.addTab(quick, "Optimization, reward preview && schedule")
            optimization = QtWidgets.QGroupBox("Optimization — applied at a learner update boundary")
            self.optimization_group = optimization
            opt_outer = QtWidgets.QVBoxLayout(optimization)
            self.live_algorithm_label = QtWidgets.QLabel("SAC · algorithm fixed for this run")
            self.live_algorithm_label.setWordWrap(True); self.live_algorithm_label.setObjectName("muted")
            opt_outer.addWidget(self.live_algorithm_label)
            scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumWidth(370)
            fields_widget = QtWidgets.QWidget(); self._optimization_form = QtWidgets.QFormLayout(fields_widget)
            self.optimization_fields = {}
            self.optimization_bools = {}
            self._build_optimization_fields("sac")
            scroll.setWidget(fields_widget); opt_outer.addWidget(scroll, 1)
            self.optimization_apply = self._button("Apply optimization changes", self._apply_optimization, True)
            self.optimization_apply.setEnabled(False)
            opt_outer.addWidget(self.optimization_apply)
            opt_outer.addWidget(self._button("Load current settings into editors", self._load_runtime_editors))
            self.optimization_note = QtWidgets.QLabel()
            self.optimization_note.setWordWrap(True); self.optimization_note.setObjectName("muted")
            opt_outer.addWidget(self.optimization_note)
            split.addWidget(optimization, 1)
            reward = QtWidgets.QGroupBox("Reward function — expression and preview")
            reward_layout = QtWidgets.QVBoxLayout(reward)
            self.reward_editor = QtWidgets.QPlainTextEdit(); self.reward_editor.setMaximumHeight(125)
            self.reward_editor.setPlaceholderText("Load current settings to edit the reward expression")
            self.reward_editor.textChanged.connect(lambda: self.reward_message.setText("Draft edited. Preview and use Update reward function to apply it."))
            reward_layout.addWidget(self.reward_editor)
            visual = self._button("Reward canvas…", self._edit_reward_visually)
            visual.setToolTip("Edit the draft reward as coloured blocks: bonuses, penalties, gates and products, "
                              "with a what-if preview of each block")
            reward_layout.addWidget(visual, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            self.reward_help = QtWidgets.QLabel(
                "x: measured m · phi: measured rad (0 upright) · sway: pole angle from hanging rad (0 down) · "
                "action: command [-1,1] · u: command V · dt: sample s\n"
                "History: past(x, 5), deriv(phi, 5), deriv2(x); aliases x_prev, x_dot, x_ddot (also phi/action/u). "
                "One lag is one control sample.\n"
                "Robust input variation: trimmed_std(deriv(u), 5, 1) removes the largest |derivative|, "
                "then takes population std of the four signed survivors. rolling_std/mean/min/max and trimmed_mean are also available.\n"
                "Other variables: position_limit, voltage_limit, terminated, truncated, step, t, pi. "
                "Functions: sin, cos, tanh, abs, sqrt, exp, log, clip, minimum, maximum, where.")
            self.reward_help.setWordWrap(True); self.reward_help.setObjectName("muted"); reward_layout.addWidget(self.reward_help)
            statistic_example = QtWidgets.QHBoxLayout()
            self.reward_stat_example = QtWidgets.QLineEdit("trimmed_std(deriv(u), 5, 1)")
            self.reward_stat_example.setReadOnly(True)
            self.reward_stat_example.setToolTip("V/s. Use a negative scaled term in the reward; this is the statistic alone.")
            statistic_example.addWidget(QtWidgets.QLabel("Robust statistic"))
            statistic_example.addWidget(self.reward_stat_example, 1)
            statistic_example.addWidget(self._button("Copy expression", lambda: QtWidgets.QApplication.clipboard().setText(self.reward_stat_example.text())))
            reward_layout.addLayout(statistic_example)
            preview_mode = QtWidgets.QHBoxLayout()
            preview_mode.addWidget(QtWidgets.QLabel("Preview"))
            self.reward_preview_mode = QtWidgets.QComboBox()
            self.reward_preview_mode.addItems(["Angle slice (constant history)", "Selected episode (time)"])
            preview_mode.addWidget(self.reward_preview_mode, 1)
            reward_layout.addLayout(preview_mode)
            preview_controls = QtWidgets.QHBoxLayout()
            self.reward_x = QtWidgets.QDoubleSpinBox(); self.reward_x.setDecimals(4); self.reward_x.setRange(-.5, .5); self.reward_x.setSingleStep(.02)
            self.reward_u = QtWidgets.QDoubleSpinBox(); self.reward_u.setDecimals(3); self.reward_u.setRange(-10., 10.); self.reward_u.setSingleStep(.1)
            preview_controls.addWidget(QtWidgets.QLabel("x (m)")); preview_controls.addWidget(self.reward_x)
            preview_controls.addWidget(QtWidgets.QLabel("u (V)")); preview_controls.addWidget(self.reward_u)
            preview_controls.addWidget(self._button("Preview reward", self._preview_reward)); reward_layout.addLayout(preview_controls)
            self.reward_plot = pg.PlotWidget(title="One-sample reward versus measured angle (nonterminal, step 1)")
            self.reward_plot.setLabel("bottom", "Measured angle", units="deg"); self.reward_plot.setLabel("left", "Reward")
            self.reward_plot.addLegend(); self.reward_plot.showGrid(x=True, y=True, alpha=.15)
            self.reward_active_curve = self.reward_plot.plot(pen=pg.mkPen("#8cb8ff", width=2), name="Active")
            self.reward_draft_curve = self.reward_plot.plot(pen=pg.mkPen("#ffbc72", width=2), name="Draft")
            reward_layout.addWidget(self.reward_plot, 1)
            self.reward_message = QtWidgets.QLabel("No reward loaded."); self.reward_message.setWordWrap(True); reward_layout.addWidget(self.reward_message)
            self.reward_preview_mode.currentIndexChanged.connect(self._preview_reward)
            self.reward_update = self._button("Update reward function", self._apply_reward, True); reward_layout.addWidget(self.reward_update)
            self.reward_update.setEnabled(False)
            rescoring = QtWidgets.QHBoxLayout()
            rescoring.addWidget(self._button("Recompute selected episode", self._rescore_selected))
            rescoring.addWidget(self._button("Recompute recorded episodes", self._rescore_all))
            reward_layout.addLayout(rescoring)
            self.reward_update_note = QtWidgets.QLabel()
            self.reward_update_note.setWordWrap(True); self.reward_update_note.setObjectName("muted")
            reward_layout.addWidget(self.reward_update_note)
            split.addWidget(reward, 2)
            self._set_runtime_algorithm_hints("sac")

        def _set_runtime_algorithm_hints(self, algorithm):
            if algorithm in ("ppo", "d3po"):
                self.optimization_note.setText(
                    "Only changed fields are sent. Accepted changes keep learned networks and Adam state, "
                    "discard the pending PPO rollout, and collect fresh data. Repeated edits can postpone "
                    "an update. Polling preserves your drafts.")
                self.reward_update_note.setText(
                    "Updating PPO's reward keeps networks and Adam state, discards the pending rollout, "
                    "and collects fresh data with the new reward. Repeated edits can postpone an update. "
                    "Recomputing recordings writes new files and preserves originals; return curves from "
                    "different reward revisions are not directly comparable.")
            else:
                self.optimization_note.setText(
                    "Only changed fields are sent. Adam momentum and the learned networks are retained. "
                    "Current values are loaded only on request so polling cannot overwrite your edits.")
                self.reward_update_note.setText(
                    "Updating reward changes future learning and relabels sampled experience. "
                    "Recomputing recordings writes new episode files with the draft reward, preserving "
                    "the original trajectories and rewards. Old and new return curves belong to "
                    "different reward revisions.")

        def _append_console(self, text):
            previous_scroll = self.console.verticalScrollBar().value()
            cursor = QtGui.QTextCursor(self.console.document())
            cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
            cursor.insertText(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(text)))
            if self.follow_log.isChecked():
                self.console.setTextCursor(cursor)
                self.console.ensureCursorVisible()
            else:
                self.console.verticalScrollBar().setValue(previous_scroll)

        def _build_optimization_fields(self, algorithm, published_fields=None):
            allowed = frozenset(optimization_fields(algorithm))
            if isinstance(published_fields, (list, tuple)):
                allowed &= frozenset(name for name in published_fields if isinstance(name, str))
            if (getattr(self, "_live_allowed_fields", None) == allowed
                    and self._live_algorithm == algorithm):
                return
            while self._optimization_form.rowCount():
                self._optimization_form.removeRow(0)
            self.optimization_fields = {}
            self.optimization_bools = {}
            for key, label in LIVE_FIELD_LABELS.items():
                if key not in allowed:
                    continue
                editor = QtWidgets.QLineEdit(); editor.setObjectName("live_" + key)
                editor.setPlaceholderText("Load current values")
                self.optimization_fields[key] = editor
                self._optimization_form.addRow(label, editor)
            for key, label in LIVE_BOOL_LABELS.items():
                if key in allowed:
                    checkbox = QtWidgets.QCheckBox(label)
                    self.optimization_bools[key] = checkbox
                    self._optimization_form.addRow(checkbox)
            self._live_algorithm = algorithm
            self._live_allowed_fields = allowed
            self.live_algorithm_label.setText(f"{algorithm_label(algorithm)} · algorithm fixed for this run")

        def _runtime_values(self):
            runtime = self.last_status.get("runtime", {})
            if not isinstance(runtime, dict):
                runtime = {}
            values = dict(runtime.get("optimization", {}))
            try:
                from .config import load_config
                from .inspection_context import inspection_context
                path = Path(self.config_edit.text())
                if self.run is not None:
                    # The editable preset chooser belongs to new experiments
                    # and the manual simulator. Live edits belong to the
                    # attached learner's saved physical/configuration context.
                    candidates = (self.run / "config.json", self.run / "config.yaml")
                    path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
                config = load_config(path)
                if self.run is None and self.algorithm_combo.currentData() in ALGORITHM_NAMES:
                    config = new_run_configuration(config, self.algorithm_combo.currentData())
                self._active_runtime_config = config
                self._runtime_algorithm = config.algorithm
                stage_index = self.last_status.get("stage_index", 0) if self.run is not None else 0
                context = inspection_context(config, stage_index=stage_index)
                self._active_runtime_environment = context.environment
                self._active_runtime_preview_context = context.label
                defaults = asdict(config.algorithm_config)
                if not config.on_policy:
                    defaults["updates_per_batch"] = config.training.updates_per_batch
                defaults.update(values); values = defaults
                for name, rate in learning_rate_values(self.last_status).items():
                    if rate is not None:
                        values[name + "_learning_rate"] = rate
                for key in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
                    if key not in optimization_fields(config.algorithm):
                        continue
                    if key == "alpha_learning_rate" and config.algorithm_config.fixed_alpha:
                        values[key] = None
                        continue
                    if values.get(key) is None:
                        values[key] = values.get("learning_rate", 3e-4)
                configured_reward = context.stage.get("configured_reward", config.reward.to_dict())
                reward = runtime.get("reward", self.last_status.get("reward", configured_reward))
                return runtime, values, reward, context.simulator
            except Exception:
                self._active_runtime_config = None
                self._runtime_algorithm = recorded_algorithm(self.last_status)
                self._active_runtime_environment = None
                self._active_runtime_preview_context = "Fallback simulator defaults; no active configuration was resolved."
                from ..physics import SimulatorConfig
                from .rewards import RewardConfig
                return runtime, values, runtime.get("reward", self.last_status.get("reward", RewardConfig().to_dict())), SimulatorConfig()

        def _build_schedule_editor(self):
            box = QtWidgets.QGroupBox("Schedule — choose the current stage / phase and range")
            box.setMaximumHeight(230)
            layout = QtWidgets.QVBoxLayout(box)
            self.schedule_label = QtWidgets.QLabel("Attach an active run with a learning schedule.")
            self.schedule_label.setWordWrap(True); self.schedule_label.setObjectName("muted")
            layout.addWidget(self.schedule_label)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Stage / phase"))
            self.schedule_combo = QtWidgets.QComboBox(); self.schedule_combo.setMinimumWidth(220)
            row.addWidget(self.schedule_combo); row.addStretch(1)
            row.addWidget(self._button("Load current schedule", self._load_schedule_editor))
            self.schedule_apply = self._button("Apply schedule", self._apply_schedule, True)
            self.schedule_apply.setEnabled(False); row.addWidget(self.schedule_apply)
            layout.addLayout(row)
            ranges = QtWidgets.QWidget(); self.schedule_grid = QtWidgets.QGridLayout(ranges)
            self.schedule_grid.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(ranges)
            note = QtWidgets.QLabel(
                "Adaptive runs: the chosen phase and ranges apply to future episode resets; streaks and cooldown "
                "restart and the next evaluation waits a full interval. A phase's reward is installed with it. "
                "Fixed stages: the stage's physics and reward start now and replay is refilled; the actor is kept.")
            note.setWordWrap(True); note.setObjectName("muted"); layout.addWidget(note)
            self.schedule_range_editors = {}
            self._schedule_loaded = None
            return box

        @staticmethod
        def _schedule_text(schedule):
            if not isinstance(schedule, dict) or schedule.get("mode") in (None, "none"):
                return "This run has no learning schedule; there is no stage or range to choose."
            if schedule["mode"] == "stages":
                stages = schedule.get("stages", [])
                index = int(schedule.get("stage_index", 0))
                name = stages[index] if 0 <= index < len(stages) else "?"
                return f"Active: stage {index + 1}/{len(stages)} · {name}"
            ranges = " · ".join(f"{key} ∈ [{pair[0]:g}, {pair[1]:g}]" for key, pair in schedule.get("ranges", {}).items())
            phases = schedule.get("phases") or []
            if phases:
                index = int(schedule.get("phase_index", 0))
                return f"Active: phase {index + 1}/{len(phases)} · {phases[index]} · {ranges}"
            return f"Active: {ranges}"

        def _load_schedule_editor(self):
            try:
                if self.run is None:
                    raise ValueError("Attach an active learner first")
                status = read_complete_json(self.run / "status.json") or {}
                schedule = (status.get("runtime") or {}).get("schedule")
                if not isinstance(schedule, dict) or schedule.get("mode") in (None, "none"):
                    raise ValueError("This learner reports no learning schedule. Start or resume it with this project version.")
                self._schedule_loaded = schedule
                self.schedule_combo.clear()
                if schedule["mode"] == "stages":
                    for index, name in enumerate(schedule.get("stages", [])):
                        self.schedule_combo.addItem(f"{index + 1}. {name}", index)
                    self.schedule_combo.setCurrentIndex(int(schedule.get("stage_index", 0)))
                else:
                    for index, name in enumerate(schedule.get("phases") or ["adaptive range"]):
                        self.schedule_combo.addItem(f"{index + 1}. {name}", index)
                    self.schedule_combo.setCurrentIndex(int(schedule.get("phase_index", 0)))
                self.schedule_combo.setEnabled(self.schedule_combo.count() > 1)
                while self.schedule_grid.count():
                    item = self.schedule_grid.takeAt(0)
                    if item.widget() is not None:
                        item.widget().deleteLater()
                self.schedule_range_editors = {}
                for row, (name, spec) in enumerate((schedule.get("parameters") or {}).items()):
                    current = schedule["ranges"][name]
                    low, high = spec["allowed_range"]
                    editors = []
                    for value in current:
                        editor = QtWidgets.QDoubleSpinBox(); editor.setDecimals(0 if spec.get("integer") else 4)
                        editor.setRange(float(low), float(high)); editor.setValue(float(value))
                        editor.setSingleStep(float(spec.get("increase_step", .01)))
                        editors.append(editor)
                    both = spec.get("movable_boundary") == "both"
                    editors[0].setEnabled(both)
                    rule = (f"contains initial {spec['initial_range']}" if both else
                            f"lower fixed at {spec['initial_range'][0]:g}")
                    self.schedule_grid.addWidget(QtWidgets.QLabel(name), row, 0)
                    self.schedule_grid.addWidget(QtWidgets.QLabel("from"), row, 1)
                    self.schedule_grid.addWidget(editors[0], row, 2)
                    self.schedule_grid.addWidget(QtWidgets.QLabel("to"), row, 3)
                    self.schedule_grid.addWidget(editors[1], row, 4)
                    hint = QtWidgets.QLabel(f"allowed [{low:g}, {high:g}] · {rule}"); hint.setObjectName("muted")
                    self.schedule_grid.addWidget(hint, row, 5)
                    self.schedule_range_editors[name] = editors
                self.schedule_label.setText(self._schedule_text(schedule) + " · editors loaded")
            except Exception as error:
                self._error(error)

        def schedule_payload(self):
            """The schedule command for the current editor values."""
            schedule = self._schedule_loaded
            if schedule is None:
                raise ValueError("Use Load current schedule first")
            if schedule["mode"] == "stages":
                return {"stage": int(self.schedule_combo.currentData())}
            payload = {"ranges": {name: [editors[0].value(), editors[1].value()]
                                  for name, editors in self.schedule_range_editors.items()}}
            if schedule.get("phases"):
                payload["phase"] = int(self.schedule_combo.currentData())
            return payload

        def _ensure_live_config_editor(self, *, force=True):
            """Build the All settings editor the first time it is shown (LazyHost) or needed."""
            if self.live_config_editor is not None:
                return self.live_config_editor
            if not force or getattr(self, "_closing", False):
                return None
            from .config_editor import LiveConfigurationEditor
            editor = LiveConfigurationEditor(project_root=self.project_root)
            editor.apply_requested.connect(self._apply_live_config)
            editor.reload_requested.connect(self._load_live_config)
            self.live_config_host.layout().addWidget(editor)
            self.live_config_editor = editor
            if self.run is not None:
                self._load_live_config()
            return editor

        def _load_live_config(self):
            """Show the attached learner's current configuration in the All settings editor."""
            try:
                if self.run is None:
                    raise ValueError("Attach a run first")
                editor = self._ensure_live_config_editor(force=True)
                status = read_complete_json(self.run / "status.json") or {}
                runtime = status.get("runtime", {}) if isinstance(status.get("runtime"), dict) else {}
                algorithm = recorded_algorithm(status, self._live_algorithm)
                if editor.load_run(self.run, algorithm):
                    self._live_config_source = {"run": self.run, "run_id": status.get("run_id"),
                                                "session_id": runtime.get("session_id"),
                                                "revision": runtime.get("revision", 0)}
            except Exception as error:
                self._error(error)

        def _apply_live_config(self, changes):
            from .runtime_control import submit_runtime_command
            try:
                if self.run is None:
                    raise ValueError("Attach an active learner first")
                if self._runtime_pending is not None:
                    raise ValueError("Wait for the pending change to be acknowledged before applying another")
                status = read_complete_json(self.run / "status.json") or {}
                runtime = status.get("runtime", {}) if isinstance(status.get("runtime"), dict) else {}
                if status.get("kind") == "hyperparameter_search":
                    raise ValueError("Live changes are disabled for an automatic study.")
                if status.get("state", status.get("status")) not in {"training", "running", "initializing"} or not runtime.get("session_id"):
                    raise ValueError("This learner is not accepting live changes. Start or resume it with this project version.")
                source = getattr(self, "_live_config_source", {})
                if (source.get("run") != self.run or source.get("run_id") != status.get("run_id")
                        or source.get("session_id") != runtime.get("session_id")
                        or source.get("revision") != runtime.get("revision")):
                    raise ValueError("The learner's settings changed after they were loaded (another edit, a stage "
                                     "change or a restart). Your draft is kept; press Load current settings, redo "
                                     "the edit and apply again.")
                command = submit_runtime_command(self.run, run_id=status["run_id"], session_id=runtime["session_id"],
                                                 expected_revision=int(runtime["revision"]), config=changes)
                self._runtime_pending = {"command": command, "run": self.run, "optimization": None, "reward": None,
                                         "config": changes}
                self.runtime_status.setText(f"QUEUED · {len(changes)} setting(s) · requested at step "
                                            f"{int(status.get('transitions', 0)):,}")
                self.live_config_editor.apply_button.setEnabled(False)
                self._append_console(f"[live config] Queued {command['command_id']}: {sorted(changes)}\n")
            except Exception as error:
                self._error(error)

        def _apply_schedule(self):
            from .runtime_control import submit_runtime_command
            try:
                if self.run is None:
                    raise ValueError("Attach an active learner first")
                if self._runtime_pending is not None:
                    raise ValueError("Wait for the pending change to be acknowledged before applying another")
                payload = self.schedule_payload()
                status = read_complete_json(self.run / "status.json") or {}
                runtime = status.get("runtime", {})
                if status.get("state", status.get("status")) not in {"training", "running", "initializing"} or not runtime.get("session_id"):
                    raise ValueError("This learner is not accepting live changes.")
                command = submit_runtime_command(self.run, run_id=status["run_id"], session_id=runtime["session_id"],
                                                 expected_revision=int(runtime["revision"]), schedule=payload)
                self._runtime_pending = {"command": command, "run": self.run, "optimization": None, "reward": None}
                self.runtime_status.setText(f"QUEUED · schedule change · requested at step {int(status.get('transitions', 0)):,}")
                self.schedule_apply.setEnabled(False)
                self._append_console(f"[schedule] Queued {command['command_id']}: {payload}\n")
            except Exception as error:
                self._error(error)

        def _load_runtime_editors(self):
            if self.run is not None:
                current = read_complete_json(self.run / "status.json")
                if current:
                    self.last_status = current
            runtime, values, reward, simulator = self._runtime_values()
            algorithm = self._runtime_algorithm
            self._build_optimization_fields(algorithm, runtime.get("editable_optimization_fields"))
            self._set_runtime_algorithm_hints(algorithm)
            self._set_metric_algorithm(algorithm)
            self._editor_source = {"run": self.run, "run_id": self.last_status.get("run_id"),
                                   "session_id": runtime.get("session_id"), "revision": runtime.get("revision", 0),
                                   "algorithm": algorithm}
            self._optimization_baseline = dict(values)
            for key, editor in self.optimization_fields.items():
                value = values.get(key)
                fixed = key == "alpha_learning_rate" and value is None
                editor.setEnabled(not fixed)
                editor.setText("fixed (no optimizer)" if fixed else "none" if value is None else str(value))
            for key, checkbox in self.optimization_bools.items():
                checkbox.setChecked(bool(values.get(key, False)))
            self._active_reward = dict(reward)
            self._draft_objectives = [dict(item) for item in (reward.get("objectives") or [])]
            self.reward_editor.setPlainText(str(reward.get("expression", "")))
            self.reward_x.setRange(-simulator.position_limit, simulator.position_limit)
            self.reward_u.setRange(-simulator.input_voltage_limit, simulator.input_voltage_limit)
            self._runtime_loaded = True
            if runtime.get("session_id"):
                self.runtime_status.setText(f"{algorithm_label(algorithm)} editors loaded · settings revision {runtime.get('revision', 0)} · step {int(self.last_status.get('transitions', 0)):,}. Changes require Apply / Update and learner acknowledgement.")
            self._preview_reward()

        @staticmethod
        def _parse_optimization(key, text):
            value = text.strip()
            if key in {"lr_schedule", "advantage_scale"}:
                return value.lower()
            if key == "target_entropy" and value.lower() == "auto":
                return "auto"
            if key in {"max_grad_norm", "value_clip", "target_kl"} and value.lower() in {"none", "null", "off"}:
                return None
            if key in {"batch_size", "updates_per_batch", "policy_update_interval", "target_update_interval",
                       "lr_plateau_patience", "lr_plateau_cooldown", "lr_plateau_grace_evaluations",
                       "epochs", "rollout_steps", "top_quantiles_to_drop_per_net"}:
                return int(value)
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{key} must be finite")
            return number

        def _queue_runtime_command(self, *, optimization=None, reward=None):
            from .runtime_control import submit_runtime_command
            if self.run is None:
                raise ValueError("Attach an active learner first")
            if self._runtime_pending is not None:
                raise ValueError("Wait for the pending change to be acknowledged before applying another")
            # Read the current atomic publication at click time rather than
            # trusting a different run or an old polling frame.
            status = read_complete_json(self.run / "status.json") or {}
            if status.get("kind") == "hyperparameter_search":
                raise ValueError("Live optimization and reward changes are disabled for an automatic study. Edit its search YAML for a new study, or use the winning configuration for a new run.")
            runtime = status.get("runtime", {})
            state = status.get("state", status.get("status"))
            if state not in {"training", "running", "initializing"} or not runtime.get("session_id"):
                raise ValueError("This learner is not accepting live changes. Start or resume it with this project version.")
            source = getattr(self, "_editor_source", {})
            algorithm = recorded_algorithm(status, self._live_algorithm)
            if (source.get("run") != self.run or source.get("run_id") != status.get("run_id") or
                    source.get("session_id") != runtime.get("session_id") or source.get("revision") != runtime.get("revision") or
                    source.get("algorithm", "sac") != algorithm):
                raise ValueError("The learner settings or session changed after these editors were loaded. Your draft is preserved. Use Load current settings into editors before applying a change.")
            allowed = frozenset(optimization_fields(algorithm))
            if isinstance(runtime.get("editable_optimization_fields"), list):
                allowed &= frozenset(runtime["editable_optimization_fields"])
            if optimization is not None and set(optimization) - allowed:
                raise ValueError(f"These fields are not live parameters of {algorithm_label(algorithm)}: {sorted(set(optimization) - allowed)}")
            command = submit_runtime_command(self.run, run_id=source["run_id"], session_id=source["session_id"],
                                             expected_revision=int(source["revision"]), optimization=optimization, reward=reward)
            self._runtime_pending = {"command": command, "run": self.run, "optimization": optimization, "reward": reward}
            self.runtime_status.setText(f"QUEUED · waiting for learner acknowledgement · requested at step {int(status.get('transitions', 0)):,}")
            self.optimization_apply.setEnabled(False); self.reward_update.setEnabled(False)
            self._append_console(f"[live tuning] Queued {command['command_id']} at step {int(status.get('transitions', 0)):,}; no change is confirmed yet.\n")

        def _apply_optimization(self):
            try:
                baseline = getattr(self, "_optimization_baseline", {})
                changes = {}
                for key, editor in self.optimization_fields.items():
                    if not editor.isEnabled():
                        continue
                    value = self._parse_optimization(key, editor.text())
                    if value != baseline.get(key):
                        changes[key] = value
                for key, checkbox in self.optimization_bools.items():
                    if checkbox.isChecked() != bool(baseline.get(key, False)):
                        changes[key] = checkbox.isChecked()
                if not changes:
                    self.runtime_status.setText("No optimization fields were changed."); return
                self._queue_runtime_command(optimization=changes)
            except Exception as error:
                self._error(error)

        def _edit_reward_visually(self):
            from .reward_builder import RewardBuilderDialog
            from .rewards import DEFAULT_REWARD_HISTORY_STEPS
            try:
                _, _, active, simulator = self._runtime_values()
            except Exception:  # noqa: BLE001 - no learner attached: edit with default plant limits
                active, simulator = {}, None
            environment = getattr(self, "_active_runtime_environment", None)
            # A vector reward (D3PO) opens with its objectives as regions; edits keep them.
            objectives = list(getattr(self, "_draft_objectives", None) or active.get("objectives") or [])
            result = RewardBuilderDialog.edit_reward(
                self, self.reward_editor.toPlainText().strip() or str(active.get("expression", "")) or "0",
                objectives, simulator=simulator,
                history_steps=getattr(environment, "reward_history_steps", DEFAULT_REWARD_HISTORY_STEPS),
                input_ranges=getattr(environment, "reward_inputs", None),
                episode_seconds=getattr(environment, "episode_seconds", None),
                run=getattr(self, "run", None), title="Live reward draft — reward canvas")
            if result is not None:
                text, objectives = result
                self._draft_objectives = [dict(item) for item in objectives]
                self.reward_editor.setPlainText(text)
                self._preview_reward()

        def _draft_reward(self, *, enforce_history_capacity=True):
            from .rewards import DEFAULT_REWARD_HISTORY_STEPS, RewardConfig, validate_reward
            _, _, active, simulator = self._runtime_values()
            expression = self.reward_editor.toPlainText().strip()
            revision = int(active.get("revision", 0)) + (expression != active.get("expression"))
            environment = self._active_runtime_environment
            maximum_steps = round(environment.episode_seconds / simulator.control_dt) if environment is not None else 6000
            history_steps = (getattr(environment, "reward_history_steps", DEFAULT_REWARD_HISTORY_STEPS)
                             if enforce_history_capacity else None)
            objectives = tuple(getattr(self, "_draft_objectives", None) or ())
            return validate_reward(RewardConfig(expression=expression, revision=revision, objectives=objectives),
                                   simulator, maximum_steps=maximum_steps, history_steps=history_steps)

        def _preview_reward(self):
            try:
                from .rewards import DEFAULT_REWARD_HISTORY_STEPS, RewardFunction, constant_numpy_history
                recorded = self.reward_preview_mode.currentIndex() == 1
                draft = self._draft_reward(enforce_history_capacity=not recorded)
                _, _, active, simulator = self._runtime_values()
                self.reward_x.setRange(-simulator.position_limit, simulator.position_limit)
                self.reward_u.setRange(-simulator.input_voltage_limit, simulator.input_voltage_limit)
                self.reward_x.setEnabled(not recorded); self.reward_u.setEnabled(not recorded)
                if recorded:
                    from .replay import evaluate_episode_rewards
                    if self.episode is None:
                        raise ValueError("Open a recording in Episode replay, then preview its measured trajectory.")
                    old = evaluate_episode_rewards(self.episode, active)
                    new = evaluate_episode_rewards(self.episode, draft)
                    axis = self.episode.arrays["t"] - self.episode.arrays["t"][0]
                    self.reward_plot.setLabel("bottom", "Episode time", units="s")
                    self.reward_plot.setTitle("Reward on the selected measured trajectory")
                    context = (f"Recording {self.episode.path.name} · {self.episode.sample_count - 1:,} control steps · "
                               f"{self.episode.duration:.3f} s. Uses saved samples, commands, timing and terminal flags. "
                               "Reset reward remains zero; the original recording is unchanged.")
                else:
                    # Tracking (crane) tasks are centred on the hanging pole: the axis is the reward's
                    # `sway` (0 = hanging, +-180 = upright). Swing-up keeps the measured angle (0 = upright).
                    # 1001 samples (0.36 deg) keep typical whole/half-degree limits off the grid: with a
                    # constant history phi_prev == phi, so an exact-limit sample would fire a crossing term.
                    hanging = getattr(self._active_runtime_environment, "task", None) == "tracking"
                    axis = np.linspace(-180.0, 180.0, 1001)
                    phi = np.radians(axis) + (np.pi if hanging else 0.0)
                    old_function, new_function = RewardFunction(active), RewardFunction(draft)
                    history_steps = max(old_function.required_history_steps, new_function.required_history_steps)
                    preview_step = max(1, history_steps)
                    inputs = dict(x=self.reward_x.value(), phi=phi, action=self.reward_u.value() / simulator.input_voltage_limit,
                                  step=preview_step, simulator=simulator)
                    inputs["reward_history"] = constant_numpy_history(
                        x=inputs["x"], phi=phi, action=inputs["action"], simulator=simulator,
                        history_steps=history_steps)
                    input_values, input_label = self._preview_reward_inputs()
                    if input_values is not None:
                        inputs["reward_inputs"] = np.broadcast_to(input_values, phi.shape + input_values.shape)
                    old = old_function.evaluate_numpy(**inputs)
                    new = new_function.evaluate_numpy(**inputs)
                    old = np.broadcast_to(np.asarray(old), phi.shape); new = np.broadcast_to(np.asarray(new), phi.shape)
                    if hanging:
                        self.reward_plot.setLabel("bottom", "Pole sway from hanging", units="deg")
                        self.reward_plot.setTitle("Reward versus sway (0 = hanging, ±180 = upright; constant history)")
                    else:
                        self.reward_plot.setLabel("bottom", "Measured angle", units="deg")
                        self.reward_plot.setTitle("Reward versus measured angle (constant history)")
                    capacity = getattr(self._active_runtime_environment, "reward_history_steps", DEFAULT_REWARD_HISTORY_STEPS)
                    context = (f"{self._active_runtime_preview_context} Synthetic constant history: numerical derivatives "
                               "and their rolling standard deviations are zero, and *_prev equals the current sample, "
                               "so event terms (e.g. a limit crossing) never fire here. "
                               + ("Tracking: x_ref = 0 and the reference flags (target_reached, in_*, first_*, delta_*) "
                                  "are 0. " if hanging else "")
                               + (f"Reward inputs {input_label}. " if input_label else "")
                               + f"Nonterminal step {preview_step:,} ({preview_step * simulator.control_dt:.3f} s); "
                               f"learner capacity {capacity:,} past samples ({capacity * simulator.control_dt:.3f} s). "
                               "Select an episode to inspect motion, events and input variation.")
                self.reward_active_curve.setData(axis, old)
                self.reward_draft_curve.setData(axis, new)
                self.reward_message.setText(f"Valid draft · hash {draft.digest[:12]} · active revision {active.get('revision', 0)}. {context}")
                self._reward_preview_stage_key = (self.last_status.get("run_id"), self.last_status.get("stage_index", 0))
                return True
            except Exception as error:
                self.reward_message.setText(f"Draft invalid: {error}")
                return False

        def _preview_reward_inputs(self):
            """input1, input2, ... for the angle slice and a caption label, or (None, "") without inputs.

            The Reward inputs box (policy replay) wins when filled; otherwise each configured
            environment.reward_inputs range contributes its upper end. Without either, every inputN
            would silently be 0 (e.g. a 0 deg sway limit), so the preview would not match training.
            """
            ranges = getattr(self._active_runtime_environment, "reward_inputs", None) or ()
            box = getattr(self, "manual_reward_inputs", None)
            text = box.text().replace(",", " ").split() if box is not None else []
            if text:
                try:
                    values = [float(value) for value in text]
                except ValueError:
                    raise ValueError("Reward inputs: give numbers separated by spaces, or leave it empty") from None
                source = "from the Reward inputs box"
            else:
                values = [float(bounds[1]) for bounds in ranges]
                source = "at the upper end of environment.reward_inputs"
            if not values:
                return None, ""
            label = ", ".join(f"input{index}={value:g}" for index, value in enumerate(values, 1))
            return np.asarray(values, dtype=np.float64), f"{label} ({source})"

        def _apply_reward(self):
            try:
                reward = self._draft_reward()
                self._queue_runtime_command(reward=reward.to_dict())
            except Exception as error:
                self._error(error)

        def _poll_runtime(self, status):
            from .runtime_control import read_runtime_ack
            runtime = status.get("runtime", {})
            if not isinstance(runtime, dict):
                runtime = {}
            if not self._runtime_loaded:
                self._load_runtime_editors()
            live = getattr(self, "live_config_editor", None)
            if live is not None and runtime.get("session_id") and not live._dirty and self._runtime_pending is None:
                source = getattr(self, "_live_config_source", {})
                if (source.get("run") != self.run or source.get("session_id") != runtime.get("session_id")
                        or source.get("revision") != runtime.get("revision")):
                    self._load_live_config()
            if isinstance(runtime.get("reward"), dict):
                changed = self._active_reward != runtime["reward"]
                self._active_reward = dict(runtime["reward"])
                stage_changed = getattr(self, "_reward_preview_stage_key", None) != (
                    status.get("run_id"), status.get("stage_index", 0))
                if changed or stage_changed:
                    self._preview_reward()
            if self._runtime_pending is not None:
                pending = self._runtime_pending
                command = pending["command"]
                ack = read_runtime_ack(pending["run"], command["command_id"])
                if ack is not None:
                    applied = ack.get("status") == "applied"
                    message = (f"{str(ack.get('status', 'unknown')).upper()} · revision {ack.get('revision', '?')} · step {int(ack.get('transitions', 0)):,} · update {int(ack.get('gradient_updates', 0)):,} · {ack.get('applied_at', '')}")
                    if ack.get("error"):
                        message += "\n" + str(ack["error"])
                    self.runtime_status.setText(message)
                    self._append_console("[live tuning] " + message.replace("\n", " | ") + "\n")
                    if applied and pending.get("optimization"):
                        self._optimization_baseline.update(pending["optimization"])
                    if applied and getattr(self, "_editor_source", {}).get("session_id") == ack.get("session_id"):
                        self._editor_source["revision"] = ack["revision"]
                    self._runtime_pending = None
                    if pending.get("config") is not None and self.live_config_editor is not None:
                        if applied:
                            self._load_live_config()      # show what the learner now uses
                            self.live_config_editor._message("✓ Applied by the learner (revision "
                                                             f"{ack.get('revision', '?')}).")
                        else:
                            self.live_config_editor._message("Rejected by the learner: " + str(ack.get("error", "")),
                                                             error=True)
                elif runtime.get("session_id") and runtime["session_id"] != command.get("session_id"):
                    self.runtime_status.setText("Previous learner session ended; its queued change is not confirmed. Load the current settings before retrying.")
                    self._runtime_pending = None
                elif status.get("state", status.get("status")) in {"stopped", "complete", "budget_exhausted", "error", "failed"}:
                    message = ("NOT CONFIRMED · learner ended before an acknowledgement was available. "
                               "Your draft is preserved; check the saved active settings before resubmitting.")
                    self.runtime_status.setText(message)
                    self._append_console("[live tuning] " + message + "\n")
                    self._runtime_pending = None
            active = status.get("state", status.get("status")) in {"training", "running", "initializing"} and bool(runtime.get("session_id"))
            matching_algorithm = recorded_algorithm(status, self._live_algorithm) == self._live_algorithm
            self.optimization_apply.setEnabled(active and matching_algorithm and self._runtime_pending is None)
            self.reward_update.setEnabled(active and self._runtime_pending is None)
            if hasattr(self, "schedule_apply"):
                schedule = runtime.get("schedule")
                self.schedule_label.setText(self._schedule_text(schedule))
                self.schedule_apply.setEnabled(active and self._runtime_pending is None and self._schedule_loaded is not None
                                               and isinstance(schedule, dict) and schedule.get("mode") not in (None, "none"))

        def _start_gui_job(self, operation, payload):
            from .gui_runtime import write_json
            output = self._new_inspection(operation)
            spec = {"operation": operation, "output": str(output), **payload}
            write_json(output / "job.json", spec)
            job = self._spawn(operation, ["-m", "cartpole_rl.research.gui_runtime", "--job", output / "job.json"], output / "console.log")
            self._job_context[job.pid] = {"operation": operation, "output": output, "run": self.run,
                                          "view_generation": self._view_generation}
            self._add_log(output / "console.log")
            return job

        def _rescore_selected(self):
            try:
                if self.episode is None:
                    raise ValueError("Open a recorded episode in the Episode replay tab first")
                self._start_gui_job("rescore", {"episodes": [str(self.episode.path)], "reward": self._draft_reward(enforce_history_capacity=False).to_dict()})
                self.reward_message.setText("Recomputing the selected episode in a separate process…")
            except Exception as error:
                self._error(error)

        def _rescore_all(self):
            try:
                if self.run is None:
                    raise ValueError("Attach a run with recorded episodes first")
                episodes = [path for path in available_episodes(self.run) if not any(part.startswith("rescore_") for part in path.parts)]
                if not episodes:
                    raise ValueError("This run has no completed original recordings to recompute")
                self._start_gui_job("rescore", {"episodes": [str(path) for path in episodes], "reward": self._draft_reward(enforce_history_capacity=False).to_dict()})
                self.reward_message.setText(f"Recomputing {len(episodes):,} recordings in a separate process…")
            except Exception as error:
                self._error(error)

        def _error(self, message):
            self._append_console(f"[error] {message}\n")
            self.statusBar().showMessage(str(message), 15000)
            QtWidgets.QMessageBox.warning(self, "PS600 research", str(message))

        def _task(self, function, done):
            task = _Task(function, self)
            self._tasks.add(task)
            task.result.connect(lambda value: done(value) if not self._closing else None)
            task.failed.connect(lambda message: self._error(message) if not self._closing else None)
            task.finished.connect(lambda: self._task_finished(task))
            task.start()
            return task

        def _task_finished(self, task):
            if self._disposed:
                # dispose() may wait for the native thread after the event
                # loop has stopped. Its queued callback must not touch an
                # already destroyed Qt wrapper when events resume.
                return
            self._tasks.discard(task)
            task.deleteLater()
            if task is self._slice_task:
                self._slice_task = None
                if not self._closing:
                    self.slice_button.setEnabled(True)
            if self._closing and not self._tasks:
                self.close()
                QtWidgets.QApplication.instance().quit()

        def _select_start_algorithm(self, algorithm):
            self.algorithm_combo.blockSignals(True)
            self.algorithm_combo.setCurrentIndex(self.algorithm_combo.findData(algorithm))
            self.algorithm_combo.blockSignals(False)

        def _load_start_algorithm_from_config(self):
            """Read only the next-run draft; attached live editors have their own source."""
            if not self.algorithm_combo.isEnabled() or self.resume_edit.text().strip():
                return
            try:
                from .config import load_config
                config = load_config(Path(self.config_edit.text()).expanduser())
                self._select_start_algorithm(config.algorithm)
                if self.run is None:
                    self._load_runtime_editors()
            except Exception:
                # Invalid drafts are reported when validated or started, not on
                # every keystroke in a path field.
                return

        def _update_algorithm_lock(self, *_):
            """Only an unused destination without a resume may choose an algorithm."""
            if not hasattr(self, "algorithm_combo"):
                return
            QtCore.QTimer.singleShot(0, self._refresh_network_editor_lock)
            resume = self.resume_edit.text().strip()
            if resume:
                path = Path(resume).expanduser()
                metadata = read_complete_json(path.with_suffix(".json")) or {}
                known = metadata.get("algorithm")
                if known is None and metadata.get("kind") == "training":
                    known = "sac"  # Complete pre-selection training sidecars.
                destination = Path(self.run_edit.text()).expanduser().resolve()
                if self._starting_algorithm is not None and self._starting_algorithm[0] == destination:
                    launched = read_complete_json(destination / "status.json")
                    if launched is not None:
                        known = recorded_algorithm(launched, known or "sac")
                self._select_start_algorithm(known if known in ALGORITHM_NAMES else None)
                self.algorithm_combo.setEnabled(False)
                self.algorithm_combo.setToolTip("Locked: resume uses the algorithm embedded in the checkpoint. The learner verifies its complete configuration before starting.")
                return
            destination = Path(self.run_edit.text()).expanduser().resolve()
            starting = self._starting_algorithm
            if starting is not None and starting[0] == destination:
                self._select_start_algorithm(starting[1])
                self.algorithm_combo.setEnabled(False)
                return
            status = read_complete_json(destination / "status.json")
            saved = read_complete_json(destination / "config.json")
            if saved is None and (destination / "config.yaml").is_file():
                try:
                    from .config import load_config
                    saved = {"algorithm": load_config(destination / "config.yaml").algorithm}
                except Exception:
                    saved = {}
            if status is not None or saved is not None or (destination / "metadata.json").is_file():
                algorithm = recorded_algorithm(status or {}, recorded_algorithm(saved or {}))
                self._select_start_algorithm(algorithm)
                self.algorithm_combo.setEnabled(False)
                self.algorithm_combo.setToolTip("Locked for this saved run. Choose New experiment to select an algorithm for a fresh run.")
            else:
                self.algorithm_combo.setEnabled(True)
                if self.algorithm_combo.currentData() not in ALGORITHM_NAMES:
                    self._select_start_algorithm("sac")
                self.algorithm_combo.setToolTip("Choose once before Start learner. SAC lexicographic adds known elapsed episode time (no hidden velocity/state). Live tuning exposes this algorithm's supported parameters.")

        def _new_algorithm_selected(self, *_):
            if not self.algorithm_combo.isEnabled():
                return
            if self.algorithm_combo.currentData() == "sac_lexicographic":
                self.statusBar().showMessage("SAC lexicographic uses the configured plant and adds elapsed episode fraction to the actor's observations.", 15000)
            if self.run is None and hasattr(self, "optimization_fields"):
                self._load_runtime_editors()

        def _browse_config(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Research configuration", str(self.project_root / "configs"), "Configuration (*.yaml *.yml *.json)")
            if path:
                self.config_edit.setText(path)
                try:
                    from .config import load_config
                    config = load_config(path)
                    self._load_start_algorithm_from_config()
                    self.device_combo.setCurrentText(config.training.device)
                    self._set_learner_device(config.training.learner_device)
                    self.steps_spin.setValue(config.training.total_transitions)
                    self._manual_reset()
                except Exception as error:
                    self._error(error)

        def _edit_networks(self):
            try:
                from .new_run_gui import NetworkRestartEditor
                editor = getattr(self, "_network_editor", None)
                if editor is None:
                    editor = NetworkRestartEditor(self.config_edit.text(), project_root=self.project_root, parent=self)
                    editor.configuration_selected.connect(self._use_schedule_configuration)
                    self._network_editor = editor
                self._refresh_network_editor_lock()
                editor.show(); editor.raise_(); editor.activateWindow()
            except Exception as error:
                self._error(error)

        def _refresh_network_editor_lock(self):
            """Architecture/restarts are fixed once a destination is launched, saved or resumed."""
            editor = getattr(self, "_network_editor", None)
            if editor is None or not hasattr(self, "algorithm_combo"):
                return
            locked = not self.algorithm_combo.isEnabled()
            if locked != editor.locked:
                editor.set_locked(locked, "Read-only: the selected destination is launched, saved or resumed; its "
                                          "architecture and restart settings are fixed. Choose New experiment to edit.")

        def _edit_schedule(self):
            try:
                from .schedule_editor import ScheduleEditor
                editor = getattr(self, "_schedule_editor", None)
                if editor is None:
                    editor = ScheduleEditor(self.config_edit.text(), project_root=self.project_root, parent=self)
                    editor.configuration_selected.connect(self._use_schedule_configuration)
                    self._schedule_editor = editor
                editor.show(); editor.raise_(); editor.activateWindow()
            except Exception as error:
                self._error(error)

        def _edit_configuration(self):
            try:
                from .config_editor import ConfigurationEditor
                editor = getattr(self, "_configuration_editor", None)
                current = self.config_edit.text().strip() or None
                if editor is None:
                    editor = ConfigurationEditor(current, project_root=self.project_root, parent=self)
                    editor.configuration_selected.connect(self._use_schedule_configuration)
                    self._configuration_editor = editor
                elif current and editor.source_path is not None and Path(current).resolve() != editor.source_path.resolve():
                    if editor._confirm_discard():
                        editor.load(current)
                editor.show(); editor.raise_(); editor.activateWindow()
            except Exception as error:
                self._error(error)

        def _use_schedule_configuration(self, path):
            try:
                from .config import load_config
                config = load_config(path)
                self.config_edit.setText(str(Path(path).resolve()))
                self.resume_edit.clear()
                self.run_edit.setText(str(unused_run_path(Path(self.run_edit.text()))))
                self.device_combo.setCurrentText(config.training.device)
                self._set_learner_device(config.training.learner_device)
                self.steps_spin.setValue(config.training.total_transitions)
                self._starting_algorithm = None
                self._update_algorithm_lock()
                self._load_start_algorithm_from_config()
                self._append_console("[schedule] Selected a validated configuration and prepared a fresh run directory. Press Start learner to start the new experiment. Existing learners continue independently.\n")
            except Exception as error:
                self._error(error)

        def _browse_run(self):
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Attach to a run", self.run_edit.text())
            if path:
                self.run_edit.setText(path); self._attach_run()

        def _browse_resume(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Full training checkpoint", self.run_edit.text(), "Research checkpoint (*.pt)")
            if path:
                self.resume_edit.setText(path)
                candidate = Path(path).parent.parent / "config.yaml"
                if candidate.is_file():
                    self.config_edit.setText(str(candidate))
                self._update_algorithm_lock()

        def _use_best_checkpoint(self):
            """Prepare an immutable checkpoint branch while the learner runs."""
            try:
                source = self.run or Path(self.run_edit.text()).expanduser().resolve()
                selected = best_checkpoint_reference(source)
                checkpoint = selected["training_checkpoint_path"]
                destination = unused_run_path(selected["run_dir"])
                self.resume_edit.setText(str(checkpoint))
                self.run_edit.setText(str(destination))
                source_config = selected["run_dir"] / "config.yaml"
                if source_config.is_file():
                    self.config_edit.setText(str(source_config))
                # Best pairs may predate the source's current step. Continue
                # toward its original requested endpoint when known, rather
                # than accidentally adding another complete 100M budget.
                metadata = read_complete_json(selected["run_dir"] / "metadata.json") or {}
                initial, requested = metadata.get("initial_transitions"), metadata.get("requested_additional_transitions")
                captured = selected["identity"].get("transitions")
                if all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                       for value in (initial, requested, captured)):
                    remaining = initial + requested - captured
                    if remaining > 0:
                        self.steps_spin.setValue(remaining)
                label = progress_label(selected["identity"])
                self._append_console(f"[best checkpoint] Prepared {selected['snapshot_id']} · {label}\n"
                                     f"Full checkpoint: {checkpoint}\nNew run: {destination}\n"
                                     f"Additional transitions: {self.steps_spin.value():,}. Press Start learner to begin.\n")
                self.statusBar().showMessage(f"Best checkpoint selected · {label} · new run ready; press Start learner", 15000)
                self.tabs.setCurrentIndex(0)
                self._update_algorithm_lock()
            except Exception as error:
                self._error(error)

        def _attach_run(self):
            self.run = Path(self.run_edit.text()).expanduser().resolve()
            try:
                self.run_registry.remember_run(self.run)
            except (OSError, RuntimeError) as error:
                self._append_console(f"[run manager] Could not remember this folder: {error}\n")
            self._view_generation += 1
            self.last_status = {}; self._snapshot_files = []; self._episode_files = []
            self._snapshot_roles = {}
            self._pending_snapshot_choices = None
            self._pending_replay = None
            self._runtime_loaded = False
            self._optimization_baseline = {}
            if self._runtime_pending is not None and self._runtime_pending["run"] != self.run:
                self._runtime_pending = None
            self._metric_history.clear(); self._log_offsets.clear(); self._episode_steps = None
            self.adaptive_panel.set_run(self.run)
            self.search_panel.set_run(self.run)
            self.training_plot_tabs.setTabVisible(self.adaptive_tab_index, False)
            self.training_plot_tabs.setTabVisible(self.search_tab_index, False)
            self.runtime_tab.setEnabled(True)
            self.snapshot_combo.clear(); self.inspector_snapshot.clear(); self.episode_list.clear()
            self.manual_policy_combo.clear(); self.manual_policy_combo.addItem("Latest complete policy (resolved when clicked)", "__latest__")
            self.metrics_table.setRowCount(0); self._update_metric_plots()
            self.run_summary.setText("Waiting for published run status.")
            self.active_dynamics_label.setText("Phase, episode delay/friction ranges and operating clearance appear here.")
            self.best_checkpoint_button.setEnabled((self.run / "best" / "latest.json").is_file())
            self.learning_rate_label.setText("Learning-rate telemetry appears when the learner publishes it.")
            self._last_lr_signature = None
            self.console.clear(); self.log_combo.clear(); self.log_combo.addItems(["learner.log", "evaluator.log"])
            for job in self._jobs:
                if job.log_path.is_relative_to(self.run) and job.kind not in ("learner", "hyperparameter search"):
                    self.log_combo.addItem(str(job.log_path))
            self._append_console(f"[viewer] Attached to {self.run}\n")
            config = self.run / "config.yaml"
            if config.is_file():
                self.config_edit.setText(str(config))
                try:
                    from .config import load_config
                    training = load_config(config).training
                    device = training.device
                    if self.device_combo.findText(device) < 0:
                        self.device_combo.addItem(device)
                    self.device_combo.setCurrentText(device)
                    self._set_learner_device(training.learner_device)
                except Exception as error:
                    self._append_console(f"[viewer] Could not read attached configuration: {error}\n")
            self._metric_history.extend(read_training_metric_history(self.run / "metrics.csv"))
            self._update_metric_plots()
            self.statusBar().showMessage(f"Watching {self.run}")
            self._poll_run()
            self._update_algorithm_lock()

        def _new_experiment(self):
            self._starting_algorithm = None
            self.run_edit.setText(str(unused_run_path(Path(self.run_edit.text()))))
            self.resume_edit.clear()
            self._update_algorithm_lock()
            self.tabs.setCurrentIndex(0)
            self._append_console("[new experiment] Prepared a fresh run directory. Choose the algorithm, then press Start learner. The attached learner continues independently.\n")
            self.statusBar().showMessage("New experiment ready: choose an algorithm, then Start learner", 15000)
            self._refresh_start_guard()

        def _refresh_start_guard(self):
            """Refresh the start/stop controls now (startup, after a launch or a stop request)."""
            if self._closing:
                return
            self._guard_generation += 1  # a listing still running on the worker is now stale
            try:
                rows = self.run_registry.list_runs(details=False)
            except Exception as error:
                self._apply_start_guard(None, error)
            else:
                self._apply_start_guard(rows, None)

        def _poll_start_guard(self):
            """Per-poll refresh: the run listing runs on a worker thread and is applied on a later poll."""
            if self._closing:
                return
            if self._guard_future is not None:
                future, generation = self._guard_future
                if not future.done():
                    return
                self._guard_future = None
                if generation == self._guard_generation:
                    error = future.exception()
                    self._apply_start_guard(None if error else future.result(), error)
            try:
                future = self._guard_executor.submit(self.run_registry.list_runs, details=False)
            except RuntimeError:  # executor shut down while closing
                return
            self._guard_future = (future, self._guard_generation)

        def _apply_start_guard(self, rows, failure):
            try:
                if failure is not None:
                    raise failure
                self._manager_runs = rows
                active = [row for row in self._manager_runs if row["blocks_start"]]
                self.start_training_button.setEnabled(not active)
                self.search_setup_button.setEnabled(not active)
                self.start_training_button.setToolTip(
                    "An active/starting learner already exists. Open Run manager to attach, stop, or explicitly allow a parallel launch."
                    if active else "Start one learner in the prepared run directory.")
                self.run_manager_note.setText(
                    f"{len(active)} learner(s) active / starting · use Run manager to attach or stop."
                    if active else "No learner active · one at a time. Closing this viewer keeps training running.")
                self.run_manager_note.setToolTip(self.run_manager_note.text())
                attached = next((row for row in self._manager_runs if self.run is not None and
                                 Path(row["run_dir"]) == self.run), None)
                self.stop_training_button.setEnabled(bool(attached and attached["can_stop"]))
            except Exception as error:
                self.start_training_button.setEnabled(False)
                self.search_setup_button.setEnabled(False)
                self.stop_training_button.setEnabled(False)
                self.run_manager_note.setText("Run manager unavailable; startup paused until process ownership can be checked.")
                self.run_manager_note.setToolTip(str(error))

        def _show_run_manager(self):
            from .run_manager_gui import RunManagerDialog
            if self._run_manager_dialog is None:
                self._run_manager_dialog = RunManagerDialog(self.run_registry,
                    attach=self._attach_managed_run, show_log=self._show_managed_log,
                    replay=self._replay_managed_run, start_prepared=self._start_training,
                    renamed=self._managed_run_renamed, parent=self)
            dialog = self._run_manager_dialog
            dialog.refresh()
            if dialog.selected() is None:
                if self.run is not None:
                    dialog.select_run(self.run)
                if dialog.selected() is None and dialog.rows:
                    dialog.select_run(dialog.rows[0]["run_dir"])
            dialog.show(); dialog.raise_(); dialog.activateWindow()

        def _show_search_setup(self):
            from .hpo_gui import SearchSetupDialog
            if self._search_setup_dialog is None:
                directory = Path(self.run_edit.text()).expanduser().parent / f"hpo_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
                self._search_setup_dialog = SearchSetupDialog(project_root=self.project_root,
                    training_path=self.config_edit.text(), output=directory,
                    device=self.device_combo.currentText(), parent=self)
                self._search_setup_dialog.launch_requested.connect(self._start_search)
            dialog = self._search_setup_dialog
            dialog.show(); dialog.raise_(); dialog.activateWindow()

        def _start_search(self, request):
            reservation = None
            try:
                from .hpo_gui import prepare_search_request
                request = prepare_search_request(request["training_path"], request["search_path"],
                    request.get("benchmark_path") or "", request["output"], request["device"])
                run = Path(request["output"])
                reservation = self.run_registry.reserve_launch(run, request["algorithm"], stop_file=run / "STOP")
                args = [self.project_root / "research_sweep.py", "--config", request["training_path"],
                    "--search-config", request["search_path"], "--output", run, "--device", request["device"],
                    "--run-manager-root", self.run_registry.root, "--reservation-token", reservation]
                if request["benchmark_path"]:
                    args.extend(["--benchmark-config", request["benchmark_path"]])
                job = self._spawn("hyperparameter search", args, run / "learner.log")
                self.run_registry.bind_launch(reservation, job.pid)
                self._learner_launches[job.pid] = reservation
                self._starting_algorithm = (run, request["algorithm"])
                self.run_edit.setText(str(run)); self.resume_edit.clear()
                self._attach_run()
                self._refresh_start_guard()
                if self._search_setup_dialog is not None:
                    self._search_setup_dialog.message.setText("Search started. The dashboard follows the study; Stop attached search saves progress. Closing this dialog keeps it running.")
                    self._search_setup_dialog.launch_button.setEnabled(False)
                return True
            except RunConflict as error:
                self._append_console(f"[run manager] {error}\n")
                self._refresh_start_guard(); self._show_run_manager()
                return False
            except Exception as error:
                if reservation is not None:
                    self.run_registry.cancel_launch(reservation)
                self._error(error); self._refresh_start_guard()
                return False

        def _attach_managed_run(self, run):
            self.run_edit.setText(str(run)); self._attach_run()
            self.tabs.setCurrentIndex(0)

        def _managed_run_renamed(self, old, new):
            """A saved run's folder was renamed in Run manager: follow it if it is attached."""
            old, new = Path(old).resolve(), Path(new).resolve()
            if self.run is not None and Path(self.run).resolve() == old:
                self._attach_managed_run(new)
            elif Path(self.run_edit.text()).expanduser().resolve() == old:
                self.run_edit.setText(str(new))

        def _show_managed_log(self, run):
            self._attach_managed_run(run)
            self._add_log(Path(run) / "learner.log")
            self._poll_run()

        def _replay_managed_run(self, run):
            self._attach_managed_run(run)
            self._replay_latest_policy()

        def _spawn(self, kind, args, log):
            job = launch_detached(args, project_root=self.project_root, log_path=log, kind=kind)
            self._jobs.append(job)
            self._append_console(f"[{kind}] Started independent process {job.pid}. Log: {job.log_path}\n")
            return job

        def _open_fitting_gui(self):
            try:
                args = [self.project_root / "simulator_fit_gui.py"]
                configuration = Path(self.config_edit.text()).expanduser()
                if configuration.is_file():
                    args.extend(["--config", configuration.resolve()])
                log = self.project_root / "gui_jobs" / f"simulator_fit_{uuid.uuid4().hex[:12]}.log"
                self._spawn("simulator fit", args, log)
            except Exception as error:
                QtWidgets.QMessageBox.warning(self, "Cannot open simulator fitting", str(error))

        def _set_learner_device(self, device):
            device = device or "same"
            if self.learner_device_combo.findText(device) < 0:
                self.learner_device_combo.addItem(device)
            self.learner_device_combo.setCurrentText(device)

        def _start_training(self, checked=False, *, allow_parallel=False):
            reservation = None
            try:
                from .config import load_config
                resume = Path(self.resume_edit.text()).expanduser().resolve() if self.resume_edit.text().strip() else None
                config_path = Path(self.config_edit.text()).expanduser().resolve()
                if resume is None:
                    selected = self.algorithm_combo.currentData()
                    if selected not in ALGORITHM_NAMES:
                        raise ValueError("Choose a learning algorithm before starting a new run")
                    new_run_configuration(load_config(config_path), selected)
                elif not resume.is_file():
                    raise ValueError("The selected full training checkpoint does not exist")
                run = Path(self.run_edit.text()).expanduser().resolve()
                if any(job.kind == "learner" and job.log_path.parent == run and job.process.poll() is None for job in self._jobs):
                    raise ValueError("A learner started by this viewer is already running in that directory")
                reservation = self.run_registry.reserve_launch(run,
                    selected if resume is None else self.algorithm_combo.currentData() or "checkpoint",
                    stop_file=run / "STOP", allow_parallel=allow_parallel)
                args = [self.project_root / "research_train.py", "--output", run,
                        "--device", self.device_combo.currentText(),
                        "--learner-device", self.learner_device_combo.currentText(),
                        "--steps", str(self.steps_spin.value()), "--stop-file", run / "STOP",
                        "--run-manager-root", self.run_registry.root, "--launch-token", reservation]
                if allow_parallel:
                    args.append("--allow-parallel")
                if resume is not None:
                    args += ["--resume", resume]
                else:
                    args += ["--config", config_path, "--algorithm", selected]
                job = self._spawn("learner", args, run / "learner.log")
                self.run_registry.bind_launch(reservation, job.pid)
                self._learner_launches[job.pid] = reservation
                self._starting_algorithm = (run, selected if resume is None else None)
                self._update_algorithm_lock()
                self._attach_run()
                self._refresh_start_guard()
                return True
            except RunConflict as error:
                self._append_console(f"[run manager] {error}\n")
                self._refresh_start_guard()
                self._show_run_manager()
                return False
            except Exception as error:
                if reservation is not None:
                    self.run_registry.cancel_launch(reservation)
                self._error(error)
                self._refresh_start_guard()
                return False

        def _stop_training(self):
            try:
                run = self.run or Path(self.run_edit.text()).expanduser().resolve()
                row = next((row for row in self.run_registry.list_runs() if Path(row["run_dir"]) == run), None)
                if row is None:
                    raise ValueError("Attach to a verified active learner in Run manager before requesting Stop")
                self.run_registry.request_stop(row["entry_id"])
                self._append_console("[learner] Cooperative stop requested; wait for its saved-checkpoint status.\n")
                self._refresh_start_guard()
            except Exception as error:
                self._error(error)

        def _selected_snapshot(self, combo=None):
            combo = self.snapshot_combo if combo is None else combo
            value = combo.currentData()
            if not value:
                raise ValueError("Attach a run with a published actor snapshot first")
            if value == "__latest__":
                if self.run is None:
                    raise ValueError("Attach a run first")
                return latest_published_snapshot(self.run)
            return Path(value)

        def _refresh_policies(self):
            if self.run is None:
                return
            self._pending_snapshot_choices = (available_snapshots(self.run), snapshot_roles(self.run))
            self._sync_snapshot_choices(*self._pending_snapshot_choices)

        def _sync_snapshot_choices(self, snapshots, roles):
            pending = False
            for combo in (self.snapshot_combo, self.inspector_snapshot, self.manual_policy_combo):
                # Never change row geometry/order under an open popup or force
                # the cursor away from a selected immutable policy.
                if combo.view().isVisible():
                    pending = True
                    continue
                previous = combo.currentData()
                combo.blockSignals(True)
                try:
                    allowed = {str(path) for path in snapshots}
                    for index in range(combo.count() - 1, -1, -1):
                        if combo.itemData(index) not in allowed and combo.itemData(index) != "__latest__":
                            combo.removeItem(index)
                    for path in snapshots:
                        metadata = read_complete_json(path.with_suffix(".json")) or {}
                        prefix = "/".join(roles.get(path.name, []))
                        progress = progress_label(metadata)
                        label = (f"[{prefix}] " if prefix else "") + algorithm_label(recorded_algorithm(metadata)) + " · " + (progress or path.stem)
                        label += f" · {policy_friction_label(metadata)}"
                        found = combo.findData(str(path))
                        if found < 0:
                            combo.addItem(label, str(path)); found = combo.count() - 1
                        else:
                            combo.setItemText(found, label)
                        combo.setItemData(found, path.name + "\n" + str(path), QtCore.Qt.ItemDataRole.ToolTipRole)
                    selected = combo.findData(previous)
                    if self.follow_snapshot.isChecked() and combo is self.snapshot_combo:
                        try:
                            selected = combo.findData(str(latest_published_snapshot(self.run)))
                        except ValueError:
                            pass
                    if selected >= 0:
                        combo.setCurrentIndex(selected)
                    elif combo.count():
                        combo.setCurrentIndex(combo.count() - 1)
                finally:
                    combo.blockSignals(False)
            self._snapshot_files = list(snapshots); self._snapshot_roles = dict(roles)
            self._pending_snapshot_choices = (list(snapshots), dict(roles)) if pending else None

        def _new_inspection(self, prefix):
            if self.run is None:
                raise ValueError("Attach a run first")
            return self.run / "inspection" / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"

        def _evaluate_snapshot(self):
            try:
                snapshot = self._selected_snapshot()
                output = self._new_inspection("test")
                args = [self.project_root / "research_evaluate.py", "--snapshot", snapshot, "--output", output,
                        "--episodes", str(self.eval_episodes.value()), "--seed", str(self.eval_seed.value()), "--device", "cpu"]
                if self.override_friction.isChecked():
                    args += ["--friction-scale", str(self.test_friction.value())]
                self._spawn("evaluation", args, output / "console.log")
                self._add_log(output / "console.log")
            except Exception as error:
                self._error(error)

        def _auto_latest_toggled(self, enabled):
            # The Simulator tab and Episode replay tab checkboxes are one setting.
            for box in (getattr(self, "auto_latest_policy", None), getattr(self, "auto_latest_replay", None)):
                if box is not None and box.isChecked() != enabled:
                    box.blockSignals(True); box.setChecked(enabled); box.blockSignals(False)
            self._auto_policy_snapshot = None
            self._auto_manual_pending = None
            if enabled:
                self.follow_replay.setChecked(True)
                if self.manual_mode.currentIndex() != 1 and not self.manual_running:
                    self.manual_mode.setCurrentIndex(1)
                try:
                    self._auto_policy_tick()
                except Exception as error:
                    self._error(error)

        def _auto_policy_tick(self):
            """Simulate every newly published policy; show it without interrupting a playing episode.

            New episodes are listed in the Episode replay tab (followed there like evaluations). The
            Simulator tab takes a new episode once its current one has played to the end, and
            plays the last one again while there is nothing newer.
            """
            box = getattr(self, "auto_latest_policy", None)
            if box is None or not box.isChecked() or self.run is None or self._closing:
                return
            busy = any(context.get("operation") == "policy_replay" and context.get("run") == self.run
                       for context in self._job_context.values())
            if not busy:
                try:
                    latest = latest_published_snapshot(self.run).resolve()
                except ValueError:
                    latest = None
                if latest is not None and latest != getattr(self, "_auto_policy_snapshot", None):
                    # Remember it before launching, so a failing snapshot is not retried every second.
                    self._auto_policy_snapshot = latest
                    self._simulate_policy(latest, latest=True, automatic=True)
            if self.manual_mode.currentIndex() != 1:
                return
            episode = self._manual_episode
            finished = episode is None or self._manual_episode_index >= episode.sample_count - 1
            if self.manual_running or not finished:
                return                                   # playing, or paused/rewound by the user
            pending = getattr(self, "_auto_manual_pending", None)
            if pending is not None:
                self._auto_manual_pending = None
                path, snapshot = pending
                try:
                    self._manual_episode = load_episode(path)
                except Exception as error:
                    self.statusBar().showMessage(f"Keeping previous policy episode: {error}", 5000)
                    return
                self._manual_episode_snapshot = snapshot
            elif episode is None:
                return
            self._manual_reset()
            self.manual_info.setText("AUTO · " + self.manual_info.text())
            self.manual_running = True; self.manual_start.setText("Pause")
            self.manual_last_tick = time.perf_counter()

        AUTO_EPISODES_KEPT = 30

        def _prune_automatic_episodes(self):
            """Keep only the newest automatic latest-policy episodes (one is made per published policy)."""
            folders = sorted((self.run / "inspection").glob("latest_policy_*"))
            in_use = [Path(str(path)).resolve() for path in (
                getattr(getattr(self, "episode", None), "path", None),
                getattr(getattr(self, "comparison", None), "path", None),
                getattr(self._manual_episode, "path", None)) if path is not None]
            for folder in folders[:-self.AUTO_EPISODES_KEPT]:
                if any(folder.resolve() in path.parents for path in in_use):
                    continue
                shutil.rmtree(folder, ignore_errors=True)

        def _simulate_policy(self, snapshot, *, latest=False, automatic=False, training=None):
            """Simulate one recorded episode of ``snapshot`` in a separate CPU process.

            ``training`` (default: ``automatic``) runs the snapshot's own training
            dynamics: friction and delay drawn from its stage, its episode length and
            reward inputs. The Simulator tab's inspection boxes are then ignored, so the
            Episode replay tab shows the same simulator the learner trains on.
            """
            training = automatic if training is None else training
            # Pin the complete immutable file before launching; learner pointer
            # changes cannot replace the policy used by this episode.
            if any(context.get("operation") == "policy_replay" and context.get("run") == self.run
                   for context in self._job_context.values()):
                raise ValueError("A policy episode is already being generated for this run")
            snapshot = Path(snapshot).resolve()
            if not snapshot.is_file() or not snapshot.with_suffix(".json").is_file():
                raise ValueError("The selected policy is not completely published")
            if automatic:
                self._prune_automatic_episodes()
            output = self._new_inspection("latest_policy" if automatic else "policy_replay")
            args = [self.project_root / "research_evaluate.py", "--snapshot", snapshot, "--output", output,
                    "--episodes", "1", "--record-episodes", "1", "--seed", str(self.eval_seed.value()), "--device", "cpu"]
            if not training:
                # Inspection episodes use the Friction fraction box, which defaults to the
                # middle of the current stage's friction range, and the optional overrides.
                args += ["--friction-scale", f"{self.manual_friction.value():.6g}"]
                text = self.manual_reward_inputs.text().replace(",", " ").split()
                if text:
                    try:
                        values = [float(value) for value in text]
                    except ValueError:
                        raise ValueError("Reward inputs: give numbers separated by spaces, or leave it empty") from None
                    args += ["--reward-inputs", *[f"{value:.9g}" for value in values]]
                # Optional inspection timing: a set duration keeps the target changing (tracking task).
                if self.manual_duration.value() > 0:
                    args += ["--episode-seconds", f"{self.manual_duration.value():.6g}"]
                if self.manual_reference_period.value() > 0:
                    args += ["--reference-period", f"{self.manual_reference_period.value():.6g}"]
            job = self._spawn("policy replay", args, output / "console.log")
            self._job_context[job.pid] = {"operation": "policy_replay", "output": output, "run": self.run,
                                          "snapshot": snapshot, "view_generation": self._view_generation,
                                          "automatic": automatic}
            self.manual_policy_button.setEnabled(False); self.replay_latest_button.setEnabled(False)
            self.replay_feasible_button.setEnabled(False)
            if automatic:
                # Background work: the views keep playing; no log tab per episode.
                return
            self._add_log(output / "console.log")
            self.manual_running = False; self.manual_start.setText("Start")
            self.manual_mode.setCurrentIndex(1)
            self.manual_info.setText("GENERATING EPISODE in an independent CPU process · " + progress_label(read_complete_json(snapshot.with_suffix(".json")) or {}) + "\n" + snapshot.name)
            self._show_page(self.manual_tab)

        def _simulate_selected_policy(self):
            try:
                self._simulate_policy(self._selected_snapshot(self.manual_policy_combo))
            except Exception as error:
                self._error(error)

        def _replay_latest_policy(self, training=False):
            try:
                if self.run is None:
                    raise ValueError("Attach a run first")
                self._simulate_policy(latest_published_snapshot(self.run), latest=True, training=training)
            except Exception as error:
                self._error(error)

        def _sync_stage_friction(self, status):
            """Default the friction boxes to the middle of the current stage's range.

            A box follows the stage (and stage changes) until the user edits it; an edited value is kept.
            """
            middle = stage_friction_midpoint(status)
            if middle is None:
                return
            automatic = self.__dict__.setdefault("_automatic_friction", {})
            for name in ("manual_friction", "test_friction"):
                box = getattr(self, name, None)
                if box is None:
                    continue
                previous = automatic.get(name)
                if previous is not None and abs(box.value() - previous) > 1e-9:
                    continue                      # edited by the user: keep it
                if previous is None or abs(previous - middle) > 1e-9:
                    box.setValue(middle)
                automatic[name] = box.value()
            self.manual_friction.setToolTip(
                f"Friction for policy and manual simulations, as a fraction of the target model. "
                f"Defaults to {100 * middle:g}% of target, the middle of the current stage's friction range.")

        def _export_for_hardware(self, *, best: bool, ask_path: bool = True):
            """Export the selected (or best) actor with hardware_export.py in an independent process."""
            try:
                if self.run is None:
                    raise ValueError("Attach a run first")
                if best:
                    snapshot, role = best_policy_snapshot(self.run)
                else:
                    snapshot, role = self._selected_snapshot(), "selected"
                    if snapshot.suffix == ".json":
                        snapshot = snapshot.with_suffix(".pt")
                output = hardware_export_path(self.project_root, self.run, snapshot)
                if ask_path:
                    chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                        self, f"Export {role} policy for hardware", str(output), "Policy bundle (*.npz)")
                    if not chosen:
                        return
                    output = Path(chosen)
                    if output.suffix.lower() != ".npz":
                        output = output.with_suffix(".npz")
                log = self.project_root / "gui_jobs" / f"hardware_export_{uuid.uuid4().hex[:12]}.log"
                job = self._spawn("hardware export", [self.project_root / "hardware_export.py", "--snapshot", snapshot,
                                                      "--output", output], log)
                self._job_context[job.pid] = {"operation": "hardware_export", "output": output, "run": self.run,
                                              "snapshot": snapshot, "role": role}
                self._append_console(f"[hardware export] {role} actor {snapshot.name} → {output}\n")
            except Exception as error:
                self._error(error)

        def _replay_best_feasible_policy(self):
            try:
                if self.run is None:
                    raise ValueError("Attach a run first")
                self._simulate_policy(best_feasible_snapshot(self.run), latest=True)
            except Exception as error:
                self._error(error)

        def _compare_snapshots(self):
            try:
                if len(self._snapshot_files) < 2:
                    raise ValueError("At least two published snapshots are needed for comparison")
                dialog = QtWidgets.QDialog(self); dialog.setWindowTitle("Compare snapshots under identical tests"); dialog.resize(620, 430)
                layout = QtWidgets.QVBoxLayout(dialog)
                layout.addWidget(QtWidgets.QLabel("Select at least two snapshots. Every policy uses the same seeds and friction levels."))
                listing = QtWidgets.QListWidget(); listing.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
                for path in self._snapshot_files:
                    metadata = read_complete_json(path.with_suffix(".json")) or {}
                    label = f"{metadata.get('transitions', '?'):,} transitions" if isinstance(metadata.get('transitions'), int) else path.stem
                    label += f" / {policy_friction_label(metadata)} / " + ", ".join(self._snapshot_roles.get(path.name, []))
                    item = QtWidgets.QListWidgetItem(label + "\n" + path.name); item.setData(QtCore.Qt.ItemDataRole.UserRole, str(path)); listing.addItem(item)
                layout.addWidget(listing)
                friction = QtWidgets.QLineEdit("0 0.5 1"); layout.addWidget(QtWidgets.QLabel("Test friction fractions, separated by spaces")); layout.addWidget(friction)
                buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
                buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
                if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    return
                snapshots = [item.data(QtCore.Qt.ItemDataRole.UserRole) for item in listing.selectedItems()]
                levels = [float(value) for value in friction.text().split()]
                if len(snapshots) < 2 or not levels or any(not math.isfinite(level) or not 0 <= level <= 1 for level in levels):
                    raise ValueError("Choose at least two snapshots and friction fractions within 0..1")
                output = self._new_inspection("comparison")
                args = [self.project_root / "research_compare.py", "--snapshots", *snapshots,
                        "--output", output, "--seed", str(self.eval_seed.value()), "--episodes", str(self.eval_episodes.value()),
                        "--friction-scales", *map(str, levels)]
                self._spawn("comparison", args, output / "console.log"); self._add_log(output / "console.log")
            except Exception as error:
                self._error(error)

        def _compare_adaptive_policies(self):
            try:
                if self.run is None or not isinstance(self.last_status.get("adaptive"), dict):
                    raise ValueError("Attach an adaptive run before comparing its best and latest policies")
                if any(context.get("operation") == "adaptive_comparison" and context.get("run") == self.run
                       for context in self._job_context.values()):
                    raise ValueError("A best/latest comparison for this run is already in progress")
                latest_published_snapshot(self.run)
                best_checkpoint_reference(self.run)
                identity = f"compare_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
                output = self.run / "comparisons" / identity
                log = self.run / "gui_jobs" / f"{identity}.log"
                job = self._spawn("best/latest comparison", [self.project_root / "research_compare.py",
                    "--run", self.run, "--output", output, "--device", "cpu"], log)
                self._job_context[job.pid] = {"operation": "adaptive_comparison", "run": self.run,
                    "view_generation": self._view_generation, "output": output}
                self.adaptive_panel.comparison_started(output)
                self._add_log(log)
                return True
            except Exception as error:
                self._error(error)
                return False

        def _start_tensorboard(self):
            try:
                if self.run is None:
                    raise ValueError("Attach a run first")
                self._spawn("tensorboard", ["-m", "tensorboard.main", "--logdir", self.run / "tensorboard", "--host", "127.0.0.1", "--port", "6006"], self.run / "tensorboard.log")
                self._add_log(self.run / "tensorboard.log")
                self._append_console("[tensorboard] Open http://127.0.0.1:6006 in your browser.\n")
            except Exception as error:
                self._error(error)

        def _add_log(self, path):
            text = str(path)
            if self.log_combo.findText(text) < 0:
                self.log_combo.addItem(text)
            self.log_combo.setCurrentText(text)

        def _poll_run(self):
            # Timer callbacks must not throw through Qt's event dispatcher;
            # malformed/temporarily unavailable telemetry is an observer error.
            try:
                self._poll_run_inner()
                self._auto_policy_tick()
                self._last_poll_error = None
            except Exception as error:
                message = f"[viewer] Polling kept the last valid display: {type(error).__name__}: {error}"
                if getattr(self, "_last_poll_error", None) != message:
                    self._append_console(message + "\n")
                    self._last_poll_error = message
                self.statusBar().showMessage(message, 5000)

        def _poll_run_inner(self):
            if self._closing:
                return
            self._poll_start_guard()
            if self.run is None:
                return
            status = read_complete_json(self.run / "status.json", self.last_status)
            self.best_checkpoint_button.setEnabled((self.run / "best" / "latest.json").is_file())
            replay_busy = any(context.get("operation") == "policy_replay" and context.get("run") == self.run
                              for context in self._job_context.values())
            self.replay_feasible_button.setEnabled(not replay_busy and (self.run / "snapshots" / "best_feasible.json").is_file())
            self._update_multiobjective_status(status or {})
            adaptive = isinstance((status or {}).get("adaptive"), dict)
            search = (status or {}).get("kind") == "hyperparameter_search"
            was_adaptive = self.training_plot_tabs.isTabVisible(self.adaptive_tab_index)
            was_search = self.training_plot_tabs.isTabVisible(self.search_tab_index)
            self.training_plot_tabs.setTabVisible(self.adaptive_tab_index, adaptive)
            self.training_plot_tabs.setTabVisible(self.search_tab_index, search)
            self.adaptive_panel.update_status(status or {})
            self.search_panel.update_status(status or {})
            # Read-only: status data only; never steps or resets the learner.
            self.training_plot_tabs.setTabVisible(self.restart_tab_index,
                                                  isinstance((status or {}).get("state_restarts"), dict))
            self.restart_panel.update_status(status or {})
            if adaptive and not was_adaptive:
                self.training_plot_tabs.setCurrentIndex(self.adaptive_tab_index)
            if search and not was_search:
                self.training_plot_tabs.setCurrentIndex(self.search_tab_index)
            self.runtime_tab.setEnabled(not search)
            self.runtime_tab.setToolTip("Automatic studies freeze each candidate's task and optimization settings; use the winning configuration for a new run." if search else "")
            self.stop_training_button.setText("Stop attached search" if search else "Stop attached learner")
            if status:
                self.last_status = status
                self._sync_stage_friction(status)
                if not search:
                    self._poll_runtime(status)
                else:
                    self.runtime_status.setText("Automatic search owns this study. Live optimizer and reward changes are disabled; every candidate keeps its declared settings.")
                algorithm = recorded_algorithm(status, self._live_algorithm)
                self._set_metric_algorithm(algorithm)
                if Path(self.run_edit.text()).expanduser().resolve() == self.run:
                    self._update_algorithm_lock()
                state = status.get("state", status.get("status", "waiting"))
                transitions = status.get("transitions", status.get("total_transitions", 0))
                scale = status.get("friction_scale", 0.)
                profile = status.get("active_dynamics")
                friction_text = (policy_friction_label(status)
                                 if isinstance(profile, dict) and profile.get("mode") in {"schedule", "adaptive"}
                                 else f"{100 * float(scale):g}%")
                timing = []
                for key, title in (("wall_seconds", "wall s"), ("simulated_seconds_per_env", "sim s/env")):
                    value = status.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(value):
                        timing.append(f"{value:,.1f} {title}")
                timing_text = "  |  " + " · ".join(timing) if timing else ""
                self.run_summary.setText(f"{algorithm_label(algorithm)} · {str(state).upper()}  |  step {int(transitions):,}  |  friction {friction_text}  |  stage {int(status.get('stage_index', 0)) + 1}/{status.get('stage_count', '?')}  |  checks {status.get('passed_checks', 0)}/{status.get('required_passes', '?')}{timing_text}")
                self.active_dynamics_label.setText(active_dynamics_summary(status))
                lr_text = learning_rate_summary(status)
                self.learning_rate_label.setText(lr_text)
                rates = learning_rate_values(status)
                schedule = status.get("learning_rate_schedule")
                if isinstance(schedule, dict):
                    signature = (schedule.get("mode"), schedule.get("stage_index"), *rates.values())
                    if signature != self._last_lr_signature:
                        self._append_console("[learning rates] " + lr_text.replace("\n", " | ") + "\n")
                        self._last_lr_signature = signature
                metrics = status.get("metrics", {})
                metrics = metrics if isinstance(metrics, dict) else {}
                table = {"Training transitions (current step)": transitions,
                         "Completed episodes": status.get("completed_episodes", "not recorded"),
                         "Gradient updates": status.get("gradient_updates", 0), **metrics}
                if algorithm == "sac_lexicographic" and "actor_primary_loss" in table:
                    table.pop("actor_q_loss", None)
                if algorithm in {"ppo", "d3po", "td3"}:
                    irrelevant = {"alpha", "actor_alpha", "loss_alpha", "lr_alpha", "alpha_grad_norm",
                                  "alpha_updates", "alpha_updated"}
                    if algorithm == "td3":
                        irrelevant |= {"entropy", "actor_entropy_loss"}
                    else:
                        irrelevant |= {"actor_q_loss", "q_mean", "q_std", "target_updates", "target_updated"}
                    table = {key: value for key, value in table.items() if key not in irrelevant}
                latest = status.get("last_evaluation") or {}
                summary = latest.get("summary", {}) if isinstance(latest, dict) else {}
                for key in ("final_success_rate", "swing_up_success_rate", "rail_hit_rate", "mean_return", "balanced_seconds", "mean_max_hold_seconds", "rms_voltage"):
                    if key in summary:
                        table["evaluation/" + key] = summary[key]
                if isinstance(latest, dict) and "snapshot_transitions" in latest:
                    table["evaluation/snapshot_transitions"] = latest["snapshot_transitions"]
                self.metrics_table.setRowCount(len(table))
                metric_names = {"lr_actor": "Actor learning rate", "lr_critic": "Critic learning rate",
                                "lr_alpha": "Entropy learning rate", "actor_updates": "Actor optimizer steps",
                                "alpha_updates": "Entropy optimizer steps", "target_updates": "Target updates",
                                "actor_grad_norm": "Actor gradient norm", "critic_grad_norm": "Critic gradient norm",
                                "actor_updated": "Actor stepped this update", "alpha_updated": "Entropy stepped this update",
                                "target_updated": "Targets updated this update",
                                "training/episode_return": "Mean accumulated environment reward",
                                "loss_actor": "Total actor loss", "loss_qvalue": "Critic regression loss",
                                "entropy": "Policy differential entropy H (nats)",
                                "actor_q_loss": "Actor Q component (−mean soft Q)",
                                "actor_entropy_loss": "Actor entropy component (α mean log π)",
                                "actor_alpha": "α used for this actor objective",
                                "actor_policy_loss": "PPO clipped policy surrogate",
                                "loss_value": "State-value regression loss",
                                "value_loss_weighted": "Weighted state-value loss",
                                "ppo_approx_kl": "PPO approximate KL",
                                "ppo_clip_fraction": "PPO clipped ratio fraction",
                                "ppo_epochs_completed": "PPO epochs completed",
                                "ppo_minibatches": "PPO minibatches",
                                "ppo_rollout_samples": "Fresh PPO rollout samples",
                                "ppo_early_stop": "PPO KL early stop",
                                "explained_variance": "Value explained variance",
                                "metric_transitions": "Training step of this metric sample"}
                if algorithm == "sac_lexicographic":
                    metric_names["actor_q_loss"] = "Primary objective loss (without entropy)"
                    metric_names["actor_primary_loss"] = "Primary objective loss (without entropy)"
                if algorithm == "td3":
                    metric_names["actor_q_loss"] = "Actor Q component (−mean Q1)"
                elif algorithm in ("ppo", "d3po"):
                    metric_names["actor_entropy_loss"] = "Actor entropy component (−coefficient × H)"
                    metric_names["actor_diversity_loss"] = "D3PO diversity component (λ_div × mismatch²)"
                    metric_names["d3po_diversity_kl"] = "D3PO KL to a nearby preference"
                    metric_names["d3po_diversity_target"] = "D3PO target KL (α·|w − w′|₁)"
                for row, (key, value) in enumerate(table.items()):
                    label = metric_names.get(key, str(key).replace("_", " "))
                    item = QtWidgets.QTableWidgetItem(label); item.setToolTip(label)
                    self.metrics_table.setItem(row, 0, item)
                    rendered = "—" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)
                    self.metrics_table.setItem(row, 1, QtWidgets.QTableWidgetItem(rendered))
                if search:
                    from .hpo_gui import study_summary
                    self.run_summary.setText(study_summary(status))
                    self.active_dynamics_label.setText("All candidates use the same fixed benchmark and held-out confirmation. Search settings and resolved benchmark are saved in the study directory.")
                    self.learning_rate_label.setText("Optimizer settings vary between candidates according to the search YAML. Inspect trial rows for each candidate's parameters.")
                    self.training_plot_tabs.setTabVisible(self.multiobjective_tab_index, False)
                else:
                    self._record_metric_sample(metrics, status)
                    if adaptive:
                        from .adaptive_gui import adaptive_summary
                        self.run_summary.setText(algorithm_label(algorithm) + " · " + str(state).upper() + " | " + adaptive_summary(status) + timing_text)
            try:
                snapshots = available_snapshots(self.run)
                roles = snapshot_roles(self.run)
                if snapshots != self._snapshot_files or roles != self._snapshot_roles or self._pending_snapshot_choices:
                    self._sync_snapshot_choices(snapshots, roles)
                episodes = available_episodes(self.run)
                if episodes != self._episode_files:
                    previous_item = self.episode_list.currentItem()
                    previous = previous_item.data(QtCore.Qt.ItemDataRole.UserRole) if previous_item else None
                    scroll = self.episode_list.verticalScrollBar().value()
                    self._episode_files = episodes
                    present = {self.episode_list.item(i).data(QtCore.Qt.ItemDataRole.UserRole): self.episode_list.item(i)
                               for i in range(self.episode_list.count())}
                    listed = {str(path) for path in episodes}
                    for row in reversed(range(self.episode_list.count())):
                        key = self.episode_list.item(row).data(QtCore.Qt.ItemDataRole.UserRole)
                        if key not in listed:              # pruned automatic episode
                            present.pop(key, None)
                            self.episode_list.takeItem(row)
                    for path in reversed(episodes):
                        if str(path) in present:
                            continue
                        metadata = read_complete_json(path.with_suffix(".json")) or {}
                        metrics = metadata.get("metrics", {})
                        outcome = "final hold" if metrics.get("final_success") else "rail hit" if metrics.get("rail_hit") else "episode"
                        steps = metrics.get("steps", metrics.get("step_count", metadata.get("steps")))
                        duration = metrics.get("seconds", metrics.get("duration_seconds", metadata.get("duration_seconds")))
                        duration_text = f" · {float(duration):.2f} s" if isinstance(duration, (float, int)) else ""
                        step_text = f" · {int(steps):,} samples" if isinstance(steps, (float, int)) else ""
                        progress = progress_label(metadata, episode=True)
                        source = "LATEST POLICY · " if path.parent.parent.name.startswith("latest_policy_") else ""
                        label = f"{source}{path.stem}\n{progress}\n{friction_label(metadata.get('friction_profile'))} · {outcome}{duration_text}{step_text}"
                        reported_return = metrics.get("return")
                        if isinstance(reported_return, (int, float)) and not isinstance(reported_return, bool) and math.isfinite(reported_return):
                            label += f"\nreported return {reported_return:+.6g}"
                        item = QtWidgets.QListWidgetItem(label); item.setToolTip(str(path) + "\nSnapshot: " + str(metadata.get("policy_checkpoint_id", "unknown"))); item.setData(QtCore.Qt.ItemDataRole.UserRole, str(path))
                        self.episode_list.addItem(item)
                    if previous in present:
                        self.episode_list.setCurrentItem(present[previous])
                    self.episode_list.verticalScrollBar().setValue(scroll)
                    self._pending_replay = episodes[-1] if episodes else None
                self._load_pending_replay()
            except OSError:
                pass
            log_name = self.log_combo.currentText()
            log_path = Path(log_name) if Path(log_name).is_absolute() else self.run / log_name
            text, offset = read_log_tail(log_path, self._log_offsets.get(log_path))
            self._log_offsets[log_path] = offset
            if text:
                self._append_console(text)
            for job in list(self._jobs):
                result = job.process.poll()
                if result is not None:
                    self._append_console(f"[{job.kind}] Process {job.pid} exited with code {result}.\n")
                    self._jobs.remove(job)
                    token = self._learner_launches.pop(job.pid, None)
                    if token is not None:
                        self.run_registry.cancel_launch(token)
                        self._starting_algorithm = None
                        self._update_algorithm_lock()
                    self._finish_gui_job(job, result)

        def _finish_gui_job(self, job, code):
            context = self._job_context.pop(job.pid, None)
            if context is None:
                return
            operation = context["operation"]
            if operation == "hardware_export":
                output = Path(context["output"])
                if code == 0 and output.is_file():
                    message = (f"Hardware policy ready: {output} ({context.get('role')} actor "
                               f"{Path(context['snapshot']).stem}). Load it in hardware_gui.py → Run policy.")
                else:
                    message = f"Hardware export failed with exit code {code}. See {job.log_path}"
                self._append_console(f"[hardware export] {message}\n")
                if not self._closing:
                    self.statusBar().showMessage(message, 15000)
                return
            if operation == "slice":
                self.slice_button.setEnabled(True)
            if operation == "policy_replay":
                self.manual_policy_button.setEnabled(True); self.replay_latest_button.setEnabled(True)
            if self._closing or context.get("run") != self.run or context.get("view_generation", self._view_generation) != self._view_generation:
                return
            output = context["output"]
            if operation == "adaptive_comparison":
                result = read_complete_json(output / "comparison.json") or {}
                error = None if code == 0 and result.get("status") == "complete" else (
                    result.get("error") or f"Exit code {code}; see {job.log_path}")
                self.adaptive_panel.comparison_finished(output, report=result, error=error)
                self._append_console((f"[comparison] Failed: {error}" if error else
                    f"[comparison] Fixed-task best/latest results: {output / 'comparison.json'}") + "\n")
                return
            result = read_complete_json(output / "result.json") or {}
            if code != 0 or result.get("status") == "failed":
                message = result.get("error") or f"{operation} failed with exit code {code}. See {job.log_path}"
                self._append_console(f"[{operation}] {message}\n")
                self.statusBar().showMessage(message, 15000)
                if operation == "policy_replay":
                    self.manual_info.setText("Policy simulation failed. " + message)
                if operation == "slice":
                    self.slice_caption.setText("Policy slice failed. " + message)
                if operation == "rescore":
                    self.reward_message.setText(message)
                return
            if operation == "slice":
                with np.load(result.pop("arrays"), allow_pickle=False) as archive:
                    result.update({key: archive[key].copy() for key in ("x", "phi", "action_voltage")})
                self._show_slice(result)
            elif operation == "rescore":
                paths = result.get("episodes", [])
                failures = result.get("errors", [])
                self.reward_message.setText(f"Recomputed {len(paths):,} episode(s), {len(failures):,} failed · reward revision {result.get('reward', {}).get('revision', '?')}. Original recordings are preserved.")
                for failure in failures[:5]:
                    self._append_console(f"[reward recompute] {failure['source']}: {failure['error']}\n")
                if paths:
                    self.follow_replay.setChecked(False)
                    self.open_episode(Path(paths[0]))
            elif operation == "policy_replay":
                candidates = sorted(path for path in (output / "replays").glob("*.npz") if path.with_suffix(".json").is_file())
                automatic = context.get("automatic", False)
                if not candidates:
                    if not automatic:
                        self.manual_info.setText("Policy simulation completed without a recording; see its console log.")
                    return
                if automatic:
                    # Listed (and followed) in the Episode replay tab by the next poll; the Simulator
                    # tab takes it when its current episode has finished.
                    self._auto_manual_pending = (candidates[0], context["snapshot"])
                    return
                self._manual_episode = load_episode(candidates[0])
                self._manual_episode_snapshot = context["snapshot"]
                profile = self._manual_episode.metadata.get("friction_profile", {})
                scale = profile.get("fraction_of_target", profile.get("scale")) if isinstance(profile, dict) else profile
                if isinstance(scale, (float, int)) and not isinstance(scale, bool) and 0 <= scale <= MAX_TEST_FRICTION:
                    self.manual_friction.setValue(scale)
                self.follow_replay.setChecked(False); self.open_episode(candidates[0])
                self.manual_mode.setCurrentIndex(1)
                self._manual_reset()
                self.manual_running = True; self.manual_start.setText("Pause")
                self.manual_last_tick = time.perf_counter()
                self._show_page(self.manual_tab)

        def _open_episode_dialog(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Recorded episode", str(self.run or self.project_root), "Episode archive (*.npz)")
            if path:
                self.follow_replay.setChecked(False); self.open_episode(Path(path))

        def _select_episode_item(self, item):
            self.follow_replay.setChecked(False)
            self._pending_replay = None
            self.open_episode(Path(item.data(QtCore.Qt.ItemDataRole.UserRole)))

        def _follow_replay_changed(self, enabled):
            self._pending_replay = self._episode_files[-1] if enabled and self._episode_files else None
            self._load_pending_replay()

        def _load_pending_replay(self):
            # Keep a newly published episode pending while the current replay
            # is playing. Attempt it once on pause; a corrupt publication never
            # displaces the last valid record or causes a repeated warning.
            if self._pending_replay is not None and self.follow_replay.isChecked() and not self.playing:
                path, self._pending_replay = self._pending_replay, None
                if self.episode is None or self.episode.path != path:
                    self.open_episode(path, report_error=False)

        def open_episode(self, path, *, report_error=True):
            try:
                loaded = load_episode(path)
            except Exception as error:
                if report_error:
                    self._error(error)
                else:
                    self.statusBar().showMessage(f"Keeping previous episode: {error}", 5000)
                return
            self.episode = loaded; self.index = 0; self.playing = False; self.play_button.setText("Play")
            self.play_time = float(loaded.arrays["t"][0])
            self.seek_slider.blockSignals(True)
            self.seek_slider.setRange(0, loaded.sample_count - 1)
            self.seek_slider.setValue(0)
            self.seek_slider.blockSignals(False)
            recorded_reward = loaded.metadata.get("reward")
            recorded_reward = recorded_reward if isinstance(recorded_reward, dict) else {}
            revision = loaded.metadata.get("reward_revision", recorded_reward.get("revision", "?"))
            self.replay_meta.setText(f"Snapshot {loaded.metadata['policy_checkpoint_id']} · {progress_label(loaded.metadata, episode=True)}\nSeed {loaded.metadata['seed']} · friction {friction_label(loaded.metadata['friction_profile'])} · {loaded.sample_count - 1:,} control steps · {float(loaded.arrays['t'][-1]):.3f} s · reward revision {revision}\nRecorded full state is diagnostic; the actor saw the saved measured observation/history.")
            self._update_replay_reward_summary()
            self._update_comparison_label()
            self._update_traces(); self._render_sample()
            if self.reward_preview_mode.currentIndex() == 1:
                self._preview_reward()

        def _open_comparison_dialog(self):
            if self.episode is None:
                self._error("Open a primary episode first"); return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Comparison episode", str(self.run or self.project_root), "Episode archive (*.npz)")
            if path:
                try:
                    self.comparison = load_episode(path)
                    self._update_replay_reward_summary()
                    self._update_comparison_label()
                    self._update_traces(); self._render_sample()
                except Exception as error:
                    self._error(error)

        def _clear_comparison(self):
            self.comparison = None; self._update_replay_reward_summary(); self._update_comparison_label()
            self._update_traces(); self._render_sample()

        def _update_replay_reward_summary(self):
            """Read each immutable reward series once, outside the playback timer."""
            self._replay_reward_cumulative = {}
            for column, episode in ((1, self.episode), (2, self.comparison)):
                for row in range(4):
                    item = self.replay_reward_table.item(row, column)
                    item.setText("—"); item.setToolTip("")
                if episode is None:
                    continue
                try:
                    cumulative = episode.cumulative_reward
                    self._replay_reward_cumulative[column] = cumulative
                    self.replay_reward_table.item(0, column).setText(f"{episode.total_reward:+.8g}")
                except ValueError as error:
                    self.replay_reward_table.item(0, column).setText("unavailable")
                    self.replay_reward_table.item(0, column).setToolTip(str(error))
                total_item = self.replay_reward_table.item(0, column)
                font = total_item.font(); font.setBold(True); font.setPointSize(12); total_item.setFont(font)
                total_item.setForeground(QtGui.QColor("#76e3cd" if column == 1 else "#f1977a"))
                arrays, metadata = episode.arrays, episode.metadata
                last = {name: arrays[name][-1] for name in ("reward_reference",) if name in arrays}
                outcome = ("reference reached" if bool(arrays["terminated"][-1]) and reached_reference(last) else
                           "terminated" if bool(arrays["terminated"][-1]) else
                           "time limit" if bool(arrays["truncated"][-1]) else "partial / no end flag")
                self.replay_reward_table.item(2, column).setText(f"{episode.duration:.3f} s · {episode.sample_count - 1:,} steps · {outcome}")
                reward = metadata.get("reward")
                reward = reward if isinstance(reward, dict) else {}
                revision = metadata.get("reward_revision", reward.get("revision", "?"))
                run_id = metadata.get("run_id")
                run_text = "run " + str(run_id)[:12] if run_id else "run unrecorded"
                steps = metadata.get("policy_transitions", metadata.get("snapshot_transitions", metadata.get("transitions")))
                step_text = f"policy step {int(steps):,}" if isinstance(steps, (int, float)) and not isinstance(steps, bool) and math.isfinite(steps) else "policy step unrecorded"
                source_item = self.replay_reward_table.item(3, column)
                source_item.setText(f"{run_text} · revision {revision}\n{step_text}")
                source_item.setToolTip(f"File: {episode.path}\nRun: {metadata.get('run_id', 'unrecorded')}\nSnapshot: {metadata.get('policy_checkpoint_id', 'unrecorded')}\n{progress_label(metadata, episode=True)}\nReward revision: {revision}\nReward hash: {metadata.get('reward_hash', 'unrecorded')}\nExpression: {reward.get('expression', 'unrecorded')}")
                self.replay_reward_table.item(2, column).setToolTip(f"Recorded times: {float(arrays['t'][0]):.6g} to {float(arrays['t'][-1]):.6g} s. Duration differences can be outcomes of early termination; compare the configured test horizon as well.")
            self._update_replay_cursor_rewards()

        def _update_replay_cursor_rewards(self):
            if self.episode is None:
                return
            time_s = float(self.episode.arrays["t"][self.index])
            for column, episode in ((1, self.episode), (2, self.comparison)):
                item = self.replay_reward_table.item(1, column)
                if episode is None:
                    item.setText("—"); continue
                cumulative = self._replay_reward_cumulative.get(column)
                if cumulative is None:
                    item.setText("unavailable"); continue
                start, end = float(episode.arrays["t"][0]), float(episode.arrays["t"][-1])
                tolerance = 1e-12 * max(1., abs(start), abs(end), abs(time_s))
                if time_s < start - tolerance:
                    item.setText(f"not started (starts at {start:.3f} s)"); continue
                index = episode.index_at(time_s)
                when = float(episode.arrays["t"][index])
                suffix = f"record ended at {end:.3f} s" if time_s > end + tolerance else f"at {when:.3f} s"
                item.setText(f"{float(cumulative[index]):+.8g} · {suffix}")

        def _update_comparison_label(self):
            if self.episode is None or self.comparison is None:
                self.comparison_label.clear()
                self.replay_reward_difference.setText("Total stays fixed during playback; reward to cursor follows the selected recorded time.")
                return
            conditions = comparison_conditions(self.episode, self.comparison, include_reward=False)
            reward_conditions = reward_comparison_conditions(self.episode, self.comparison)
            conditions["same_reward_function"] = reward_conditions["same_reward_function"]
            changed = [key.replace("same_", "").replace("_", " ") for key, same in conditions.items()
                       if key != "same_reward_function" and not same]
            notes = ["Recorded test controls match." if not changed else "Different or unrecorded test controls: " + ", ".join(changed) + "."]
            for key, label in (("same_reward_function", "Reward definition"),
                               ("same_sampling_period", "Sampling period"),
                               ("same_episode_horizon", "Configured test horizon")):
                result = reward_conditions[key]
                notes.append(label + (" matches." if result is True else " differs." if result is False else " is unrecorded or unverifiable."))
            if reward_conditions["same_recorded_duration"] is False:
                notes.append("Recorded durations differ; early termination can cause this.")
            for key, label in (("complete_primary", "Primary"), ("complete_comparison", "Comparison")):
                complete = reward_conditions[key]
                if complete is not True:
                    notes.append(label + (" is a partial recording." if complete is False else " recording completeness is unverified."))
            notes.append("Orange dashed traces are the comparison. Revisions identify local edits, not equal reward equations.")
            self.comparison_label.setText("\n".join(notes))
            first, second = self._replay_reward_cumulative.get(1), self._replay_reward_cumulative.get(2)
            if first is not None and second is not None:
                difference = float(first[-1]) - float(second[-1])
                rendered = f"{difference:+.8g}" if math.isfinite(difference) else "unavailable (numeric overflow)"
                comparable = not changed and all(reward_conditions[key] is True for key in
                    ("same_reward_function", "same_sampling_period", "same_episode_horizon", "complete_primary", "complete_comparison"))
                context = "recorded test settings match" if comparable else "descriptive difference; check comparison context"
                self.replay_reward_difference.setText(f"Total difference (Primary − Comparison): {rendered} · {context}.")
            else:
                self.replay_reward_difference.setText("Total difference unavailable because a recorded reward sum cannot be represented.")

        def _phi_hanging_zero(self):
            """φ plot convention, from the primary recording's task, optionally flipped."""
            tracking = self.episode is not None and recorded_task(self.episode) == "tracking"
            flip = getattr(self, "phi_flip", None)
            return tracking != (flip is not None and flip.isChecked())

        def _trace_values(self, episode):
            a = episode.arrays
            return [a["observation"][:, 0], phi_degrees(a["observation"][:, 1], hanging_zero=self._phi_hanging_zero()),
                    a["action_voltage"], np.asarray(a["reward"], dtype=np.float64).reshape(-1)]

        def _update_traces(self):
            if self.episode is None:
                return
            zero = "hanging" if self._phi_hanging_zero() else "upright"
            self.trace_plots[1].setTitle(f"Measured phi (0 = {zero})", size="10pt")
            arrays = self.episode.arrays
            for index, (curve, values) in enumerate(zip(self.trace_curves, self._trace_values(self.episode))):
                self._set_trace(curve, index, arrays["t"], values)
            self.applied_voltage_curve.setData(arrays["t"], arrays.get("applied_voltage", np.full(len(arrays["t"]), np.nan)))
            self._update_reward_terms()
            for curve in self.comparison_curves:
                curve.clear()
            if self.comparison:
                for index, (curve, values) in enumerate(zip(self.comparison_curves, self._trace_values(self.comparison))):
                    self._set_trace(curve, index, self.comparison.arrays["t"], values)
            self.trace_plots[0].setXRange(float(arrays["t"][0]), max(float(arrays["t"][-1]), .002), padding=.01)
            if self.signals_window is not None and self.signals_window.isVisible():
                self._refresh_signals_window()

        def _show_signals_window(self):
            """Open (or raise) the signal plot window, synced to this tab's episode, cursor and zoom."""
            if self.signals_window is None:
                from .replay_signals_gui import ReplaySignalsWindow
                window = ReplaySignalsWindow(self)
                window.seek_requested.connect(self._seek_time)
                window.x_range_changed.connect(self._signals_range_changed)
                self.trace_plots[0].sigXRangeChanged.connect(self._replay_range_changed)
                self.signals_window = window
            self.signals_window.show()
            self._refresh_signals_window()
            self.signals_window.raise_(); self.signals_window.activateWindow()

        def _refresh_signals_window(self):
            window = self.signals_window
            if self.episode is None:
                window.set_episodes([], np.zeros(0)); return
            hanging = self._phi_hanging_zero()
            comparison = self.comparison
            window.set_episodes(
                replay_signals(self.episode, breakdown=self.reward_breakdown, hanging_zero=hanging),
                self.episode.arrays["t"],
                None if comparison is None else replay_signals(comparison, hanging_zero=hanging),
                None if comparison is None else comparison.arrays["t"],
                title=f"{self.episode.metadata.get('policy_checkpoint_id', '')} · seed {self.episode.metadata.get('seed', '?')}")
            window.set_x_range(*self.trace_plots[0].viewRange()[0])
            window.set_cursor(float(self.episode.arrays["t"][self.index]))

        def _seek_time(self, time_s):
            if self.episode is not None:
                self._seek(self.episode.index_at(time_s))

        def _replay_range_changed(self, _view, x_range):
            if self.signals_window is not None and self.signals_window.isVisible():
                self.signals_window.set_x_range(float(x_range[0]), float(x_range[1]))

        def _signals_range_changed(self, low, high):
            self.trace_plots[0].setXRange(low, high, padding=0)

        @staticmethod
        def _set_trace(curve, index, t, values):
            if index != 3:
                curve.setData(t, values)
                return
            # A sample's reward belongs to the control interval ending at it: draw it
            # as a step over that interval, exactly on top of the term bars.
            t = np.asarray(t, dtype=np.float64)
            first = t[0] - (t[1] - t[0] if t.size > 1 else 1.)
            curve.setData(np.concatenate(([first], t)), values, stepMode="center")

        def _update_reward_terms(self):
            """Split the primary recording's own reward into stacked term bars (once per episode)."""
            plot = self.trace_plots[3]
            for item in self.reward_term_bars:
                plot.removeItem(item)
            self.reward_term_bars, self.reward_breakdown, self.reward_breakdown_error = [], None, None
            self.reward_term_bar_terms, self.reward_term_stack, self.reward_term_hover = [], None, None
            self.reward_terms_legend.setToolTip("")
            if self.episode is None:
                self._update_reward_terms_legend(); return
            from .replay import evaluate_episode_reward_terms
            try:
                self.reward_breakdown = breakdown = evaluate_episode_reward_terms(self.episode)
            except Exception as error:
                self.reward_breakdown_error = str(error)
                self._update_reward_terms_legend(); return
            t = np.asarray(self.episode.arrays["t"], dtype=np.float64)
            # A sample's reward scores the control interval that ends at it.
            width = np.diff(t, prepend=t[0] - (t[1] - t[0] if t.size > 1 else 1.))
            positive_base, negative_base = np.zeros_like(t), np.zeros_like(t)
            lower, upper = np.zeros((2, len(breakdown.values), t.size))
            for index, values in enumerate(breakdown.values):
                color = reward_term_color(index)
                # Each term's vertical extent per sample, for hover hit tests.
                lower[index] = np.where(values > 0, positive_base, negative_base + np.minimum(values, 0))
                upper[index] = np.where(values > 0, positive_base + values, negative_base)
                for mask, base in ((values > 0, positive_base), (values < 0, negative_base)):
                    if not mask.any():
                        continue
                    bars = pg.BarGraphItem(x0=(t - width)[mask], width=width[mask], y0=base[mask],
                                           height=values[mask], brush=pg.mkBrush(color), pen=pg.mkPen(None))
                    bars.setZValue(1); plot.addItem(bars)
                    self.reward_term_bars.append(bars); self.reward_term_bar_terms.append(index)
                    base[mask] += values[mask]
            self.reward_term_stack = (t, width, lower, upper)
            self._update_reward_terms_legend()

        def reward_term_at(self, x: float, y: float) -> int | None:
            """Index of the term whose stacked bar covers plot point (x, y), else None."""
            if self.reward_term_stack is None or not (math.isfinite(x) and math.isfinite(y)):
                return None
            t, width, lower, upper = self.reward_term_stack
            sample = int(np.searchsorted(t, x, side="left"))   # bar i spans (t[i] − width[i], t[i]]
            if sample >= t.size or x <= t[sample] - width[sample]:
                return None
            low, high = lower[:, sample], upper[:, sample]
            hits = np.flatnonzero((low < high) & (low <= y) & (y <= high))
            return int(hits[0]) if hits.size else None

        def _hover_reward_plot(self, position):
            view = self.trace_plots[3].getPlotItem().vb
            term = None
            if view.sceneBoundingRect().contains(position):
                point = view.mapSceneToView(position)
                term = self.reward_term_at(point.x(), point.y())
            self._set_reward_term_hover(term)

        def reward_legend_term_at(self, point) -> int | None:
            """Term whose key row lies under a point in the key label's coordinates, else None.

            QLabel hides its text layout, so an identical mirror document (margin 0,
            same font and width, bottom-aligned like the label) locates the row; a
            whole row counts, including the blank space between its cells.
            """
            legend, breakdown = self.reward_terms_legend, self.reward_breakdown
            if breakdown is None:
                return None
            area = legend.contentsRect()
            key = (legend.text(), area.width(), legend.font().key())
            if self._reward_legend_layout is None or self._reward_legend_layout[0] != key:
                document = QtGui.QTextDocument(); document.setDocumentMargin(0)
                document.setDefaultFont(legend.font()); document.setHtml(key[0]); document.setTextWidth(area.width())
                self._reward_legend_layout = (key, document)
            document = self._reward_legend_layout[1]
            height = document.size().height()
            y = point.y() - (area.bottom() + 1 - height)
            if not 0 <= y < height:
                return None
            position = document.documentLayout().hitTest(
                QtCore.QPointF(point.x() - area.left(), y), QtCore.Qt.HitTestAccuracy.FuzzyHit)
            cursor = QtGui.QTextCursor(document); cursor.setPosition(max(position, 0))
            table = cursor.currentTable()
            term = table.cellAt(cursor).row() - 1 if table is not None else -1
            return term if 0 <= term < len(breakdown.terms) else None

        def _set_reward_term_hover(self, term: int | None):
            """Light up one term in both the stacked bars and the legend; dim the other bars."""
            if term == self.reward_term_hover:
                return
            self.reward_term_hover = term
            for bars, index in zip(self.reward_term_bars, self.reward_term_bar_terms):
                color = pg.mkColor(reward_term_color(index))
                bars.setOpts(brush=pg.mkBrush(color.lighter(135) if index == term else color))
                bars.setOpacity(1. if term is None or index == term else .22)
            self._update_reward_terms_legend()

        def eventFilter(self, watched, event):
            if hasattr(self, "reward_term_hover"):   # filters attach before __init__ finishes
                kind, legend = event.type(), self.reward_terms_legend
                if kind == QtCore.QEvent.Type.MouseMove and watched is legend:
                    self._set_reward_term_hover(self.reward_legend_term_at(event.position()))
                elif kind == QtCore.QEvent.Type.Leave and (watched is legend or watched is self.trace_plots[3]):
                    self._set_reward_term_hover(None)
            return super().eventFilter(watched, event)

        def _update_reward_terms_legend(self):
            breakdown = self.reward_breakdown
            if breakdown is None:
                text = ("Open an episode to split its reward into terms." if self.episode is None else
                        "Reward terms unavailable: " + html.escape(self.reward_breakdown_error or "unknown reason"))
                self.reward_terms_legend.setText(text); return
            self.reward_terms_legend.setText(
                reward_terms_legend_html(breakdown, self.episode, self.index, self.reward_term_hover))
            if not self.reward_terms_legend.toolTip():
                self.reward_terms_legend.setToolTip(
                    "Additive terms of the recording's own reward expression; they add up to the recorded reward. "
                    "×w marks terms scaled by constants, time, dt or limits. Values follow the replay cursor.\n\n"
                    + "\n".join(term.signed_text for term in breakdown.terms))

        def _render_sample(self):
            if self.episode is None:
                return
            sample = self.episode.sample(self.index)
            comparison = self.comparison.sample(self.comparison.index_at(float(sample["t"]))) if self.comparison else None
            sim = self.episode.metadata.get("simulator", {})
            self.canvas.set_sample(sample["state"], sim.get("position_limit", .5),
                                   f"RECORDED TRUE POSE · {float(sample['t']):.3f} s",
                                   None if comparison is None else comparison["state"],
                                   reference=sample.get("reference"))
            mode = ("STICK" if bool(sample["sticking"]) else "SLIDE / FREE") if "sticking" in sample else "mode not recorded"
            flags = ("reference reached" if bool(sample["terminated"]) and reached_reference(sample) else
                     "rail/terminal" if bool(sample["terminated"]) else "time limit" if bool(sample["truncated"]) else "active")
            applied = f"{float(sample['applied_voltage']):+.3f} V / " if "applied_voltage" in sample else ""
            self.sample_label.setText(f"Step {self.index:,}/{self.episode.sample_count - 1:,} · {float(sample['t']):.3f} s  |  command {float(sample['action_voltage']):+.3f} V  |  applied {applied}{float(sample['force_applied']):+.3f} N  |  drag {float(sample['friction_force']):+.3f} N  |  reward {float(sample['reward']):+.5g}  |  {mode}  |  {flags}")
            self._update_replay_cursor_rewards()
            self._update_reward_terms_legend()
            self.seek_slider.blockSignals(True); self.seek_slider.setValue(self.index); self.seek_slider.blockSignals(False)
            for cursor in self.cursors:
                cursor.setValue(float(sample["t"]))
            if self.signals_window is not None and self.signals_window.isVisible():
                self.signals_window.set_cursor(float(sample["t"]))

        def _toggle_play(self):
            if self.episode is None:
                return
            if not self.playing and self.index == self.episode.sample_count - 1:
                self._seek(0)
            self.playing = not self.playing
            self.last_play_tick = time.perf_counter()
            self.play_button.setText("Pause" if self.playing else "Play")

        def _seek(self, value):
            if self.episode is None:
                return
            self.index = int(np.clip(value, 0, self.episode.sample_count - 1))
            self.play_time = float(self.episode.arrays["t"][self.index]); self.last_play_tick = time.perf_counter()
            self._render_sample()

        def _step_replay(self, amount):
            self.playing = False; self.play_button.setText("Play"); self._seek(self.index + amount)

        def _play_tick(self):
            now = time.perf_counter()
            elapsed = now - self.last_play_tick; self.last_play_tick = now
            if self.playing and self.episode:
                self.play_time += elapsed * float(self.speed_combo.currentText().removesuffix("x"))
                self.index = self.episode.index_at(self.play_time)
                self._render_sample()
                if self.index == self.episode.sample_count - 1:
                    self.playing = False; self.play_button.setText("Play")
            self._manual_tick(now)

        def _export_csv(self):
            if self.episode is None:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export recorded samples", str(self.episode.path.with_suffix(".csv")), "CSV (*.csv)")
            if path:
                try:
                    self.episode.export_csv(path); self.statusBar().showMessage(f"Exported {path}", 10000)
                except Exception as error:
                    self._error(error)

        def _export_video(self):
            if self.episode is None:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export recorded video", str(self.episode.path.with_suffix(".mp4")), "MP4 video (*.mp4);;Animated GIF (*.gif)")
            if path:
                episode, speed = self.episode, float(self.speed_combo.currentText().removesuffix("x"))
                self.statusBar().showMessage("Exporting recorded frames in the background…")
                self._task(lambda: export_video(episode, path, speed=speed), lambda result: self.statusBar().showMessage(f"Exported {result}", 15000))

        def _compute_slice(self):
            try:
                snapshot = self._selected_snapshot(self.inspector_snapshot)
                fixed = None
                history_metadata = None
                if self.history_mode.currentIndex() == 1:
                    if self.episode is None:
                        raise ValueError("Open a replay and select a frame to supply its older measurement history")
                    fixed = self.episode.arrays["history"][self.index].copy()
                    history_metadata = self.episode.metadata
                self._start_gui_job("slice", {"snapshot": str(snapshot), "points": self.grid_points.value(),
                                               "history": None if fixed is None else fixed.tolist(),
                                               "history_metadata": history_metadata,
                                               "time_fraction": self.slice_time_fraction.value()})
                self.slice_button.setEnabled(False); self.slice_caption.setText("Computing snapshot actions in a separate CPU process…")
            except Exception as error:
                self._error(error)

        def _show_slice(self, result):
            self._slice = result
            xx, phi = result["x"], np.degrees(result["phi"])
            self.slice_image.setImage(result["action_voltage"], autoLevels=False)
            dx, dy = xx[1] - xx[0], phi[1] - phi[0]
            self.slice_image.setRect(QtCore.QRectF(float(xx[0] - dx / 2), float(phi[0] - dy / 2), float(xx[-1] - xx[0] + dx), float(phi[-1] - phi[0] + dy)))
            self.colorbar.setLevels((-result["voltage_limit"], result["voltage_limit"]))
            self.slice_plot.autoRange()
            self.slice_caption.setText(f"{Path(result['snapshot']).name} · {progress_label(result.get('metadata', {}))} · deterministic command voltage\n{result['context']} Coordinates are quantized sensor values. No true velocity or friction is supplied to the actor.")

        def _export_slice(self):
            if self._slice is None:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export policy slice", "policy_slice.csv", "CSV (*.csv)")
            if path:
                xx, pp = np.meshgrid(self._slice["x"], self._slice["phi"])
                data = np.column_stack((xx.ravel(), pp.ravel(), self._slice["action_voltage"].ravel()))
                np.savetxt(path, data, delimiter=",", header="measured_x_m,measured_phi_rad,command_voltage_V", comments="", fmt="%.10g")
                self.statusBar().showMessage(f"Exported {path}", 10000)

        def _manual_voltage_changed(self, value):
            self.manual_slider.blockSignals(True); self.manual_slider.setValue(round(value * 1000)); self.manual_slider.blockSignals(False)

        def _manual_mode_changed(self, *_):
            self.manual_running = False
            if not hasattr(self, "manual_slider"):
                return
            manual = self.manual_mode.currentIndex() == 0
            self.manual_voltage.setEnabled(manual); self.manual_slider.setEnabled(manual); self.manual_zero.setEnabled(manual)
            self.manual_apply_model.setText("Apply model && reset" if manual else "Simulate with this friction")
            self._manual_reset()

        def _manual_apply_model(self):
            if self.manual_mode.currentIndex() == 1:
                self._simulate_selected_policy()
            else:
                self._manual_reset()

        def _manual_reset(self):
            if self.manual_mode.currentIndex() == 1:
                self.manual_running = False; self.manual_start.setText("Start")
                self._manual_episode_index = 0; self.manual_time = 0.; self.manual_accumulator = 0.
                self.manual_last_tick = time.perf_counter()
                self.manual_samples.clear()
                if self._manual_episode is None:
                    self.manual_info.setText("Select a saved policy and click Simulate selected policy, or Replay latest policy.")
                    return
                record = self._manual_episode
                self.manual_info.setText("RECORDED POLICY SIMULATION · " + progress_label(record.metadata, episode=True)
                                         + f" · {record.sample_count - 1:,} steps · {float(record.arrays['t'][-1]):.3f} s\n"
                                         + str(record.metadata["policy_checkpoint_id"]) + " · friction "
                                         + friction_label(record.metadata["friction_profile"]) + " · frozen throughout episode")
                self._manual_draw()
                return
            from ..physics import CartPoleSimulator, SimulatorConfig
            from ..curriculum import scale_friction
            target = SimulatorConfig()
            config_path = Path(self.config_edit.text())
            if config_path.is_file():
                try:
                    from .config import load_config
                    target = load_config(config_path).simulator
                except Exception:
                    return
            config = scale_friction(target, self.manual_friction.value())
            self.manual_sim = CartPoleSimulator(config, seed=7)
            self.manual_sim.reset(seed=7, initial_state=[0., 0., np.pi, 0.])
            self.manual_time = 0.; self.manual_accumulator = 0.; self.manual_running = False
            self.manual_last_tick = time.perf_counter(); self.manual_start.setText("Start")
            self.manual_voltage.setRange(-config.input_voltage_limit, config.input_voltage_limit)
            self.manual_slider.setRange(round(-config.input_voltage_limit * 1000), round(config.input_voltage_limit * 1000))
            self.manual_voltage.setValue(0.)
            self.manual_samples.clear(); self.manual_samples.append((0., 0.))
            self.manual_info.setText(f"CPU reference · {config.sample_rate_hz:g} Hz · {config.force_per_volt:g} N/V · friction {100 * self.manual_friction.value():g}% of target · episode delay {self.manual_sim.input_delay_samples} samples")
            self._manual_draw()

        def _manual_toggle(self):
            if self.manual_mode.currentIndex() == 1:
                if self._manual_episode is None:
                    self._simulate_selected_policy()
                    return
                if self._manual_episode_index >= self._manual_episode.sample_count - 1:
                    self._manual_reset()
                self.manual_running = not self.manual_running
                self.manual_last_tick = time.perf_counter()
                self.manual_start.setText("Pause" if self.manual_running else "Start")
                return
            if self.manual_sim is None or self.manual_sim.rail_hit:
                self._manual_reset()
            self.manual_running = not self.manual_running
            self.manual_last_tick = time.perf_counter()
            self.manual_start.setText("Pause" if self.manual_running else "Start")

        def _manual_single(self):
            self.manual_running = False; self.manual_start.setText("Start")
            if self.manual_mode.currentIndex() == 1:
                if self._manual_episode is not None:
                    self._manual_episode_index = min(self._manual_episode_index + 1, self._manual_episode.sample_count - 1)
                    self.manual_time = float(self._manual_episode.arrays["t"][self._manual_episode_index])
                    self._manual_draw()
                return
            if self.manual_sim is None:
                self._manual_reset()
            if self.manual_sim.rail_hit:
                return
            measurement = self.manual_sim.step_voltage(self.manual_voltage.value())
            self.manual_time += self.manual_sim.config.control_dt
            self.manual_samples.append((self.manual_time, float(measurement[0])))
            if self.manual_sim.rail_hit:
                self.manual_running = False; self.manual_start.setText("Start")
            self._manual_draw()

        def _manual_tick(self, now):
            elapsed = min(.1, max(0., now - self.manual_last_tick)); self.manual_last_tick = now
            if self.manual_mode.currentIndex() == 1:
                if not self.manual_running or self._manual_episode is None:
                    return
                self.manual_time += elapsed
                self._manual_episode_index = self._manual_episode.index_at(self.manual_time)
                if self._manual_episode_index >= self._manual_episode.sample_count - 1:
                    self.manual_time = float(self._manual_episode.arrays["t"][-1])
                    self.manual_running = False; self.manual_start.setText("Start")
                self._manual_draw()
                return
            if not self.manual_running or self.manual_sim is None:
                return
            self.manual_accumulator += elapsed
            dt = self.manual_sim.config.control_dt
            steps = min(64, int(self.manual_accumulator / dt))
            for _ in range(steps):
                measurement = self.manual_sim.step_voltage(self.manual_voltage.value())
                self.manual_time += dt; self.manual_accumulator -= dt
                self.manual_samples.append((self.manual_time, float(measurement[0])))
                if self.manual_sim.rail_hit:
                    self.manual_running = False; self.manual_start.setText("Start"); self.manual_accumulator = 0.; break
            if steps:
                self._manual_draw()

        def _manual_draw(self):
            if self.manual_mode.currentIndex() == 1:
                record = self._manual_episode
                if record is None:
                    return
                sample = record.sample(self._manual_episode_index)
                limit = record.metadata.get("simulator", {}).get("position_limit", .5)
                self.manual_canvas.set_sample(sample["state"], limit, f"RECORDED POLICY · step {self._manual_episode_index:,} · {float(sample['t']):.3f} s",
                                              reference=sample.get("reference"))
                self.manual_voltage.blockSignals(True); self.manual_voltage.setValue(float(sample["action_voltage"])); self.manual_voltage.blockSignals(False)
                self._manual_voltage_changed(float(sample["action_voltage"]))
                outcome = ("REFERENCE REACHED" if bool(sample["terminated"]) and reached_reference(sample) else
                           "RAIL CONTACT" if bool(sample["terminated"]) else
                           "TIME LIMIT" if bool(sample["truncated"]) else "active")
                self.manual_telemetry.setText(f"Step {self._manual_episode_index:,}/{record.sample_count - 1:,} · {float(sample['t']):.3f} s · measured x {float(sample['observation'][0]):+.5f} m · phi {math.degrees(float(sample['observation'][1])):+.2f} deg · command {float(sample['action_voltage']):+.3f} V · applied force {float(sample['force_applied']):+.3f} N · reward {float(sample['reward']):+.5g} · {outcome}")
                end = self._manual_episode_index + 1
                self.manual_curve.setData(record.arrays["t"][:end], record.arrays["observation"][:end, 0])
                self.manual_plot.setXRange(max(0., float(sample["t"]) - 10), max(2., float(sample["t"])), padding=.01)
                return
            if self.manual_sim is None:
                return
            state = self.manual_sim._state.copy()  # Diagnostic drawing only; never a policy observation.
            measured = self.manual_sim.measure()
            steps = round(self.manual_time / self.manual_sim.config.control_dt)
            self.manual_canvas.set_sample(state, self.manual_sim.config.position_limit, f"CPU REFERENCE · step {steps:,} · {self.manual_time:.3f} s")
            self.manual_telemetry.setText(f"Step {steps:,} · {self.manual_time:.3f} s · measured x {measured[0]:+.5f} m · phi {math.degrees(float(measured[1])):+.2f} deg · command {self.manual_voltage.value():+.3f} V · applied {self.manual_sim.last_applied_force:+.3f} N" + (" · RAIL CONTACT — reset to continue" if self.manual_sim.rail_hit else ""))
            values = np.asarray(self.manual_samples)
            self.manual_curve.setData(values[:, 0], values[:, 1])
            self.manual_plot.setXRange(max(0., self.manual_time - 10), max(2., self.manual_time), padding=.01)

        def _close_plots(self):
            """Dismantle linked graphics while their scenes and Qt app exist.

            Parent-widget close does not invoke PlotWidget.close(). Leaving
            its axes, menus and scene items to interpreter destruction can
            produce a native crash after an otherwise successful session.
            """
            if self._plots_closed:
                return
            self._plots_closed = True
            plots = tuple(self.findChildren(pg.PlotWidget))
            # Replay charts share a time axis. Disconnect every endpoint
            # before closing any of the linked scenes.
            for plot in plots:
                plot.setXLink(None)
                plot.setYLink(None)
            for plot in plots:
                plot.close()
                plot.deleteLater()

        def closeEvent(self, event):
            # Deliberately no learner/evaluator process signals here.
            self._closing = True; self.playing = False; self.manual_running = False
            self.poll_timer.stop(); self.play_timer.stop()
            executor = getattr(self, "_guard_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            for name in ("_run_manager_dialog", "_search_setup_dialog", "_network_editor"):
                dialog = getattr(self, name, None)
                if dialog is not None:
                    dialog.close()
            if self._tasks:
                self.hide(); event.ignore()
                for task in self._tasks:
                    task.requestInterruption()
            else:
                self._close_plots()
                event.accept()

        def dispose(self):
            """Finish local work and queue Qt destruction before app teardown.

            A normal close waits asynchronously in closeEvent. The owner also
            uses this finalizer if the application event loop exits directly.
            Detached learner/evaluator jobs are deliberately not touched.
            """
            if self._disposed:
                return
            self._disposed = True
            self._closing = True
            self.playing = False; self.manual_running = False
            self.poll_timer.stop(); self.play_timer.stop()
            executor = getattr(self, "_guard_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            tasks = tuple(self._tasks)
            for task in tasks:
                task.requestInterruption()
            for task in tasks:
                task.wait()
                task.deleteLater()
            self._tasks.clear()
            self._slice_task = None
            self.close()
            self._close_plots()
            self.deleteLater()

else:
    class ResearchViewer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("The research viewer requires PySide6-Essentials and pyqtgraph. " + QT_IMPORT_ERROR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect PS600 research training, snapshots and recorded episodes independently.")
    parser.add_argument("--run", type=Path, help="Attach to a research run directory")
    parser.add_argument("--episode", type=Path, help="Open a recorded episode .npz")
    parser.add_argument("--run-manager-root", type=Path, help="Shared runs folder for learner coordination (default: this project's runs/)")
    parser.add_argument("--density", choices=DENSITIES, default=None,
                        help="Layout density: compact trims padding for screens up to ~1080 px tall (DPI-scaled), "
                             "comfortable keeps the roomy layout; auto (default, or PS600_GUI_DENSITY) picks by screen height")
    args = parser.parse_args(argv)
    if not QT_AVAILABLE:
        parser.error("Install the research GUI requirements (PySide6-Essentials and pyqtgraph). " + QT_IMPORT_ERROR)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("PS600 Research")
    app.setFont(QtGui.QFont("Segoe UI", 10))
    window = ResearchViewer(run=args.run, episode=args.episode, run_manager_root=args.run_manager_root,
                            density=args.density)
    if window.fits_preferred_size():
        window.show()
    else:
        window.showMaximized()          # small or high-DPI-scaled screen: use all of it
    try:
        raise SystemExit(app.exec())
    finally:
        window.dispose()
        # processEvents() alone does not deliver DeferredDelete. Destroy the
        # owned window/plots now, while QApplication graphics state is alive.
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    main()
