"""Controlled policy comparisons and actual Optuna training experiments."""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
import hashlib
import math
import os
from pathlib import Path

from .checkpoints import load_actor_payload, read_json, resolve_snapshot_path, write_json_atomic
from .config import config_hash, save_config
from ..simulators.registry import simulator_to_dict
from .environment_factory import active_environment, environment_settings
from .evaluator import evaluate_snapshot


def _comparison_conditions(config, metadata=None):
    # Friction is the explicitly swept variable. Delays, guards and the saved
    # reward must remain the same for every actor in a controlled comparison.
    simulator, extras = active_environment(config, snapshot_metadata=metadata, friction_override=1.0)
    environment = environment_settings(config, snapshot_metadata=metadata)
    return {"simulator": simulator_to_dict(simulator), "environment": asdict(environment),
            "randomization": extras.get("parameter_randomization", {}),
            "physics_dtype": config.training.dtype, "reward_hash": config.reward.digest}


def compare_snapshots(snapshots, output, *, friction_scales=(0.0, 0.5, 1.0),
                      episodes=20, seed=2000000, seeds=None, device="cpu", record_episodes=2):
    """Freeze pointers first, then evaluate every actor on identical conditions.

    No comparison result is submitted to a curriculum gate. Saved policies may
    have different training hyperparameters, but their physics and success
    definitions must match for an unambiguous comparison.
    """
    paths = [resolve_snapshot_path(path) for path in snapshots]
    if not paths:
        raise ValueError("At least one snapshot is required")
    frozen = [load_actor_payload(path, "cpu") for path in paths]
    conditions = _comparison_conditions(frozen[0][2], frozen[0][1])
    for item in frozen[1:]:
        other = _comparison_conditions(item[2], item[1])
        if any(other[key] != conditions[key] for key in ("simulator", "environment", "physics_dtype", "randomization")):
            raise ValueError("Comparisons require identical physical targets, active delay distributions, "
                             "operating boundaries, measurements, histories, dtype, and success rules; "
                             "choose actors with the same active conditions")
        if other["reward_hash"] != conditions["reward_hash"]:
            raise ValueError("Comparisons require identical saved reward functions; "
                             "choose actors with the same reward revision or expression")
    levels = list(friction_scales)
    if (not levels or any(isinstance(level, bool) or not isinstance(level, (int, float))
                          or not math.isfinite(level) or not 0 <= level <= 1 for level in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError("Provide distinct friction fractions in [0, 1]")
    if seeds is None:
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
            raise ValueError("episodes must be a positive integer")
        seeds = list(range(seed, seed + episodes))
    else:
        seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Provide distinct nonnegative integer seeds")
    _nonnegative_integer(record_episodes, "record_episodes")
    output = Path(output).expanduser().resolve()
    if output.exists() and any(path.name != "console.log" for path in output.iterdir()):
        raise FileExistsError("Choose a new comparison directory to preserve prior evidence")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "kind": "controlled_policy_comparison", "seeds": seeds,
                "friction_scales": levels, "conditions": conditions, "device": str(device),
                "snapshots": [{"path": str(path), "checkpoint_id": item[1]["checkpoint_id"],
                               "config_hash": item[1]["config_hash"]} for path, item in zip(paths, frozen)]}
    write_json_atomic(output / "experiment.json", manifest)
    rows = []
    for index, (path, item) in enumerate(zip(paths, frozen)):
        info = item[1]
        for level_index, level in enumerate(levels):
            # The index keeps distinct levels distinct even when their display
            # strings round to the same six decimal places.
            destination = output / f"policy_{index:02d}_{info['checkpoint_id'][:12]}" / f"friction_{level_index:03d}_{level:.6f}"
            result = evaluate_snapshot(path, destination, seeds=seeds, friction_scale=level,
                                       device=device, record_episodes=record_episodes)
            row = {"policy_index": index, "checkpoint_id": info["checkpoint_id"],
                   "training_transitions": info["transitions"], "policy_friction_scale": info["friction_scale"],
                   "test_friction_scale": level, "evaluation_dir": str(destination)}
            row.update({key: value for key, value in result["summary"].items()
                        if isinstance(value, (str, int, float, bool))})
            rows.append(row)
            with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    result = {**manifest, "status": "complete", "rows": rows}
    write_json_atomic(output / "comparison.json", result)
    return result


def _nonnegative_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class _SearchLock:
    """One search process owns an output directory; the OS releases its lock."""

    def __init__(self, path):
        self.path, self.handle = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            self.handle = None
            raise RuntimeError("Another Optuna search owns this output directory") from error
        return self

    def __exit__(self, *exc):
        self.handle.close()


def _trial_sampler_seed(search_seed, trial_number):
    """Stable uint32 seed, independent of process boundaries and Python hash."""
    value = f"ps600-tpe-v1:{search_seed}:{trial_number}".encode("ascii")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def _ranges_overlap(first, second):
    return max(first.start, second.start) < min(first.stop, second.stop)


def _validate_held_out_seeds(config, trial_number, transitions, evaluation_seed, evaluation_episodes):
    """Reserve independent test seeds before any expensive trial is started.

    The runner can request at most one new validation batch per configured
    evaluation interval. Its final vector tick can exceed the transition
    budget by fewer than num_envs rows. Reserve that complete upper bound,
    including the first configured batch even for very short smoke budgets.
    """
    training_seed = config.training.seed + trial_number * 10000
    training = range(training_seed, training_seed + config.training.num_envs)
    held_out = range(evaluation_seed, evaluation_seed + evaluation_episodes)
    if _ranges_overlap(held_out, training):
        raise ValueError(f"Held-out evaluation seeds overlap training seeds for trial {trial_number}")
    interval = config.curriculum.eval_every if config.curriculum.enabled else config.training.snapshot_every
    possible_transitions = transitions + config.training.num_envs - 1
    batches = max(1, (possible_transitions + interval - 1) // interval)
    start = config.evaluation.seed
    stop = start + batches * config.evaluation.episodes
    # The learner's validation allocator skips this trial's training seeds.
    if training.stop > start and training.start < stop:
        stop += training.stop - max(start, training.start)
    if _ranges_overlap(held_out, range(start, stop)):
        raise ValueError(f"Held-out evaluation seeds overlap possible curriculum/evaluation seeds for trial {trial_number}")
    return training_seed


def run_optuna(config, output, *, trials=10, transitions=None, seed=42,
               evaluation_episodes=20, evaluation_seed=3000000, device=None,
               study_name=None, storage=None):
    """Deprecated v4.1 API, retained for loading/reproducing existing studies.

    New searches use ``hpo.run_hyperparameter_search`` and research_sweep.py.
    This legacy implementation cannot resume into the new study schema: its
    single-seed weighted score and resource protocol are intentionally frozen.

    Tune the selected learner and score held-out deterministic episodes.

    Objective = 1000 * final-hold rate - 100 * rail-hit rate + mean balanced
    seconds + 0.01 * mean return. Its components remain visible independently.
    This search never changes the calibrated plant or the curriculum rules.
    Each trial reconstructs a TPE sampler from a recorded seed derived from
    (search_seed, trial.number), while retaining all earlier trial history.
    Sequential uninterrupted and resumed searches therefore use the same
    suggestions given the same completed trial outcomes and Optuna version.
    There is no pickled sampler state. Concurrent search writers are refused.
    """
    import warnings
    warnings.warn("run_optuna is the deprecated v4.1 study protocol; use run_hyperparameter_search "
                  "for paired seeds, pruning and fixed-task confirmation", DeprecationWarning, stacklevel=2)
    config.validate()
    if config.staged_curriculum.enabled or config.learning_schedule.enabled:
        raise ValueError("Staged Optuna searches need a common held-out delay and reward profile, "
                         "which is not configured here. Use a legacy/adaptive preset for a "
                         "controlled hyperparameter search.")
    try:
        import optuna
    except ImportError as error:
        raise ImportError("Optuna is optional; install requirements-research-optional.txt") from error
    from .runner import run_training
    _nonnegative_integer(trials, "trials", 1)
    _nonnegative_integer(seed, "search seed")
    _nonnegative_integer(evaluation_episodes, "evaluation_episodes", 1)
    _nonnegative_integer(evaluation_seed, "evaluation_seed")
    budget = config.training.total_transitions if transitions is None else transitions
    _nonnegative_integer(budget, "transitions_per_trial", 1)
    if not config.on_policy and budget <= config.training.learning_starts:
        raise ValueError("Trial budget must exceed learning_starts to measure a learned policy")
    if study_name is None:
        study_name = f"ps600_{config.algorithm}"
    if not isinstance(study_name, str) or not study_name.strip():
        raise ValueError("study_name must be a nonempty string")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    database = storage or "sqlite:///" + (output / "optuna.sqlite3").as_posix()
    settings = {"schema_version": 1, "kind": f"optuna_{config.algorithm}_search", "base_config": config.to_dict(),
                "base_config_hash": config_hash(config), "search_seed": seed,
                "transitions_per_trial": budget,
                "evaluation_episodes": evaluation_episodes, "evaluation_seed": evaluation_seed,
                "objective": "1000*final_success_rate - 100*rail_hit_rate + balanced_seconds + 0.01*mean_return",
                "device_override": device, "study_name": study_name, "storage": database,
                "sampler": {"name": "TPESampler", "optuna_version": optuna.__version__,
                            "schedule": "ps600-tpe-v1", "execution": "sequential n_jobs=1",
                            "seed_derivation": "uint32 big-endian first four SHA256 bytes of ASCII ps600-tpe-v1:{search_seed}:{trial_number}"},
                "seed_policy": {"training": "base training seed + 10000 * trial number",
                                "held_out": "disjoint from training and all possible validation seed batches within the trial budget"}}
    algorithm_config = config.algorithm_config
    capacity = (algorithm_config.rollout_steps * config.training.num_envs if config.on_policy
                else algorithm_config.replay_capacity)
    batch_limit = min(capacity, settings["transitions_per_trial"])
    batch_options = [value for value in (64, 128, 256, 512, 1024) if value <= batch_limit]
    if not batch_options:
        if config.on_policy:
            batch_options = [max(1, min(algorithm_config.batch_size, batch_limit))]
        else:
            if algorithm_config.batch_size > batch_limit:
                raise ValueError("Trial budget/replay capacity must allow at least one complete learner minibatch")
            batch_options = [algorithm_config.batch_size]

    expected_trial_number = None

    def objective(trial):
        if trial.number != expected_trial_number:
            raise RuntimeError("The Optuna study changed concurrently; sequential trial numbering is required")
        training_seed = _validate_held_out_seeds(config, trial.number, budget, evaluation_seed, evaluation_episodes)
        trial.set_user_attr("sampler_seed", _trial_sampler_seed(seed, trial.number))
        trial.set_user_attr("training_seed", training_seed)
        parameters = {"learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True)}
        if config.on_policy:
            parameters["clip_epsilon"] = trial.suggest_float("clip_epsilon", 0.1, 0.3)
        else:
            parameters["tau"] = trial.suggest_float("tau", 0.002, 0.02, log=True)
        parameters["batch_size"] = trial.suggest_categorical("batch_size", batch_options)
        if config.on_policy:
            parameters["epochs"] = trial.suggest_categorical("epochs", [3, 5, 10])
        # Explicit per-network rates in a base YAML would otherwise silently
        # override the trial's proposed shared rate. Keep historical SAC search
        # suggestions unchanged when its original rate overrides are absent.
        for field in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
            if getattr(algorithm_config, field, None) is not None:
                parameters[field] = parameters["learning_rate"]
        selected = replace(algorithm_config, **parameters)
        training = replace(config.training, total_transitions=settings["transitions_per_trial"],
                           seed=training_seed,
                           updates_per_batch=(config.training.updates_per_batch if config.on_policy else
                               trial.suggest_categorical("updates_per_batch", [4, 8, 16, 32])),
                           device=device or config.training.device)
        trial_config = replace(config, **{config.algorithm: selected}, training=training).validate()
        destination = output / f"trial_{trial.number:04d}"
        trial.set_user_attr("run_directory", str(destination))
        run_training(trial_config, destination)
        snapshot = resolve_snapshot_path(destination)
        # Always test the same full target, regardless of each trial's current
        # curriculum stage. A short trial may perform poorly; that is recorded.
        result = evaluate_snapshot(snapshot, destination / "held_out_evaluation",
                                   episodes=evaluation_episodes, seed=evaluation_seed,
                                   friction_scale=1.0, device=trial_config.evaluation.device,
                                   record_episodes=min(2, evaluation_episodes))
        summary = result["summary"]
        for key in ("final_success_rate", "rail_hit_rate", "balanced_seconds", "mean_return", "rms_voltage"):
            trial.set_user_attr(key, summary[key])
        trial.set_user_attr("checkpoint_id", summary["checkpoint_id"])
        trial.set_user_attr("curriculum_complete", read_json(destination / "status.json")["curriculum_complete"])
        return 1000 * summary["final_success_rate"] - 100 * summary["rail_hit_rate"] + summary["balanced_seconds"] + 0.01 * summary["mean_return"]

    with _SearchLock(output / "search.lock"):
        settings_path = output / "search.json"
        if settings_path.exists():
            if read_json(settings_path) != settings:
                raise ValueError("An existing search has different settings or sampler schedule; choose a new output directory")
        elif any(path.name not in {"console.log", "search.lock"} for path in output.iterdir()):
            raise FileExistsError("Choose a new search directory to preserve prior evidence")
        study = optuna.create_study(study_name=study_name, storage=database, load_if_exists=True,
                                    direction="maximize", sampler=optuna.samplers.TPESampler(seed=_trial_sampler_seed(seed, 0)))
        identity = {"settings_hash": config_hash(settings), "output_directory": str(output)}
        previous_identity = study.user_attrs.get("ps600_search_identity")
        previous_trials = study.get_trials(deepcopy=False)
        if previous_identity is not None and previous_identity != identity:
            raise ValueError("The Optuna study belongs to different search settings or an output directory")
        if previous_identity is None and previous_trials:
            raise ValueError("The existing Optuna study has no matching reproducible-search identity")
        if any(t.state in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING) for t in previous_trials):
            raise RuntimeError("The Optuna study contains running or queued trials; resolve them before resuming sequential search")
        next_number = max((t.number for t in previous_trials), default=-1) + 1
        for number in range(next_number, next_number + trials):
            training_seed = _validate_held_out_seeds(config, number, budget, evaluation_seed, evaluation_episodes)
            replace(config, training=replace(config.training, seed=training_seed,
                    total_transitions=budget, device=device or config.training.device)).validate()
        study.set_user_attr("ps600_search_identity", identity)
        write_json_atomic(settings_path, settings)
        save_config(output / "base_config.yaml", config)
        try:
            for number in range(next_number, next_number + trials):
                # Changing this public attribute retains the stored observations
                # while making sampler randomness independent of process restarts.
                expected_trial_number = number
                study.sampler = optuna.samplers.TPESampler(seed=_trial_sampler_seed(seed, number))
                study.optimize(objective, n_trials=1, n_jobs=1)
        finally:
            rows = [{"trial": t.number, "state": t.state.name, "value": t.value,
                     **t.params, **t.user_attrs} for t in study.trials]
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (output / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            write_json_atomic(output / "trials.json", {"trials": rows})
        best = study.best_trial
        result = {"best_trial": best.number, "value": best.value, "parameters": best.params,
                  "metrics": best.user_attrs, "storage": database, "study_name": study_name}
        write_json_atomic(output / "best_trial.json", result)
        return result
