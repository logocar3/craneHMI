"""Sequential, resumable TPE search with paired seeds and fixed-task pruning.

One run-manager lease owns the complete study, including evaluation gaps.
Every resource rung continues full checkpoints, replay and RNG state. Search
and confirmation episodes never enter learner gates or replay buffers.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import threading

from .atomic_io import AtomicReplaceBlocked
from .benchmark_evaluation import evaluate_fixed_benchmark, validate_benchmark_compatibility
from .checkpoints import (
    _sha256, load_actor_payload, load_training_checkpoint, publish_actor_snapshot,
    read_json, write_json_atomic,
)
from .config import config_hash, save_config
from .experiments import _SearchLock, _trial_sampler_seed
from .hpo_config import HPOConfig, apply_parameters
from .run_manager import RunRegistry


HPO_ENGINE_VERSION = "sequential_tpe_fixed_benchmark_v1"


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def aggregate_benchmark_results(results):
    """Finite, success-first score with strictly bounded lower-priority terms.

    A single additional successful episode outweighs ALL possible changes in
    boundary hits, hold progress and fixed-benchmark reward. Given equal success
    counts, a single avoided physical/operating boundary violation also
    outweighs all lower terms. This
    encoding assumes the same seed/episode counts at every rung and candidate.
    """
    if not results:
        raise ValueError("At least one complete benchmark result is required")
    rows = [row for result in results for row in result["episodes"]]
    if not rows:
        raise ValueError("Benchmark contains no episodes")
    if any(not result["summary"].get("evaluation_complete") for result in results):
        raise ValueError("Only complete benchmark batches can rank or prune candidates")
    n = len(rows)
    successes = sum(bool(row["final_success"]) for row in rows)
    rail_free = sum(not bool(row["rail_hit"]) for row in rows)
    boundary_free = sum(not bool(row.get("boundary_violation", row["rail_hit"])) for row in rows)
    returns = [float(row["return"]) for row in rows]
    holds = [float(row["max_hold_seconds"]) for row in rows]
    if any(not math.isfinite(value) for value in returns + holds):
        raise ValueError("Non-finite benchmark metrics cannot rank an HPO trial")
    windows = [float(result["summary"]["success_hold_seconds"]) for result in results]
    if len(set(windows)) != 1 or windows[0] <= 0:
        raise ValueError("Benchmark success windows differ between training seeds")
    mean_return = sum(returns) / n
    hold_progress = sum(min(1.0, max(0.0, value / windows[0])) for value in holds) / n
    return_tiebreak = 0.5 + math.atan(mean_return) / math.pi
    score = (successes + (boundary_free + 0.5 * hold_progress + 0.25 * return_tiebreak) / (n + 1)) / (n + 1)
    seed_success = [sum(bool(row["final_success"]) for row in result["episodes"]) / len(result["episodes"])
                    for result in results]
    mean_seed = sum(seed_success) / len(seed_success)
    metrics = {"score": score, "episodes": n, "successful_episodes": successes,
            "rail_free_episodes": rail_free, "final_success_rate": successes / n,
            "boundary_free_episodes": boundary_free,
            "boundary_violation_rate": 1.0 - boundary_free / n,
            "rail_hit_rate": 1.0 - rail_free / n, "mean_return": mean_return,
            "mean_max_hold_seconds": sum(holds) / n, "hold_progress": hold_progress,
            "training_seed_success_rates": seed_success,
            "training_seed_success_std": math.sqrt(sum((value - mean_seed)**2 for value in seed_success)
                                                    / len(seed_success)),
            "score_definition": "(success_count + (boundary_free_count + 0.5*hold_progress + 0.25*(0.5+atan(mean_return)/pi))/(N+1))/(N+1)"}
    physical = [result["summary"].get("physical_objectives", result["summary"].get("multiobjective"))
                for result in results]
    if all(item is not None for item in physical):
        counts = [len(result["episodes"]) for result in results]
        complete_count = sum(item.get("complete_window_count", 0) for item in physical)
        costs = {"complete_window_count": complete_count, "missing_window_count": n - complete_count,
                 "valid": all(item.get("valid") is True for item in physical),
                 "signal_source": physical[0].get("signal_source")}
        for key in ("mean_abs_x_m", "mean_abs_phi_deg", "rms_u_V"):
            values = [item.get(key) for item in physical]
            if costs["valid"] and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                value = sum(count * (item**2 if key == "rms_u_V" else item)
                            for count, item in zip(counts, values)) / n
                costs[key] = math.sqrt(value) if key == "rms_u_V" else value
            else:
                costs[key] = None
        metrics["physical_objectives"] = costs
    return metrics


def _checkpoint_reference(path):
    """Check immutable lineage without deserializing a potentially large replay."""
    path = Path(path).expanduser().resolve()
    sidecar = read_json(path.with_suffix(".json"))
    if sidecar.get("kind") != "training" or sidecar.get("sha256") != _sha256(path):
        raise ValueError("HPO continuation checkpoint is incomplete or its checksum changed")
    transitions = sidecar.get("transitions")
    if isinstance(transitions, bool) or not isinstance(transitions, int) or transitions < 0:
        raise ValueError("HPO continuation checkpoint has invalid progress")
    return {"checkpoint": str(path), "checkpoint_sha256": sidecar["sha256"],
            "checkpoint_id": sidecar["checkpoint_id"], "transitions": transitions}


def _validate_candidate_checkpoint(payload, expected_config):
    """Permit authored stage rewards, while excluding interactive trial edits."""
    from .config import ResearchConfig
    from .runner import _semantics
    saved = ResearchConfig.from_dict(payload["config"])
    stage = payload["curriculum_state"]["stage_index"]
    if payload.get("runtime_revision", 0) != stage:
        raise ValueError("HPO candidates are frozen: a live optimizer/reward edit changed this trial; start a new study")
    if expected_config.learning_schedule.enabled:
        expected_reward = expected_config.resolved_stages[stage].reward.expression
    elif expected_config.staged_curriculum.enabled and stage > 0:
        expected_reward = expected_config.staged_curriculum.reward_for_stage(stage,
            expected_config.simulator, expected_config.environment.operating_clearance).expression
    else:
        expected_reward = expected_config.reward.expression
    if (saved.reward.expression != expected_reward or
            _semantics(saved) != _semantics(replace(expected_config, reward=saved.reward))):
        raise ValueError("HPO checkpoint changed the frozen optimizer/task or authored stage reward")
    for field in ("seed", "num_envs", "dtype", "device", "updates_per_batch", "rollout_steps",
                  "learning_starts", "random_action_hold_steps"):
        if getattr(saved.training, field) != getattr(expected_config.training, field):
            raise ValueError(f"HPO checkpoint changed frozen training.{field}")
    return saved


def _capture_checkpoint_actor(checkpoint, destination, expected_config=None):
    """Publish actor tensors from the EXACT full learner being scored.

    Each segment is a new directory, so its final checkpoint is never replaced
    by a later rung. This makes the pair usable for resuming the chosen policy.
    """
    destination = Path(destination)
    payload = load_training_checkpoint(checkpoint, "cpu")
    agent = payload["agent"]
    algorithm = payload["config"].get("algorithm", "sac")
    if expected_config is not None:
        _validate_candidate_checkpoint(payload, expected_config)
    prefix = "actor_network_params."
    weights = ({name[len(prefix):]: value for name, value in agent["loss"].items() if name.startswith(prefix)}
               if algorithm == "sac" else agent["actor"])
    if not weights:
        raise ValueError("The continuation checkpoint contains no actor tensors")
    context = payload.get("active_dynamics", {})
    metadata = {
        "run_id": payload["run_id"], "transitions": payload["transitions"],
        "gradient_updates": agent["gradient_updates"], "actor_updates": agent.get("actor_updates", 0),
        "stage_index": payload["curriculum_state"]["stage_index"],
        "friction_scale": (1.0 if context.get("mode") in ("schedule", "adaptive")
                           else context.get("friction_range", [1.0, 1.0])[1]),
        "runtime_revision": payload.get("runtime_revision", 0),
        "active_dynamics": context, "purpose": "hpo_resource_checkpoint",
        "source_training_checkpoint": str(Path(checkpoint).resolve()),
    }
    if (destination / "snapshots" / "latest.json").exists():
        actor_payload, info, _ = load_actor_payload(destination)
    else:
        info = publish_actor_snapshot(destination, weights, agent["actor_spec"], payload["config"], metadata)
        actor_payload, info, _ = load_actor_payload(info["checkpoint_path"])
    from .best_checkpoints import _validate_pair
    _validate_pair(actor_payload, info, payload)
    reference = _checkpoint_reference(checkpoint)
    pair = {**reference, "actor": info["checkpoint_path"], "actor_sha256": info["sha256"],
            "actor_checkpoint_id": info["checkpoint_id"], "config_hash": info["config_hash"],
            "gradient_updates": info["gradient_updates"], "algorithm": algorithm,
            "resume_reward": payload["config"]["reward"]}
    write_json_atomic(destination / "pair.json", pair)
    return pair


class _SearchStopped(Exception):
    pass


class _SearchRunner:
    def __init__(self, config, settings, benchmark, output, lease, optuna):
        self.config, self.settings, self.benchmark = config, settings, benchmark
        self.output, self.lease, self.optuna = Path(output), lease, optuna
        self.stop_file = self.output / "STOP"
        self.resources = settings.rounded_resources(config)
        self.state_path = self.output / "search_state.json"
        self.state = (read_json(self.state_path) if self.state_path.exists() else
                      {"schema_version": 1, "active_trial": None, "selected_trial": None,
                       "confirmation": {}, "sealed": False})
        self.status_lock = threading.Lock()
        self.status = {"schema_version": 1, "kind": "hyperparameter_search",
                       "algorithm": config.algorithm, "trial_limit": settings.max_trials,
                       "study_name": settings.study_name, "run_id": settings.study_name,
                       "run_manager": {"root": str(lease.registry.root), "entry_id": lease.token},
                       "budget": settings.budget_preview(config), "best_trial": None}
        pruner = (optuna.pruners.NopPruner() if settings.pruner == "none" else
                  optuna.pruners.MedianPruner(n_startup_trials=settings.prune_startup_trials,
                      n_warmup_steps=settings.prune_warmup_rungs, n_min_trials=settings.prune_min_trials))
        self.study = optuna.create_study(study_name=settings.study_name, direction="maximize",
            storage="sqlite:///" + str(self.output / "optuna.sqlite3"), load_if_exists=True,
            sampler=self._sampler(0), pruner=pruner)

    def _sampler(self, number):
        sampler = self.optuna.samplers.TPESampler(
            seed=_trial_sampler_seed(self.settings.sampler_seed, number),
            n_startup_trials=self.settings.startup_trials, multivariate=True)
        if number == 0 and self.settings.include_baseline:
            return self.optuna.samplers.PartialFixedSampler(self.settings.baseline_parameters(self.config), sampler)
        return sampler

    def _save_state(self):
        write_json_atomic(self.state_path, self.state)

    def _check_stop(self):
        if self.stop_file.exists() or self.lease.stop_requested:
            raise _SearchStopped()

    def _total_transitions(self):
        total = 0
        for path in (self.output / "trials").glob("trial_*/trial.json"):
            journal = read_json(path)
            total += sum(item.get("transitions", 0) for item in journal.get("seed_runs", {}).values())
        total += sum(item.get("transitions", 0) for item in self.state["confirmation"].get("seed_runs", {}).values())
        return total

    def _publish(self, **values):
        with self.status_lock:
            self.status.update(values, updated_utc=_utc())
            for name in ("status.json", "hpo_status.json"):
                try:
                    write_json_atomic(self.output / name, self.status, retry_timeout=.2)
                except AtomicReplaceBlocked:
                    # Telemetry must not kill a Windows learner when a viewer
                    # briefly holds a file open; durable journals still retry.
                    pass

    @contextmanager
    def _mirror_training(self, directory, before):
        stopped = threading.Event()
        aggregate_before = self._total_transitions()
        def monitor():
            while not stopped.wait(1.0):
                try:
                    child = read_json(directory / "status.json")
                    current = int(child.get("transitions", before))
                    self._publish(transitions=aggregate_before + max(0, current - before),
                                  active_seed_transitions=current,
                                  active_gradient_updates=child.get("gradient_updates", 0),
                                  active_simulated_seconds_per_env=child.get("simulated_seconds_per_env"))
                except (OSError, ValueError, TypeError):
                    continue
        thread = threading.Thread(target=monitor, name="hpo-progress", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join(timeout=2.0)

    def _journal(self, number):
        directory = self.output / "trials" / f"trial_{number:05d}"
        path = directory / "trial.json"
        return directory, path, (read_json(path) if path.exists() else {
            "number": number, "parameters": None, "seed_runs": {}, "rungs": [], "state": "RUNNING"})

    def _recover_seed(self, progress):
        """An interrupted segment can resume from its latest complete checkpoint."""
        candidates = []
        for segment in progress.get("segments", []):
            if segment.get("complete"):
                continue
            directory = Path(segment["directory"])
            for name in ("final.pt", "failed.pt", "latest.pt"):
                path = directory / "checkpoints" / name
                if path.is_file() and path.with_suffix(".json").is_file():
                    reference = _checkpoint_reference(path)
                    candidates.append((reference["transitions"], reference, segment))
        if candidates:
            _, newest, segment = max(candidates, key=lambda item: item[0])
            if newest["transitions"] >= progress.get("transitions", 0):
                progress.update(newest)
                progress["checkpoint_segment"] = segment["directory"]
                status_path = Path(segment["directory"]) / "status.json"
                status = read_json(status_path) if status_path.exists() else {}
                progress["qualified_early"] = bool(status.get("curriculum_complete")
                    and status.get("status") == "complete" and newest["transitions"] < segment["target_steps"])
                segment["complete"] = True
        return progress

    def _train_seed(self, candidate, seed, target, progress, directory, save):
        from .runner import _run_training_owned

        self._check_stop()
        self._recover_seed(progress)
        expected = replace(candidate, training=replace(candidate.training, seed=seed))
        if progress.get("checkpoint") and progress.get("pair", {}).get("checkpoint_sha256") != progress["checkpoint_sha256"]:
            progress["pair"] = _capture_checkpoint_actor(progress["checkpoint"],
                Path(progress["checkpoint_segment"]) / "hpo_actor", expected)
            save()
        if progress.get("transitions", 0) < target and not progress.get("qualified_early"):
            segments = progress.setdefault("segments", [])
            segment = directory / "segments" / f"segment_{len(segments):04d}"
            before = progress.get("transitions", 0)
            segments.append({"directory": str(segment), "target_steps": target, "before_steps": before})
            save()
            training = replace(candidate.training, seed=seed, total_transitions=target - before, save_replay=True)
            from .rewards import RewardConfig
            # A stage may legitimately have installed its authored reward.
            # Continue that exact current revision, keeping schedule defaults
            # frozen to the original definitions.
            reward = (RewardConfig(**progress["pair"]["resume_reward"])
                      if progress.get("pair") else candidate.reward)
            chunk = replace(candidate, training=training, reward=reward).validate()
            self._publish(phase="confirmation_training" if self.state["sealed"] else "training",
                          active_seed=seed, active_run_dir=str(segment),
                          active_seed_transitions=before, transitions=self._total_transitions())
            print(f"[HPO {_utc()}] trial={self.status.get('trial_number')} seed={seed} "
                  f"steps={before:,}->{target:,} starting/resuming {segment}", flush=True)
            with self._mirror_training(segment, before):
                checkpoint = _run_training_owned(chunk, segment, resume=progress.get("checkpoint"),
                                                  stop_file=self.stop_file, lease=self.lease)
            progress.update(_checkpoint_reference(checkpoint))
            progress["checkpoint_segment"] = str(segment)
            segments[-1]["complete"] = True
            child = read_json(segment / "status.json")
            progress["qualified_early"] = bool(child.get("curriculum_complete")
                and child.get("status") == "complete" and progress["transitions"] < target)
            save()
            self._check_stop()
            if progress["transitions"] < target and not progress["qualified_early"]:
                raise RuntimeError("Learner stopped below its resource target without a stop request or qualification")
        pair_dir = Path(progress["checkpoint_segment"]) / "hpo_actor"
        if (progress.get("pair", {}).get("checkpoint_sha256") != progress["checkpoint_sha256"]):
            progress["pair"] = _capture_checkpoint_actor(progress["checkpoint"], pair_dir, expected)
        save()
        return progress["pair"]

    def _evaluate(self, pair, entry, directory, seeds, purpose, save):
        self._check_stop()
        expected = {"source_checkpoint_id": pair["actor_checkpoint_id"],
                    "source_snapshot_sha256": pair["actor_sha256"],
                    "benchmark_config_hash": config_hash(self.benchmark),
                    "purpose": purpose, "seeds": list(seeds)}
        previous = entry.get("output_dir")
        if previous and (Path(previous) / "summary.json").is_file():
            result = read_json(Path(previous) / "summary.json")
            if any(result["summary"].get(key) != value for key, value in expected.items()):
                raise ValueError("Saved HPO evaluation identity changed; refusing to reuse it")
            if not result["summary"].get("evaluation_complete"):
                raise ValueError("Saved HPO evaluation is incomplete")
            return result
        attempt = 0
        while (directory / f"attempt_{attempt:03d}").exists():
            attempt += 1
        output = directory / f"attempt_{attempt:03d}"
        entry["output_dir"] = str(output)
        save()
        self._publish(phase=purpose, active_snapshot=pair["actor"], transitions=self._total_transitions())
        from .evaluator import EvaluationCancelled
        try:
            result = evaluate_fixed_benchmark(pair["actor"], self.benchmark, output, seeds=seeds,
                device=self.settings.evaluation_device,
                record_episodes=self.settings.confirmation_record_episodes if purpose == "hpo_confirmation" else 0,
                stop_requested=lambda: self.stop_file.exists() or self.lease.stop_requested, purpose=purpose)
        except EvaluationCancelled as error:
            raise _SearchStopped() from error
        if any(result["summary"].get(key) != value for key, value in expected.items()):
            raise ValueError("Fixed benchmark result does not identify the requested actor/task/seeds")
        if self.config.state_restarts.enabled:
            # Tuning and confirmation must score ordinary-start episodes only.
            from .evaluation_origins import normal_start_problem
            problem = normal_start_problem(result["summary"])
            if problem is not None or result["summary"].get("training_uses_state_restarts") is not True:
                raise ValueError(f"HPO benchmark lacks normal-start evidence: {problem or 'missing source provenance'}")
        entry["summary"] = result["summary"]
        save()
        return result

    def _run_trial(self, trial):
        directory, path, journal = self._journal(trial.number)
        save = lambda: write_json_atomic(path, journal)
        parameters = {key: spec.suggest(trial, key) for key, spec in self.settings.space.items()}
        if journal["parameters"] is not None and journal["parameters"] != parameters:
            raise ValueError("Optuna parameters differ from the saved learner trial")
        journal["parameters"] = parameters
        save()
        try:
            candidate = apply_parameters(self.config, parameters)
        except ValueError as error:
            # Individually valid bounds can still form an invalid combination
            # (for example batch_size > a separately tuned replay_capacity).
            journal.update(state="FAIL", validation_error=str(error), finished_utc=_utc())
            trial.set_user_attr("validation_error", str(error))
            save()
            print(f"[HPO] trial={trial.number} rejected invalid settings: {error}", flush=True)
            return self.optuna.trial.TrialState.FAIL, None
        save_config(directory / "candidate_config.yaml", candidate)
        trial.set_user_attr("directory", str(directory))
        trial.set_user_attr("training_seeds", list(self.settings.training_seeds))
        trial.set_user_attr("benchmark_config_hash", config_hash(self.benchmark))
        for rung, target in enumerate(self.resources):
            self._check_stop()
            self._publish(status="training", trial_number=trial.number, rung=rung + 1,
                          rung_count=len(self.resources), resource_per_seed=target)
            if rung < len(journal["rungs"]) and journal["rungs"][rung].get("metrics"):
                metrics = journal["rungs"][rung]["metrics"]
            else:
                if rung == len(journal["rungs"]):
                    journal["rungs"].append({"resource_per_seed": target, "evaluations": {}})
                    save()
                record = journal["rungs"][rung]
                results = []
                for seed in self.settings.training_seeds:
                    progress = journal["seed_runs"].setdefault(str(seed), {"transitions": 0, "segments": []})
                    pair = self._train_seed(candidate, seed, target, progress,
                                            directory / f"seed_{seed}", save)
                    entry = record["evaluations"].setdefault(str(seed), {})
                    results.append(self._evaluate(pair, entry,
                        directory / "evaluations" / f"rung_{rung:03d}" / f"seed_{seed}",
                        self.settings.tuning_seeds, "hpo_tuning", save))
                metrics = aggregate_benchmark_results(results)
                record.update(metrics=metrics, completed_utc=_utc())
                save()
            # Re-reporting an existing rung is intentionally avoided: Optuna
            # persists its first value, while our journal validates identity.
            frozen = next(item for item in self.study.get_trials() if item.number == trial.number)
            if rung not in frozen.intermediate_values:
                trial.report(metrics["score"], step=rung)
            elif frozen.intermediate_values[rung] != metrics["score"]:
                raise ValueError("Optuna intermediate score differs from the durable rung journal")
            trial.set_user_attr("latest_metrics", metrics)
            print(f"[HPO {_utc()}] trial={trial.number} rung={rung+1}/{len(self.resources)} "
                  f"steps/seed={target:,} success={metrics['final_success_rate']:.1%} "
                  f"boundary_hits={metrics['boundary_violation_rate']:.1%} "
                  f"rail_hits={metrics['rail_hit_rate']:.1%} score={metrics['score']:.8f}", flush=True)
            # Final resource results are COMPLETE candidates; a last-minute
            # pruner decision must never discard fully paid-for evidence.
            if rung < len(self.resources) - 1 and trial.should_prune():
                journal.update(state="PRUNED", finished_utc=_utc())
                save()
                return self.optuna.trial.TrialState.PRUNED, None
        journal.update(state="COMPLETE", finished_utc=_utc())
        save()
        return self.optuna.trial.TrialState.COMPLETE, metrics["score"]

    def _export(self):
        trials = self.study.get_trials()
        rows = [{"number": trial.number, "state": trial.state.name, "value": trial.value,
                 "params": trial.params, "intermediate_values": trial.intermediate_values,
                 "metrics": trial.user_attrs.get("latest_metrics"),
                 "directory": trial.user_attrs.get("directory")} for trial in trials]
        write_json_atomic(self.output / "trials.json", rows)
        with (self.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("number", "state", "value", "params", "metrics", "directory"))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                                 for key, value in row.items() if key != "intermediate_values"})
        completed = [trial for trial in trials if trial.state == self.optuna.trial.TrialState.COMPLETE]
        if not completed:
            return None
        best = self.study.best_trial
        _, _, journal = self._journal(best.number)
        result = {"number": best.number, "value": best.value, "parameters": best.params,
                  "metrics": best.user_attrs["latest_metrics"],
                  "actor_checkpoint_pairs": {seed: item["pair"] for seed, item in journal["seed_runs"].items()},
                  "selection_dataset": "tuning", "benchmark_config_hash": config_hash(self.benchmark)}
        write_json_atomic(self.output / "best_trial.json", result)
        save_config(self.output / "best_config.yaml", apply_parameters(self.config, best.params))
        self._publish(best_trial=best.number, best_metrics=result["metrics"])
        return result

    def _confirm(self, best):
        # Selection is permanently fixed BEFORE any confirmation episode runs.
        chosen = self.state["selected_trial"]
        if chosen is not None and chosen != best["number"]:
            raise ValueError("Confirmation has already locked a different selected candidate")
        self.state.update(selected_trial=best["number"], sealed=True)
        self._publish(trial_number=best["number"], selection_locked=True, phase="confirmation")
        confirmation = self.state["confirmation"]
        confirmation.setdefault("seed_runs", {})
        confirmation.setdefault("evaluations", {})
        self._save_state()
        candidate = apply_parameters(self.config, best["parameters"])
        seeds = self.settings.confirmation_training_seeds or self.settings.training_seeds
        results, pairs = [], {}
        for seed in seeds:
            self._check_stop()
            if self.settings.confirmation_training_seeds:
                progress = confirmation["seed_runs"].setdefault(str(seed), {"transitions": 0, "segments": []})
                pair = self._train_seed(candidate, seed, self.resources[-1], progress,
                    self.output / "confirmation" / f"seed_{seed}", self._save_state)
            else:
                pair = best["actor_checkpoint_pairs"][str(seed)]
            pairs[str(seed)] = pair
            entry = confirmation["evaluations"].setdefault(str(seed), {})
            results.append(self._evaluate(pair, entry,
                self.output / "confirmation" / "evaluations" / f"seed_{seed}",
                self.settings.confirmation_seeds, "hpo_confirmation", self._save_state))
        metrics = aggregate_benchmark_results(results)
        report = {"selected_trial": best["number"], "selection_is_unchanged": True,
                  "training_seeds": list(seeds), "fresh_training_seeds": bool(self.settings.confirmation_training_seeds),
                  "evaluation_seeds": list(self.settings.confirmation_seeds), "metrics": metrics,
                  "actor_checkpoint_pairs": pairs, "completed_utc": _utc()}
        write_json_atomic(self.output / "confirmation.json", report)
        confirmation["complete"] = True
        self._save_state()
        return report

    def run(self):
        self.lease.clear_stale_stop(self.stop_file)
        self._publish(status="training", phase="initializing", transitions=self._total_transitions())
        try:
            if self.state["confirmation"].get("complete") and (self.output / "search_result.json").exists():
                result = read_json(self.output / "search_result.json")
                self._publish(status="complete", phase="complete", transitions=result["transitions"],
                              best_trial=result["best_trial"]["number"], active_run_dir=None)
                return result
            while True:
                self._check_stop()
                trials = self.study.get_trials()
                running = [trial for trial in trials if trial.state == self.optuna.trial.TrialState.RUNNING]
                if len(running) > 1 or any(trial.state == self.optuna.trial.TrialState.WAITING for trial in trials):
                    raise ValueError("Study contains unexpected concurrent/waiting trials; one local owner is required")
                if not running and len(trials) >= self.settings.max_trials:
                    break
                if self.state["sealed"]:
                    raise ValueError("This study has exposed its confirmation holdout; start a new study to search further")
                if running:
                    frozen = running[0]
                    self.study.sampler = self._sampler(frozen.number)
                    # Optuna documents Trial(study, trial_id). FrozenTrial's
                    # storage identifier is the single compatibility access
                    # needed to resume an unfinished ask/tell transaction;
                    # the exact Optuna version is frozen in study.json.
                    trial = self.optuna.trial.Trial(self.study, frozen._trial_id)
                else:
                    number = max((trial.number for trial in trials), default=-1) + 1
                    self.study.sampler = self._sampler(number)
                    trial = self.study.ask()
                self.state["active_trial"] = trial.number
                self._save_state()
                state, value = self._run_trial(trial)
                self.study.tell(trial, values=value, state=state)
                self.state["active_trial"] = None
                self._save_state()
                self._export()
            best = self._export()
            if best is None:
                raise RuntimeError("No trial reached its final resource; no best policy can be selected")
            confirmation = self._confirm(best)
            result = {"schema_version": 1, "kind": "hyperparameter_search", "status": "complete",
                      "study_name": self.settings.study_name, "algorithm": self.config.algorithm,
                      "best_trial": best, "confirmation": confirmation,
                      "transitions": self._total_transitions(), "completed_utc": _utc(),
                      "output_dir": str(self.output)}
            write_json_atomic(self.output / "search_result.json", result)
            self._publish(status="complete", phase="complete", transitions=result["transitions"],
                          active_run_dir=None, confirmation=confirmation["metrics"])
            return result
        except _SearchStopped:
            self._save_state()
            best = self._export()
            result = {"status": "stopped", "best_trial": best, "active_trial": self.state["active_trial"],
                      "output_dir": str(self.output), "resume": "Repeat the same search command to continue checkpoints"}
            self._publish(status="stopped", phase="stopped", transitions=self._total_transitions())
            return result
        except BaseException as error:
            self._save_state()
            self._publish(status="error", phase="error", error=f"{type(error).__name__}: {error}",
                          transitions=self._total_transitions())
            raise


def run_hyperparameter_search(training_config, search_config: HPOConfig, output, *, benchmark_config,
                              run_manager_root=None, reservation_token=None, device=None, resume=True):
    """Run or resume a single-process study, with at most one live learner.

    ``max_trials`` means the total study size, not additional trials. A resumed
    study must keep its task, space, seeds, rung budgets and Optuna version. It
    may increase max_trials only before confirmation starts.
    """
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("Automatic tuning requires Optuna: install requirements-research-optional.txt") from error
    if not isinstance(search_config, HPOConfig):
        search_config = HPOConfig.from_dict(search_config)
    config = (training_config if device is None else
              replace(training_config, training=replace(training_config.training, device=device)))
    search_config.validate_for(config)
    validate_benchmark_compatibility(config, benchmark_config)
    output = Path(output).expanduser().resolve()
    identity_settings = search_config.to_dict()
    identity_settings.pop("max_trials")
    from .batched_physics import RNG_VERSION
    from ..simulators.registry import simulator_version
    identity = {"engine": HPO_ENGINE_VERSION, "algorithm": config.algorithm,
                "training_config_hash": config_hash(config), "benchmark_config_hash": config_hash(benchmark_config),
                "search_settings": identity_settings, "optuna_version": optuna.__version__,
                "simulator_version": simulator_version(config.simulator), "rng_version": RNG_VERSION}
    registry = RunRegistry(run_manager_root)
    lease = registry.acquire_learner(output, config.algorithm, stop_file=output / "STOP",
                                     reservation_token=reservation_token, allow_parallel=False)
    try:
        with _SearchLock(output / ".hpo.lock"):
            manifest_path = output / "study.json"
            if manifest_path.exists():
                if not resume:
                    raise FileExistsError("HPO output already contains a study; choose a new directory or enable resume")
                old = read_json(manifest_path)
                if old.get("identity") != identity:
                    raise ValueError("HPO task, benchmark, seeds, space, budget, devices or software version changed; start a new study")
                if search_config.max_trials < old["max_trials"]:
                    raise ValueError("Resumed max_trials cannot shrink the existing study")
                state_path = output / "search_state.json"
                if state_path.exists() and read_json(state_path).get("sealed") and search_config.max_trials != old["max_trials"]:
                    raise ValueError("Confirmation holdout is already exposed; create a new study before increasing trials")
                old["max_trials"] = search_config.max_trials
                write_json_atomic(manifest_path, old)
            else:
                unexpected = {path.name for path in output.iterdir()} - {".hpo.lock", "learner.log", "console.log"}
                if unexpected:
                    raise FileExistsError("HPO output contains other artifacts; use a new study directory")
                write_json_atomic(manifest_path, {"schema_version": 1, "identity": identity,
                    "identity_hash": _json_hash(identity), "max_trials": search_config.max_trials,
                    "created_utc": _utc(), "budget": search_config.budget_preview(config)})
            save_config(output / "training_config.yaml", config)
            save_config(output / "benchmark_config.yaml", benchmark_config)
            write_json_atomic(output / "hpo_config.json", search_config.to_dict())
            return _SearchRunner(config, search_config, benchmark_config, output, lease, optuna).run()
    finally:
        lease.close()


__all__ = ["HPO_ENGINE_VERSION", "run_hyperparameter_search", "aggregate_benchmark_results"]
