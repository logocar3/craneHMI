"""Runner-side ADR orchestration, kept outside the optimizer/physics loops."""
from __future__ import annotations

import json
from pathlib import Path

from .adaptive_context import benchmark_fingerprint, frozen_adaptive_benchmark
from .adaptive_evaluation import benchmark_score
from .best_checkpoints import discard_evaluation_candidate, promote_best_pair
from .checkpoints import load_actor_payload, read_json, write_json_atomic
from .config import config_hash
from .multiobjective_progress import MultiobjectiveProgress


def publish_adaptive_request(run, snapshot):
    plan = snapshot["adaptive_plan"]
    if plan != run.adaptive.pending_evaluation:
        discard_evaluation_candidate(run.output, snapshot)
        return
    request_id = plan["evaluation_id"]
    request = {
        "schema_version": 1, "kind": "adaptive", "request_id": request_id, "run_id": run.run_id,
        "snapshot_id": snapshot["checkpoint_id"], "snapshot_path": snapshot["checkpoint_path"],
        "config_hash": snapshot["config_hash"], "stage_index": snapshot["stage_index"],
        "friction_scale": snapshot["friction_scale"], "snapshot_transitions": snapshot["transitions"],
        "snapshot_updates": snapshot["gradient_updates"], "snapshot_actor_updates": snapshot["actor_updates"],
        "runtime_revision": snapshot["runtime_revision"], "reward_revision": snapshot["reward_revision"],
        "reward_hash": snapshot["reward_hash"], "active_dynamics": snapshot["active_dynamics"],
        "adaptive_plan": plan, "seeds": plan["seeds"],
        "episode_seconds": run.active_environment_settings.episode_seconds,
        "output_dir": str(run.output / "evaluation" / "episodes" / request_id),
    }
    if getattr(run, "restarts", None) is not None:
        request["training_uses_state_restarts"] = True
    run.pending_gate = {"request": request, "snapshot": snapshot}
    write_json_atomic(run.output / "evaluation" / "requests" / (request_id + ".json"), request)
    run._event("adaptive_evaluation_requested", request_id=request_id, snapshot_id=snapshot["checkpoint_id"],
               range_version=plan["range_version"], bounds=plan["bounds"])
    print(f"ADR evaluation at {snapshot['transitions']:,} transitions: distribution + frontier + "
          f"fixed benchmark, range v{plan['range_version']} {plan['bounds']}. Learning continues.", flush=True)


def poll_adaptive_result(run):
    if run.pending_gate is None:
        return
    request, snapshot = run.pending_gate["request"], run.pending_gate["snapshot"]
    path = run.output / "evaluation" / "results" / (request["request_id"] + ".json")
    if not path.is_file():
        return
    result = read_json(path)
    if result.get("status") != "complete":
        run.adaptive.cancel_pending_evaluation(str(result.get("error") or result.get("status") or "incomplete result"))
        run.pending_gate = None
        discard_evaluation_candidate(run.output, snapshot)
        run._event("adaptive_evaluation_rejected", request_id=request["request_id"], result=result)
        if result.get("status") == "error":
            raise RuntimeError(f"Independent adaptive evaluation failed: {result.get('error')}")
        return
    for key in ("kind", "request_id", "run_id", "snapshot_id", "snapshot_path", "config_hash",
                "snapshot_transitions", "snapshot_updates", "snapshot_actor_updates", "runtime_revision",
                "reward_revision", "reward_hash", "stage_index", "friction_scale",
                "active_dynamics", "adaptive_plan", "seeds", "episode_seconds"):
        if result.get(key) != request.get(key):
            raise RuntimeError(f"Independent adaptive evaluation identity mismatch: {key}")
    if request.get("training_uses_state_restarts") is True:
        from .evaluation_origins import normal_start_problem
        groups = result.get("groups")
        if not isinstance(groups, dict) or set(groups) != {"distribution", "frontier", "benchmark"}:
            raise RuntimeError("Adaptive evaluation lacks its required normal-start evaluation groups")
        for role, group in (("summary", result.get("summary")), *sorted(groups.items())):
            problem = normal_start_problem(group)
            if problem is not None:
                raise RuntimeError(f"Adaptive {role} evaluation rejected: {problem}")
    if (request["runtime_revision"] != run.runtime_revision or
            request["snapshot_updates"] <= run.last_gate_updates or
            request["snapshot_actor_updates"] <= run.last_gate_actor_updates or
            request["snapshot_transitions"] > run.transitions):
        raise RuntimeError("Adaptive evaluation is stale or ahead of learner progress")
    # Stage all control decisions before committing them. Failed publication
    # cannot consume a qualification streak without preserving the winner.
    following = type(run.adaptive)(run.adaptive.config, config_fingerprint=run.adaptive.config_fingerprint)
    following.load_state_dict(run.adaptive.state_dict())
    decision = following.observe(result.get("adaptive_result"), run.transitions)
    if not decision.counted:
        raise RuntimeError(f"Adaptive evaluation rejected: {decision.reason}")
    summary = result["summary"]
    expected_benchmark = frozen_adaptive_benchmark(run.config, request["adaptive_plan"]["benchmark"]["randomization"])
    if (not isinstance(summary, dict) or
            summary.get("benchmark_fingerprint") != benchmark_fingerprint(run.config) or
            summary.get("benchmark_config_hash") != config_hash(expected_benchmark) or
            summary.get("source_checkpoint_id") != snapshot["checkpoint_id"] or
            summary.get("source_snapshot_sha256") != snapshot["sha256"] or
            summary.get("source_config_hash") != snapshot["config_hash"] or
            summary.get("seeds") != snapshot["evaluation_seeds"] or
            summary.get("evaluation_complete") is not True or summary.get("deterministic") is not True):
        raise RuntimeError("Adaptive fixed benchmark does not identify the captured actor/task/seeds")
    if (isinstance(summary.get("episodes"), bool) or not isinstance(summary.get("episodes"), int) or
            summary["episodes"] != len(snapshot["evaluation_seeds"]) or
            isinstance(summary.get("episode_seconds"), bool) or
            summary.get("episode_seconds") != request["episode_seconds"]):
        raise RuntimeError("Adaptive fixed benchmark must cover the complete frozen batch and horizon")
    try:
        score = benchmark_score(summary)
    except (ValueError, TypeError) as error:
        raise RuntimeError(f"Invalid fixed benchmark metrics: {error}") from error
    improved = run.adaptive_best_score is None or score > tuple(run.adaptive_best_score)
    objective_decision = None
    objectives = run.multiobjective
    feasible_actor = run.feasible_actor
    if objectives is not None:
        objectives = MultiobjectiveProgress.from_dict(objectives.to_dict(), run.config.multiobjective)
        objective_decision = objectives.observe(summary.get("multiobjective"),
            transitions=request["snapshot_transitions"], evaluation_id=request["request_id"],
            curriculum_complete=following.target_qualified)
        score, improved = objective_decision.score, objective_decision.promote
        if improved and objective_decision.admissible:
            payload, info, _ = load_actor_payload(snapshot["checkpoint_path"], run.device)
            feasible_actor = {"actor_state_dict": payload["actor_state_dict"], "actor_spec": payload["actor_spec"],
                              "metadata": info, "config": payload["config"], "evaluation_report": summary["multiobjective"]}
    best = run.best_checkpoint_pair
    if improved:
        aliases = ("best_fixed_benchmark",)
        if objective_decision is not None and objective_decision.admissible:
            aliases += ("best_feasible",)
        best = promote_best_pair(run.output, snapshot, summary, aliases=aliases,
                                 score=score, fixed_benchmark=True,
                                 keep_recent_training=run.config.training.keep_best_training_checkpoints)
    else:
        discard_evaluation_candidate(run.output, snapshot)
    if decision.changed:
        phase = {"phase": following.phase_index} if hasattr(following, "phase_index") else {}
        randomization = run.config.learning_schedule.resolve_adaptive(
            run.config, following.current_ranges(), **phase).to_dict()["randomization"]
        run.env.update_parameter_ranges(randomization, range_version=following.range_version)
    run.adaptive = following
    run.multiobjective, run.feasible_actor = objectives, feasible_actor
    if objective_decision is not None and objective_decision.phase_changed:
        run.agent.set_objective_phase(objectives.phase, objectives.protected_cost_limits)
        run.lr_schedule.reconfigure(run.config.algorithm_config, reason="adaptive multiobjective phase changed")
    # No network, optimizer, replay or ongoing episode is reset here.
    run.best_checkpoint_pair = best
    if improved:
        run.adaptive_best_score = list(score)
    rate_metric = (objective_decision.learning_rate_metric if objective_decision is not None
                   else summary["final_success_rate"])
    rate_event = run.lr_schedule.observe_evaluation(rate_metric, stage_index=0,
        snapshot_updates=request["snapshot_updates"], evaluation_id=request["request_id"])
    run.last_gate_updates, run.last_gate_actor_updates = request["snapshot_updates"], request["snapshot_actor_updates"]
    run.latest_evaluation = {**request, "summary": summary, "adaptive_result": result["adaptive_result"],
                             "groups": result["groups"], "accepted_at_transitions": run.transitions}
    run.pending_gate = None
    run.log.evaluation(summary, request["snapshot_transitions"])
    from .runner import _append_csv_record, _utc
    row = {"utc": _utc(), **decision.to_dict()}
    row.pop("metrics")
    row.update(**decision.metrics, lower=decision.new_range[0], upper=decision.new_range[1],
               **({"bounds": json.dumps(following.current_ranges(), sort_keys=True)}
                  if hasattr(following, "phase_index") else {}),
               benchmark_success_rate=summary["final_success_rate"],
               benchmark_boundary_rate=summary["boundary_violation_rate"],
               benchmark_rms_voltage=summary["rms_voltage"], best_promoted=improved)
    _append_csv_record(run.output / "adaptive_evaluations.csv", row)
    run._event("adaptive_evaluation_counted", **row, actor_restored=False)
    if decision.changed or run.adaptive.config.logging.record_every_update:
        write_json_atomic(run.output / "adaptive_state.json", run.adaptive.status(run.transitions))
    if improved:
        run._event("best_pair_saved", snapshot_id=request["snapshot_id"],
                   snapshot_transitions=request["snapshot_transitions"],
                   full_checkpoint=best["training_checkpoint_path"], score=list(score),
                   comparison="fixed adaptive benchmark")
    if rate_event.get("reduced"):
        run._event("learning_rate_reduced", **rate_event, schedule=run.lr_schedule.status())
    print(f"ADR {decision.action}: {decision.reason}; range v{decision.range_version} "
          f"{decision.new_range}; distribution={decision.metrics['distribution_success_rate']:.0%}, "
          f"frontier={decision.metrics['frontier_success_rate']:.0%}, "
          f"fixed benchmark={summary['final_success_rate']:.0%}. Current actor retained.", flush=True)
    if getattr(decision, "phase_changed", False):
        run._event("adaptive_phase_started", phase_index=following.phase_index, phase_name=following.phase.name,
                   active_parameter=following.active_parameter, bounds=following.current_ranges())
        expression = following.phase_reward()
        if expression is not None and expression != run.config.reward.expression:
            run.apply_schedule_reward(expression, reason=f"adaptive phase {following.phase.name}")
        print(f"ADR phase {following.phase_index + 1}/{len(following.config.phases)}: {following.phase.name}"
              + (f", adapting {following.active_parameter}" if following.active_parameter else ", holding until passing")
              + ("; reward replaced" if expression is not None else ""), flush=True)


__all__ = ["publish_adaptive_request", "poll_adaptive_result"]
