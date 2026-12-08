"""Independent paired ADR tests and a separate, unchanging best-policy task."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping
import math
from numbers import Real

from .adaptive_context import benchmark_fingerprint, frozen_adaptive_benchmark, metadata_range
from .adaptive_curriculum import AdaptiveEvaluationResult
from .adaptive_phases import controller_for_range
from .benchmark_evaluation import evaluate_fixed_benchmark
from .checkpoints import load_actor_payload, write_json_atomic
from .environment_factory import active_environment, environment_settings


def evaluate_adaptive_request(request, *, device="cpu", stop_requested=None):
    if request.get("schema_version") != 1 or request.get("kind") != "adaptive":
        raise ValueError("Unsupported adaptive evaluation request")
    _, info, config = load_actor_payload(request["snapshot_path"], device="cpu")
    if not config.adaptive_curriculum:
        raise ValueError("An adaptive request requires an adaptive actor")
    active_environment(config, snapshot_metadata=info)
    plan = request.get("adaptive_plan")
    if plan != info.get("adaptive_plan") or not isinstance(plan, dict):
        raise ValueError("Adaptive plan differs from the immutable actor snapshot")
    bindings = {"snapshot_id": info["checkpoint_id"], "run_id": info["run_id"],
                "config_hash": info["config_hash"], "snapshot_transitions": info["transitions"],
                "snapshot_updates": info["gradient_updates"], "snapshot_actor_updates": info["actor_updates"],
                "runtime_revision": info["runtime_revision"], "reward_hash": info["reward_hash"],
                "reward_revision": info["reward_revision"], "stage_index": info["stage_index"],
                "friction_scale": info["friction_scale"], "seeds": plan["seeds"],
                "episode_seconds": environment_settings(config, snapshot_metadata=info).episode_seconds,
                "active_dynamics": info["active_dynamics"], "request_id": plan["evaluation_id"]}
    if any(request.get(key) != value for key, value in bindings.items()):
        raise ValueError("Adaptive request does not identify this exact actor/configuration")
    frozen = metadata_range(config, info)
    rules = config.learning_schedule.adaptive
    # Reconstruct the complete plan from the authored rules and saved range;
    # a modified request cannot replace the hard frontier with an easier test.
    verifier = controller_for_range(rules, frozen)
    expected = verifier.evaluation_plan(info["checkpoint_id"], info["transitions"], request["request_id"])
    if plan != expected:
        raise ValueError("Adaptive evaluation plan differs from its configured seeds/bounds/protocol")
    output = Path(request["output_dir"]).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for role in ("distribution", "frontier", "benchmark"):
        seeds = plan["benchmark"]["seeds"] if role == "benchmark" else plan["seeds"][role]
        frozen_config = frozen_adaptive_benchmark(config, plan[role]["randomization"])
        reports[role] = evaluate_fixed_benchmark(info["checkpoint_path"], frozen_config, output / role,
            seeds=seeds, device=device, record_episodes=(config.evaluation.record_episodes if role == "benchmark" else 0),
            stop_requested=stop_requested, purpose="adr_benchmark")
        rows = reports[role]["episodes"]
        if len(rows) != len(seeds) or [row["seed"] for row in rows] != seeds:
            raise ValueError(f"Incomplete {role} adaptive evaluation")
    counts = {}
    for role in ("distribution", "frontier"):
        rows = reports[role]["episodes"]
        counts.update({role + "_successes": sum(bool(row["final_success"]) and not bool(row["boundary_violation"]) for row in rows),
                       role + "_episodes": len(rows),
                       role + "_rail_hits": sum(bool(row["boundary_violation"]) for row in rows)})
    paired = AdaptiveEvaluationResult(
        policy_checkpoint_id=info["checkpoint_id"], range_version=frozen["range_version"],
        config_fingerprint=frozen["config_fingerprint"], evaluation_id=request["request_id"],
        bounds=frozen["bounds"], evaluation_transition=info["transitions"],
        evaluation_complete=True, deterministic_actor=True, seeds=plan["seeds"], **counts)
    benchmark = reports["benchmark"]["summary"]
    benchmark["benchmark_fingerprint"] = benchmark_fingerprint(config)
    benchmark["boundary_metric"] = "physical rail OR configured operating-clearance contact"
    result = {"schema_version": 1, **request, "status": "complete", "adaptive_result": paired.to_dict(),
              "summary": benchmark, "groups": {key: value["summary"] for key, value in reports.items()},
              "episodes": reports["benchmark"]["episodes"], "replays": reports["benchmark"]["replays"]}
    write_json_atomic(output / "adaptive_summary.json", result)
    return result


def benchmark_score(summary):
    """Physical success dominates safety, hold quality, then command effort."""
    if not isinstance(summary, Mapping):
        raise ValueError("Fixed benchmark summary must be a mapping")
    names = ("final_success_rate", "boundary_violation_rate", "mean_max_hold_seconds",
             "balanced_seconds", "rms_voltage")
    values = []
    for name in names:
        value = summary.get(name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid fixed benchmark metric: {name}")
        if name.endswith("_rate") and value > 1:
            raise ValueError(f"Fixed benchmark fraction exceeds one: {name}")
        values.append(float(value))
    success, boundary, hold, balanced, voltage = values
    return success, -boundary, hold, balanced, -voltage


__all__ = ["evaluate_adaptive_request", "benchmark_score"]
