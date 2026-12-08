"""Policy-collapse protection coordinator (learner side).

Three roles, as in docs/POLICY_PROTECTION.md:

* the **training policy** keeps learning and may regress;
* a **candidate** is a frozen actor snapshot plus the full learner state captured
  at the same boundary (the existing best-pair capture);
* the **best verified policy** is immutable and replaced only by the gate.

Flow per evaluation interval (aggregate environment transitions):

    snapshot("protection") -> development request (fixed paired seeds)
      -> gate 1-5 against the stored best metrics
      -> confirmation request (fresh seeds)          [if required]
      -> gate 6 -> promote: immutable best pair + aliases + deployment file,
                   then protection/best_verified.json is written LAST.
    The development result of every candidate also measures the *training*
    policy: confirmed drops on protected groups trigger a full-state rollback.

The coordinator never changes stage gates or the curriculum. It runs entirely
through files and the independent evaluator, like the stage gates.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid

import torch

from .best_checkpoints import discard_evaluation_candidate, import_best_pair, load_best_pair, promote_best_pair
from .checkpoints import read_json, write_json_atomic
from .evaluation_origins import evaluation_start_fields
from .protection_config import (build_suite, confirmation_base, confirmation_suite, suite_fingerprint,
                                upright_returns)
from .protection_gate import (EvaluationRecord, GateDecision, RegressionMonitor, confirmation_decision,
                              deployable, development_decision, progress, provisional_score, resolve_roles,
                              retained)
from .protection_replay import ProtectedReplay, mixed_batch

STATE_VERSION = 1


def _utc():
    return datetime.now(timezone.utc).isoformat()


class PolicyProtection:
    def __init__(self, runner):
        self.runner = runner
        self.settings = runner.config.policy_protection
        self.root = runner.output / "protection"
        for name in ("requests", "evaluations", "stable"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.suite = build_suite(runner.config)
        self.fingerprint = suite_fingerprint(runner.config, self.suite)
        self.confirmation_suite = confirmation_suite(self.settings, self.suite)
        self.expected = {item.name: item.episodes for item in self.suite}
        self.expected_confirmation = {item.name: item.episodes for item in self.confirmation_suite}
        self.best = None                  # EvaluationRecord of the verified best (development suite)
        self.best_reference = None        # promote_best_pair reference (paths, ids)
        self.best_transitions = None
        self.best_deployable = False      # verified best also meets checkpoint.deploy_* criteria
        self.provisional = None           # {"score": [...], "reference": {...}}
        self.monitor = RegressionMonitor()
        self.stable = []                  # [{"path", "snapshot_id", "transitions"}], newest last
        self.pending = None               # {"phase", "request", "snapshot", "development"}
        self.last_request_transitions = None
        self.last_request_updates = -1
        self.confirmations = 0
        self.evaluations = self.promotions = self.rejections = 0
        self.last_decision = None
        self.last_record = None
        self.anchor_actor = None
        # Return metric: progress = (return - untrained) / (perfect episode - untrained) per group.
        self.initial_returns = None       # {group: mean return of the run's first development evaluation}
        self.upright_returns = (upright_returns(self.suite) if self.settings.promotion.metric == "return" else {})
        self.replay = None
        replay = self.settings.protected_replay
        if replay.enabled and not runner.config.on_policy:
            self.replay = ProtectedReplay(replay, num_envs=runner.config.training.num_envs,
                                          max_steps=runner.env.max_steps, device=runner.agent.replay_device,
                                          learner_device=runner.device, staging_device=runner.device)
        self._install_anchor()

    # ------------------------------------------------------------------
    # Events and identity
    # ------------------------------------------------------------------
    def event(self, name, **fields):
        record = {"event": name, "utc": _utc(), "transitions": self.runner.transitions,
                  "stage_index": self.runner.state.stage_index, "suite_fingerprint": self.fingerprint, **fields}
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False, default=str) + "\n")

    def reference(self):
        """(record, kind) every comparison is made against: the verified best, else (optionally)
        the best unverified provisional policy, else (None, None)."""
        if self.best is not None:
            return self.best, "verified"
        if (self.settings.regression.use_provisional and self.provisional is not None
                and self.provisional.get("record") is not None):
            return EvaluationRecord.from_dict(self.provisional["record"]), "provisional"
        return None, None

    def return_scale(self):
        """{group: (untrained return, perfect - untrained)} for the return metric, once known."""
        if self.settings.promotion.metric != "return" or self.initial_returns is None:
            return None
        return {name: (self.initial_returns[name], max(self.upright_returns[name] - self.initial_returns[name], 1.0))
                for name in self.expected
                if self.upright_returns.get(name) is not None and self.initial_returns.get(name) is not None}

    def roles(self):
        return resolve_roles(self.settings, list(self.expected), self.reference()[0], self.return_scale())

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------
    def due(self) -> bool:
        runner = self.runner
        if self.pending is not None or any(purpose == "protection" for _, purpose in runner.publications):
            return False
        if runner.agent.gradient_updates <= self.last_request_updates:
            return False
        previous = self.last_request_transitions
        start = previous if previous is not None else runner.initial_transitions
        return runner.transitions >= start + self.settings.eval_every_transitions

    def request_if_due(self):
        if self.due():
            self.last_request_transitions = self.runner.transitions
            self.last_request_updates = self.runner.agent.gradient_updates
            self.runner._snapshot("protection")

    def published(self, snapshot):
        """The candidate actor and its full learner state are on disk: ask for development evaluation."""
        self._request("development", snapshot)

    def _request(self, phase, snapshot, development=None):
        runner = self.runner
        request_id = uuid.uuid4().hex
        if phase == "development":
            scenarios, base = self.suite, self.settings.evaluation.fixed_seed
        else:
            scenarios = self.confirmation_suite
            base = confirmation_base(self.settings, self.suite, self.confirmations)
            self.confirmations += 1
        request = {"schema_version": 1, "kind": "protection", "phase": phase, "request_id": request_id,
                   "run_id": runner.run_id, "snapshot_id": snapshot["checkpoint_id"],
                   "snapshot_path": snapshot["checkpoint_path"], "config_hash": snapshot["config_hash"],
                   "friction_scale": snapshot.get("friction_scale", 1.0),
                   "snapshot_transitions": snapshot["transitions"], "snapshot_updates": snapshot["gradient_updates"],
                   "suite_fingerprint": self.fingerprint, "seed_base": base,
                   "scenarios": [item.to_dict() for item in scenarios],
                   "output_dir": str(self.root / "evaluations" / f"{snapshot['checkpoint_id']}_{phase}")}
        # Requests go to the evaluator's queue; a copy stays with the protection history.
        write_json_atomic(runner.output / "evaluation" / "requests" / f"protection_{request_id}.json", request)
        self.pending = {"phase": phase, "request": request, "snapshot": snapshot, "development": development}
        self.event("protection_evaluation_requested", phase=phase, request_id=request_id,
                   snapshot_id=snapshot["checkpoint_id"], snapshot_transitions=snapshot["transitions"],
                   episodes=sum(item.episodes for item in scenarios), seed_base=base)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    def poll(self):
        if self.pending is None:
            return
        request = self.pending["request"]
        path = self.runner.output / "evaluation" / "results" / f"protection_{request['request_id']}.json"
        if not path.is_file():
            return
        result = read_json(path)
        phase, snapshot = self.pending["phase"], self.pending["snapshot"]
        if result.get("status") != "complete":
            self.event("protection_evaluation_failed", phase=phase, request_id=request["request_id"],
                       status=result.get("status"), error=result.get("error"))
            print(f"Protection {phase} evaluation not counted: {result.get('status')} {result.get('error', '')}",
                  flush=True)
            self._finish_candidate(snapshot, keep_stable=False)
            return
        if (result.get("snapshot_id") != snapshot["checkpoint_id"] or result.get("suite_fingerprint") != self.fingerprint
                or result.get("seed_base") != request["seed_base"]):
            raise RuntimeError("Protection evaluation result does not match its request")
        expected = self.expected if phase == "development" else self.expected_confirmation
        record = EvaluationRecord.from_result(result, expected, self.fingerprint)
        if phase == "development":
            self._development(record, snapshot)
        else:
            self._confirmation(record, snapshot, self.pending["development"])

    def _development(self, record, snapshot):
        self.evaluations += 1
        self.last_record = record
        if self.settings.promotion.metric == "return" and self.initial_returns is None:
            # The run's first evaluation is the untrained reference of the progress scale.
            self.initial_returns = {name: summary["mean_return"] for name, summary in record.groups.items()}
            self.event("protection_return_scale", untrained_return=self.initial_returns,
                       perfect_episode_return=self.upright_returns)
        roles = self.roles()
        reference, kind = self.reference()
        decision = development_decision(record, self.best, self.settings, roles)
        self.last_decision = decision.to_dict()
        self._log_decision(decision, record, snapshot, roles)
        regression = self.monitor.observe(record, reference, roles, self.settings, self.runner.transitions)
        if regression["action"] != "none":
            regression = {**regression, "reference": kind}
            self.event("protection_regression", **regression)
        rollback = regression["action"] == "rollback"
        if regression["action"] == "exhausted":
            print("Policy protection: confirmed regression, but the automatic rollback limit is reached. "
                  "Training continues; the verified best policy is unchanged.", flush=True)
        if decision.needs_confirmation and not rollback:
            self.pending = None
            self._request("confirmation", snapshot, development=record.to_dict())
        elif decision.accept and not rollback:
            self.pending = None
            self._promote(record, snapshot, decision)
        else:
            self.rejections += 0 if decision.accept else 1
            self._maybe_provisional(record, snapshot)
            keep = retained(record, reference, roles, self.settings.promotion) and not rollback
            self._finish_candidate(snapshot, keep_stable=keep)
        if rollback:
            self._rollback(regression)

    def _confirmation(self, confirmation, snapshot, development):
        development = EvaluationRecord.from_dict(development)
        roles = self.roles()
        decision = confirmation_decision(confirmation, self.best, self.settings, roles)
        self.last_decision = decision.to_dict()
        self._log_decision(decision, confirmation, snapshot, roles)
        if decision.accept:
            self.pending = None
            self._promote(development, snapshot, decision, confirmation=confirmation)
        else:
            self.rejections += 1
            self._maybe_provisional(development, snapshot)
            keep = decision.retention_ok and retained(development, self.reference()[0], roles, self.settings.promotion)
            self._finish_candidate(snapshot, keep_stable=keep)

    def _log_decision(self, decision, record, snapshot, roles):
        self.event("protection_decision", **decision.to_dict(), snapshot_id=snapshot["checkpoint_id"],
                   snapshot_transitions=snapshot["transitions"],
                   success={name: summary["success_rate"] for name, summary in record.groups.items()},
                   returns={name: summary["mean_return"] for name, summary in record.groups.items()},
                   violations={name: summary["violation_rate"] for name, summary in record.groups.items()},
                   protected=list(roles.protected), baseline=list(roles.baseline), target=list(roles.target))
        verdict = "accepted" if decision.accept else ("needs confirmation" if decision.needs_confirmation
                                                      else f"rejected ({decision.reason})")
        mean_return = record.mean_return(record.groups)
        print(f"Policy protection {decision.phase} at {snapshot['transitions']:,} transitions: {verdict}; "
              f"mean success {record.mean_success(record.groups):.0%}"
              + (f", mean return {mean_return:.1f}" if mean_return is not None else "")
              + f" over {len(record.groups)} scenario group(s).", flush=True)

    # ------------------------------------------------------------------
    # Persistence of candidates
    # ------------------------------------------------------------------
    def _keep_best_training(self):
        training = getattr(getattr(self.runner, "config", None), "training", None)
        return getattr(training, "keep_best_training_checkpoints", 0)

    def _reference_path(self, key, reference=None):
        """A best-pair path, preferring its run-relative form (runs may be moved or copied)."""
        reference = self.best_reference if reference is None else reference
        relative = reference.get("relative_" + key)
        if relative and (self.runner.output / relative).is_file():
            return self.runner.output / relative
        return Path(reference[key])

    def _summary(self, record, snapshot, decision, confirmation=None):
        meta = snapshot
        return {"checkpoint_id": snapshot["checkpoint_id"], "config_hash": meta["config_hash"],
                "evaluation_complete": True, "deterministic": True, "purpose": "policy_protection",
                # Suite episodes always start from ordinary resets, never from the restart archive.
                **evaluation_start_fields(training_uses_state_restarts=self.runner.restarts is not None),
                "suite_fingerprint": self.fingerprint, "decision": decision.to_dict(),
                "development": record.to_dict(),
                "confirmation": None if confirmation is None else confirmation.to_dict(),
                **{key: meta.get(key) for key in ("friction_scale", "stage_index", "runtime_revision",
                                                  "reward_revision", "reward_hash") if key in meta}}

    def _promote(self, record, snapshot, decision, confirmation=None):
        """Commit a verified policy. Any failure leaves the previous verified best and its pointer untouched."""
        summary = self._summary(record, snapshot, decision, confirmation)
        previous = None if self.best_reference is None else self.best_reference.get("snapshot_id")
        try:
            # Immutable pair (actor + full learner) first; it is complete before any alias names it.
            reference = promote_best_pair(self.runner.output, snapshot, summary,
                                          aliases=("best_verified",),
                                          score=provisional_score(record, record.groups, self.settings.promotion.metric,
                                                                  self.roles()),
                                          keep_recent_training=self._keep_best_training())
            deployment = None
            ready = deployable(record, resolve_roles(self.settings, list(self.expected), record),
                               self.settings.checkpoint)
            if self.settings.checkpoint.save_deployment and ready:
                try:
                    deployment = self._write_deployment(reference, record, summary)
                except Exception as error:  # noqa: BLE001 - the verified pair itself is safe
                    self.event("protection_deployment_failed", snapshot_id=snapshot["checkpoint_id"],
                               error=f"{type(error).__name__}: {error}")
            manifest = {"schema_version": 1, "kind": "best_verified_policy", "promoted_utc": _utc(),
                        "snapshot_id": snapshot["checkpoint_id"], "snapshot_transitions": snapshot["transitions"],
                        "previous_snapshot_id": previous, "reason": decision.reason,
                        "suite_fingerprint": self.fingerprint, "suite_version": self.settings.evaluation.suite_version,
                        "metrics": record.groups, "confirmation": None if confirmation is None else confirmation.groups,
                        "best_pair": reference, "deployment": deployment, "deployable": ready,
                        "protected_groups": list(resolve_roles(self.settings, list(self.expected), record).protected)}
            # The pointer is replaced last, after every referenced file is complete.
            write_json_atomic(self.root / "best_verified.json", manifest)
        except Exception as error:  # noqa: BLE001 - never lose the learner over a failed promotion
            self.event("protection_promotion_failed", snapshot_id=snapshot["checkpoint_id"],
                       error=f"{type(error).__name__}: {error}", previous_snapshot_id=previous)
            print(f"Policy protection: promotion of {snapshot['checkpoint_id']} failed ({error}); "
                  "the previous verified policy is unchanged.", flush=True)
            discard_evaluation_candidate(self.runner.output, snapshot)
            return False
        self.best, self.best_reference, self.best_transitions = record, reference, snapshot["transitions"]
        self.best_deployable = ready
        self.promotions += 1
        self.stable = [item for item in self.stable if item["transitions"] > snapshot["transitions"]]
        self.event("protection_promoted", snapshot_id=snapshot["checkpoint_id"], reason=decision.reason,
                   previous_snapshot_id=previous, deployment=deployment)
        print(f"Policy protection: promoted {snapshot['checkpoint_id']} as the best verified policy"
              + (" (deployable)." if ready else " (not yet deployable; deploy/ is unchanged)."), flush=True)
        self._install_anchor()
        return True

    def _write_deployment(self, reference, record, summary):
        """A single self-contained inference file: actor, spec, preprocessing/action settings, metrics."""
        from .checkpoints import load_actor_payload
        payload, info, config = load_actor_payload(self._reference_path("actor_path", reference))
        environment = config.effective_environment(config.environment)
        deployment = {
            "schema_version": 1, "kind": "deployment_policy", "algorithm": config.algorithm,
            "actor_state_dict": payload["actor_state_dict"], "actor_spec": payload["actor_spec"],
            "observation": {"history_length": environment.history_length,
                            "history_stride": environment.history_stride,
                            "recent_action_steps": environment.recent_action_steps,
                            "include_time": environment.include_time,
                            "layout": "per frame: x/position_limit, sin(phi), cos(phi), previous action; "
                                      "then recent actions (see cartpole_rl/research/torchrl_env.py)"},
            "action": {"units": "normalized voltage in [-1, 1]",
                       "voltage_limit": config.simulator.input_voltage_limit,
                       "force_per_volt": config.simulator.force_per_volt,
                       "control_dt": config.simulator.control_dt},
            "config": config.to_dict(), "snapshot": info, "metrics": record.groups,
            "suite_fingerprint": self.fingerprint, "created_utc": _utc(),
        }
        directory = self.runner.output / "deploy"
        directory.mkdir(exist_ok=True)
        name = f"best_verified_{reference['snapshot_id']}.pt"
        temporary = directory / (name + ".tmp")
        torch.save(deployment, temporary)
        torch.load(temporary, map_location="cpu", weights_only=True)  # loadability check
        temporary.replace(directory / name)
        alias = directory / "best_verified_policy.pt"
        shutil.copyfile(directory / name, directory / "best_verified_policy.pt.tmp")
        (directory / "best_verified_policy.pt.tmp").replace(alias)
        return {"path": f"deploy/{name}", "alias": "deploy/best_verified_policy.pt"}

    def _maybe_provisional(self, record, snapshot):
        """Until a policy verifies, keep the best *unverified* pair for recovery (clearly marked)."""
        if self.best is not None or not self.settings.promotion.keep_provisional or record.problem() is not None:
            return
        metric = self.settings.promotion.metric
        score = provisional_score(record, record.groups, metric, self.roles())
        if (metric == "success" and score[0] <= 0) or (self.provisional is not None and score <= self.provisional["score"]):
            return
        summary = self._summary(record, snapshot, GateDecision(False, "provisional_unverified", "development"))
        reference = promote_best_pair(self.runner.output, snapshot, summary,
                                      aliases=("best_provisional_unverified",), score=score,
                                      keep_recent_training=self._keep_best_training())
        self.provisional = {"score": score, "reference": reference, "record": record.to_dict(),
                            "transitions": snapshot["transitions"]}
        self.event("protection_provisional", snapshot_id=snapshot["checkpoint_id"], score=score)

    def _finish_candidate(self, snapshot, *, keep_stable):
        """Retain a non-regressed candidate's full state as a recovery point, else discard it."""
        self.pending = None
        candidate = snapshot.get("candidate_checkpoint_path")
        root = self.runner.output
        if keep_stable and candidate and Path(candidate).is_file() and not (root / "best" / f"{snapshot['checkpoint_id']}.json").exists():
            target = self.root / "stable" / Path(candidate).name
            Path(candidate).replace(target)
            Path(candidate).with_suffix(".json").replace(target.with_suffix(".json"))
            self.stable.append({"path": str(target.relative_to(root).as_posix()),
                                "snapshot_id": snapshot["checkpoint_id"], "transitions": snapshot["transitions"]})
            while len(self.stable) > self.settings.checkpoint.keep_recent_training:
                old = self.stable.pop(0)
                for path in ((root / old["path"]), (root / old["path"]).with_suffix(".json")):
                    path.unlink(missing_ok=True)
        discard_evaluation_candidate(root, snapshot)

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------
    def recovery_checkpoint(self):
        """The newest full state shown to retain the reference: a stable candidate, else the reference
        pair itself (the verified best, or before verification the provisional best)."""
        options = [(item["transitions"], self.runner.output / item["path"]) for item in self.stable]
        if self.best_reference is not None:
            options.append((self.best_transitions or 0, self._reference_path("training_checkpoint_path")))
        elif self.reference()[1] == "provisional":
            options.append((self.provisional.get("transitions") or 0,
                            self._reference_path("training_checkpoint_path", self.provisional["reference"])))
        options = [item for item in options if item[1].is_file()]
        return max(options, key=lambda item: item[0])[1] if options else None

    def _rollback(self, regression):
        path = self.recovery_checkpoint()
        if path is None:
            self.event("protection_rollback_skipped", reason="no stable recovery checkpoint", **regression)
            return
        factor = self.settings.regression.rollback_learning_rate_factor
        try:
            details = self.runner.restore_learning_state(path, learning_rate_factor=factor,
                                                         reason=f"policy protection: {regression['reason']}")
        except (ValueError, RuntimeError, OSError) as error:
            self.event("protection_rollback_failed", path=str(path), error=f"{type(error).__name__}: {error}")
            print(f"Policy protection rollback failed: {error}. Training continues unchanged.", flush=True)
            return
        self.monitor.rolled_back(self.runner.transitions)
        if self.replay is not None:
            self.replay.reset_episodes()
        self.event("protection_rollback", path=str(path), rollback_count=self.monitor.rollbacks, **details,
                   **regression)
        print(f"Policy protection: confirmed regression against the {regression.get('reference', 'verified')} "
              f"best ({regression['reason']}); restored the full learner state "
              f"from {Path(path).name}, learning rates x{factor:g} "
              f"(rollback {self.monitor.rollbacks}/{self.settings.regression.max_rollbacks_per_run}).", flush=True)

    # ------------------------------------------------------------------
    # Protected replay and anchoring hooks
    # ------------------------------------------------------------------
    def observe(self, transition, done, success):
        if self.replay is not None:
            self.replay.observe(transition, done, success, self.runner.state.stage_index)

    def after_collect(self):
        if self.replay is not None and self.replay.harvest_due():
            added = self.replay.harvest()
            if added:
                self.event("protected_replay_harvest", added_transitions=added, size=self.replay.size,
                           strata=self.replay.strata())

    def batch(self, agent):
        if self.replay is None:
            return None
        return mixed_batch(agent, self.replay, self.settings.protected_replay.sample_fraction)

    def mixing_source(self):
        """(reservoir, fraction) for learners that mix protected rows themselves, or None."""
        if self.replay is None:
            return None
        return self.replay, float(self.settings.protected_replay.sample_fraction)

    def environment_reset(self):
        if self.replay is not None:
            self.replay.reset_episodes()

    def _install_anchor(self):
        anchor = self.settings.actor_anchor
        agent = self.runner.agent
        if not anchor.enabled or self.runner.config.on_policy:
            return
        if self.best_reference is None:
            agent.actor_regularizer = None
            return
        from .checkpoints import load_actor_snapshot
        # The anchor is part of the update, so it runs where the learner does.
        actor, _, _ = load_actor_snapshot(self._reference_path("actor_path"), agent.device)
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        actor.eval()
        self.anchor_actor = actor
        weight, size = float(anchor.weight), int(anchor.batch_size)

        def regularizer():
            from .algorithms import actor_action
            if self.replay is None or self.replay.weights is None or weight == 0:
                return None
            states = self.replay.sample(size)["observation"].to(agent.device).float()
            with torch.no_grad():
                reference = actor_action(self.anchor_actor, states, deterministic=True)
            current = actor_action(agent.actor, states, deterministic=True)
            return weight * (current - reference).square().mean()

        agent.actor_regularizer = regularizer

    # ------------------------------------------------------------------
    # Status, metrics, checkpoints
    # ------------------------------------------------------------------
    def metrics(self):
        values = {"protection/evaluations": self.evaluations, "protection/promotions": self.promotions,
                  "protection/rejections": self.rejections, "protection/rollback_count": self.monitor.rollbacks,
                  "protection/has_verified_best": int(self.best is not None),
                  "protection/best_deployable": int(self.best_deployable)}
        reference, _ = self.reference()
        if self.last_record is not None:
            for name, summary in self.last_record.groups.items():
                values[f"protection/current_success/{name}"] = summary["success_rate"]
                values[f"protection/current_return/{name}"] = summary["mean_return"]
                values[f"protection/safety_violations/{name}"] = summary["violation_rate"]
                if reference is not None and name in reference.groups:
                    values[f"protection/best_success/{name}"] = reference.success(name)
                    values[f"protection/success_gap/{name}"] = summary["success_rate"] - reference.success(name)
                    values[f"protection/best_return/{name}"] = reference.groups[name]["mean_return"]
        if self.last_decision is not None:
            values["protection/candidate_accepted"] = int(bool(self.last_decision["accept"]))
        if self.replay is not None:
            values["protection/protected_replay_size"] = self.replay.size
            values["protection/protected_replay_fraction"] = (self.settings.protected_replay.sample_fraction
                                                              if self.replay.weights is not None else 0.0)
        rates = self.runner.agent.learning_rates()
        values["protection/lr_actor"] = rates["actor"]
        values["protection/lr_critic"] = rates["critic"]
        return values

    def status(self):
        roles = self.roles()
        return {"suite_fingerprint": self.fingerprint, "groups": list(self.expected),
                "protected_groups": list(roles.protected), "baseline_groups": list(roles.baseline),
                "best_verified": None if self.best_reference is None else {
                    "snapshot_id": self.best_reference.get("snapshot_id"), "transitions": self.best_transitions,
                    "success": {name: summary["success_rate"] for name, summary in self.best.groups.items()},
                    "return": {name: summary["mean_return"] for name, summary in self.best.groups.items()}},
                "deployable": self.best_deployable, "reference": self.reference()[1],
                "metric": self.settings.promotion.metric,
                "return_scale": self.return_scale(),
                "best_progress": (None if self.reference()[0] is None or self.return_scale() is None else
                                  {name: progress(self.reference()[0], name, self.roles()) for name in self.expected}),
                "provisional": None if self.provisional is None else self.provisional["score"],
                "pending": None if self.pending is None else {
                    "phase": self.pending["phase"], "snapshot_id": self.pending["snapshot"]["checkpoint_id"]},
                "last_decision": self.last_decision, "evaluations": self.evaluations,
                "promotions": self.promotions, "rejections": self.rejections,
                "rollbacks": self.monitor.rollbacks, "stable_checkpoints": len(self.stable),
                "protected_replay": None if self.replay is None else {
                    "size": self.replay.size, "strata": self.replay.strata(), "stride": self.replay.stride,
                    "harvested_episodes": self.replay.harvested_episodes}}

    def state_dict(self, include_replay=False):
        return {"schema_version": STATE_VERSION, "suite_fingerprint": self.fingerprint,
                "best": None if self.best is None else self.best.to_dict(),
                "best_reference": self.best_reference, "best_transitions": self.best_transitions,
                "best_deployable": self.best_deployable, "initial_returns": self.initial_returns,
                "provisional": self.provisional, "monitor": self.monitor.to_dict(), "stable": list(self.stable),
                "last_request_transitions": self.last_request_transitions,
                "last_request_updates": self.last_request_updates, "confirmations": self.confirmations,
                "evaluations": self.evaluations, "promotions": self.promotions, "rejections": self.rejections,
                "last_decision": self.last_decision,
                "replay": None if self.replay is None else self.replay.state_dict(include_replay)}

    def load_state_dict(self, state):
        if state is None:
            return
        if state.get("schema_version") != STATE_VERSION:
            raise ValueError("Unsupported policy-protection checkpoint state")
        if state.get("suite_fingerprint") != self.fingerprint:
            # A changed suite cannot compare paired metrics: keep the verified files, start comparisons afresh.
            self.event("protection_suite_changed", previous=state.get("suite_fingerprint"))
            print("Policy protection: the evaluation suite changed; earlier verified policies stay on disk, "
                  "but comparisons restart.", flush=True)
            return
        self.initial_returns = state.get("initial_returns")
        self.best = None if state.get("best") is None else EvaluationRecord.from_dict(state["best"])
        self.best_deployable = bool(state.get("best_deployable", self.best is not None and deployable(
            self.best, resolve_roles(self.settings, list(self.expected), self.best), self.settings.checkpoint)))
        self.best_reference = state.get("best_reference")
        if self.best_reference is not None:
            # Verify the pair; a resume into a new run directory imports it there.
            local = self.runner.output / self.best_reference["relative_manifest_path"]
            source = local if local.is_file() else Path(self.best_reference["manifest_path"])
            if not source.is_file():
                raise ValueError("The verified best pair recorded in this checkpoint is missing: "
                                 f"{self.best_reference['relative_manifest_path']}")
            if source != local:
                self.best_reference = import_best_pair(source, self.runner.output, aliases=("best_verified",))
            else:
                load_best_pair(local)
        self.best_transitions = state.get("best_transitions")
        self.provisional = state.get("provisional")
        self.monitor = RegressionMonitor.from_dict(state.get("monitor", {}))
        self.stable = [item for item in state.get("stable", []) if (self.runner.output / item["path"]).is_file()]
        self.last_request_transitions = state.get("last_request_transitions")
        self.last_request_updates = int(state.get("last_request_updates", -1))
        self.confirmations = int(state.get("confirmations", 0))
        for key in ("evaluations", "promotions", "rejections"):
            setattr(self, key, int(state.get(key, 0)))
        self.last_decision = state.get("last_decision")
        if self.replay is not None and state.get("replay") is not None:
            self.replay.load_state_dict(state["replay"])
        self._install_anchor()

    def finish(self):
        """At shutdown an unfinished evaluation is dropped; its candidate files are removed."""
        if self.pending is not None:
            self.event("protection_evaluation_pending_at_finish", phase=self.pending["phase"],
                       snapshot_id=self.pending["snapshot"]["checkpoint_id"])
            discard_evaluation_candidate(self.runner.output, self.pending["snapshot"])
            self.pending = None


def load_best_verified(run_dir, device="cpu"):
    """(actor, metadata, config, manifest) of a run's best verified policy."""
    from .checkpoints import load_actor_snapshot
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "protection" / "best_verified.json")
    pair = manifest["best_pair"]
    path = run_dir / pair["relative_actor_path"]
    actor, info, config = load_actor_snapshot(path if path.is_file() else pair["actor_path"], device)
    return actor, info, config, manifest


def load_deployment_policy(path, device="cpu"):
    """Actor and settings from a deploy/best_verified_policy.pt file."""
    from .algorithms import actor_from_spec
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("kind") != "deployment_policy":
        raise ValueError("Not a deployment policy file")
    actor = actor_from_spec(payload["actor_spec"], device=device)
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor.eval()
    return actor, payload


__all__ = ["PolicyProtection", "load_best_verified", "load_deployment_policy"]
