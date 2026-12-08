"""Evaluation-driven phases and fixed priority budgets, independent of Torch.

Training multipliers concern expected costs. This controller instead admits a
policy only after every episode of a complete independent evaluation satisfies
both mandatory constraints. Protected objective limits never move with a later
candidate, preventing pairwise tolerance creep.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from collections.abc import Mapping

from .multiobjective_config import MultiobjectiveConfig
from .multiobjective_metrics import lexicographic_score, within_objective_budgets


@dataclass(frozen=True)
class ObjectiveDecision:
    promote: bool
    admissible: bool
    rollback: bool
    phase_changed: bool
    reason: str
    score: tuple
    learning_rate_metric: float


class MultiobjectiveProgress:
    def __init__(self, config: MultiobjectiveConfig, *, transitions=0):
        self.config = config.validate()
        self.phase_index = -1
        self.phase_started_step = int(transitions)
        self.complete = False
        self.qualified_checks = 0
        self.stalled_checks = 0
        self.protected_cost_limits = {}
        self.best_report = None
        self.last_evaluation = None
        self.context_hash = None
        self.significant_best = None
        self.rollback_count = 0
        self.last_evaluation_step = -1
        self.used_evaluations = []

    @property
    def phase(self):
        return "feasibility" if self.phase_index < 0 else self.config.objective_order[self.phase_index]

    @property
    def best_feasible(self):
        return bool(self.best_report and self.best_report["all_feasible"])

    def observe(self, report, *, transitions, evaluation_id, curriculum_complete):
        # Validate before changing even counters. Result identity is also checked
        # by the runner, but direct users cannot count a report twice here.
        score = lexicographic_score(report)
        report = deepcopy(report)
        if (report.get("spec_hash") != self.config.digest or
                list(report["objective_order"]) != list(self.config.objective_order)):
            raise ValueError("Evaluation uses a different multiobjective specification")
        context = report.get("context_hash")
        if not isinstance(context, str) or not context or self.context_hash not in (None, context):
            raise ValueError("Evaluation uses different dynamics; reset multiobjective progress first")
        if (isinstance(transitions, bool) or not isinstance(transitions, int) or
                transitions < self.phase_started_step or transitions <= self.last_evaluation_step):
            raise ValueError("Multiobjective evaluations require increasing snapshot steps")
        if not isinstance(evaluation_id, str) or not evaluation_id or evaluation_id in self.used_evaluations:
            raise ValueError("Multiobjective evaluation was already counted or has no identifier")
        old_phase = self.phase
        feasible = bool(report["all_feasible"])
        admissible = within_objective_budgets(report, self.protected_cost_limits)
        had_feasible = self.best_feasible
        promote = False
        if self.best_report is None:
            promote = True
        elif admissible:
            if not had_feasible:
                promote = True
            elif self.phase_index < 0:
                promote = score > lexicographic_score(self.best_report)
            else:
                promote = report["objective_means"][self.phase] < self.best_report["objective_means"][self.phase]
        elif not had_feasible:
            # No soft-cost term can make an infeasible policy look better.
            promote = score > lexicographic_score(self.best_report)
        if promote:
            self.best_report = report

        rollback = had_feasible and not admissible and self.config.rollback_on_failure
        if rollback:
            self.rollback_count += 1
        self.context_hash = context
        self.last_evaluation = report
        self.last_evaluation_step = transitions
        self.used_evaluations.append(evaluation_id)
        mature = transitions - self.phase_started_step >= self.config.min_phase_steps
        reason = "accepted" if admissible else "hard requirements failed" if not feasible else "protected objective exceeded"
        if self.phase_index < 0:
            self.qualified_checks = self.qualified_checks + 1 if feasible else 0
            ready = curriculum_complete or not self.config.refine_after_curriculum
            if mature and ready and self.qualified_checks >= self.config.qualification_checks:
                self.phase_index = 0
                self.phase_started_step = transitions
                self.stalled_checks = 0
                self.significant_best = self.best_report["objective_means"][self.phase]
                reason = "hard requirements qualified; refining " + self.phase
            # A scalar for an optional LR scheduler only, never policy admission.
            metric = report["feasible_rate"] - .5 * (
                report["angle_failure_fraction"] + report["position_failure_fraction"])
        else:
            metric = -report["objective_means"][old_phase] if admissible else -1e6
            if not admissible:
                self.stalled_checks = 0
                self.complete = False
            else:
                value = self.best_report["objective_means"][old_phase]
                if self.significant_best is None or value < self.significant_best - self.config.objective_min_delta:
                    self.significant_best = value
                    self.stalled_checks = 0
                else:
                    self.stalled_checks += 1
                if mature and self.stalled_checks >= self.config.objective_patience:
                    if self.phase_index < len(self.config.objective_order) - 1:
                        # Freeze once. Later accepted candidates may consume this
                        # tolerance but cannot move its reference upward.
                        self.protected_cost_limits[old_phase] = (
                            value + self.config.objective_tolerances[old_phase])
                        self.phase_index += 1
                        self.phase_started_step = transitions
                        self.stalled_checks = 0
                        self.significant_best = self.best_report["objective_means"][self.phase]
                        reason = "protected " + old_phase + "; refining " + self.phase
                    else:
                        self.complete = True
                        reason = "all priority phases qualified; continuing refinement"
        return ObjectiveDecision(promote, admissible, rollback, self.phase != old_phase,
                                 reason, tuple(score), float(metric))

    def to_dict(self):
        return deepcopy({"version": 1, "spec_hash": self.config.digest,
            "phase_index": self.phase_index, "phase_started_step": self.phase_started_step,
            "complete": self.complete, "qualified_checks": self.qualified_checks,
            "stalled_checks": self.stalled_checks, "protected_cost_limits": self.protected_cost_limits,
            "best_report": self.best_report, "last_evaluation": self.last_evaluation,
            "context_hash": self.context_hash, "significant_best": self.significant_best,
            "rollback_count": self.rollback_count, "last_evaluation_step": self.last_evaluation_step,
            "used_evaluations": self.used_evaluations})

    def status(self):
        return {**self.to_dict(), "phase": self.phase, "best_feasible": self.best_feasible}

    @classmethod
    def from_dict(cls, values, config):
        state = cls(config)
        if not isinstance(values, Mapping) or values.get("version") != 1 or values.get("spec_hash") != config.digest:
            raise ValueError("Incompatible multiobjective progress checkpoint")
        expected = set(state.to_dict())
        if set(values) != expected:
            raise ValueError("Incomplete multiobjective progress checkpoint")
        for key in ("phase_started_step", "qualified_checks", "stalled_checks", "rollback_count"):
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Invalid multiobjective progress counter: " + key)
        phase = values["phase_index"]
        if isinstance(phase, bool) or not isinstance(phase, int) or phase not in (-1, 0, 1, 2):
            raise ValueError("Invalid multiobjective phase")
        limits = values["protected_cost_limits"]
        expected_limits = set(config.objective_order[:max(phase, 0)])
        if not isinstance(limits, Mapping) or set(limits) != expected_limits:
            raise ValueError("Missing previously protected objective")
        for value in [*limits.values(), *([] if values["significant_best"] is None else [values["significant_best"]])]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid objective baseline or protected limit")
        ids = values["used_evaluations"]
        if (not isinstance(ids, list) or any(not isinstance(v, str) or not v for v in ids) or
                len(ids) != len(set(ids)) or not isinstance(values["complete"], bool)):
            raise ValueError("Invalid multiobjective evaluation history")
        step = values["last_evaluation_step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < -1:
            raise ValueError("Invalid multiobjective evaluation step")
        if values["qualified_checks"] > len(ids) or values["stalled_checks"] > len(ids):
            raise ValueError("Objective counters exceed the recorded evaluation history")
        if ids:
            if step < values["phase_started_step"] or values["last_evaluation"] is None or values["best_report"] is None:
                raise ValueError("Objective evaluation history has inconsistent step/evidence")
        elif (step != -1 or values["last_evaluation"] is not None or phase != -1 or
              values["qualified_checks"] or values["stalled_checks"]):
            raise ValueError("Objective qualification requires recorded independent evaluations")
        if phase >= 0 and (values["qualified_checks"] < config.qualification_checks or values["significant_best"] is None):
            raise ValueError("Refinement phase lacks its mandatory qualification history")
        if phase < 0 and values["significant_best"] is not None:
            raise ValueError("Feasibility phase cannot have a soft-objective baseline")
        if values["complete"] and (phase != len(config.objective_order) - 1 or
                len(ids) < config.qualification_checks + len(config.objective_order) * config.objective_patience):
            # Completion remains latched during subsequent admissible
            # improvements, which may restart the current plateau counter.
            raise ValueError("Completion requires evaluation history through the final objective")
        if values["best_report"] is not None and (not isinstance(values["context_hash"], str) or not values["context_hash"]):
            raise ValueError("Saved objective evidence has no dynamics context")
        for key in ("best_report", "last_evaluation"):
            report = values[key]
            if report is not None:
                lexicographic_score(report)
                if report.get("spec_hash") != config.digest or report.get("context_hash") != values["context_hash"]:
                    raise ValueError("Saved objective evidence has different task semantics")
        if phase >= 0 and not within_objective_budgets(values["best_report"], limits):
            raise ValueError("Refinement phase is missing its feasible incumbent")
        for key in expected - {"version", "spec_hash"}:
            setattr(state, key, deepcopy(values[key]))
        return state


__all__ = ["MultiobjectiveProgress", "ObjectiveDecision"]
