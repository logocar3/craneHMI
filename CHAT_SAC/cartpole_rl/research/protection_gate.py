"""Promotion gate and regression monitor for policy protection (no Torch).

The gate is lexicographic, never a weighted reward score:

1. validity      - complete, finite, every scenario present with its episodes;
2. safety        - boundary violations within the hard limit on critical groups,
                   and no safety regression against the verified best;
3. retention     - success on each protected group no worse than the best minus
                   a tolerance (protected groups: configured, or those the best
                   has mastered);
4. eligibility   - minimum absolute success on the baseline groups;
5. improvement   - better success on the target groups, or equal success with
                   clearly lower control effort (optional paired-bootstrap test);
6. confirmation  - the same safety/retention/eligibility checks on fresh seeds.

Comparisons are paired: the best's development metrics were measured on the
same scenarios and seeds, so they are stored with the best and reused.

With ``promotion.metric: return`` the mean evaluation return replaces success
in protection, retention, improvement and regression detection, expressed as
*progress* = (return - untrained return) / (perfect-episode return - untrained
return) per group (``GroupRoles.return_scale``). Eligibility and the effort
tie-breaker are skipped. The suite's reward is fixed when the run starts, so
returns stay comparable across live reward edits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

METRIC_VERSION = 1


def summarize_group(rows: Sequence[Mapping[str, Any]]) -> dict:
    """Aggregate per-episode rows of one scenario group."""
    count = len(rows)
    successes = sum(bool(row["success"]) for row in rows)
    violations = sum(bool(row["boundary_violation"]) for row in rows)
    swing_times = sorted(row["swingup_time_s"] for row in rows if row["success"] and row["swingup_time_s"] is not None)

    def mean(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None

    return {"episodes": count, "successes": successes, "success_rate": successes / count if count else 0.0,
            "violations": violations, "violation_rate": violations / count if count else 0.0,
            "median_swingup_time_s": float(np.median(swing_times)) if swing_times else None,
            "mean_stable_time_s": mean("stable_time_s"), "mean_abs_x": mean("mean_abs_x"),
            "mean_abs_phi": mean("mean_abs_phi"), "mean_abs_dphi": mean("mean_abs_dphi"),
            "mean_u_squared": mean("mean_u_squared"), "mean_return": mean("return")}


def summarize(rows_by_group: Mapping[str, Sequence[Mapping]]) -> dict:
    return {name: summarize_group(rows) for name, rows in rows_by_group.items()}


@dataclass
class EvaluationRecord:
    """One completed suite evaluation of one policy (candidate or best)."""

    groups: dict                 # name -> summary
    successes: dict              # name -> [bool] in seed order (for paired tests)
    expected: dict               # name -> required episode count
    suite_fingerprint: str = ""

    @classmethod
    def from_result(cls, result: Mapping, expected: Mapping[str, int], suite_fingerprint: str = ""):
        rows = {}
        for row in result.get("episodes", ()):
            rows.setdefault(row["group"], []).append(row)
        for values in rows.values():
            values.sort(key=lambda row: row["seed"])
        return cls(summarize(rows), {name: [bool(row["success"]) for row in values] for name, values in rows.items()},
                   dict(expected), suite_fingerprint)

    def to_dict(self):
        return {"groups": self.groups, "successes": self.successes, "expected": self.expected,
                "suite_fingerprint": self.suite_fingerprint, "metric_version": METRIC_VERSION}

    @classmethod
    def from_dict(cls, values):
        return cls(dict(values["groups"]), {key: list(value) for key, value in values["successes"].items()},
                   dict(values["expected"]), values.get("suite_fingerprint", ""))

    def problem(self) -> str | None:
        """Validity: every expected group with its full episode count and finite metrics."""
        for name, count in self.expected.items():
            summary = self.groups.get(name)
            if summary is None:
                return f"missing scenario group {name}"
            if summary["episodes"] != count:
                return f"group {name} has {summary['episodes']} of {count} episodes"
            for key, value in summary.items():
                if isinstance(value, float) and not math.isfinite(value):
                    return f"non-finite {key} in group {name}"
        return None

    def success(self, name):
        return self.groups[name]["success_rate"]

    def violations(self, name):
        return self.groups[name]["violation_rate"]

    def mean_success(self, names):
        names = list(names)
        return float(np.mean([self.success(name) for name in names])) if names else 0.0

    def mean_return(self, names):
        values = [self.groups[name]["mean_return"] for name in names]
        return float(np.mean(values)) if values and None not in values else None

    def value(self, name, metric):
        """The deciding quantity of one group: success rate, or mean return."""
        return self.success(name) if metric == "success" else self.groups[name]["mean_return"]

    def mean_effort(self, names):
        values = [self.groups[name]["mean_u_squared"] for name in names if self.groups[name]["mean_u_squared"] is not None]
        return float(np.mean(values)) if values else None


@dataclass
class GroupRoles:
    protected: tuple
    baseline: tuple
    target: tuple
    critical: tuple
    return_scale: dict | None = None     # return metric: {group: (untrained return, perfect - untrained)}


def _return_metric(promotion) -> bool:
    return getattr(promotion, "metric", "success") == "return"


def progress(record: "EvaluationRecord", name, roles: "GroupRoles"):
    """Return progress of a group (0 = untrained policy, 1 = perfect episode), or None if unknown."""
    scale = (roles.return_scale or {}).get(name)
    value = record.groups.get(name, {}).get("mean_return")
    if scale is None or value is None:
        return None
    initial, span = scale
    return (value - initial) / span


def _mean_progress(record, names, roles):
    values = [progress(record, name, roles) for name in names]
    return None if not values or None in values else float(np.mean(values))


def resolve_roles(settings, names: Sequence[str], best: EvaluationRecord | None,
                  return_scale: Mapping | None = None) -> GroupRoles:
    """Configured roles, or automatic ones (protected = groups the verified best has mastered)."""
    evaluation = settings.evaluation
    names = tuple(names)
    if evaluation.protected_groups is not None:
        protected = evaluation.protected_groups
    elif best is None:
        protected = ()
    elif _return_metric(settings.promotion):
        scales = return_scale or {}
        protected = tuple(name for name in names if name in best.groups and name in scales
                          and (best.groups[name]["mean_return"] - scales[name][0]) / scales[name][1]
                          >= evaluation.protect_return_progress - 1e-12)
    else:
        protected = tuple(name for name in names if name in best.groups
                          and best.success(name) >= evaluation.protect_threshold)
    baseline = evaluation.baseline_groups if evaluation.baseline_groups is not None else names[:1]
    target = evaluation.target_groups if evaluation.target_groups is not None else names
    critical = evaluation.critical_groups if evaluation.critical_groups is not None else names
    return GroupRoles(tuple(protected), tuple(baseline), tuple(target), tuple(critical),
                      None if return_scale is None else dict(return_scale))


@dataclass
class GateDecision:
    accept: bool
    reason: str
    phase: str                         # development | confirmation
    retention_ok: bool = False         # safe to resume training from (no regression)
    needs_confirmation: bool = False
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return {"accept": self.accept, "reason": self.reason, "phase": self.phase,
                "retention_ok": self.retention_ok, "needs_confirmation": self.needs_confirmation,
                "details": self.details}


def _lost(record: EvaluationRecord, best: EvaluationRecord, name, promotion, roles: GroupRoles,
          tolerance=0.0) -> bool:
    """True when ``record`` lost more than the allowed amount of the best's value on group ``name``."""
    if _return_metric(promotion):
        reference, value = progress(best, name, roles), progress(record, name, roles)
        if reference is None or value is None:
            return value is None and reference is not None
        return reference - value > promotion.max_group_return_regression + tolerance + 1e-12
    return best.success(name) - record.success(name) > promotion.max_group_success_regression + tolerance + 1e-12


def _paired_improvement_probability(candidate: EvaluationRecord, best: EvaluationRecord, names, *,
                                    samples=2000, seed=12345) -> float:
    """Paired bootstrap P(mean success difference > 0) over identical scenario/seed episodes."""
    differences = []
    for name in names:
        a, b = candidate.successes.get(name, []), best.successes.get(name, [])
        if len(a) != len(b):
            return 0.0
        differences.extend(int(x) - int(y) for x, y in zip(a, b))
    if not differences:
        return 0.0
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return float((means > 0).mean())


def _safety_and_retention(record: EvaluationRecord, best: EvaluationRecord | None, roles: GroupRoles,
                          promotion, *, tolerance: float) -> tuple[str | None, dict]:
    details = {}
    for name in roles.critical:
        rate = record.violations(name)
        if rate > promotion.max_critical_violation_rate + 1e-12:
            return f"unsafe:{name}", {"violation_rate": rate, "limit": promotion.max_critical_violation_rate}
    if best is not None:
        # Safety comes first: no critical group may hit the boundary clearly more often than the best.
        for name in roles.critical:
            if name in best.groups and (record.violations(name) > best.violations(name)
                                        + promotion.max_group_safety_regression + tolerance + 1e-12):
                return f"safety_regression:{name}", {"violation_rate": record.violations(name),
                                                     "best": best.violations(name)}
        for name in roles.protected:
            if name not in best.groups:
                continue
            details[name] = ({"candidate_progress": progress(record, name, roles), "best_progress": progress(best, name, roles)}
                             if _return_metric(promotion) else {"candidate": record.success(name), "best": best.success(name)})
            if _lost(record, best, name, promotion, roles, tolerance):
                return f"regression:{name}", details
    return None, details


def retained(record: EvaluationRecord, reference: EvaluationRecord | None, roles: GroupRoles, promotion) -> bool:
    """Evidence that a policy kept what the reference achieved: safe to resume training from.

    Requires at least one protected group; without one there is nothing to retain, so a
    candidate is never a recovery point just because nothing regressed.
    """
    names = [name for name in roles.protected if reference is not None and name in reference.groups
             and name in record.groups]
    if not names:
        return False
    return all(not _lost(record, reference, name, promotion, roles)
               and record.violations(name) <= reference.violations(name) + promotion.max_group_safety_regression + 1e-12
               for name in names)


def deployable(record: EvaluationRecord, roles: GroupRoles, checkpoint) -> bool:
    """Deployment readiness of a verified policy (absolute criteria, separate from verification)."""
    return (all(record.success(name) >= checkpoint.deploy_min_success - 1e-12
                for name in roles.baseline if name in record.groups)
            and all(record.violations(name) <= checkpoint.deploy_max_violation_rate + 1e-12
                    for name in roles.critical if name in record.groups))


def _eligibility(record: EvaluationRecord, roles: GroupRoles, promotion, *, tolerance: float):
    if _return_metric(promotion):
        return None                                   # return metric: no absolute success floor
    for name in roles.baseline:
        if record.success(name) < promotion.min_baseline_success - tolerance - 1e-12:
            return f"below_eligibility_threshold:{name}"
    return None


def development_decision(candidate: EvaluationRecord, best: EvaluationRecord | None, settings,
                         roles: GroupRoles) -> GateDecision:
    """Gates 1-5 on the fixed development suite (paired with the stored best)."""
    promotion = settings.promotion
    problem = candidate.problem()
    if problem is not None:
        return GateDecision(False, f"invalid:{problem}", "development")
    reason, details = _safety_and_retention(candidate, best, roles, promotion, tolerance=0.0)
    if reason is not None:
        return GateDecision(False, reason, "development", details=details)
    retention_ok = True
    reason = _eligibility(candidate, roles, promotion, tolerance=0.0)
    if reason is not None:
        return GateDecision(False, reason, "development", retention_ok, details=details)
    if best is not None and _return_metric(promotion):
        targets = [name for name in roles.target if name in best.groups]
        ours, theirs = _mean_progress(candidate, targets, roles), _mean_progress(best, targets, roles)
        if ours is None or theirs is None:
            return GateDecision(False, "invalid:missing return progress", "development")
        gain = ours - theirs
        details.update(target_progress=ours, best_progress=theirs, progress_gain=gain,
                       target_return=candidate.mean_return(targets), best_return=best.mean_return(targets))
        if gain < promotion.min_return_improvement - 1e-12:
            return GateDecision(False, "no_verified_improvement", "development", retention_ok, details=details)
    elif best is not None:
        targets = [name for name in roles.target if name in best.groups]
        gain = candidate.mean_success(targets) - best.mean_success(targets)
        details["target_gain"] = gain
        improved = gain >= promotion.min_target_improvement - 1e-12
        if improved and promotion.improvement_confidence > 0:
            probability = _paired_improvement_probability(candidate, best, targets)
            details["improvement_probability"] = probability
            improved = probability >= promotion.improvement_confidence
        if not improved and promotion.allow_effort_tiebreaker and gain >= -1e-12:
            ours, theirs = candidate.mean_effort(targets), best.mean_effort(targets)
            if ours is not None and theirs is not None and theirs > 0:
                reduction = (theirs - ours) / theirs
                details["effort_reduction"] = reduction
                improved = reduction >= promotion.min_effort_improvement
                if improved:
                    details["tiebreaker"] = "effort"
        if not improved:
            return GateDecision(False, "no_verified_improvement", "development", retention_ok, details=details)
    needs = promotion.require_confirmation
    return GateDecision(not needs, "passed_development" if needs else
                        ("first_verified_candidate" if best is None else "promoted"),
                        "development", retention_ok, needs, details)


def confirmation_decision(confirmation: EvaluationRecord, best: EvaluationRecord | None, settings,
                          roles: GroupRoles) -> GateDecision:
    """Gate 6: fresh seeds must also satisfy safety, retention and eligibility (with a margin)."""
    promotion = settings.promotion
    problem = confirmation.problem()
    if problem is not None:
        return GateDecision(False, f"invalid_confirmation:{problem}", "confirmation", True)
    reason, details = _safety_and_retention(confirmation, best, roles, promotion,
                                            tolerance=promotion.confirmation_margin)
    if reason is None:
        reason = _eligibility(confirmation, roles, promotion, tolerance=promotion.confirmation_margin)
    if reason is not None:
        # Failing only eligibility on fresh seeds does not mean the candidate lost earlier skills.
        kept = not reason.startswith(("unsafe", "regression", "safety_regression"))
        return GateDecision(False, f"confirmation_failed:{reason}", "confirmation", kept, details=details)
    return GateDecision(True, "first_verified_candidate" if best is None else "promoted", "confirmation", True,
                        details=details)


def provisional_score(record: EvaluationRecord, names, metric="success", roles: GroupRoles | None = None) -> list:
    """Ranking for an unverified fallback: success (or return), then fewer violations, then return (or success)."""
    names = list(names)
    violations = float(np.mean([record.violations(name) for name in names])) if names else 0.0
    returns = [record.groups[name]["mean_return"] for name in names if record.groups[name]["mean_return"] is not None]
    mean_return = float(np.mean(returns)) if returns else 0.0
    if metric == "return":
        mean_progress = None if roles is None else _mean_progress(record, names, roles)
        return [mean_return if mean_progress is None else mean_progress, -violations, record.mean_success(names)]
    return [record.mean_success(names), -violations, mean_return]


@dataclass
class RegressionMonitor:
    """Confirmed drops of the training policy on protected groups trigger at most bounded rollbacks."""

    consecutive: int = 0
    rollbacks: int = 0
    last_rollback_transitions: int | None = None
    exhausted_reported: bool = False

    def observe(self, record: EvaluationRecord, best: EvaluationRecord | None, roles: GroupRoles, settings,
                transitions: int) -> dict:
        regression = settings.regression
        if not regression.enabled or best is None or not roles.protected:
            self.consecutive = 0
            return {"action": "none", "reason": "no protected reference"}
        if _return_metric(settings.promotion):
            # Lost return progress (fraction of the untrained-to-perfect span).
            drops = {name: progress(best, name, roles) - progress(record, name, roles)
                     for name in roles.protected if name in best.groups and name in record.groups
                     and progress(best, name, roles) is not None and progress(record, name, roles) is not None}
            limit = regression.return_drop
        else:
            drops = {name: best.success(name) - record.success(name) for name in roles.protected
                     if name in best.groups and name in record.groups}
            limit = regression.success_drop_absolute
        worst = max(drops, key=drops.get) if drops else None
        unsafe = any(record.violations(name) > settings.promotion.max_critical_violation_rate + 1e-12
                     and best.violations(name) <= settings.promotion.max_critical_violation_rate + 1e-12
                     for name in roles.critical if name in best.groups)
        regressed = worst is not None and drops[worst] > limit + 1e-12
        if not regressed:
            self.consecutive = 0
            return {"action": "none", "reason": "no regression", "drops": drops}
        self.consecutive += 1
        detail = {"drops": drops, "group": worst, "consecutive": self.consecutive, "unsafe": unsafe}
        if self.consecutive < regression.confirmation_checks:
            return {"action": "suspected", "reason": f"regression:{worst}", **detail}
        if self.rollbacks >= regression.max_rollbacks_per_run:
            first = not self.exhausted_reported
            self.exhausted_reported = True
            return {"action": "exhausted" if first else "none",
                    "reason": "maximum automatic rollbacks reached; continuing without rollback", **detail}
        if (self.last_rollback_transitions is not None and
                transitions - self.last_rollback_transitions < regression.cooldown_transitions):
            return {"action": "cooldown", "reason": "rollback cooldown", **detail}
        return {"action": "rollback", "reason": f"confirmed_regression:{worst}", **detail}

    def rolled_back(self, transitions: int):
        self.rollbacks += 1
        self.consecutive = 0
        self.last_rollback_transitions = int(transitions)

    def to_dict(self):
        return {"consecutive": self.consecutive, "rollbacks": self.rollbacks,
                "last_rollback_transitions": self.last_rollback_transitions,
                "exhausted_reported": self.exhausted_reported}

    @classmethod
    def from_dict(cls, values):
        return cls(**{key: values[key] for key in ("consecutive", "rollbacks", "last_rollback_transitions",
                                                    "exhausted_reported") if key in values})


__all__ = ["EvaluationRecord", "GateDecision", "GroupRoles", "METRIC_VERSION", "RegressionMonitor",
           "confirmation_decision", "deployable", "development_decision", "provisional_score", "resolve_roles",
           "progress", "retained",
           "summarize", "summarize_group"]
