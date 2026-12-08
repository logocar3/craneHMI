"""Explicit normal-start evidence for policies from restart-enabled training.

Archived restarts change only the training start distribution. Qualification,
best-policy promotion, ADR gates and HPO scores must come from ordinary
normal-start episodes. A missing field or a boolean count is not valid proof.
These checks supplement, never replace, the existing actor/configuration,
seed, freshness and completion checks.
"""
from __future__ import annotations

from collections.abc import Mapping

NORMAL_ONLY = "normal_only"


def evaluation_start_fields(*, training_uses_state_restarts: bool) -> dict:
    """Fields every independent evaluation summary publishes."""
    return {"start_distribution": NORMAL_ONLY, "archive_restarts_used": 0,
            "training_uses_state_restarts": bool(training_uses_state_restarts)}


def normal_start_problem(summary) -> str | None:
    """Return None when ``summary`` proves normal-start evaluation."""
    if not isinstance(summary, Mapping):
        return "evaluation summary is missing"
    if summary.get("start_distribution") != NORMAL_ONLY:
        return "evaluation does not declare start_distribution: normal_only"
    used = summary.get("archive_restarts_used")
    if type(used) is not int or used != 0:
        return "evaluation does not prove archive_restarts_used == 0"
    return None


def require_normal_start(summary, *, label="evaluation"):
    problem = normal_start_problem(summary)
    if problem is not None:
        raise ValueError(f"{label}: {problem}")
    return summary


__all__ = ["NORMAL_ONLY", "evaluation_start_fields", "normal_start_problem", "require_normal_start"]
