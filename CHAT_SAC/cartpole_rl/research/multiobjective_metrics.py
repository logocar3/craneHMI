"""Finite-horizon objective signals and strict independent admission metrics.

Every final window contains the last W = ceil(window_seconds / dt) POST-step
samples, k = N-W+1, ..., N. The reset sample is excluded. An early endpoint
cannot obtain a cheap objective by omitting that window: training costs charge
its unobserved remainder, while observed evaluation means remain unavailable.

This module imports Torch lazily so inspecting a specification or comparing
published evaluations does not initialize a learner or a CUDA context.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math

from .multiobjective_config import MultiobjectiveConfig, COST_NAMES, SOFT_OBJECTIVES


METRICS_VERSION = 1


def _spec(value):
    if isinstance(value, MultiobjectiveConfig):
        return value.validate()
    return MultiobjectiveConfig.from_dict(value)


def window_sample_count(window_seconds, dt, horizon_steps):
    """Round the requested window up to complete control samples."""
    for name, value in (("window_seconds", window_seconds), ("dt", dt)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or horizon_steps < 1:
        raise ValueError("horizon_steps must be a positive integer")
    count = math.ceil(window_seconds / dt - 1e-12)
    if not 1 <= count <= horizon_steps:
        raise ValueError("The sampled balancing window must fit inside the episode horizon")
    return count


def poststep_window_mask(step, horizon_steps, window_steps):
    """Return the shared right-closed sampled-window mask for scalars/tensors."""
    return (step >= horizon_steps - window_steps + 1) & (step <= horizon_steps)


def evaluation_context_hash(spec, *, dt, horizon_steps, context=None):
    specification = _spec(spec)
    count = window_sample_count(specification.window_seconds, dt, horizon_steps)
    identity = {
        "metrics_version": METRICS_VERSION,
        "spec_hash": specification.digest,
        "sample_dt": dt, "horizon_steps": horizon_steps, "window_steps": count,
        "sample_convention": "last_W_poststep_samples_right_closed",
        "context": {} if context is None else context,
    }
    try:
        text = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Evaluation context must contain finite JSON data") from error
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _torch_rows(torch, value, shape, device, *, dtype=None):
    result = torch.as_tensor(value, device=device, dtype=dtype)
    if result.shape == (*shape, 1):
        result = result.squeeze(-1)
    try:
        result = torch.broadcast_to(result, shape)
    except RuntimeError as error:
        raise ValueError(f"Expected values broadcastable to batch shape {tuple(shape)}") from error
    return result if dtype is None else result.to(dtype)


def transition_costs_torch(config, *, step, horizon_steps, dt, state,
                           measurement, command_voltage, terminated, truncated):
    """Return normalized episodic cost increments in COST_NAMES order.

    Cost critics must stop bootstrap at either endpoint. With cost_gamma=1,
    summing these increments yields the final-window violation fractions and
    mean normalized soft costs. Missing final-window samples at an early
    endpoint are assigned violations and ``failure_soft_cost``. These synthetic
    failure charges are never presented as observed replay measurements.
    """
    import torch
    specification = _spec(config)
    count = window_sample_count(specification.window_seconds, dt, horizon_steps)
    if not torch.is_tensor(state) or state.ndim < 1 or state.shape[-1] != 4:
        raise ValueError("state must be a tensor with final dimension 4")
    if (not torch.is_tensor(measurement) or measurement.shape != (*state.shape[:-1], 2)
            or measurement.device != state.device):
        raise ValueError("measurement must match the state batch and device with final dimension 2")
    shape, device = state.shape[:-1], state.device
    selected = state[..., (0, 2)] if specification.signal_source == "state" else measurement
    if not selected.dtype.is_floating_point:
        raise ValueError("Objective signals must use a floating-point tensor dtype")
    # The independently accumulated metrics use float64. Match the wrapping
    # and comparisons here, then store ordinary float32 replay cost labels.
    selected = selected.to(torch.float64)
    steps = _torch_rows(torch, step, shape, device)
    voltage = _torch_rows(torch, command_voltage, shape, device, dtype=selected.dtype)
    terminated = _torch_rows(torch, terminated, shape, device, dtype=torch.bool)
    truncated = _torch_rows(torch, truncated, shape, device, dtype=torch.bool)
    torch._assert_async(torch.isfinite(steps).all() & (steps == steps.floor()).all()
                        & (steps >= 1).all() & (steps <= horizon_steps).all(),
                        "Multiobjective costs require integer post-step indices within the horizon")
    torch._assert_async(torch.isfinite(state).all() & torch.isfinite(measurement).all()
                        & torch.isfinite(voltage).all(),
                        "Multiobjective signals must be finite")
    x = selected[..., 0].abs()
    angle = torch.atan2(selected[..., 1].sin(), selected[..., 1].cos()).abs()
    endpoint_failure = terminated | (truncated & (steps < horizon_steps))
    raw = torch.stack((
        ((angle > specification.angle_limit) | endpoint_failure).to(selected.dtype),
        ((x > specification.position_limit) | endpoint_failure).to(selected.dtype),
        x / specification.x_reference, angle / specification.angle_reference,
        (voltage / specification.u_reference).square(),
    ), -1)
    torch._assert_async(torch.isfinite(raw).all(), "Multiobjective normalized costs must be finite")
    mask = poststep_window_mask(steps, horizon_steps, count)
    costs = raw * mask[..., None] / count
    remaining = (horizon_steps - steps.clamp(min=horizon_steps - count)).clamp(min=0, max=count)
    remainder = remaining.to(selected.dtype) / count * (terminated | truncated).to(selected.dtype)
    penalty = torch.tensor((1., 1., specification.failure_soft_cost,
                            specification.failure_soft_cost, specification.failure_soft_cost),
                           device=device, dtype=selected.dtype)
    result = (costs + remainder[..., None] * penalty).to(torch.float32)
    torch._assert_async(torch.isfinite(result).all(), "Multiobjective cost labels must be representable as float32")
    return result


class MultiobjectiveAccumulator:
    """Device-resident per-episode metrics; no recording buffers are required."""

    def __init__(self, config, *, num_envs, dt, horizon_steps, device="cpu"):
        import torch
        self.torch = torch
        self.spec = _spec(config)
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.n, self.dt, self.horizon_steps = num_envs, float(dt), horizon_steps
        self.window_steps = window_sample_count(self.spec.window_seconds, dt, horizon_steps)
        self.device = torch.device(device)
        for name in ("observed", "last_step", "window_count", "valid_window_count", "angle_violations",
                     "position_violations", "angle_failures", "position_failures"):
            setattr(self, name, torch.zeros(num_envs, dtype=torch.int64, device=self.device))
        for name in ("invalid_sequence", "invalid_signal", "endpoint", "terminated", "truncated", "boundary"):
            setattr(self, name, torch.zeros(num_envs, dtype=torch.bool, device=self.device))
        self.sums = torch.zeros((num_envs, 3), dtype=torch.float64, device=self.device)
        self.maxima = torch.zeros_like(self.sums)

    def update(self, *, step, x, phi, command_voltage, active=True, signals_valid=True,
               terminated=False, truncated=False, boundary_violation=False):
        """Consume one post-step vector; completed inactive rows are ignored."""
        torch = self.torch
        rows = lambda value, dtype=None: _torch_rows(torch, value, (self.n,), self.device, dtype=dtype)
        active = rows(active, torch.bool)
        raw_step = rows(step)
        integer_step = torch.isfinite(raw_step) & (raw_step == raw_step.floor())
        step = raw_step.to(torch.int64)
        sequence_ok = integer_step & (step == self.last_step + 1) & (step >= 1) & (step <= self.horizon_steps) & ~self.endpoint
        self.invalid_sequence |= active & ~sequence_ok
        x, phi, voltage = rows(x, torch.float64), rows(phi, torch.float64), rows(command_voltage, torch.float64)
        angle = torch.atan2(phi.sin(), phi.cos()).abs()
        x = x.abs()
        squared_voltage = voltage.square()
        raw = torch.stack((x, angle, squared_voltage), -1)
        normalized = raw / torch.tensor((self.spec.x_reference, self.spec.angle_reference, self.spec.u_reference ** 2),
                                        dtype=torch.float64, device=self.device)
        finite = (rows(signals_valid, torch.bool) & torch.isfinite(raw).all(-1)
                  & torch.isfinite(normalized).all(-1))
        self.invalid_signal |= active & ~finite
        window = active & poststep_window_mask(step, self.horizon_steps, self.window_steps)
        valid = window & finite
        self.window_count += window.to(torch.int64)
        self.valid_window_count += valid.to(torch.int64)
        terminated, truncated = rows(terminated, torch.bool), rows(truncated, torch.bool)
        endpoint_failure = terminated | (truncated & (step < self.horizon_steps))
        angle_violation, position_violation = angle > self.spec.angle_limit, x > self.spec.position_limit
        self.angle_violations += (valid & angle_violation).to(torch.int64)
        self.position_violations += (valid & position_violation).to(torch.int64)
        self.angle_failures += (window & (~finite | angle_violation | endpoint_failure)).to(torch.int64)
        self.position_failures += (window & (~finite | position_violation | endpoint_failure)).to(torch.int64)
        self.sums += torch.where(valid[:, None], raw, 0.)
        self.invalid_signal |= active & ~torch.isfinite(self.sums).all(-1)
        maxima = torch.stack((x, angle, voltage.abs()), -1)
        self.maxima = torch.maximum(self.maxima, torch.where(valid[:, None], maxima, 0.))
        self.observed += active.to(torch.int64)
        self.last_step = torch.where(active, step, self.last_step)
        ended = terminated | truncated
        self.endpoint |= active & ended
        self.terminated |= active & terminated
        self.truncated |= active & truncated
        self.boundary |= active & rows(boundary_violation, torch.bool)

    def finalize(self, *, context=None):
        """Transfer only final accumulators and return (episode rows, summary)."""
        values = {name: getattr(self, name).detach().cpu().tolist() for name in (
            "observed", "last_step", "window_count", "valid_window_count", "angle_violations",
            "position_violations", "angle_failures", "position_failures",
            "invalid_sequence", "invalid_signal", "terminated", "truncated",
            "boundary", "sums", "maxima")}
        window, horizon = self.window_steps, self.horizon_steps
        rows = []
        for i in range(self.n):
            data_valid = not (values["invalid_sequence"][i] or values["invalid_signal"][i])
            complete_horizon = (values["observed"][i] == horizon and values["last_step"][i] == horizon
                                and not values["invalid_sequence"][i])
            complete_window = (values["window_count"][i] == window and values["valid_window_count"][i] == window
                               and not values["invalid_sequence"][i]
                               and all(math.isfinite(value) for value in values["sums"][i]))
            missing = max(0, window - values["window_count"][i])
            missing_valid = max(0, window - values["valid_window_count"][i])
            angle_fraction = min(1., (values["angle_failures"][i] + missing) / window)
            position_fraction = min(1., (values["position_failures"][i] + missing) / window)
            means = [value / window for value in values["sums"][i]]
            normalized = [means[0] / self.spec.x_reference, means[1] / self.spec.angle_reference,
                          means[2] / (self.spec.u_reference ** 2)]
            padded = [value + self.spec.failure_soft_cost * missing_valid / window for value in normalized]
            feasible = (data_valid and complete_horizon and complete_window and
                        not values["terminated"][i] and not values["boundary"][i] and
                        values["angle_violations"][i] == values["position_violations"][i] == 0)
            reasons = []
            for flag, reason in ((not complete_horizon, "incomplete_horizon"),
                                 (not complete_window, "incomplete_window"),
                                 (values["invalid_sequence"][i], "invalid_sequence"),
                                 (values["invalid_signal"][i], "nonfinite_signal"),
                                 (values["terminated"][i], "terminated"),
                                 (values["boundary"][i], "boundary_violation"),
                                 (bool(values["angle_violations"][i]), "angle_limit"),
                                 (bool(values["position_violations"][i]), "position_limit")):
                if flag:
                    reasons.append(reason)
            row = {
                "mo_feasible": bool(feasible), "mo_data_valid": bool(data_valid),
                "mo_horizon_complete": bool(complete_horizon), "mo_window_complete": bool(complete_window),
                "mo_failure_reason": "|".join(reasons),
                "mo_window_samples": values["window_count"][i], "mo_window_samples_expected": window,
                "mo_effective_window_seconds": window * self.dt,
                "mo_window_start_seconds": (horizon - window) * self.dt,
                "mo_window_end_seconds": horizon * self.dt,
                "mo_angle_failure_fraction": angle_fraction,
                "mo_position_failure_fraction": position_fraction,
                "mo_angle_violation_fraction": values["angle_violations"][i] / window if complete_window else None,
                "mo_position_violation_fraction": values["position_violations"][i] / window if complete_window else None,
                "mo_boundary_violation": bool(values["boundary"][i]),
                "mo_mean_abs_x_m": means[0] if complete_window else None,
                "mo_mean_abs_phi_rad": means[1] if complete_window else None,
                "mo_mean_abs_phi_deg": math.degrees(means[1]) if complete_window else None,
                "mo_rms_u_V": math.sqrt(means[2]) if complete_window else None,
                "mo_max_abs_x_m": values["maxima"][i][0] if complete_window else None,
                "mo_max_abs_phi_deg": math.degrees(values["maxima"][i][1]) if complete_window else None,
                "mo_max_abs_u_V": values["maxima"][i][2] if complete_window else None,
                **{f"mo_cost_{name}": value if complete_window else None
                   for name, value in zip(SOFT_OBJECTIVES, normalized)},
                "mo_episode_cost_angle": angle_fraction,
                "mo_episode_cost_position": position_fraction,
                **{f"mo_episode_cost_{name}": value if data_valid else None
                   for name, value in zip(SOFT_OBJECTIVES, padded)},
            }
            rows.append(row)
        count = sum(row["mo_feasible"] for row in rows)
        valid = all(row["mo_data_valid"] for row in rows)
        complete = all(row["mo_window_complete"] for row in rows)
        mean = lambda key: sum(row[key] for row in rows) / self.n
        summary = {
            "version": METRICS_VERSION, "spec_hash": self.spec.digest,
            "context_hash": evaluation_context_hash(self.spec, dt=self.dt, horizon_steps=horizon, context=context),
            "specification": self.spec.to_dict(), "signal_source": self.spec.signal_source,
            "control_signal": "command_voltage", "objective_order": list(self.spec.objective_order),
            "sample_convention": "last_W_poststep_samples_right_closed",
            "sample_dt": self.dt, "horizon_steps": horizon, "horizon_seconds": horizon * self.dt,
            "requested_window_seconds": self.spec.window_seconds, "window_steps": window,
            "effective_window_seconds": window * self.dt,
            "episodes": self.n, "valid": valid, "feasible_count": count,
            "feasible_rate": count / self.n, "all_feasible": count == self.n,
            "complete_window_count": sum(row["mo_window_complete"] for row in rows),
            "angle_failure_fraction": mean("mo_angle_failure_fraction"),
            "position_failure_fraction": mean("mo_position_failure_fraction"),
            "angle_violation_fraction": mean("mo_angle_violation_fraction") if complete and valid else None,
            "position_violation_fraction": mean("mo_position_violation_fraction") if complete and valid else None,
            "boundary_violation_rate": mean("mo_boundary_violation"),
            "objective_means": {name: mean(f"mo_cost_{name}") if complete and valid else None
                                for name in SOFT_OBJECTIVES},
            "mean_episode_costs": ({name: mean(f"mo_episode_cost_{name}") for name in COST_NAMES}
                                   if valid else None),
            "mean_abs_x_m": mean("mo_mean_abs_x_m") if complete and valid else None,
            "mean_abs_phi_deg": mean("mo_mean_abs_phi_deg") if complete and valid else None,
            "rms_u_V": math.sqrt(sum(row["mo_rms_u_V"] ** 2 for row in rows) / self.n)
                if complete and valid else None,
        }
        return rows, summary


def _report(value):
    if not isinstance(value, Mapping):
        raise ValueError("A multiobjective evaluation must be a mapping")
    if "summary" in value:
        value = value["summary"]
    if isinstance(value, Mapping) and "multiobjective" in value:
        value = value["multiobjective"]
    if not isinstance(value, Mapping) or value.get("version") != METRICS_VERSION or value.get("valid") is not True:
        raise ValueError("A valid complete multiobjective metric report is required")
    episodes, feasible = value.get("episodes"), value.get("feasible_count")
    if (isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1 or
            isinstance(feasible, bool) or not isinstance(feasible, int) or not 0 <= feasible <= episodes or
            value.get("all_feasible") is not (feasible == episodes) or
            not math.isclose(_number(value.get("feasible_rate")), feasible / episodes, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Inconsistent multiobjective feasibility evidence")
    order = value.get("objective_order")
    if (not isinstance(order, (tuple, list)) or len(order) != 3 or
            any(not isinstance(name, str) for name in order) or set(order) != set(SOFT_OBJECTIVES)):
        raise ValueError("Invalid multiobjective priority order")
    if value["all_feasible"]:
        if (value.get("complete_window_count") != episodes or
                any(_number(value.get(key)) != 0 for key in
                    ("angle_violation_fraction", "position_violation_fraction", "angle_failure_fraction",
                     "position_failure_fraction", "boundary_violation_rate"))):
            raise ValueError("Feasibility contradicts the window or violation evidence")
        costs = value.get("objective_means", {})
        if not isinstance(costs, Mapping):
            raise ValueError("Missing complete-window objective means")
        for name in SOFT_OBJECTIVES:
            _number(costs.get(name))
    return value


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative objective metric")
    return float(value)


def lexicographic_score(report):
    """A strict maximization key: feasibility precedes every soft objective.

    There is deliberately no pairwise epsilon. The controller applies fixed
    protected-objective budgets so repeated replacements cannot accumulate
    tolerance drift. Infeasible policies are ranked only by hard evidence.
    """
    report = _report(report)
    if report["all_feasible"]:
        costs = report.get("objective_means", {})
        return (1., *(-_number(costs.get(name)) for name in report["objective_order"]), 0., 0.)
    angle, position = (_number(report.get(f"{name}_failure_fraction")) for name in ("angle", "position"))
    return (0., _number(report["feasible_rate"]), -_number(report.get("boundary_violation_rate")),
            -max(angle, position), -(angle + position), 0.)


def compare_multiobjective(candidate, incumbent):
    """Compare two compatible reports, returning -1, 0 or 1 for the candidate."""
    candidate, incumbent = _report(candidate), _report(incumbent)
    for key in ("spec_hash", "context_hash"):
        if (not isinstance(candidate.get(key), str) or not candidate[key] or
                candidate[key] != incumbent.get(key)):
            raise ValueError(f"Cannot compare multiobjective evaluations with different {key}")
    first, second = lexicographic_score(candidate), lexicographic_score(incumbent)
    return int(first > second) - int(first < second)


def within_objective_budgets(report, budgets):
    """Require strict feasibility and all previously frozen soft-cost limits."""
    if not isinstance(budgets, Mapping) or set(budgets) - set(SOFT_OBJECTIVES):
        raise ValueError("Protected objective budgets may contain only x, phi and u")
    limits = {name: _number(value) for name, value in budgets.items()}
    try:
        report = _report(report)
        if not report["all_feasible"]:
            return False
        costs = report.get("objective_means", {})
        return all(_number(costs.get(name)) <= maximum for name, maximum in limits.items())
    except ValueError:
        return False


__all__ = ["METRICS_VERSION", "MultiobjectiveAccumulator", "window_sample_count",
           "poststep_window_mask", "transition_costs_torch", "evaluation_context_hash",
           "lexicographic_score", "compare_multiobjective", "within_objective_budgets"]
