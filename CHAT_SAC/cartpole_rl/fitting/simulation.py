"""Replay recorded commands through the existing CPU cart-pole simulator.

This module is independent of Qt, Torch and the learner.  It compares one
explicitly mapped recording with a chosen physical configuration; it does not
estimate parameters automatically.  Commands are held until their next sample
and the simulator always advances at its configured control period.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import csv
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
from typing import Any, Callable, Mapping
import uuid

import numpy as np

from ..physics import CartPoleSimulator, SimulatorConfig


class ComparisonCancelled(RuntimeError):
    """A comparison was cancelled before it produced a complete result."""


def _finite(value, name, *, minimum=None, positive=False, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if minimum is not None and (value <= minimum if positive else value < minimum):
        raise ValueError(f"{name} must be {'>' if positive else '>='} {minimum}")
    return value


@dataclass(frozen=True)
class FitOptions:
    """Manual comparison settings; all time values use recording-relative s."""

    start_time: float = 0.0
    end_time: float | None = None
    initial_x: float | None = None
    initial_phi: float | None = None
    initial_velocity: float | None = None
    initial_omega: float | None = None
    velocity_window: float = 0.05
    comparison_output: str = "state"
    delay_history: str = "recorded"
    seed: int = 0
    max_steps: int = 500_000

    def __post_init__(self):
        for name in ("start_time", "end_time"):
            object.__setattr__(self, name, _finite(getattr(self, name), name,
                minimum=0.0, optional=name == "end_time"))
        if self.end_time is not None and self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time")
        for name in ("initial_x", "initial_phi", "initial_velocity", "initial_omega"):
            object.__setattr__(self, name, _finite(getattr(self, name), name, optional=True))
        object.__setattr__(self, "velocity_window", _finite(self.velocity_window,
            "velocity_window", minimum=0.0, positive=True))
        if self.comparison_output not in ("state", "sensor"):
            raise ValueError("comparison_output must be 'state' or 'sensor'")
        if self.delay_history not in ("recorded", "zero", "first_input"):
            raise ValueError("delay_history must be 'recorded', 'zero' or 'first_input'")
        for name, minimum in (("seed", 0), ("max_steps", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class FitResult:
    """Completed aligned traces; angle traces are unwrapped radians.

    Residuals are measured minus simulated.  Angular residuals use the shortest
    circular difference, so crossing the +/-pi representation boundary does not
    create an artificial full-turn error.  A rail contact truncates all arrays
    at the first contact sample; metrics never include a fictitious continuation.
    """

    time: np.ndarray
    measured_position: np.ndarray | None
    measured_angle: np.ndarray | None
    simulated_position: np.ndarray
    simulated_angle: np.ndarray
    input_voltage: np.ndarray
    applied_voltage: np.ndarray
    position_residual: np.ndarray | None
    angle_residual: np.ndarray | None
    states: np.ndarray
    metrics: dict[str, Any]
    metadata: dict[str, Any]
    warnings: tuple[str, ...]

    def report(self):
        return {"schema_version": 1, "kind": "simulator_data_comparison",
                "metrics": _json_value(self.metrics), "metadata": _json_value(self.metadata),
                "warnings": list(self.warnings)}


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_value(asdict(value))
    return value


def _array(value, name, length=None, optional=False):
    if value is None and optional:
        return None
    result = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != 1 or len(result) < 2:
        raise ValueError(f"{name} must be a one-dimensional array with at least two samples")
    if length is not None and len(result) != length:
        raise ValueError(f"{name} must have the same sample count as time")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains a non-finite sample")
    return result


def _recording_arrays(recording, config=None):
    times = _array(recording.time, "time")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Recording times must be strictly increasing")
    position = _array(recording.position, "position", len(times), optional=True)
    angle = _array(recording.angle, "angle", len(times), optional=True)
    if position is None and angle is None:
        raise ValueError("Choose at least one measured output: cart position or pendulum angle")
    if angle is not None:
        angle = np.unwrap(angle)
    force = getattr(recording, "input_force", None)
    if config is not None and force is not None:
        # A measured force is already in physical units. Changing the assumed
        # voltage gain must not change that force when it is replayed.
        voltage = _array(force, "input_force", len(times)) / config.force_per_volt
    else:
        voltage = _array(recording.input_voltage, "input_voltage", len(times))
    return times, voltage, position, angle


def _slope(times, values, start, width):
    if values is None:
        return 0.0
    left = max(float(times[0]), start - width / 2.0)
    right = min(float(times[-1]), left + width)
    left = max(float(times[0]), right - width)
    indices = np.flatnonzero((times >= left) & (times <= right))
    if len(indices) < 2:
        nearest = int(np.searchsorted(times, start))
        first = max(0, min(nearest - 1, len(times) - 2))
        indices = np.arange(first, first + 2)
    x = times[indices] - np.mean(times[indices])
    y = values[indices] - np.mean(values[indices])
    return float(np.dot(x, y) / np.dot(x, x))


def estimate_initial_state(recording, *, start_time=0.0, velocity_window=0.05):
    """Return [x, xdot, phi, omega] from measured poses and local linear fits.

    If an output was intentionally left unmapped, its initial pose defaults to
    x=0 or phi=pi (hanging down), and its velocity defaults to zero. The main
    comparison reports these assumptions, and every component can be overridden.
    """
    options = FitOptions(start_time=start_time, velocity_window=velocity_window)
    times, _, position, angle = _recording_arrays(recording)
    if not times[0] <= options.start_time <= times[-1]:
        raise ValueError("Initial time lies outside the recording")
    start = options.start_time
    return np.array([
        0.0 if position is None else np.interp(start, times, position),
        _slope(times, position, start, options.velocity_window),
        math.pi if angle is None else np.interp(start, times, angle),
        _slope(times, angle, start, options.velocity_window),
    ], dtype=np.float64)


def _held_values(times, values, query, *, before=0.0):
    """Causal zero-order hold, allowing one floating-point ULP at a knot."""
    indices = np.searchsorted(times, np.nextafter(query, np.inf), side="right") - 1
    return np.where(indices < 0, before, values[np.maximum(indices, 0)])


def _error_metrics(prefix, residual, unit):
    if residual is None:
        return {f"{prefix}_{name}_{unit}": None for name in
                ("rmse", "mae", "max_abs_error", "bias")}
    return {
        f"{prefix}_rmse_{unit}": float(np.sqrt(np.mean(residual * residual))),
        f"{prefix}_mae_{unit}": float(np.mean(np.abs(residual))),
        f"{prefix}_max_abs_error_{unit}": float(np.max(np.abs(residual))),
        f"{prefix}_bias_{unit}": float(np.mean(residual)),
    }


def _readonly(value):
    if value is None:
        return None
    result = np.ascontiguousarray(value).copy()
    result.setflags(write=False)
    return result


def compare_recording(recording, config: SimulatorConfig, options: FitOptions | None = None,
                      *, cancelled: Callable[[], bool] | None = None,
                      progress: Callable[[float], None] | None = None) -> FitResult:
    """Simulate a confirmed mapping with fixed-rate, zero-order-held input.

    ``progress`` receives a completed fraction in [0, 1]. ``cancelled`` is checked
    before allocation and at least once per 64 control samples. Cancellation
    raises ``ComparisonCancelled`` instead of returning a partial apparent fit.
    The caller owns the explicit mapping confirmation; this pure engine never
    reads or accepts an import preference automatically.
    """
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig")
    options = FitOptions() if options is None else options
    if not isinstance(options, FitOptions):
        raise TypeError("options must be FitOptions")
    if cancelled is not None and cancelled():
        raise ComparisonCancelled("Comparison cancelled")
    times, voltage, position, angle = _recording_arrays(recording, config)
    start = options.start_time
    requested_end = float(times[-1]) if options.end_time is None else options.end_time
    if start < times[0] or requested_end > times[-1] or requested_end <= start:
        raise ValueError("Choose a nonempty comparison window entirely inside the recording")
    duration = requested_end - start
    ticks = int(math.floor(duration / config.control_dt + 1e-10))
    if ticks < 1:
        raise ValueError(
            f"The comparison window ({duration:.3g} s) is shorter than one simulator control sample "
            f"({config.control_dt:g} s). Check the recording's time signal, or 'Sample period if no "
            f"time' on the Data tab (the recording spans {float(times[-1] - times[0]):.3g} s).")
    if ticks > options.max_steps:
        raise ValueError(f"The window requires {ticks:,} simulation steps, above the limit of "
                         f"{options.max_steps:,}; choose a shorter window")
    grid = start + np.arange(ticks + 1, dtype=np.float64) * config.control_dt
    # Floating-point multiplication can put an exact final tick just outside
    # the data by one ULP; clipping that endpoint does not add a physics step.
    if grid[-1] > requested_end:
        grid[-1] = requested_end
    issued = _held_values(times, voltage, grid)
    clipped_issued = np.clip(issued, -config.input_voltage_limit, config.input_voltage_limit)
    measured_x = None if position is None else np.interp(grid, times, position)
    measured_phi = None if angle is None else np.interp(grid, times, angle)
    initial = np.array([
        0.0 if measured_x is None else measured_x[0],
        _slope(times, position, start, options.velocity_window),
        math.pi if measured_phi is None else measured_phi[0],
        _slope(times, angle, start, options.velocity_window),
    ], dtype=np.float64)
    sources = ["default zero" if position is None else "measured/interpolated",
               "default zero" if position is None else "local linear estimate",
               "default hanging down" if angle is None else "measured/interpolated",
               "default zero" if angle is None else "local linear estimate"]
    for index, name in enumerate(("initial_x", "initial_velocity", "initial_phi", "initial_omega")):
        override = getattr(options, name)
        if override is not None:
            initial[index] = override
            sources[index] = "manual override"
    if abs(initial[0]) >= config.position_limit:
        raise ValueError("Initial cart position is outside or on the configured physical rail; "
                         "check position units, offset, initial state and position_limit")

    warnings = list(getattr(recording, "warnings", ()))
    if position is None:
        warnings.append("Cart position is not mapped: the hidden initial position/velocity "
                        "use the displayed defaults or manual overrides, and no position error is computed.")
    if angle is None:
        warnings.append("Pendulum angle is not mapped: the hidden initial angle/velocity "
                        "use the displayed defaults or manual overrides, and no angle error is computed.")
    if position is not None and np.any(np.abs(measured_x) > config.position_limit):
        warnings.append("Some measured cart positions exceed the configured physical rails; "
                        "check the mapping and position limit.")
    differences = np.diff(times)
    median_dt = float(np.median(differences))
    jitter = float(np.sqrt(np.mean((differences - median_dt) ** 2)))
    resampled = (not np.allclose(differences, config.control_dt, rtol=1e-6, atol=1e-12)
                 or not np.any(np.isclose(times, start, rtol=0, atol=1e-12)))
    if resampled:
        warnings.append(f"Recorded sampling has median period {median_dt:.9g} s; the simulator "
                        f"keeps {config.control_dt:.9g} s. Commands use zero-order hold; "
                        "measured poses are interpolated for comparison.")
    if grid[-1] < requested_end - max(1e-12, config.control_dt * 1e-9):
        warnings.append("The requested window ends between simulator control ticks; comparison "
                        "stops at the last complete tick inside that window.")

    simulator = CartPoleSimulator(config, seed=options.seed)
    simulator.reset(seed=options.seed, initial_state=initial)
    delay = simulator.input_delay_samples
    history_times = start + np.arange(-delay, 0, dtype=np.float64) * config.control_dt
    missing_history = 0
    if options.delay_history == "recorded":
        history = _held_values(times, voltage, history_times)
        missing_history = int(np.count_nonzero(history_times < times[0]))
        if missing_history:
            warnings.append(f"{missing_history} delayed command sample(s) precede the recording; "
                            "those unknown prior commands are initialized to zero.")
    elif options.delay_history == "first_input":
        history = np.full(delay, issued[0], dtype=np.float64)
        if delay:
            warnings.append("The delay queue assumes the first window input was already held "
                            "before the window; this is a selected initial-history assumption.")
    else:
        history = np.zeros(delay, dtype=np.float64)
        if delay:
            warnings.append("The delay queue is explicitly initialized to zero at the selected window start.")
    history = np.clip(history, -config.input_voltage_limit, config.input_voltage_limit)
    # This is offline actuator initialization, not an extra policy observation.
    # Each queue value is a bounded force, as expected by CartPoleSimulator.step.
    simulator._command_queue = deque((history * config.force_per_volt).tolist())
    states = np.empty((ticks + 1, 4), dtype=np.float64)
    sensor = np.empty((ticks + 1, 2), dtype=np.float64)
    applied = np.empty(ticks + 1, dtype=np.float64)
    states[0] = simulator._state
    sensor[0] = simulator.measure()
    completed = 0
    if progress is not None:
        progress(0.0)
    for index in range(ticks):
        if index % 64 == 0:
            if cancelled is not None and cancelled():
                raise ComparisonCancelled("Comparison cancelled")
            if progress is not None:
                progress(index / ticks)
        try:
            measurement = simulator.step_voltage(float(issued[index]))
        except (ArithmeticError, FloatingPointError, ValueError) as error:
            raise ValueError(f"Simulation failed at t={grid[index]:.9g} s: {error}") from error
        applied[index] = simulator.last_applied_force / config.force_per_volt
        states[index + 1] = simulator._state
        sensor[index + 1] = measurement
        completed = index + 1
        if simulator.rail_hit:
            break
    if cancelled is not None and cancelled():
        raise ComparisonCancelled("Comparison cancelled")
    count = completed + 1
    grid, issued, states, sensor = grid[:count], issued[:count], states[:count], sensor[:count]
    # The last command/actuator values describe the interval beginning at the
    # last plotted sample; no additional state transition is invented for it.
    applied[completed] = (simulator._command_queue[0] / config.force_per_volt
                          if delay else clipped_issued[completed])
    applied = applied[:count]
    measured_x = None if measured_x is None else measured_x[:count]
    measured_phi = None if measured_phi is None else measured_phi[:count]
    if options.comparison_output == "sensor":
        simulated_x = sensor[:, 0]
        simulated_phi = np.unwrap(sensor[:, 1])
        simulated_phi += 2.0 * math.pi * round((initial[2] - simulated_phi[0]) / (2.0 * math.pi))
    else:
        simulated_x, simulated_phi = states[:, 0], states[:, 2]
    error_x = None if measured_x is None else measured_x - simulated_x
    error_phi = (None if measured_phi is None else
                 (measured_phi - simulated_phi + math.pi) % (2.0 * math.pi) - math.pi)
    actual_duration = float(grid[-1] - grid[0])
    clipped = int(np.count_nonzero(np.abs(issued[:-1]) > config.input_voltage_limit))
    if clipped:
        warnings.append(f"{clipped} issued command sample(s) exceed the model voltage limit "
                        f"(+/-{config.input_voltage_limit:.9g} V) and are saturated by the simulator.")
    if simulator.rail_hit:
        warnings.append(f"Simulation reached a physical rail at control sample t={grid[-1]:.9g} s; "
                        "traces and errors stop there. No post-contact continuation is included.")
    if options.comparison_output == "state" and (config.x_noise_std or config.angle_noise_std):
        warnings.append("Physical-state comparison is selected: configured sensor noise does not "
                        "enter the compared output. Select sensor output to include noise and quantization.")
    metrics = {
        **_error_metrics("position", error_x, "m"),
        **_error_metrics("angle", error_phi, "rad"),
        **_error_metrics("angle", None if error_phi is None else np.rad2deg(error_phi), "deg"),
        "samples_compared": count, "simulated_steps": completed,
        "duration_s": actual_duration, "requested_duration_s": duration,
        "coverage_fraction": min(1.0, actual_duration / duration),
        "input_clipped_samples": clipped, "rail_hit": bool(simulator.rail_hit),
        "rail_hit_time_s": float(grid[-1]) if simulator.rail_hit else None,
    }
    mapping = getattr(recording, "mapping", {})
    if hasattr(mapping, "to_dict"):
        mapping = mapping.to_dict()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(getattr(recording, "source_path", "")),
        "source_metadata": _json_value(getattr(recording, "metadata", {})),
        "mapping": _json_value(mapping), "simulator": config.to_dict(),
        "options": options.to_dict(), "initial_state": initial.tolist(),
        "initial_state_sources": sources,
        "window": {"requested_start_time": start, "requested_end_time": requested_end,
                   "actual_start_time": float(grid[0]), "actual_end_time": float(grid[-1])},
        "sampling": {"recorded_median_dt": median_dt, "recorded_min_dt": float(differences.min()),
                     "recorded_max_dt": float(differences.max()), "jitter_rms": jitter,
                     "model_dt": config.control_dt, "resampled": bool(resampled)},
        "actual_input_delay_samples": delay, "delay_history_used": options.delay_history,
        "delay_history_times": history_times.tolist(), "delay_history_voltage": history.tolist(),
        "missing_history_samples": missing_history, "comparison_output": options.comparison_output,
        "angles": "unwrapped radians for plots; shortest circular difference for errors",
        "input_hold": "sample u[k] acts over [t[k], t[k+1]) after the configured delay",
        "last_input_sample": "Shown at the last plotted time; no following transition is simulated",
        "rail_contact_time_resolution_s": config.control_dt,
    }
    if progress is not None:
        progress(1.0)
    return FitResult(*map(_readonly, (grid, measured_x, measured_phi, simulated_x,
        simulated_phi, issued, applied, error_x, error_phi, states)),
        metrics=metrics, metadata=metadata, warnings=tuple(dict.fromkeys(warnings)))


def export_comparison(result: FitResult, path: str | Path) -> dict[str, str]:
    """Export aligned CSV, complete comparison report and reusable plant JSON.

    ``path`` is a chosen CSV filename (or a filename stem). Existing exports at
    those exact names are replaced atomically only after all files have been
    serialized. Source recordings are never modified.
    """
    if not isinstance(result, FitResult):
        raise TypeError("result must be a FitResult")
    destination = Path(path).expanduser().resolve()
    if destination.suffix.lower() != ".csv":
        destination = destination.with_suffix(".csv")
    report_path = destination.with_suffix(".json")
    config_path = destination.with_name(destination.stem + ".simulator.json")
    source = result.metadata.get("source_path")
    if source and any(candidate == Path(source).expanduser().resolve()
                      for candidate in (destination, report_path, config_path)):
        raise ValueError("Comparison exports cannot replace the source recording")
    columns = {
        "time_s": result.time, "input_voltage_V": result.input_voltage,
        "applied_voltage_V": result.applied_voltage,
        "simulated_x_m": result.simulated_position, "simulated_phi_rad": result.simulated_angle,
        "simulated_phi_deg": np.rad2deg(result.simulated_angle),
        "simulated_xdot_m_s": result.states[:, 1], "simulated_omega_rad_s": result.states[:, 3],
    }
    if result.measured_position is not None:
        columns.update(measured_x_m=result.measured_position, position_residual_m=result.position_residual)
    if result.measured_angle is not None:
        columns.update(measured_phi_rad=result.measured_angle, measured_phi_deg=np.rad2deg(result.measured_angle),
                       angle_residual_rad=result.angle_residual,
                       angle_residual_deg=np.rad2deg(result.angle_residual))
    destination.parent.mkdir(parents=True, exist_ok=True)
    targets = (destination, report_path, config_path)
    temporaries = [target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp") for target in targets]
    try:
        with temporaries[0].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values()))
            handle.flush()
            os.fsync(handle.fileno())
        for temporary, value in ((temporaries[1], result.report()),
                                 (temporaries[2], result.metadata["simulator"])):
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        for temporary, target in zip(temporaries, targets):
            os.replace(temporary, target)
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
    return {"csv": str(destination), "report": str(report_path), "simulator": str(config_path)}


__all__ = ["FitOptions", "FitResult", "ComparisonCancelled", "compare_recording",
           "estimate_initial_state", "export_comparison"]
