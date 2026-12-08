"""Speed-dependent edge barrier.

The cart must be able to stop before it gets closer than ``barrier_clearance`` to an end stop. Moving
toward an end stop at speed v it needs

    b(v) = clearance + v * latency + v^2 / (2 * decel)

(latency: velocity filter + actuator delay + one control period; decel: a deceleration the drive can
always deliver, below limits.max_accel). The rig brakes at ``decel`` as soon as the distance to the
end stop ahead is below b(v), then faults (campaign paused). Closer than ``barrier_hard`` to either
end stop the output goes to 0 V at once. Excitations are planned so that the reference itself never
enters the barrier, i.e. a correctly tracked experiment never trips it.

With the defaults (0.03 m, 0.06 s, 2 m/s^2): b = 3 cm at rest, 5 cm at 0.2 m/s, 10 cm at 0.4 m/s,
14 cm at 0.55 m/s, 24 cm at 0.8 m/s.
"""
from __future__ import annotations

import numpy as np


def barrier_params(limits: dict) -> tuple[float, float, float, float]:
    return (float(limits.get("barrier_clearance", 0.03)), float(limits.get("barrier_latency_s", 0.06)),
            float(limits.get("barrier_decel", 2.0)), float(limits.get("barrier_hard", 0.01)))


def barrier_distance(v_toward, limits: dict):
    """Distance from the end stop at which braking must start; v_toward >= 0 is the speed toward it."""
    c, td, a, _ = barrier_params(limits)
    v = np.maximum(np.asarray(v_toward, dtype=float), 0.0)
    return c + v * td + v * v / (2.0 * a)


def planning_margin(limits: dict) -> float:
    """Smallest distance from an end stop for any planned target (rail margin, never inside the barrier)."""
    c = barrier_params(limits)[0]
    return max(float(limits["rail_margin"]), c + 0.01)


def barrier_excess(s, v, L: float, limits: dict) -> float:
    """Largest intrusion (m) of a trajectory (s, v) into the barrier; <= 0 means it never trips."""
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    left = barrier_distance(-v, limits) - s
    right = barrier_distance(v, limits) - (L - s)
    return float(max(left.max(initial=-np.inf), right.max(initial=-np.inf)))


def check(s: float, v: float, L: float, limits: dict) -> tuple[str | None, float, float]:
    """('hard' | 'barrier' | None, distance to the critical end stop, barrier distance there)."""
    _, _, _, hard = barrier_params(limits)
    d_left, d_right = s, L - s
    if min(d_left, d_right) < hard:
        return "hard", min(d_left, d_right), hard
    if v < 0:
        b = float(barrier_distance(-v, limits))
        if d_left < b:
            return "barrier", d_left, b
    elif v > 0:
        b = float(barrier_distance(v, limits))
        if d_right < b:
            return "barrier", d_right, b
    return None, min(d_left, d_right), 0.0


__all__ = ["barrier_distance", "barrier_excess", "barrier_params", "check", "planning_margin"]
