"""Pure detection helpers used by the experiment runner (and re-usable offline).

All angles are in radians unless a name says ``_deg``.
"""
from __future__ import annotations

import math

import numpy as np

DEG = 180.0 / math.pi


def at_rest(theta: np.ndarray, dt: float, *, p2p_deg: float = 0.6, rate_deg_s: float = 2.0) -> bool:
    """True when the window shows no swing: small peak-to-peak and small mean |rate|."""
    if theta.size < 3:
        return False
    th = np.asarray(theta) * DEG
    rate = np.abs(np.diff(th)) / dt
    return bool(th.max() - th.min() <= p2p_deg and np.median(rate) <= rate_deg_s)


def steady_near(theta: np.ndarray, dt: float, target: float, tol_deg: float, rate_deg_s: float = 6.0) -> bool:
    """Operator holds the pole within ``tol_deg`` of ``target`` without moving it fast."""
    if theta.size < 3:
        return False
    th = np.asarray(theta)
    if np.max(np.abs(th - target)) * DEG > tol_deg:
        return False
    return bool(np.mean(np.abs(np.diff(th))) / dt * DEG <= rate_deg_s)


def detect_release(theta: np.ndarray, theta_hold: float, *, threshold_deg: float = 0.4, consecutive: int = 3) -> int | None:
    """First index after which the angle has moved toward zero by more than the threshold for
    ``consecutive`` samples (gravity pulls a released pole back toward the hanging position)."""
    th = np.asarray(theta)
    if th.size < consecutive:
        return None
    toward = -math.copysign(1.0, theta_hold) if abs(theta_hold) > 1e-6 else 0.0
    dev = (th - theta_hold) * (toward if toward else 1.0)
    if not toward:
        dev = np.abs(th - theta_hold)
    thr = threshold_deg / DEG
    above = dev > thr
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run >= consecutive:
            return i - consecutive + 1
    return None


def refine_release(t: np.ndarray, theta: np.ndarray, k_detect: int, theta_hold: float, *,
                   back_s: float = 0.35, fwd_s: float = 0.06) -> tuple[int, float]:
    """Release instant from a fit dev(t) = c (t - t_r)^2 for t > t_r (constant acceleration start).

    Returns (index of the last sample at or before t_r, t_r)."""
    t = np.asarray(t, dtype=float)
    th = np.asarray(theta, dtype=float)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.01
    lo = max(0, k_detect - int(back_s / dt))
    hi = min(th.size, k_detect + int(fwd_s / dt) + 1)
    if hi - lo < 5:
        return k_detect, float(t[min(k_detect, t.size - 1)])
    tt, yy = t[lo:hi], th[lo:hi]
    sign = -math.copysign(1.0, theta_hold) if abs(theta_hold) > 1e-6 else 1.0
    base = float(np.median(th[max(0, lo - int(0.3 / dt)):lo + 3])) if lo > 0 else float(yy[0])
    dev = (yy - base) * sign
    best = (math.inf, float(tt[0]))
    for tr in np.arange(tt[0], tt[-1] - 2 * dt, dt / 10.0):
        q = np.clip(tt - tr, 0.0, None) ** 2
        qq = float(q @ q)
        if qq <= 0:
            continue
        c = max(0.0, float(q @ dev) / qq)
        sse = float(np.sum((dev - c * q) ** 2))
        if sse < best[0]:
            best = (sse, float(tr))
    t_r = best[1]
    k = int(np.searchsorted(t, t_r, side="right") - 1)
    return max(0, k), t_r


def swing_amplitude_deg(theta: np.ndarray) -> float:
    th = np.asarray(theta)
    if th.size == 0:
        return math.inf
    return float((th.max() - th.min()) / 2.0 * DEG)


__all__ = ["at_rest", "detect_release", "refine_release", "steady_near", "swing_amplitude_deg"]
