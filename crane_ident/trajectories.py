"""Reference trajectories for the trolley servo (position, velocity, acceleration on the tick grid).

The manuscript's excitations are defined as accelerations. Integrated twice from rest they drift
and need more than a metre of rail, so on the laboratory rig they are realised as *position*
references whose second derivative is the manuscript's multisine inside a C2 window:

    s_r(t) = w(t) * sum_i -(A_i / w_i^2) sin(w_i t + phi_i),      a_r = s_r''

so the cart starts and ends at rest at the same place. Amplitudes keep the manuscript's ratios
and are scaled to fit the rail, the speed and acceleration limits and a predicted swing limit.
The *actual* acceleration (from the encoder) is what the identification uses.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Manuscript multisines (28)-(30): (amplitude m/s^2, angular frequency rad/s, phase rad)
PAPER_MULTISINES = {
    "a1": [(0.55, 0.72, 0.0), (0.35, 1.43, 0.35), (0.22, 2.28, 1.1)],
    "a2": [(0.36, 1.05, 0.2), (0.25, 2.55, 0.0), (0.15, 4.3, 0.7)],
    "a3": [(0.50, 0.91, 0.1), (0.30, 1.82, 0.5), (0.18, 4.1, 0.0)],
}


def _window(t: np.ndarray, T: float, ramp: float):
    """C2 window (quintic smoothstep up/down) and its first two derivatives."""
    w = np.ones_like(t)
    dw = np.zeros_like(t)
    ddw = np.zeros_like(t)
    if ramp <= 0:
        return w, dw, ddw
    for sign, x in ((1.0, t / ramp), (-1.0, (T - t) / ramp)):
        m = x < 1.0
        xm = np.clip(x[m], 0.0, 1.0)
        f = 10 * xm ** 3 - 15 * xm ** 4 + 6 * xm ** 5
        f1 = (30 * xm ** 2 - 60 * xm ** 3 + 30 * xm ** 4) / ramp
        f2 = (60 * xm - 180 * xm ** 2 + 120 * xm ** 3) / ramp ** 2
        # combine multiplicatively (up and down ramps never overlap when T >= 2 ramp)
        w0, dw0, ddw0 = w[m].copy(), dw[m].copy(), ddw[m].copy()
        w[m] = w0 * f
        dw[m] = dw0 * f + w0 * sign * f1
        ddw[m] = ddw0 * f + 2 * dw0 * sign * f1 + w0 * f2
    return w, dw, ddw


def multisine_position(components: Sequence[tuple[float, float, float]], duration: float, dt: float,
                       ramp: float = 3.0, scale: float = 1.0):
    """Position reference (relative to the start point) whose acceleration is the windowed multisine."""
    t = np.arange(int(round(duration / dt)) + 1) * dt
    p = np.zeros_like(t)
    dp = np.zeros_like(t)
    ddp = np.zeros_like(t)
    for A, w_, ph in components:
        A = A * scale
        p += -(A / w_ ** 2) * np.sin(w_ * t + ph)
        dp += -(A / w_) * np.cos(w_ * t + ph)
        ddp += A * np.sin(w_ * t + ph)
    w, dw, ddw = _window(t, duration, ramp)
    s = w * p
    v = dw * p + w * dp
    a = ddw * p + 2 * dw * dp + w * ddp
    return t, s, v, a


def pulse_position(distance: float, period: float, dt: float, tail: float = 0.0):
    """Manuscript transport pulse a = A sin(2 pi t / T) on [0, T] (A = 2 pi D / T^2), then rest."""
    A = 2 * math.pi * distance / period ** 2
    t = np.arange(int(round((period + tail) / dt)) + 1) * dt
    tt = np.minimum(t, period)
    a = np.where(t <= period, A * np.sin(2 * math.pi * tt / period), 0.0)
    v = np.where(t <= period, A * period / (2 * math.pi) * (1 - np.cos(2 * math.pi * tt / period)), 0.0)
    s = A * period / (2 * math.pi) * (tt - period / (2 * math.pi) * np.sin(2 * math.pi * tt / period))
    return t, s, v, a, A


def smooth_move(s0: float, s1: float, vmax: float, amax: float, dt: float):
    """Point-to-point move with raised-cosine acceleration phases (peak acceleration amax)."""
    D = s1 - s0
    dist = abs(D)
    if dist < 1e-9:
        t = np.zeros(1)
        return t, np.array([s1]), np.zeros(1), np.zeros(1)
    # accelerate with v = vp (1 - cos(pi t / Ta)) / 2, peak acceleration = pi vp / (2 Ta)
    vp = vmax
    Ta = math.pi * vp / (2 * amax)
    da = vp * Ta / 2                         # distance covered while accelerating
    if 2 * da > dist:                        # triangular profile
        vp = math.sqrt(dist * 2 * amax / math.pi)
        Ta = math.pi * vp / (2 * amax)
        da = vp * Ta / 2
    Tc = (dist - 2 * da) / vp
    T = 2 * Ta + Tc
    t = np.arange(int(math.ceil(T / dt)) + 1) * dt
    v = np.where(t < Ta, vp * (1 - np.cos(math.pi * t / Ta)) / 2,
                 np.where(t < Ta + Tc, vp, vp * (1 - np.cos(math.pi * np.clip(T - t, 0, None) / Ta)) / 2))
    a = np.where(t < Ta, vp * math.pi / (2 * Ta) * np.sin(math.pi * t / Ta),
                 np.where(t < Ta + Tc, 0.0, -vp * math.pi / (2 * Ta) * np.sin(math.pi * np.clip(T - t, 0, None) / Ta)))
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    s *= dist / max(s[-1], 1e-12)
    sign = 1.0 if D > 0 else -1.0
    return t, s0 + sign * s, sign * v, sign * a


def position_sine(amplitude: float, frequency_hz: float, cycles: float, dt: float, ramp: float = 1.0):
    """Small-amplitude position sine (presliding / reversal friction), C2 windowed."""
    duration = cycles / frequency_hz
    t = np.arange(int(round(duration / dt)) + 1) * dt
    w_ = 2 * math.pi * frequency_hz
    p, dp, ddp = amplitude * np.sin(w_ * t), amplitude * w_ * np.cos(w_ * t), -amplitude * w_ ** 2 * np.sin(w_ * t)
    w, dw, ddw = _window(t, duration, ramp)
    return t, w * p, dw * p + w * dp, ddw * p + 2 * dw * dp + w * ddp


def predict_swing(a: np.ndarray, dt: float, theta0_deg: float, l: float, d: float = 0.05) -> np.ndarray:
    """Swing angle [deg] predicted by the nonlinear model with constant damping d (planning only)."""
    from .model import Batch, ConstantLaw, Plant, Record, simulate
    rec = Record("plan", "plan", dt, np.asarray(a, dtype=float), np.zeros(len(a)), math.radians(theta0_deg))
    law = ConstantLaw()
    th = simulate(law, law.init_params(d)[None], Batch([rec]), Plant(l=l))
    return np.degrees(th[0, 0])


def fit_multisine(components, duration: float, dt: float, ramp: float, *, travel: float, vmax: float, amax: float,
                  swing_limit_deg: float, theta0_deg: float, l: float, d_guess: float = 0.05,
                  level: float = 1.0) -> dict:
    """Largest scale (times ``level``) that respects travel (half-range from the start), speed,
    acceleration and predicted swing limits. Returns the scaled reference and diagnostics."""
    _, s, v, a = multisine_position(components, duration, dt, ramp, 1.0)
    limits = {"travel": travel / max(np.max(np.abs(s)), 1e-9),
              "speed": vmax / max(np.max(np.abs(v)), 1e-9),
              "accel": amax / max(np.max(np.abs(a)), 1e-9)}
    scale = min(limits.values()) * level
    for _ in range(30):                      # shrink until the predicted swing is admissible
        _, s, v, a = multisine_position(components, duration, dt, ramp, scale)
        swing = predict_swing(a, dt, theta0_deg, l, d_guess)
        peak = float(np.max(np.abs(swing)))
        if peak <= swing_limit_deg:
            break
        scale *= 0.85 * swing_limit_deg / peak if peak > 0 else 0.85
    t = np.arange(len(s)) * dt
    return {"t": t, "s": s, "v": v, "a": a, "scale": float(scale), "limits": limits,
            "peak_swing_deg": peak, "peak_s": float(np.max(np.abs(s))), "peak_v": float(np.max(np.abs(v))),
            "peak_a": float(np.max(np.abs(a)))}


__all__ = ["PAPER_MULTISINES", "fit_multisine", "multisine_position", "position_sine", "predict_swing",
           "pulse_position", "smooth_move"]
