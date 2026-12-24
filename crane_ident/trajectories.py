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


# ----------------------------------------------------------------------------------------------
# Resonant pumping: from rest to an approximate swing amplitude, then a free decay
# ----------------------------------------------------------------------------------------------
G = 9.81
# planning guess of the swing damping d = viscous w + coulomb tanh(w / eps) [1/s, rad/s^2, rad/s]; the runner scales
# it after every pump experiment so that the plan reproduces the amplitude actually reached
PUMP_DAMPING = {"viscous": 0.05, "coulomb": 0.3, "eps": 0.1}
PUMP_SCALE_RANGE = (1e-3, 1e3)            # limits of the adapted damping scale


def pump_position(amplitude: float, frequency_hz: float, cycles: float, dt: float, ramp_cycles: float = 1.0):
    """Cart oscillation at the pendulum frequency, s = amplitude w(t) sin(2 pi f t) over ``cycles`` periods with C2
    ramps of ``ramp_cycles`` periods up and down; it starts and ends at rest at its start position."""
    ramp_cycles = min(float(ramp_cycles), 0.5 * float(cycles))
    return position_sine(amplitude, frequency_hz, cycles, dt, ramp=ramp_cycles / frequency_hz)


def predict_swing_damped(a: np.ndarray, dt: float, l: float, damping: dict, scale: float = 1.0,
                         tail_s: float = 0.0) -> np.ndarray:
    """Swing angle [deg] from rest, driven by ``a`` and then ``tail_s`` seconds at rest, with the planning damping
    ``scale`` x (viscous w + coulomb tanh(w / eps)) (nonlinear swing equation)."""
    from .model import Batch, ParametricLaw, Plant, Record, simulate
    a = np.concatenate([np.asarray(a, dtype=float), np.zeros(int(round(tail_s / dt)))])
    law = ParametricLaw()
    eps = min(max(float(damping.get("eps", 0.1)), law.eps_min * 1.05), law.eps_max * 0.95)
    p = law.init_params(bv=max(scale * float(damping.get("viscous", 0.0)), 1e-9), bq=1e-9,
                        bc=max(scale * float(damping.get("coulomb", 0.0)), 1e-9), eps=eps)
    rec = Record("plan", "plan", dt, a, np.zeros(len(a)), 0.0)
    return np.degrees(simulate(law, p[None], Batch([rec]), Plant(l=l))[0, 0])


def pump_peak(a: np.ndarray, dt: float, l: float, damping: dict, scale: float = 1.0) -> float:
    """Largest predicted |angle| [deg] while pumping and over one period after it."""
    period = 2 * math.pi * math.sqrt(l / G)
    return float(np.max(np.abs(predict_swing_damped(a, dt, l, damping, scale, tail_s=period))))


def plan_pump(target_deg: float, *, l: float, dt: float, travel: float, vmax: float, amax: float,
              cycles: float = 5.0, ramp_cycles: float = 1.0, damping: dict | None = None, scale: float = 1.0,
              frequency_hz: float | None = None) -> dict:
    """Cart amplitude of a resonant pump (``pump_position``) whose predicted swing peaks at ``target_deg``, within
    the travel (half-range from the start), speed and acceleration limits. ``reachable`` is False when the limits
    cap the amplitude below the target (the pump then runs at the largest admissible amplitude)."""
    damping = {**PUMP_DAMPING, **(damping or {})}
    f = float(frequency_hz) if frequency_hz else math.sqrt(G / l) / (2 * math.pi)
    t, s1, v1, a1 = pump_position(1.0, f, cycles, dt, ramp_cycles)
    limits = {"travel": travel / max(np.max(np.abs(s1)), 1e-12), "speed": vmax / max(np.max(np.abs(v1)), 1e-12),
              "accel": amax / max(np.max(np.abs(a1)), 1e-12)}
    hi = min(limits.values())
    target = abs(float(target_deg))
    peak_hi = pump_peak(hi * a1, dt, l, damping, scale)
    if peak_hi <= target:
        amp, peak = hi, peak_hi
    else:                                   # the peak grows with the amplitude: bisection
        lo, amp, peak = 0.0, hi, peak_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            pk = pump_peak(mid * a1, dt, l, damping, scale)
            if pk > target:
                hi, amp, peak = mid, mid, pk
            else:
                lo = mid
            if hi - lo < 2e-3 * hi:
                break
    return {"t": t, "s": amp * s1, "v": amp * v1, "a": amp * a1, "amplitude": float(amp), "frequency_hz": f,
            "l": float(l), "cycles": float(cycles), "ramp_cycles": float(ramp_cycles), "target_deg": target,
            "predicted_peak_deg": float(peak), "reachable": bool(peak >= 0.98 * target), "damping": damping,
            "damping_scale": float(scale), "limits": limits, "peak_s": float(amp * np.max(np.abs(s1))),
            "peak_v": float(amp * np.max(np.abs(v1))), "peak_a": float(amp * np.max(np.abs(a1)))}


def fit_pump_damping_scale(a: np.ndarray, dt: float, l: float, damping: dict, achieved_deg: float,
                           scale: float = 1.0, span: float = 50.0) -> float:
    """Damping scale with which the planning model reproduces the swing peak ``achieved_deg`` actually reached by
    the pump ``a`` (bisection in log scale within ``scale``/``span`` .. ``scale`` x ``span`` and ``PUMP_SCALE_RANGE``;
    the bound if the peak lies outside, e.g. a peak above the undamped prediction gives the lower bound)."""
    damping = {**PUMP_DAMPING, **(damping or {})}
    lo = max(math.log(scale / span), math.log(PUMP_SCALE_RANGE[0]))
    hi = min(math.log(scale * span), math.log(PUMP_SCALE_RANGE[1]))
    if pump_peak(a, dt, l, damping, math.exp(lo)) <= achieved_deg:
        return math.exp(lo)
    if pump_peak(a, dt, l, damping, math.exp(hi)) >= achieved_deg:
        return math.exp(hi)
    for _ in range(30):                     # more damping, lower peak
        mid = 0.5 * (lo + hi)
        if pump_peak(a, dt, l, damping, math.exp(mid)) > achieved_deg:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.01:
            break
    return math.exp(0.5 * (lo + hi))


def swing_period(t: np.ndarray, theta: np.ndarray, min_amp: float) -> float | None:
    """Mean swing period [s] from the zero crossings of ``theta`` while its amplitude exceeds ``min_amp`` (None
    with fewer than three crossings)."""
    theta = np.asarray(theta, dtype=float)
    if not len(theta):
        return None
    big = np.flatnonzero(np.abs(theta) > min_amp)
    if not len(big):
        return None
    th, tt = theta[:big[-1] + 1], np.asarray(t, dtype=float)[:big[-1] + 1]
    zc = np.flatnonzero(np.signbit(th[:-1]) != np.signbit(th[1:]))
    if len(zc) < 3:
        return None
    tz = tt[zc] - th[zc] * (tt[zc + 1] - tt[zc]) / (th[zc + 1] - th[zc])     # linear interpolation
    return float(2.0 * np.mean(np.diff(tz)))


__all__ = ["G", "PAPER_MULTISINES", "PUMP_DAMPING", "PUMP_SCALE_RANGE", "fit_multisine", "fit_pump_damping_scale", "multisine_position",
           "plan_pump", "position_sine", "predict_swing", "predict_swing_damped", "pulse_position", "pump_peak",
           "pump_position", "smooth_move", "swing_period"]
