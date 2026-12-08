"""The controlled synthetic benchmark of the manuscript (Section V-A, Tables I-II).

Regenerates the eight records (four identification, two validation, two test) from the
acceleration-controlled crane with the hidden damping law (3), so the identification code can be
checked against the published numbers before it is used on laboratory data.
"""
from __future__ import annotations

import math

import numpy as np

from .model import G, OracleLaw, Record

L_BENCH = 0.800
SIGMA_THETA = 0.002
DURATION = 24.0
DT = 0.01


def a1(t):
    return 0.55 * np.sin(0.72 * t) + 0.35 * np.sin(1.43 * t + 0.35) + 0.22 * np.sin(2.28 * t + 1.1)


def a2(t):
    return 0.36 * np.sin(1.05 * t + 0.2) + 0.25 * np.sin(2.55 * t) + 0.15 * np.sin(4.3 * t + 0.7)


def a3(t):
    return 0.50 * np.sin(0.91 * t + 0.1) + 0.30 * np.sin(1.82 * t + 0.5) + 0.18 * np.sin(4.1 * t)


def pulse(t):
    t = np.asarray(t, dtype=float)
    return np.where((t >= 0) & (t <= 4.0), 0.8 * np.sin(2 * np.pi * t / 4.0), 0.0)


def zero(t):
    return np.zeros_like(np.asarray(t, dtype=float))


# (name, split, kind, input, theta0 [deg]) as in Table II
EXPERIMENTS = [
    ("ID free decay 28", "id", "free_decay", zero, 28.0),
    ("ID multisine a1", "id", "multisine", a1, 12.0),
    ("ID free decay 3", "id", "free_decay", zero, 3.0),
    ("ID multisine a2", "id", "multisine", a2, -12.0),
    ("Validation transport pulse", "val", "pulse", pulse, 15.0),
    ("Validation free decay -23", "val", "free_decay", zero, -23.0),
    ("Test multisine a3", "test", "multisine", a3, -8.0),
    ("Test free decay 30", "test", "free_decay", zero, 30.0),
]


def reference_trajectory(acc, theta0, *, l=L_BENCH, law=None, duration=DURATION, dt=DT, substeps=10):
    """Noise-free reference angle and angular velocity, RK4 with ``substeps`` per sample."""
    law = law or OracleLaw()
    n = int(round(duration / dt)) + 1
    h = dt / substeps
    th, om = math.radians(theta0), 0.0
    theta = np.empty(n)
    omega = np.empty(n)
    theta[0], omega[0] = th, om

    # The records carry acceleration samples; between samples the input is linear (as in evaluation).
    t_grid = np.arange(n) * dt
    a_grid = acc(t_grid)

    def d(w):
        return law.bv * w + law.bq * abs(w) * w + law.bc * math.tanh(w / law.eps)

    def f(t_, th_, om_):
        a = float(np.interp(t_, t_grid, a_grid))
        return -(G / l) * math.sin(th_) - d(om_) - (a / l) * math.cos(th_)

    t = 0.0
    for k in range(1, n):
        for _ in range(substeps):
            k1t, k1o = om, f(t, th, om)
            k2t, k2o = om + 0.5 * h * k1o, f(t + 0.5 * h, th + 0.5 * h * k1t, om + 0.5 * h * k1o)
            k3t, k3o = om + 0.5 * h * k2o, f(t + 0.5 * h, th + 0.5 * h * k2t, om + 0.5 * h * k2o)
            k4t, k4o = om + h * k3o, f(t + h, th + h * k3t, om + h * k3o)
            th += h / 6.0 * (k1t + 2 * k2t + 2 * k3t + k4t)
            om += h / 6.0 * (k1o + 2 * k2o + 2 * k3o + k4o)
            t += h
        theta[k], omega[k] = th, om
    return theta, omega


def make_records(seed: int = 0, sigma: float = SIGMA_THETA) -> list[Record]:
    """The eight benchmark records with zero-mean Gaussian angle noise (eq. (27))."""
    rng = np.random.default_rng(seed)
    records = []
    for name, split, kind, acc, theta0 in EXPERIMENTS:
        theta, omega = reference_trajectory(acc, theta0)
        t = np.arange(theta.size) * DT
        y = theta + rng.normal(0.0, sigma, theta.size)
        a = acc(t)
        # trolley starts at rest at s = 0 (Section V-A); position by trapezoidal double integration
        v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * DT)])
        s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * DT)])
        records.append(Record(name=name, split=split, dt=DT, a=a, y=y, theta0=math.radians(theta0), omega0=0.0,
                              kind=kind, group=name, y_true=theta, omega_true=omega, s=s))
    return records


__all__ = ["EXPERIMENTS", "L_BENCH", "SIGMA_THETA", "a1", "a2", "a3", "make_records", "pulse", "reference_trajectory"]
