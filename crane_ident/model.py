"""Physically informed Takagi-Sugeno neuro-fuzzy swing models with unknown damping.

Implements Section II-IV of the manuscript (docs/PI_TS_unknown_damping_manuscript.pdf):

* swing equation  theta'' = -(g/l) sin(theta) - d(omega) - (a/l) cos(theta)            (2)
  with the exact gravity / coupling sectors rho_g = sin(theta)/theta, rho_c = cos(theta)  (5)
* damping laws d(omega):
    - ``ConstantLaw``     d = c * omega                     (local fitted-d baseline, K = 1)
    - ``ParametricLaw``   d = bv*w + bq*|w|*w + bc*tanh(w/eps) (conventional physical friction)
    - ``TriangularLaw``   d = rho_hat_K(|w|) * w, rho_hat_K = sum_j mu_j(|w|; xi) eta_j    (12)
                          (zero-order rules); with ``consequent="linear"`` first-order rules, the local
                          model of rule j a line through (xi_j, eta_j): eta_j + s_j (|w| - xi_j)
    - ``GaussianLaw``     the same with normalised Gaussian memberships (widths from the input range, or fitted)
    - ``OracleLaw``       the hidden benchmark law (3), synthetic data only
* recursive output-error simulation: RK4 with ``substeps`` steps per sample and linearly
  interpolated acceleration samples (Section V-B); memberships use the predicted state
* bounded parameterisations (20)-(21), objective (22)-(23), scaled damped Gauss-Newton
  (Levenberg-Marquardt) with central finite differences, objective-decreasing updates only

All simulations are vectorised over a batch of parameter vectors (shape ``(B, n)``) and all
records at once, so one call evaluates every finite-difference perturbation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

G = 9.81
DEG = 180.0 / math.pi


# ----------------------------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------------------------
@dataclass
class Record:
    """One experiment on a uniform time grid starting at the (known) initial state."""

    name: str
    split: str                      # "id", "val", "test" (or "cal" / "unused")
    dt: float
    a: np.ndarray                   # trolley acceleration [m/s^2], shape (N,)
    y: np.ndarray                   # measured swing angle [rad], shape (N,)
    theta0: float
    omega0: float = 0.0
    kind: str = ""                  # "free_decay", "multisine", "pulse", ...
    group: str = ""                 # experiment id without repetition (for repeat statistics)
    y_true: np.ndarray | None = None        # noise-free angle (synthetic only)
    omega_true: np.ndarray | None = None    # noise-free angular velocity (synthetic only)
    meta: dict[str, Any] = field(default_factory=dict)
    # trolley position and servo references, for display only (the models use ``a``)
    s: np.ndarray | None = None             # measured rail position [m]
    s_ref: np.ndarray | None = None         # reference position of the servo [m]
    a_ref: np.ndarray | None = None         # reference (commanded) acceleration [m/s^2]
    # filtered angle and angular speed on the record's samples (starting states of rollout windows); None: the
    # windows filter ``y`` themselves
    theta_f: np.ndarray | None = None
    omega_f: np.ndarray | None = None
    weight: float = 1.0                     # relative weight of the record in the objective (22)
    # display only (Results tab): filtered angular acceleration, filtered cart speed, motor voltage
    alpha_f: np.ndarray | None = None
    v: np.ndarray | None = None
    u: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.y.shape[0])

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) * self.dt


GEOMETRY_KEYS = ("cable_length_m", "load_mass_kg")


def record_geometry(record: Record) -> tuple[float, float]:
    """(cable length [m], load mass [kg]) of a record as measured (``meta``), NaN where not known."""
    out = []
    for k in GEOMETRY_KEYS:
        v = record.meta.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = math.nan
        out.append(v if math.isfinite(v) and v > 0 else math.nan)
    return out[0], out[1]


class Batch:
    """Records padded to a common length, with per-record weights of the objective (22)."""

    def __init__(self, records: Sequence[Record], substeps: int = 2):
        if not records:
            raise ValueError("No records")
        dts = {round(r.dt, 12) for r in records}
        if len(dts) != 1:
            raise ValueError(f"Records must share one sampling period, got {sorted(dts)}")
        self.records = list(records)
        self.dt = float(records[0].dt)
        self.substeps = int(substeps)
        self.E = len(records)
        self.N = max(r.n for r in records)
        self.lengths = np.array([r.n for r in records])
        E, N = self.E, self.N
        self.Y = np.zeros((E, N))
        self.A = np.zeros((E, N))
        self.mask = np.zeros((E, N), dtype=bool)
        for e, r in enumerate(records):
            self.Y[e, :r.n] = r.y
            self.A[e, :r.n] = r.a
            self.A[e, r.n:] = r.a[-1] if r.n else 0.0
            self.Y[e, r.n:] = r.y[-1] if r.n else 0.0
            self.mask[e, :r.n] = True
        self.theta0 = np.array([r.theta0 for r in records], dtype=float)
        self.omega0 = np.array([r.omega0 for r in records], dtype=float)
        # measured cable length [m] and load mass [kg] of every record (NaN where not known), for a plant with an
        # inertia function (``Plant.inertia_k``)
        geo = np.array([record_geometry(r) for r in records], dtype=float).reshape(E, 2)
        self.cable, self.mass = geo[:, 0], geo[:, 1]
        # Acceleration at the 2S+1 RK4 stage instants of every sample interval, shape (N-1, 2S+1, E).
        S = self.substeps
        frac = np.arange(2 * S + 1) / (2.0 * S)
        a0 = self.A[:, :-1].T[:, None, :]
        a1 = self.A[:, 1:].T[:, None, :]
        self.A_sub = a0 + frac[None, :, None] * (a1 - a0)
        # Residual weights so that sum(r^2) = sum_e w_e (1/N_e) sum_n ((yhat - y)/sigma)^2, w_e = weight_e / sum
        # (equal record weights: w_e = 1/E, eq. (22); rollout windows of one record share its weight)
        share = np.array([r.weight for r in records], dtype=float)
        share = share / share.sum()
        self.weight = self.mask * np.sqrt(share / np.maximum(self.lengths, 1))[:, None]
        self.flat_index = np.flatnonzero(self.mask.ravel())


# ----------------------------------------------------------------------------------------------
# Damping laws
# ----------------------------------------------------------------------------------------------
def _params(P):
    """Parameter rows (B, n) as given: a float array, or an ``autodiff.Dual`` / ``backprop.Var`` (np.asarray would
    drop their derivatives)."""
    return P if hasattr(P, "v") else np.asarray(P, dtype=float)


def _sigmoid(q):
    return 1.0 / (1.0 + np.exp(-np.clip(q, -60.0, 60.0)))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1.0 - p))


class Law:
    """Base class. ``evaluator(P)`` returns an object with ``d(omega)`` for a batch ``P`` (B, n)."""

    name = "law"
    n_params = 0

    def evaluator(self, P: np.ndarray):
        raise NotImplementedError

    def regularization(self, P: np.ndarray) -> np.ndarray:
        """Residual vector whose squared sum is the (unweighted) regulariser R, shape (B, m)."""
        return np.zeros((P.shape[0], 0))

    def rho(self, P: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Damping coefficient rho_d(z) = d(z)/z for z >= 0 (batch (B,) x grid)."""
        z = np.asarray(z, dtype=float)
        zz = np.where(z == 0.0, 1e-9, z)
        ev = self.evaluator(np.atleast_2d(P))
        return ev.d(np.broadcast_to(zz, (np.atleast_2d(P).shape[0],) + zz.shape)) / zz

    def describe(self, p: np.ndarray) -> dict[str, Any]:
        return {"params": [float(v) for v in np.ravel(p)]}


class ConstantLaw(Law):
    """d = c omega with c in [dmin, dmax] (eq. (20) with K = 1)."""

    name = "constant"
    n_params = 1

    def __init__(self, dmin=0.001, dmax=2.0):
        self.dmin, self.dmax = float(dmin), float(dmax)

    def value(self, P):
        return self.dmin + (self.dmax - self.dmin) * _sigmoid(_params(P)[:, 0])

    def evaluator(self, P):
        c = self.value(P)[:, None]

        class _E:
            @staticmethod
            def d(om):
                return c * om
        return _E()

    def init_params(self, c: float) -> np.ndarray:
        return np.array([_logit((c - self.dmin) / (self.dmax - self.dmin))])

    def describe(self, p):
        return {"d": float(self.value(np.atleast_2d(p))[0])}


class ParametricLaw(Law):
    """Conventional physical friction: d = bv w + bq |w| w + bc tanh(w / eps), all >= 0."""

    name = "parametric"
    n_params = 4

    def __init__(self, eps_min=0.005, eps_max=1.0):
        self.eps_min, self.eps_max = float(eps_min), float(eps_max)

    def values(self, P):
        P = _params(P)
        # log-coefficients capped (exp(8) ~ 3e3) so that wild trial steps of the fit cannot overflow
        E = np.exp(np.clip(P[:, :3], -40.0, 8.0))
        return (E[:, 0], E[:, 1], E[:, 2],
                self.eps_min + (self.eps_max - self.eps_min) * _sigmoid(P[:, 3]))

    def evaluator(self, P):
        bv, bq, bc, eps = (v[:, None] for v in self.values(P))
        inv = 1.0 / eps

        class _E:
            @staticmethod
            def d(om):
                return bv * om + bq * np.abs(om) * om + bc * np.tanh(om * inv)
        return _E()

    def init_params(self, bv=0.05, bq=1e-3, bc=1e-3, eps=0.1) -> np.ndarray:
        return np.array([math.log(bv), math.log(bq), math.log(bc),
                         _logit((eps - self.eps_min) / (self.eps_max - self.eps_min))])

    def describe(self, p):
        bv, bq, bc, eps = (float(v[0]) for v in self.values(np.atleast_2d(p)))
        return {"beta_v": bv, "beta_q": bq, "beta_c": bc, "epsilon": eps}


class OracleLaw(Law):
    """The hidden reference law (3) of the synthetic benchmark (no free parameters)."""

    name = "oracle"
    n_params = 0

    def __init__(self, bv=0.100, bq=0.040, bc=0.060, eps=0.080):
        self.bv, self.bq, self.bc, self.eps = bv, bq, bc, eps

    def evaluator(self, P):
        law = self

        class _E:
            @staticmethod
            def d(om):
                return law.bv * om + law.bq * np.abs(om) * om + law.bc * np.tanh(om / law.eps)
        return _E()

    def rho_exact(self, z):
        z = np.asarray(z, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (self.bv * z + self.bq * z * z + self.bc * np.tanh(z / self.eps)) / z
        return np.where(z == 0.0, self.bv + self.bc / self.eps, r)


class TriangularLaw(Law):
    """Positive triangular neuro-fuzzy interpolant over z = |omega| (eqs. (10)-(12), (20)-(21)).

    Parameters: q (K values, eta_j = dmin + (dmax-dmin) sigmoid(q_j)) followed, when
    ``learn_knots``, by r (K-2 values; r_{K-1} = 0) that set the knot gaps through a softmax.
    Speeds beyond Omega use the last shoulder (constant extrapolation).

    Rule consequents (``consequent``):

    * ``"constant"`` (zero-order TS, the manuscript): rule j says rho_d = eta_j, so rho_hat_K is the
      piecewise-linear interpolant of the eta_j;
    * ``"linear"`` (first-order TS): rule j says rho_d = v_j(z) = eta_j + s_j (z_c - xi_j), a line through
      (xi_j, eta_j), z_c = min(z, Omega), and rho_hat_K = sum_j mu_j(z) v_j(z). K more parameters u_j (after the
      knot parameters) give the slopes s_j = R_j tanh(u_j) / h_j with the reach h_j = the larger gap next to
      xi_j and the room R_j = min(eta_j - dmin, dmax - eta_j),
      so every local line stays within [dmin, dmax] over its reach xi_j -+ h_j, which covers the support of its
      triangle (``GaussianLaw`` clamps the local value to it), and rho_hat_K stays a blend of values within the
      bounds.
      Since mu_j(xi_j) = 1 with triangles, rho_hat_K(xi_j) = eta_j still; between the knots it is piecewise
      quadratic. u_j = 0 gives the zero-order law.
    """

    name = "triangular"
    CONSEQUENTS = ("constant", "linear")

    def __init__(self, K: int, omega_max: float = 2.0, *, learn_knots: bool = True, knots=None,
                 dmin=0.001, dmax=2.0, delta=0.005, consequent: str = "constant"):
        if K < 2:
            raise ValueError("K must be >= 2")
        if consequent not in self.CONSEQUENTS:
            raise ValueError(f"unknown consequent {consequent!r} ({', '.join(self.CONSEQUENTS)})")
        self.K = int(K)
        self.Omega = float(omega_max)
        self.dmin, self.dmax, self.delta = float(dmin), float(dmax), float(delta)
        self.learn_knots = bool(learn_knots) and K > 2
        if knots is None:
            knots = np.linspace(0.0, self.Omega, self.K)
        self.fixed_knots = np.asarray(knots, dtype=float)
        self.consequent = consequent
        self.linear = consequent == "linear"
        self._slope_at = self.K + (self.K - 2 if self.learn_knots else 0)   # first slope parameter
        self.n_params = self._slope_at + (self.K if self.linear else 0)

    # -- parameterisation -----------------------------------------------------------------------
    def eta(self, P):
        P = np.atleast_2d(P)
        return self.dmin + (self.dmax - self.dmin) * _sigmoid(P[:, :self.K])

    def knots(self, P):
        P = np.atleast_2d(P)
        B, K = P.shape[0], self.K
        if not self.learn_knots:
            return np.broadcast_to(self.fixed_knots, (B, K)).copy()
        r = np.concatenate([P[:, K:2 * K - 2], np.zeros((B, 1))], axis=1)  # (B, K-1)
        r = r - r.max(axis=1, keepdims=True)
        p = np.exp(r)
        p /= p.sum(axis=1, keepdims=True)
        gaps = self.delta + (self.Omega - (K - 1) * self.delta) * p
        # the last knot is Omega exactly (not the rounded sum of the gaps); no in-place assignment, so the
        # derivative tapes of autodiff.py / backprop.py follow it
        return np.concatenate([np.zeros((B, 1)), np.cumsum(gaps, axis=1)[:, :-1], np.full((B, 1), self.Omega)],
                              axis=1)

    @staticmethod
    def reach(xi):
        """h_j: the larger of the two gaps next to knot j (one gap at the ends), shape (B, K)."""
        gaps = np.diff(xi, axis=1)                                          # (B, K-1)
        left = np.concatenate([gaps[:, :1], gaps], axis=1)
        right = np.concatenate([gaps, gaps[:, -1:]], axis=1)
        return np.maximum(left, right)

    def _room(self, eta):
        return np.minimum(eta - self.dmin, self.dmax - eta)

    def slopes(self, P):
        """s_j of the linear rule consequents (zeros for constant consequents), shape (B, K)."""
        P = np.atleast_2d(P)
        if not self.linear:
            return np.zeros((P.shape[0], self.K))
        u = P[:, self._slope_at:self._slope_at + self.K]
        return self._room(self.eta(P)) / self.reach(self.knots(P)) * np.tanh(u)

    def init_params(self, eta, knots=None, slopes=None) -> np.ndarray:
        """Parameters for the rule values ``eta`` at ``knots`` (and, with linear consequents, the slopes
        ``slopes``, clipped to the admissible range; None: zero slopes)."""
        eta = np.broadcast_to(np.asarray(eta, dtype=float), (self.K,))
        q = _logit((eta - self.dmin) / (self.dmax - self.dmin))
        knots = self.fixed_knots if knots is None else np.asarray(knots, dtype=float)
        parts = [q]
        if self.learn_knots:
            gaps = np.diff(knots)
            p = np.clip((gaps - self.delta) / (self.Omega - (self.K - 1) * self.delta), 1e-9, None)
            r = np.log(p) - np.log(p[-1])
            parts.append(r[:-1])
        if self.linear:
            u = np.zeros(self.K)
            if slopes is not None:
                eta_b = self.eta(q)[0]                                       # eta as the law will see it
                s_max = self._room(eta_b) / self.reach(knots[None])[0]
                u = np.arctanh(np.clip(np.broadcast_to(np.asarray(slopes, dtype=float), (self.K,)) / s_max,
                                       -0.95, 0.95))
            parts.append(u)
        return np.concatenate(parts)

    @staticmethod
    def initial_partition(K: int, Omega: float, power: float, delta: float = 0.005) -> np.ndarray:
        """Eq. (24): xi_j = (j-1) delta + [Omega - (K-1) delta] ((j-1)/(K-1))^p."""
        j = np.arange(K)
        return j * delta + (Omega - (K - 1) * delta) * (j / (K - 1)) ** power

    # -- evaluation ------------------------------------------------------------------------------
    def evaluator(self, P):
        eta = self.eta(P)                       # (B, K)
        xi = self.knots(P)                      # (B, K)
        left = xi[:, :-1][:, None, :]           # (B, 1, K-1)
        inv = (1.0 / np.maximum(np.diff(xi, axis=1), 1e-12))[:, None, :]
        slope = np.diff(eta, axis=1)[:, None, :]
        base = eta[:, :1]                       # (B, 1)
        linear, Om = self.linear, self.Omega
        if linear:
            eta3, xi3, s3 = eta[:, None, :], xi[:, None, :], self.slopes(P)[:, None, :]

        class _E:
            @staticmethod
            def rho_abs(z):                     # z: (B, E)
                # ramps r_i in [0, 1] over the intervals: mu_j = r_{j-1} - r_j (r_{-1} = 1, r_{K-1} = 0), so
                # sum_j mu_j v_j = v_0 + sum_i r_i (v_{i+1} - v_i)
                ramps = np.clip((z[:, :, None] - left) * inv, 0.0, 1.0)
                if not linear:
                    return base + (ramps * slope).sum(axis=2)
                v = eta3 + s3 * (np.clip(z, 0.0, Om)[:, :, None] - xi3)       # local values (B, E, K)
                return v[:, :, 0] + (ramps * np.diff(v, axis=2)).sum(axis=2)

            @staticmethod
            def d(om):
                return _E.rho_abs(np.abs(om)) * om
        return _E()

    def memberships(self, p, z) -> np.ndarray:
        """mu_j(z) for one parameter vector, shape (len(z), K)."""
        xi = self.knots(np.atleast_2d(p))[0]
        z = np.clip(np.asarray(z, dtype=float), 0.0, self.Omega)
        mu = np.zeros((z.size, self.K))
        for j in range(self.K):
            e = np.zeros(self.K)
            e[j] = 1.0
            mu[:, j] = np.interp(z, xi, e)
        return mu

    def regularization(self, P):
        """sqrt of the terms of eq. (23): (eta_{j+1}-eta_j) / ((dmax-dmin) sqrt(dxi_j / Omega)), the squared
        slope of the interpolant integrated over each interval (times Omega / (dmax-dmin)^2). Linear consequents
        add the slopes of the local lines on the same scale, over their reach: s_j sqrt(h_j Omega) / (dmax-dmin)."""
        eta, xi = self.eta(P), self.knots(P)
        span = self.dmax - self.dmin
        reg = np.diff(eta, axis=1) / (span * np.sqrt(np.diff(xi, axis=1) / self.Omega))
        if not self.linear:
            return reg
        local = self.slopes(P) * np.sqrt(self.reach(xi) * self.Omega) / span
        return np.concatenate([reg, local], axis=1)

    def describe(self, p):
        out = {"K": self.K, "Omega": self.Omega, "learn_knots": self.learn_knots,
               "xi": [float(v) for v in self.knots(p)[0]], "eta": [float(v) for v in self.eta(p)[0]],
               "consequent": self.consequent}
        if self.linear:
            out["slope"] = [float(v) for v in self.slopes(p)[0]]
        return out


class GaussianLaw(TriangularLaw):
    """The PI-TS damping coefficient with Gaussian memberships instead of triangles: rule j is centred at the
    knot xi_j with width sigma_j, and the memberships are normalised (a partition of unity, as the triangles),

        mu_j(z) = exp(-(z - xi_j)^2 / (2 sigma_j^2)) / sum_k exp(-(z - xi_k)^2 / (2 sigma_k^2)),
        rho_d(z) = sum_j mu_j(z) eta_j,    z = min(|omega|, Omega),

    so rho_d stays a convex blend of the rule values (positive, within [dmin, dmax]) and is smooth.

    Centres and eta are parameterised as in ``TriangularLaw`` (fixed or learned knots). The widths:

    * ``learn_width=False``: computed from the input range and kept, sigma = width0 for every rule with
      width0 = Omega / (K - 1) / (2 sqrt(2 ln 2)): on the uniform grid neighbouring memberships cross at 1/2;
    * ``learn_width=True``: fitted, sigma_j = width0 exp(s_j), s_j = WIDTH_LOG tanh(u_j / WIDTH_LOG) (K parameters
      u_j after eta and the knot parameters, starting at u_j = 0). The smooth limit matters: at the start all eta
      are equal, so the widths have neither gradient nor curvature and the first Gauss-Newton step moves them by
      the full step limit; a hard clip would leave them where the gradient is exactly zero, for good, while the
      tanh keeps a (small) slope that the scaled Levenberg-Marquardt steps compensate.
    """

    name = "gaussian"
    WIDTH_LOG = 3.0                     # fitted widths stay within width0 * exp(+-3) = 0.05 ... 20 x width0

    def __init__(self, K: int, omega_max: float = 2.0, *, learn_knots: bool = True, knots=None, dmin=0.001,
                 dmax=2.0, delta=0.005, learn_width: bool = False, width: float | None = None,
                 consequent: str = "constant"):
        super().__init__(K, omega_max, learn_knots=learn_knots, knots=knots, dmin=dmin, dmax=dmax, delta=delta,
                         consequent=consequent)
        self.learn_width = bool(learn_width)
        self.width0 = float(width) if width else self.default_width(self.K, self.Omega)
        self.n_params += self.K if self.learn_width else 0

    @staticmethod
    def default_width(K: int, Omega: float) -> float:
        """Width from the input range [0, Omega]: neighbouring memberships of the uniform grid cross at 1/2."""
        return Omega / (K - 1) / (2.0 * math.sqrt(2.0 * math.log(2.0)))

    def widths(self, P):
        P = np.atleast_2d(P)
        if not self.learn_width:
            return np.full((P.shape[0], self.K), self.width0)
        L = self.WIDTH_LOG
        return self.width0 * np.exp(L * np.tanh(P[:, -self.K:] / L))

    def init_params(self, eta, knots=None, widths=None, slopes=None) -> np.ndarray:
        p = super().init_params(eta, knots, slopes)
        if not self.learn_width:
            return p
        L = self.WIDTH_LOG
        s = (np.zeros(self.K) if widths is None
             else np.log(np.broadcast_to(np.asarray(widths, dtype=float), (self.K,)) / self.width0))
        return np.concatenate([p, L * np.arctanh(np.clip(s / L, -0.999, 0.999))])

    def evaluator(self, P):
        eta = self.eta(P)[:, None, :]           # (B, 1, K)
        xi = self.knots(P)[:, None, :]
        inv2 = 0.5 / self.widths(P)[:, None, :] ** 2
        Om = self.Omega
        linear = self.linear
        if linear:              # local lines, clamped to their reach (the Gaussians never vanish)
            s3 = self.slopes(P)[:, None, :]
            h3 = self.reach(self.knots(P))[:, None, :]

        class _E:
            @staticmethod
            def rho_abs(z):                     # z: (B, E)
                dz = np.minimum(z, Om)[:, :, None] - xi
                e = -(dz ** 2) * inv2
                w = np.exp(e - e.max(axis=2, keepdims=True))     # normalised in a numerically safe way
                v = eta + s3 * np.minimum(np.maximum(dz, -h3), h3) if linear else eta
                return (w * v).sum(axis=2) / w.sum(axis=2)

            @staticmethod
            def d(om):
                return _E.rho_abs(np.abs(om)) * om
        return _E()

    def memberships(self, p, z) -> np.ndarray:
        """mu_j(z) for one parameter vector, shape (len(z), K)."""
        P = np.atleast_2d(p)
        xi, sig = self.knots(P)[0], self.widths(P)[0]
        z = np.clip(np.asarray(z, dtype=float), 0.0, self.Omega)
        e = -((z[:, None] - xi[None, :]) ** 2) / (2.0 * sig[None, :] ** 2)
        w = np.exp(e - e.max(axis=1, keepdims=True))
        return w / w.sum(axis=1, keepdims=True)

    def describe(self, p):
        return {**super().describe(p), "membership": "gaussian", "learn_width": self.learn_width,
                "width0": self.width0, "sigma": [float(v) for v in self.widths(p)[0]]}


class NeuralLaw(Law):
    """Neural-network damping coefficient in the slot of the triangular interpolant (eq. (9)).

    u = min(z, Omega) / Omega, d(omega) = rho_d(|omega|) omega, H tanh units per hidden layer:

    * one hidden layer (``layers=1``):
      rho_d = dmin + (dmax - dmin) sigmoid(b2 + sum_j w2_j tanh(w1_j u + b1_j)),
      3H + 1 parameters [w1 (H), b1 (H), w2 (H), b2];
    * two hidden layers (``layers=2``): h1 = tanh(w1 u + b1), h2 = tanh(W2 h1 + b2),
      rho_d = dmin + (dmax - dmin) sigmoid(b3 + w3 . h2),
      H^2 + 4H + 1 parameters [w1 (H), b1 (H), W2 (H x H, row i = inputs of unit i), b2 (H), w3 (H), b3].

    Like the PI-TS model it is even, positive and bounded, and speeds beyond Omega use the value at Omega;
    unlike it, the parameters have no local physical meaning.
    """

    name = "neural"

    def __init__(self, H: int, omega_max: float = 2.0, *, dmin=0.001, dmax=2.0, weight_scale=10.0, layers: int = 1):
        if H < 1:
            raise ValueError("H must be >= 1")
        if layers not in (1, 2):
            raise ValueError("layers must be 1 or 2")
        self.H = int(H)
        self.layers = int(layers)
        self.Omega = float(omega_max)
        self.dmin, self.dmax = float(dmin), float(dmax)
        self.weight_scale = float(weight_scale)
        self.n_params = 3 * self.H + 1 if self.layers == 1 else self.H ** 2 + 4 * self.H + 1

    @staticmethod
    def count(H: int, layers: int = 1) -> int:
        return 3 * H + 1 if layers == 1 else H * H + 4 * H + 1

    def _split(self, P):
        """(w1, b1, W2, b2, w3, b3) with W2, b2 None for one hidden layer (w3, b3 = output weights, bias)."""
        P = np.atleast_2d(P)
        H = self.H
        w1, b1 = P[:, :H], P[:, H:2 * H]
        if self.layers == 1:
            return w1, b1, None, None, P[:, 2 * H:3 * H], P[:, 3 * H]
        k = 2 * H + H * H
        W2 = P[:, 2 * H:k].reshape(-1, H, H)
        return w1, b1, W2, P[:, k:k + H], P[:, k + H:k + 2 * H], P[:, k + 2 * H]

    def evaluator(self, P):
        w1, b1, W2, b2, w3, b3 = self._split(P)
        w1, b1, w3, b3 = w1[:, None, :], b1[:, None, :], w3[:, None, :], b3[:, None]     # (B, 1, H), (B, 1)
        W2T = None if W2 is None else np.transpose(W2, (0, 2, 1))                         # (B, H_in, H_out)
        b2 = None if b2 is None else b2[:, None, :]
        lo, span, Om = self.dmin, self.dmax - self.dmin, self.Omega

        class _E:
            @staticmethod
            def rho_abs(z):                     # z: (B, E)
                u = np.minimum(z, Om)[:, :, None] / Om
                h = np.tanh(u * w1 + b1)
                if W2T is not None:
                    h = np.tanh(np.matmul(h, W2T) + b2)
                q = (h * w3).sum(axis=2) + b3
                return lo + span * _sigmoid(q)

            @staticmethod
            def d(om):
                return _E.rho_abs(np.abs(om)) * om
        return _E()

    def init_params(self, rho0: float, rng: np.random.Generator) -> np.ndarray:
        """Near-constant start rho_d ~ rho0: first-layer units spread over [0, Omega], small output weights."""
        H = self.H
        w1 = rng.choice([-1.0, 1.0], H) * rng.uniform(2.0, 6.0, H)
        centres = (np.arange(H) + rng.uniform(0.2, 0.8, H)) / H
        b1 = -w1 * centres
        out = _logit((rho0 - self.dmin) / (self.dmax - self.dmin))
        if self.layers == 1:
            return np.concatenate([w1, b1, rng.normal(0.0, 0.3, H), [out]])
        W2 = rng.normal(0.0, 1.5 / math.sqrt(H), (H, H))
        b2 = rng.normal(0.0, 0.1, H)
        return np.concatenate([w1, b1, W2.ravel(), b2, rng.normal(0.0, 0.3, H), [out]])

    def regularization(self, P):
        """Weight decay on all weights (the biases are free)."""
        w1, _, W2, _, w3, _ = self._split(P)
        parts = [w1] + ([] if W2 is None else [W2.reshape(W2.shape[0], -1)]) + [w3]
        return np.concatenate(parts, axis=1) / self.weight_scale

    def describe(self, p):
        w1, b1, W2, b2, w3, b3 = self._split(p)
        if self.layers == 1:
            return {"H": self.H, "Omega": self.Omega, "layers": 1, "w1": w1[0].tolist(), "b1": b1[0].tolist(),
                    "w2": w3[0].tolist(), "b2": float(b3[0])}
        return {"H": self.H, "Omega": self.Omega, "layers": 2, "w1": w1[0].tolist(), "b1": b1[0].tolist(),
                "W2": W2[0].tolist(), "b2": b2[0].tolist(), "w3": w3[0].tolist(), "b3": float(b3[0])}


# ----------------------------------------------------------------------------------------------
# Simulation
class LengthFitLaw(Law):
    """A damping law with the pendulum length as one more parameter (the last, ``q``), for fitting the length and
    the damping law together: ``l = l0 exp(c tanh q)``, ``c = ln(1 + span)``, so ``l`` stays between
    ``l0 / (1 + span)`` and ``l0 (1 + span)`` and ``q = 0`` is ``l0``, the length of the plant. The evaluator's
    ``inv_length`` (``l0 / l``, shape (B, 1)) multiplies the plant's ``1 / l`` in the simulation."""

    def __init__(self, law: Law, l0: float, span: float = 0.2):
        if not span > 0:
            raise ValueError(f"span must be positive, got {span}")
        self.law, self.l0, self.span = law, float(l0), float(span)
        self.c = math.log(1.0 + self.span)
        self.n_params = law.n_params + 1
        self.name = law.name + "+l"
        self.Omega = getattr(law, "Omega", None)

    def evaluator(self, P):
        P = _params(P)
        ev = self.law.evaluator(P[:, :-1])
        inv = np.exp(-self.c * np.tanh(P[:, -1:]))

        class _E:
            d = staticmethod(ev.d)
            inv_length = inv
        return _E()

    def regularization(self, P):
        return self.law.regularization(_params(P)[:, :-1])

    def length(self, p) -> float:
        """The pendulum length [m] of one parameter vector."""
        return float(self.l0 * math.exp(self.c * math.tanh(float(np.ravel(p)[-1]))))

    @staticmethod
    def q_of(l: float, l0: float, span: float) -> float:
        """The length parameter ``q`` of length ``l`` (inverse of ``length``)."""
        x = math.log(l / l0) / math.log(1.0 + span)
        return float(np.arctanh(np.clip(x, -0.999999, 0.999999)))

    def describe(self, p):
        p = np.ravel(p)
        return {**self.law.describe(p[:-1]), "l": self.length(p), "l0": self.l0, "span": self.span}


class InertiaLaw(Law):
    """A damping law with the inertia function ``J = k x + n``, ``x = m L^2``, as one or two more parameters (the
    last ones), for fitting it together with the damping law on records of measured cable length ``L`` and load
    mass ``m`` (``Plant.inertia_k``). ``k = k0 exp(c tanh q_k)``, ``c = ln(1 + span)``, so ``k`` stays between
    ``k0 / (1 + span)`` and ``k0 (1 + span)``; ``n = k0 x_ref tanh(q_n)`` (an extra inertia of at most the load's
    own at the reference ``x_ref``, either sign); ``q = 0`` is ``k = k0``, ``n = 0``. Without ``fit_n`` (one length
    and mass only, where ``k`` and ``n`` cannot be told apart) ``n`` stays 0. The evaluator's ``inertia`` is
    ``(k, n)`` (shapes (B, 1)); the simulation turns it into ``1 / l_eq = m L / J`` per record."""

    def __init__(self, law: Law, k0: float, x_ref: float, span: float = 0.5, fit_n: bool = True):
        if not span > 0:
            raise ValueError(f"span must be positive, got {span}")
        if not (k0 > 0 and x_ref > 0):
            raise ValueError(f"k0 and x_ref must be positive, got {k0}, {x_ref}")
        self.law, self.k0, self.x_ref, self.span, self.fit_n = law, float(k0), float(x_ref), float(span), bool(fit_n)
        self.c = math.log(1.0 + self.span)
        self.extra = 2 if self.fit_n else 1
        self.n_params = law.n_params + self.extra
        self.name = law.name + "+J"
        self.Omega = getattr(law, "Omega", None)

    def _kn(self, P):
        m = self.law.n_params
        k = self.k0 * np.exp(self.c * np.tanh(P[:, m:m + 1]))
        n = self.k0 * self.x_ref * np.tanh(P[:, m + 1:m + 2]) if self.fit_n else 0.0 * k
        return k, n

    def evaluator(self, P):
        P = _params(P)
        ev = self.law.evaluator(P[:, :self.law.n_params])
        kn = self._kn(P)

        class _E:
            d = staticmethod(ev.d)
            inertia = kn
        return _E()

    def regularization(self, P):
        return self.law.regularization(_params(P)[:, :self.law.n_params])

    def values(self, p) -> tuple[float, float]:
        """(k, n) of one parameter vector."""
        k, n = self._kn(np.atleast_2d(np.asarray(p, dtype=float)))
        return float(np.ravel(k)[0]), float(np.ravel(n)[0])

    def describe(self, p):
        p = np.ravel(p)
        k, n = self.values(p)
        return {**self.law.describe(p[:self.law.n_params]), "k": k, "n": n, "k0": self.k0, "x_ref": self.x_ref,
                "span": self.span, "fit_n": self.fit_n}


def inertia_inv_length(k, n, batch: "Batch", plant: "Plant"):
    """``1 / l_eq = m L / J`` of every record, ``J = k m L^2 + n`` (the swing equation divided by ``J``: gravity
    ``m g L``, coupling ``m a L``), from the record's measured cable length ``L`` and load mass ``m`` (``plant.mass``
    where the record has none). Records without a cable length keep ``1 / plant.l``. ``k``, ``n``: floats or
    (B, 1) arrays (or duals); returns (E,) or (B, E). ``J`` is kept above ``0.05 k m L^2``."""
    L = batch.cable
    ok = np.isfinite(L)
    m = np.where(np.isfinite(batch.mass), batch.mass, plant.mass)
    Ls = np.where(ok, L, 1.0)
    x = m * Ls * Ls
    kx = k * x
    J = np.maximum(kx + n, 0.05 * kx)
    il = (m * Ls) / J
    if ok.all():
        return il
    return il * ok + (1.0 / plant.l) * (~ok)


# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Plant:
    """Known geometry of the swing equation: one length ``l`` for every record or, with ``inertia_k``, the length
    of each record from its measured cable length ``L`` and load mass ``m`` through the inertia function
    ``J = inertia_k m L^2 + inertia_n`` (``l_eq = J / (m L)``; ``l`` is then the length of records without a
    cable length, ``mass`` the mass of records without one)."""

    l: float = 0.8
    g: float = G
    linear: bool = False            # True: local small-angle model (rho_g = rho_c = 1)
    inertia_k: float | None = None  # J = k m L^2 + n [kg m^2]; None: no inertia function, ``l`` for every record
    inertia_n: float = 0.0
    mass: float = 1.0               # load mass [kg] of records without one (inertia function only)

    def inv_length(self, batch: "Batch"):
        """``1 / l`` of the swing equation: a float, or one per record (E,) with an inertia function."""
        if self.inertia_k is None:
            return 1.0 / self.l
        return inertia_inv_length(self.inertia_k, self.inertia_n, batch, self)

    def equivalent_length(self, L: float | None, m: float | None = None) -> float:
        """``l_eq`` of a cable length ``L`` [m] and load mass ``m`` [kg] (``l`` without an inertia function or L)."""
        if self.inertia_k is None or L is None or not L > 0:
            return float(self.l)
        m = float(m) if m is not None and m > 0 else self.mass
        return float(max(self.inertia_k * m * L * L + self.inertia_n, 0.05 * self.inertia_k * m * L * L) / (m * L))

    def to_dict(self) -> dict:
        out = {"l": float(self.l), "g": float(self.g), "linear": bool(self.linear)}
        if self.inertia_k is not None:
            out.update(inertia_k=float(self.inertia_k), inertia_n=float(self.inertia_n), mass=float(self.mass))
        return out


def simulate(law: Law, P: np.ndarray, batch: Batch, plant: Plant, *, return_omega: bool = False):
    """Recursive simulation of every record for every parameter row. Returns theta (B, E, N).

    Trial parameters of the fit can make the simulation diverge; those rows overflow quietly and their
    non-finite output is replaced by a large constant, so the fit simply rejects the step."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _simulate(law, P, batch, plant, return_omega)


def _simulate(law: Law, P: np.ndarray, batch: Batch, plant: Plant, return_omega: bool):
    P = np.atleast_2d(np.asarray(P, dtype=float))
    B, E, N, S = P.shape[0], batch.E, batch.N, batch.substeps
    ev = law.evaluator(P)
    il = plant.inv_length(batch)
    inertia = getattr(ev, "inertia", None)      # InertiaLaw: (k, n) per parameter row, 1/l per record (B, E)
    if inertia is not None:
        il = inertia_inv_length(*inertia, batch, plant)
    inv = getattr(ev, "inv_length", None)       # LengthFitLaw: l0 / l per parameter row (B, 1)
    if inv is not None:
        il = il * np.asarray(inv, dtype=float)
    gl = plant.g * il
    h = batch.dt / S
    h2, h6 = 0.5 * h, h / 6.0
    th = np.broadcast_to(batch.theta0, (B, E)).astype(float).copy()
    om = np.broadcast_to(batch.omega0, (B, E)).astype(float).copy()
    out = np.empty((B, E, N))
    out[:, :, 0] = th
    oout = None
    if return_omega:
        oout = np.empty((B, E, N))
        oout[:, :, 0] = om
    d = ev.d
    if plant.linear:
        def f(t_, o_, a_):
            return -gl * t_ - d(o_) - il * a_
    else:
        sin, cos = np.sin, np.cos

        def f(t_, o_, a_):
            return -gl * sin(t_) - d(o_) - il * a_ * cos(t_)
    A_sub = batch.A_sub
    for n in range(N - 1):
        asub = A_sub[n]
        for s in range(S):
            a0, am, a1 = asub[2 * s], asub[2 * s + 1], asub[2 * s + 2]
            k1o = f(th, om, a0)
            t2, o2 = th + h2 * om, om + h2 * k1o
            k2o = f(t2, o2, am)
            t3, o3 = th + h2 * o2, om + h2 * k2o
            k3o = f(t3, o3, am)
            t4, o4 = th + h * o3, om + h * k3o
            k4o = f(t4, o4, a1)
            th = th + h6 * (om + 2.0 * o2 + 2.0 * o3 + o4)
            om = om + h6 * (k1o + 2.0 * k2o + 2.0 * k3o + k4o)
        np.clip(om, -60.0, 60.0, out=om)
        out[:, :, n + 1] = th
        if return_omega:
            oout[:, :, n + 1] = om
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = 10.0
    return (out, oout) if return_omega else out


def ts_rule_field(theta, omega, a, eta, xi, plant: Plant):
    """Explicit 4K-rule blend (13)-(15) for the swing rows (theta', omega'); used to verify Prop. 1."""
    theta = np.asarray(theta, dtype=float)
    l, g = plant.l, plant.g
    th_m = math.radians(30.0)
    rg_lo, rg_hi = math.sin(th_m) / th_m, 1.0
    rc_lo, rc_hi = math.cos(th_m), 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rg = np.where(theta == 0.0, 1.0, np.sin(theta) / theta)
    rc = np.cos(theta)
    mug = {"-": (rg_hi - rg) / (rg_hi - rg_lo), "+": (rg - rg_lo) / (rg_hi - rg_lo)}
    muc = {"-": (rc_hi - rc) / (rc_hi - rc_lo), "+": (rc - rc_lo) / (rc_hi - rc_lo)}
    vg = {"-": rg_lo, "+": rg_hi}
    vc = {"-": rc_lo, "+": rc_hi}
    z = np.clip(np.abs(omega), 0.0, xi[-1])
    K = len(eta)
    mud = []
    for j in range(K):
        e = np.zeros(K)
        e[j] = 1.0
        mud.append(np.interp(z, xi, e))
    dtheta = np.zeros_like(theta, dtype=float)
    domega = np.zeros_like(theta, dtype=float)
    for i in "-+":
        for k in "-+":
            for j in range(K):
                h = mug[i] * mud[j] * muc[k]
                # A(r, d) x + B(c) a, swing rows only
                dtheta = dtheta + h * omega
                domega = domega + h * (-(g / l) * vg[i] * theta - eta[j] * omega - vc[k] / l * a)
    return dtheta, domega


# ----------------------------------------------------------------------------------------------
# Objective and fitting
# ----------------------------------------------------------------------------------------------
@dataclass
class FitResult:
    law: Law
    p: np.ndarray
    objective: float
    iterations: int
    evaluations: int
    seconds: float
    history: list[float]
    label: str = ""
    plant: Plant | None = None
    stop_reason: str = ""           # why fit_lm stopped (STOP_REASONS)

    def describe(self) -> dict[str, Any]:
        return {"label": self.label, "objective": self.objective, "iterations": self.iterations,
                "stop_reason": self.stop_reason,
                "evaluations": self.evaluations, "seconds": self.seconds, "p": [float(v) for v in self.p],
                **self.law.describe(self.p)}


class Objective:
    """Residuals of eq. (22)-(23) for a law on a batch of records."""

    def __init__(self, law: Law, batch: Batch, plant: Plant, *, sigma=0.002, lam=1e-4):
        self.law, self.batch, self.plant = law, batch, plant
        self.sigma, self.lam = float(sigma), float(lam)
        self.evaluations = 0

    def residuals(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        self.evaluations += P.shape[0]
        th = simulate(self.law, P, self.batch, self.plant)
        r = ((th - self.batch.Y[None]) / self.sigma) * self.batch.weight[None]
        r = r.reshape(P.shape[0], -1)[:, self.batch.flat_index]
        if self.lam > 0:
            reg = self.law.regularization(P)
            if reg.shape[1]:
                r = np.concatenate([r, math.sqrt(self.lam) * reg], axis=1)
        return r

    def residuals_and_jacobian(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Residuals (m,) of one parameter vector and their exact Jacobian (m, n), by forward-mode automatic
        differentiation through the RK4 recursion and the law (``autodiff.simulate_jacobian``)."""
        from .autodiff import Dual, simulate_jacobian
        p = np.asarray(p, dtype=float).ravel()
        self.evaluations += 1
        b = self.batch
        th, dth = simulate_jacobian(self.law, p, b, self.plant)
        w = b.weight / self.sigma
        r = ((th - b.Y) * w).ravel()[b.flat_index]
        J = (dth * w[:, :, None]).reshape(-1, p.size)[b.flat_index]
        if self.lam > 0:
            reg = self.law.regularization(Dual.seed(p))
            if isinstance(reg, Dual) and reg.shape[1]:
                c = math.sqrt(self.lam)
                r = np.concatenate([r, c * reg.v[0]])
                J = np.concatenate([J, c * reg.g[0]], axis=0)
        return r, J

    def value(self, P) -> np.ndarray:
        r = self.residuals(P)
        return np.einsum("bm,bm->b", r, r)


STOP_CRITERIA = ("iterations", "objective", "step", "gradient")
STOP_REASONS = ("max_iter", "objective", "step", "gradient", "stalled", "no_parameters")


def fit_lm(objective: Objective, p0: np.ndarray, *, max_iter=100, fd_step=1e-4, tol=1e-10,
           mu0=1e-3, label="", trial_factors=(0.1, 1.0, 10.0, 100.0), log: Callable | None = None,
           progress: Callable[[int, float], None] | None = None, jacobian: str = "ad",
           max_step: float = 10.0, stop: str = "objective", patience: int = 2) -> FitResult:
    """Scaled damped Gauss-Newton (Marquardt); only decreasing steps.

    Stopping (``stop``, besides ``max_iter`` and a stalled fit - no candidate lowers J until the damping mu
    exceeds 1e10):

    * ``"iterations"``: only those two, every fit runs ``max_iter`` iterations unless it stalls;
    * ``"objective"``: the relative decrease of J of an accepted step, (J_old - J_new) / J_old, is below ``tol``;
    * ``"step"``: the largest change of a parameter (logit / log / weight units) in an accepted step is below
      ``tol``;
    * ``"gradient"``: the scaled gradient max_i |g_i| / sqrt(H_ii J) is below ``tol`` (g = J_r^T r, H = J_r^T J_r:
      the relative decrease a Gauss-Newton step along each parameter alone could give is about its square);

    each ``patience`` consecutive times (``"gradient"`` is tested before a step, its count is reset by any
    test above ``tol``). ``FitResult.stop_reason`` tells which rule ended the fit.

    ``jacobian``: "ad" - exact Jacobian by forward-mode automatic differentiation through the simulation
    (objectives with ``residuals_and_jacobian``; others fall back to "fd"); "fd" - central differences.
    ``max_step``: largest change of any (unbounded, logit / log / weight) parameter in one step; larger
    components of a Gauss-Newton step are clipped one by one (scaling the whole step would let one saturated
    parameter freeze all others). Without it, directions of tiny curvature give huge steps that saturate the
    sigmoids and tanh units at once, where the gradient vanishes and the fit stalls. Every candidate is still
    accepted only when it lowers the objective.
    ``progress(iteration, objective)`` is called after every iteration (for progress reports)."""
    if jacobian not in ("ad", "fd"):
        raise ValueError(f"jacobian must be 'ad' or 'fd', got {jacobian!r}")
    if stop not in STOP_CRITERIA:
        raise ValueError(f"stop must be one of {', '.join(STOP_CRITERIA)}, got {stop!r}")
    patience = max(int(patience), 1)
    use_ad = jacobian == "ad" and hasattr(objective, "residuals_and_jacobian")
    t0 = time.perf_counter()
    law = objective.law
    p = np.asarray(p0, dtype=float).copy()
    n = p.size
    r = objective.residuals(p)[0]
    J_val = float(r @ r)
    history = [J_val]
    if n == 0:
        return FitResult(law, p, J_val, 0, objective.evaluations, time.perf_counter() - t0, history, label,
                         objective.plant, "no_parameters")
    mu = mu0
    it = 0
    small = 0
    reason = "max_iter"
    for it in range(1, max_iter + 1):
        if use_ad:
            r, Jac = objective.residuals_and_jacobian(p)                 # exact (m, n)
        else:
            steps = fd_step * np.maximum(1.0, np.abs(p))
            P = np.repeat(p[None], 2 * n, axis=0)
            P[np.arange(n), np.arange(n)] += steps
            P[n + np.arange(n), np.arange(n)] -= steps
            R = objective.residuals(P)
            Jac = ((R[:n] - R[n:]) / (2.0 * steps[:, None])).T      # (m, n)
        H = Jac.T @ Jac
        g = Jac.T @ r
        dH = np.diag(H).copy()
        dH[dH <= 0] = 1e-12
        if stop == "gradient":
            gs = float(np.max(np.abs(g) / np.sqrt(dH * max(J_val, 1e-300))))
            small = small + 1 if gs < tol else 0
            if small >= patience:
                reason = "gradient"
                it -= 1                         # converged before this iteration's step
                break
        cands = []
        for f_ in trial_factors:
            m_ = mu * f_
            try:
                dp = -np.linalg.solve(H + m_ * np.diag(dH), g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H + m_ * np.diag(dH), g, rcond=None)[0]
            if max_step:
                dp = np.clip(dp, -max_step, max_step)
            cands.append((m_, p + dp))
        Pc = np.array([c[1] for c in cands])
        Rc = objective.residuals(Pc)
        Jc = np.einsum("bm,bm->b", Rc, Rc)
        best = int(np.argmin(Jc))
        if Jc[best] < J_val:
            rel = (J_val - Jc[best]) / max(J_val, 1e-300)
            dp_max = float(np.max(np.abs(Pc[best] - p)))
            p, r, J_val = Pc[best], Rc[best], float(Jc[best])
            mu = max(cands[best][0] * 0.3, 1e-9)
            history.append(J_val)
            if stop in ("objective", "step"):
                small = small + 1 if (rel if stop == "objective" else dp_max) < tol else 0
                if small >= patience:
                    reason = stop
                    break
        else:
            mu = mu * 1000.0
            history.append(J_val)
            if mu > 1e10:
                reason = "stalled"
                break
        if log is not None:
            log(f"{label} it {it} J={J_val:.6g} mu={mu:.2g}")
        if progress is not None:
            progress(it, J_val)
    return FitResult(law, p, J_val, it, objective.evaluations, time.perf_counter() - t0, history, label,
                     objective.plant, reason)


# ----------------------------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------------------------
def predict(law: Law, p, records: Sequence[Record], plant: Plant, substeps=2, return_omega=False):
    """List of predicted angle arrays (and angular velocities) for each record."""
    batch = Batch(records, substeps=substeps)
    res = simulate(law, np.atleast_2d(p), batch, plant, return_omega=return_omega)
    if return_omega:
        th, om = res
        return ([th[0, e, :r.n] for e, r in enumerate(records)], [om[0, e, :r.n] for e, r in enumerate(records)])
    return [res[0, e, :r.n] for e, r in enumerate(records)]


def window_records(records: Sequence[Record], horizon_s: float, overlap: float = 0.0,
                   theta_filter: dict | None = None) -> list[Record]:
    """Rollout windows: every record cut into pieces of ``horizon_s`` seconds starting every
    ``horizon_s * (1 - overlap)`` seconds (only whole windows; a record shorter than one window is one window).
    The first window starts from the record's initial state, the others from the filtered angle and angular speed
    at their first sample (``Record.theta_f``/``omega_f``, else ``y`` filtered with ``theta_filter``). The windows
    of a record share its weight, so every record keeps its weight in the objective. ``meta["parent"]`` is the
    index of the record in ``records``."""
    out = []
    for idx, r in enumerate(records):
        m = int(round(horizon_s / r.dt)) + 1
        if r.n <= m:
            starts = [0]
            m = r.n
        else:
            step = max(1, int(round(horizon_s * (1.0 - overlap) / r.dt)))
            starts = list(range(0, r.n - m + 1, step))
        if len(starts) > 1 and (r.theta_f is None or r.omega_f is None):
            from .filters import derivatives, pick
            th_f, om_f, _ = derivatives(r.y, r.dt, pick(theta_filter, "theta"))
        else:
            th_f, om_f = r.theta_f, r.omega_f
        w = r.weight / len(starts)
        for j, i in enumerate(starts):
            th0, om0 = (r.theta0, r.omega0) if i == 0 else (float(th_f[i]), float(om_f[i]))
            out.append(Record(name=f"{r.name}@{i * r.dt:g}", split=r.split, dt=r.dt, a=r.a[i:i + m], y=r.y[i:i + m],
                              theta0=th0, omega0=om0, kind=r.kind, group=r.group,
                              y_true=None if r.y_true is None else r.y_true[i:i + m],
                              meta={"parent": idx, "start_s": i * r.dt,
                                    **{k: r.meta[k] for k in GEOMETRY_KEYS if k in r.meta}}, weight=w))
    return out


def window_rmse_deg(law: Law, p, records: Sequence[Record], plant: Plant, horizon_s: float, overlap: float = 0.0,
                    substeps: int = 2, theta_filter: dict | None = None, true: bool = False) -> list[float]:
    """Windowed (rollout) angle RMSE per record [deg]: all windows of a record pooled (``true``: against the
    noise-free angle, synthetic data)."""
    wins = window_records(records, horizon_s, overlap, theta_filter)
    th = predict(law, p, wins, plant, substeps=substeps)
    sq = np.zeros(len(records))
    cnt = np.zeros(len(records))
    for w, yhat in zip(wins, th):
        ref = w.y_true if true else w.y
        k = w.meta["parent"]
        sq[k] += float(np.sum((yhat - ref) ** 2))
        cnt[k] += w.n
    return [float(np.sqrt(s / max(c, 1)) * DEG) for s, c in zip(sq, cnt)]


def rmse_deg(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)) * DEG)


def sensitivity_indicator(law: TriangularLaw, p, omega_pred: Sequence[np.ndarray]) -> np.ndarray:
    """Eq. (26): I_j = (1/N) sum_n omega_n^2 mu_j(|omega_n|)^2 over identification samples."""
    om = np.concatenate([np.ravel(o) for o in omega_pred])
    mu = law.memberships(p, np.abs(om))
    return (om[:, None] ** 2 * mu ** 2).mean(axis=0)


__all__ = ["Batch", "ConstantLaw", "DEG", "FitResult", "G", "GEOMETRY_KEYS", "InertiaLaw", "Law", "LengthFitLaw",
           "Objective", "OracleLaw", "ParametricLaw", "GaussianLaw", "Plant", "STOP_CRITERIA", "inertia_inv_length", "record_geometry", "Record", "TriangularLaw", "fit_lm", "predict", "rmse_deg", "sensitivity_indicator",
           "simulate", "ts_rule_field", "window_records", "window_rmse_deg"]
