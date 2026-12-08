"""Smoothing and differentiation filters for the measured signals (angle, cart position).

Every filter takes a uniformly sampled signal x (sample period dt) and returns the smoothed signal and its first
and second derivatives, ``derivatives(x, dt, cfg) -> (x_s, x', x'')``. They are the usual choices for estimating
derivatives in the identification of mechanical systems; all are zero-phase (no delay):

``savgol``     Savitzky-Golay: least-squares polynomial of the given order over a sliding window, derivatives of
               that polynomial at the window centre.
``butter``     zero-phase Butterworth low-pass (forward-backward), then central differences.
``loess``      robust local polynomial: weighted least squares over a sliding window (tricube kernel), iteratively
               reweighted (Tukey bisquare on the residuals) so that outliers - e.g. encoder glitches - lose their
               influence; with 0 iterations a plain LOESS fit.
``spline``     cubic smoothing spline (penalised least squares, curvature penalty); derivatives of the spline.
``whittaker``  Whittaker-Henderson (Tikhonov) smoother: least squares with a penalty on the d-th differences,
               then central differences.
``kalman``     Kalman filter + Rauch-Tung-Striebel smoother on a constant-acceleration model driven by white jerk
               (steady-state gains); the state is the signal and its two derivatives.
``none``       no smoothing: the samples as they are, central differences (with decimation, the anti-alias
               low-pass of ``decimate()`` is then the only smoothing).

The four penalised / low-pass filters are set by a cutoff frequency f_c [Hz], so they can be compared on the same
scale: Butterworth -3 dB at f_c; smoothing spline lam = 1 / (dt (2 pi f_c)^4) (gain 1/2 at f_c); Whittaker
lam = (2 pi f_c dt)^(-2d) (gain 1/2 at f_c); Kalman q/r^2 = dt (2 pi f_c)^6 (about the smoother's bandwidth).

The angle (phi) and the cart position (x) each have their own filter. The filters of the analyses are stored in
``settings/filter_settings.json`` as ``{"theta": filter, "s": filter}`` (Filter tab of igor_gui.py); without that
file both are Savitzky-Golay, window 21, order 3. An optional ``"decimate": k`` (text form ``decimate=k``) reduces
the 100 Hz grid by k before both filters (anti-alias low-pass, then every k-th sample, ``decimate()``): the filters
then work at the lower rate, with windows k times longer in time, and the records have that rate.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

SETTINGS_FILE = Path(__file__).resolve().parent.parent / "settings" / "filter_settings.json"
DEFAULT = {"kind": "savgol", "params": {"window": 21, "order": 3}}


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str                      # "int" or "float"
    default: float
    lo: float
    hi: float
    step: float = 1.0
    decimals: int = 0
    help: str = ""
    odd: bool = False              # int that must be odd (window lengths)


@dataclass(frozen=True)
class Filter:
    key: str
    title: str
    summary: str
    params: tuple[Param, ...]
    run: Callable[[np.ndarray, float, dict], tuple[np.ndarray, np.ndarray, np.ndarray]]
    latex: Callable[[dict, float], str]


# ----------------------------------------------------------------------------------------------
# The filters
# ----------------------------------------------------------------------------------------------
def _grad2(xs: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    d1 = np.gradient(xs, dt)
    return d1, np.gradient(d1, dt)


def _odd(n: int, n_max: int, n_min: int) -> int:
    n = int(n) | 1
    n = min(n, n_max if n_max % 2 else n_max - 1)
    return max(n, n_min | 1)


def _savgol(x, dt, p):
    from scipy.signal import savgol_filter
    order = int(p["order"])
    w = _odd(p["window"], len(x), order + 2)
    if w <= order or len(x) < w:
        return (x.copy(), *_grad2(x, dt))
    return tuple(savgol_filter(x, w, order, deriv=k, delta=dt, mode="interp") for k in (0, 1, 2))


def _butter(x, dt, p):
    from scipy.signal import butter, sosfiltfilt
    fc = min(float(p["cutoff_hz"]), 0.45 / dt)
    sos = butter(int(p["order"]), fc, fs=1.0 / dt, output="sos")
    pad = min(len(x) - 1, 3 * (2 * len(sos) + 1) * 4)
    xs = sosfiltfilt(sos, x, padtype="odd", padlen=pad) if len(x) > 8 else x.copy()
    return (xs, *_grad2(xs, dt))


def _loess(x, dt, p):
    """Local polynomial of order ``order`` over ``window`` samples, tricube kernel, ``iterations`` robustness
    passes with Tukey's bisquare.

    * The polynomial is fitted in the normalised coordinate v = u / h in [-1, 1] (u: sample offset, h: half
      window), so the normal equations stay well conditioned for long windows and high orders.
    * The noise scale of the bisquare is local: the running median of |residual| over five windows, floored by
      half the global median (still stretches with residual ~0 must not turn real motion elsewhere into outliers);
      residuals beyond c x scale get weight 0.
    * A window left with fewer than order + 2 weighted samples falls back to the kernel weights alone."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import median_filter
    order = int(p["order"])
    w = _odd(p["window"], len(x), order + 2)
    h = w // 2
    n = len(x)
    if n < w or h < 1:
        return (x.copy(), *_grad2(x, dt))
    Y = sliding_window_view(x, w)                                    # (n - 2h, w): full windows only
    v = np.arange(-h, h + 1, dtype=float) / h
    X = np.vander(v, order + 1, increasing=True)                     # (w, order+1): 1, v, v^2, ...
    kern = (1.0 - (np.abs(v) * h / (h + 1)) ** 3) ** 3
    rob = np.ones(n)
    n_iter = int(p["iterations"])
    # value and derivatives of a window polynomial at v: rows of the matrices below times its coefficients
    powers = np.arange(order + 1)

    def evaluate(beta, vv):
        V0 = vv[:, None] ** powers[None, :]
        V1 = np.where(powers[None, :] >= 1, powers[None, :] * vv[:, None] ** np.maximum(powers[None, :] - 1, 0), 0.0)
        V2 = np.where(powers[None, :] >= 2, powers[None, :] * (powers[None, :] - 1)
                      * vv[:, None] ** np.maximum(powers[None, :] - 2, 0), 0.0)
        return V0 @ beta, V1 @ beta, V2 @ beta

    for it in range(n_iter + 1):
        W = kern[None, :] * sliding_window_view(rob, w)              # (n - 2h, w)
        thin = (W > 1e-3 * kern.max()).sum(axis=1) < order + 2
        if thin.any():
            W[thin] = kern
        A = np.einsum("nw,wp,wq->npq", W, X, X)
        b = np.einsum("nw,wp,nw->np", W, X, Y)
        beta = np.linalg.solve(A, b[..., None])[..., 0]              # (n - 2h, order+1), centres h .. n-h-1
        # the first and last h samples: the polynomial of the first / last full window (like savgol 'interp')
        edge = np.arange(-h, 0, dtype=float) / h
        s0, s1, s2 = (np.empty(n) for _ in range(3))
        s0[h:n - h], s1[h:n - h], s2[h:n - h] = beta[:, 0], beta[:, 1], 2.0 * beta[:, 2] if order >= 2 else 0.0
        a0, a1, a2 = evaluate(beta[0], edge)
        b0, b1, b2 = evaluate(beta[-1], -edge[::-1])
        s0[:h], s1[:h], s2[:h] = a0, a1, a2
        s0[n - h:], s1[n - h:], s2[n - h:] = b0, b1, b2
        if it == n_iter:
            break
        r = np.abs(x - s0)
        floor = 0.5 * np.median(r)
        scale = np.maximum(median_filter(r, size=min(n, 5 * w), mode="nearest"), floor) / 0.6745
        if not np.any(scale > 0):
            break
        z = np.divide(r, float(p["c"]) * scale, out=np.zeros_like(r), where=scale > 0)
        rob = np.where(z < 1.0, (1.0 - z ** 2) ** 2, 0.0)
    step = h * dt                                                    # dv/dt = 1 / (h dt)
    return s0, s1 / step, s2 / step ** 2


def _spline(x, dt, p):
    from scipy.interpolate import make_smoothing_spline
    if len(x) < 6:
        return (x.copy(), *_grad2(x, dt))
    t = np.arange(len(x)) * dt
    lam = 1.0 / (dt * (2.0 * math.pi * float(p["cutoff_hz"])) ** 4)
    spl = make_smoothing_spline(t, x, lam=lam)
    return spl(t), spl.derivative(1)(t), spl.derivative(2)(t)


def _whittaker(x, dt, p):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    d = int(p["penalty_order"])
    n = len(x)
    if n <= d + 2:
        return (x.copy(), *_grad2(x, dt))
    lam = (2.0 * math.pi * float(p["cutoff_hz"]) * dt) ** (-2 * d)
    D = sparse.eye(n, format="csc")
    for _ in range(d):
        D = D[1:] - D[:-1]
    A = (sparse.eye(n, format="csc") + lam * (D.T @ D)).tocsc()
    xs = spsolve(A, x)
    return (np.asarray(xs, dtype=float), *_grad2(np.asarray(xs, dtype=float), dt))


def _kalman(x, dt, p):
    """Steady-state Kalman filter and RTS smoother, state (x, x', x''), white jerk of intensity q, measurement
    noise r = 1 (the smoother depends only on q / r^2)."""
    from scipy.linalg import solve_discrete_are
    n = len(x)
    if n < 8:
        return (x.copy(), *_grad2(x, dt))
    q = dt * (2.0 * math.pi * float(p["cutoff_hz"])) ** 6
    F = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                      [dt ** 3 / 6, dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0.0, 0.0]])
    P = solve_discrete_are(F.T, H.T, Q, np.array([[1.0]]))           # prior (predicted) covariance
    K = (P @ H.T / (H @ P @ H.T + 1.0))[:, 0]
    Pf = (np.eye(3) - np.outer(K, H[0])) @ P
    C = Pf @ F.T @ np.linalg.inv(P)
    # start from a quadratic fit of the first samples
    m = min(n, 25)
    c2, c1, c0 = np.polyfit(np.arange(m) * dt, x[:m], 2)
    xf = np.empty((n, 3))
    xp = np.empty((n, 3))
    state = np.array([c0, c1, 2 * c2])
    for k in range(n):
        pred = F @ state if k else state
        xp[k] = pred
        state = pred + K * (x[k] - pred[0])
        xf[k] = state
    xs = np.empty_like(xf)
    xs[-1] = xf[-1]
    for k in range(n - 2, -1, -1):
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
    return xs[:, 0].copy(), xs[:, 1].copy(), xs[:, 2].copy()


def _none(x, dt, p):
    """No smoothing: the samples themselves, derivatives by central differences (one-sided at the ends)."""
    return (x.copy(), *_grad2(x, dt))


def _hz(p):
    return f"{float(p['cutoff_hz']):g}"


FILTERS: dict[str, Filter] = {f.key: f for f in (
    Filter("savgol", "Savitzky-Golay",
           "Least-squares polynomial over a sliding window; derivatives of the polynomial at the window centre.",
           (Param("window", "window [samples]", "int", 21, 5, 401, 2, 0, "odd number of samples of the window", True),
            Param("order", "polynomial order", "int", 3, 2, 6, 1, 0, "order of the local polynomial (>= 2 for a "
                  "second derivative)")),
           _savgol,
           lambda p, dt: (f"Savitzky--Golay filter (window {int(p['window']) | 1} samples $={(int(p['window']) | 1) * dt:g}$~s, "
                          f"polynomial order {int(p['order'])})")),
    Filter("butter", "Butterworth, zero phase",
           "Low-pass Butterworth filter run forward and backward (no delay, squared magnitude), then central "
           "differences.",
           (Param("cutoff_hz", "cutoff [Hz]", "float", 5.0, 0.2, 40.0, 0.1, 2, "-3 dB frequency of one pass"),
            Param("order", "order", "int", 4, 1, 8, 1, 0, "order of one pass (the zero-phase filter has twice it)")),
           _butter,
           lambda p, dt: (f"zero-phase Butterworth low-pass filter (order {int(p['order'])}, cutoff {_hz(p)}~Hz, run "
                          "forward and backward) followed by central differences")),
    Filter("loess", "Robust local polynomial (IRLS)",
           "Weighted least-squares polynomial over a sliding window (tricube kernel), iteratively reweighted with "
           "Tukey's bisquare so that outliers (encoder glitches) lose their influence; 0 iterations = plain LOESS.",
           (Param("window", "window [samples]", "int", 31, 5, 401, 2, 0, "odd number of samples of the window", True),
            Param("order", "polynomial order", "int", 3, 2, 5, 1, 0, "order of the local polynomial"),
            Param("iterations", "robustness iterations", "int", 3, 0, 10, 1, 0,
                  "reweighting passes after the first fit (0: plain LOESS)"),
            Param("c", "bisquare constant", "float", 4.685, 1.0, 10.0, 0.1, 3,
                  "residuals beyond c x the robust noise scale get weight 0")),
           _loess,
           lambda p, dt: (f"robust local polynomial filter (order {int(p['order'])}, tricube window of "
                          f"{int(p['window']) | 1} samples, {int(p['iterations'])} iteratively reweighted "
                          f"least-squares passes with Tukey's bisquare, $c={float(p['c']):g}$)")),
    Filter("spline", "Smoothing spline",
           "Cubic smoothing spline: least squares plus a curvature penalty; derivatives of the spline.",
           (Param("cutoff_hz", "cutoff [Hz]", "float", 4.0, 0.2, 40.0, 0.1, 2,
                  "frequency of gain 1/2 (sets the curvature penalty)"),),
           _spline,
           lambda p, dt: (f"cubic smoothing spline (gain $1/2$ at {_hz(p)}~Hz, "
                          f"$\\lambda=1/(\\Delta t\\,(2\\pi f_c)^4)$) and its derivatives")),
    Filter("whittaker", "Whittaker-Henderson (Tikhonov)",
           "Least squares with a penalty on the d-th differences of the smoothed signal, then central differences.",
           (Param("cutoff_hz", "cutoff [Hz]", "float", 4.0, 0.2, 40.0, 0.1, 2,
                  "frequency of gain 1/2 (sets the penalty weight)"),
            Param("penalty_order", "penalty order d", "int", 3, 1, 4, 1, 0, "order of the penalised differences")),
           _whittaker,
           lambda p, dt: (f"Whittaker--Henderson (Tikhonov) smoother (penalty on the differences of order "
                          f"{int(p['penalty_order'])}, gain $1/2$ at {_hz(p)}~Hz) followed by central differences")),
    Filter("kalman", "Kalman / RTS smoother",
           "Kalman filter and Rauch-Tung-Striebel smoother on a constant-acceleration model driven by white jerk; "
           "estimates the signal and its two derivatives as states.",
           (Param("cutoff_hz", "bandwidth [Hz]", "float", 4.0, 0.2, 40.0, 0.1, 2,
                  "approximate bandwidth, sets the jerk-to-noise ratio q/r^2 = dt (2 pi f)^6"),),
           _kalman,
           lambda p, dt: (f"Kalman filter with Rauch--Tung--Striebel smoother on a constant-acceleration model "
                          f"(white jerk, bandwidth about {_hz(p)}~Hz)")),
    Filter("none", "No filter",
           "No smoothing: the recorded samples as they are, derivatives by central differences. The noise is not "
           "reduced (the second derivative amplifies it by about 4/dt^2); with decimation the anti-alias low-pass "
           "is the only smoothing.",
           (),
           _none,
           lambda p, dt: "raw samples (no smoothing) with central differences"),
)}


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
def normalize(cfg: dict | None) -> dict:
    """``{"kind", "params"}`` with every parameter of the kind (defaults filled in, values clipped)."""
    cfg = cfg or DEFAULT
    kind = cfg.get("kind", "savgol")
    if kind not in FILTERS:
        raise ValueError(f"unknown filter {kind!r} (one of {', '.join(FILTERS)})")
    given = cfg.get("params", {}) or {}
    params = {}
    for prm in FILTERS[kind].params:
        v = float(given.get(prm.name, prm.default))
        v = min(max(v, prm.lo), prm.hi)
        if prm.kind == "int":
            v = int(round(v))
            if prm.odd:
                v |= 1
        params[prm.name] = v
    return {"kind": kind, "params": params}


def from_savgol(window: int = 21, order: int = 3) -> dict:
    return normalize({"kind": "savgol", "params": {"window": window, "order": order}})


# the two measured signals, each with its own filter
SIGNALS = {"theta": "angle φ", "s": "cart position x"}
SIGNALS_TEX = {"theta": "the angle", "s": "the cart position"}


def normalize_set(cfg: dict | None) -> dict:
    """``{"theta": filter, "s": filter}`` plus ``"decimate": k`` when k > 1. A single filter (``{"kind", ...}``,
    results and settings written before the split) or None (Savitzky-Golay 21/3) applies to both signals."""
    if not cfg:
        return {k: normalize(DEFAULT) for k in SIGNALS}
    if "kind" in cfg:
        one = normalize(cfg)
        return {k: dict(one, params=dict(one["params"])) for k in SIGNALS}
    out = {k: normalize(cfg.get(k)) for k in SIGNALS}
    k = decimation(cfg)
    if k > 1:
        out["decimate"] = k
    return out


# ----------------------------------------------------------------------------------------------
# Decimation (before the filters): both signals share the grid, so it belongs to the filter set
# ----------------------------------------------------------------------------------------------
DECIMATE_MAX = 5


def decimation(cfg_set: dict | None) -> int:
    """The decimation factor k of a filter set (1: none)."""
    if not cfg_set or "kind" in cfg_set:
        return 1
    return min(max(int(cfg_set.get("decimate", 1) or 1), 1), DECIMATE_MAX)


def decimate(x: np.ndarray, k: int, phase: int = 0) -> np.ndarray:
    """Every k-th sample from ``phase`` on, after a zero-phase anti-alias low-pass (Butterworth, order 8, forward
    and backward, -3 dB at 80 % of the new Nyquist frequency): the noise above the new Nyquist frequency is
    removed instead of folded back. The filters then run on the decimated grid, so a window of N samples spans
    k times longer and the derivatives are k^1 (velocity) to k^2 (acceleration) times less noise-amplifying."""
    x = np.asarray(x, dtype=float)
    if k <= 1:
        return x.copy()
    from scipy.signal import butter, sosfiltfilt
    sos = butter(8, 0.8 / k, output="sos")              # Wn relative to the old Nyquist frequency
    pad = min(len(x) - 1, 3 * (2 * len(sos) + 1) * k)
    xs = sosfiltfilt(sos, x, padtype="odd", padlen=pad) if len(x) > 3 * k + 8 else x
    return xs[int(phase) % k::k].copy()


def describe_decimation(cfg_set: dict | None, dt: float = 0.01) -> str:
    """Short GUI text, empty without decimation."""
    k = decimation(cfg_set)
    return f"decimated by {k} to {1.0 / (dt * k):.3g} Hz before filtering" if k > 1 else ""


def savgol_set(window: int = 21, order: int = 3) -> dict:
    return normalize_set(from_savgol(window, order))


def pick(cfg_set: dict | None, signal: str) -> dict:
    """The filter of ``signal`` ("theta" or "s") from a filter set (or a single filter)."""
    return normalize_set(cfg_set)[signal]


def describe_set(cfg_set: dict | None, dt: float = 0.01, latex: bool = False) -> str:
    """Both filters; one text when they are equal."""
    st = normalize_set(cfg_set)
    k = decimation(st)
    dtf = dt * k                                    # the filters run on the decimated grid
    dec = "" if latex or k == 1 else f"; {describe_decimation(st, dt)}"
    if st["theta"] == st["s"]:
        txt = describe(st["theta"], dtf, latex)
        return txt + (" for the angle and the cart position" if latex else " (angle and cart position)") + dec
    if latex:
        return (f"{describe(st['theta'], dtf, True)} for the angle and the {describe(st['s'], dtf, True)} for the "
                "cart position")
    return "; ".join(f"{SIGNALS[s]}: {describe(st[s], dtf)}" for s in SIGNALS) + dec


def derivatives(x: np.ndarray, dt: float, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(smoothed x, x', x'') of the uniformly sampled ``x``."""
    cfg = normalize(cfg)
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return x.copy(), np.zeros_like(x), np.zeros_like(x)
    return FILTERS[cfg["kind"]].run(x, float(dt), cfg["params"])


def derivative(x: np.ndarray, dt: float, order: int, cfg: dict | None = None) -> np.ndarray:
    return derivatives(x, dt, cfg)[order]


def describe(cfg: dict | None, dt: float = 0.01, latex: bool = False) -> str:
    """Text for documents (LaTeX) or the GUI."""
    cfg = normalize(cfg)
    f = FILTERS[cfg["kind"]]
    if latex:
        return f.latex(cfg["params"], dt)
    if not f.params:
        return f.title
    return f.title + " (" + ", ".join(f"{p.label.split(' [')[0]} {cfg['params'][p.name]:g}" for p in f.params) + ")"


# ----------------------------------------------------------------------------------------------
# Text form (Filter tab -> Identify form / --filter): "phi=savgol(window=21,order=3) x=kalman(cutoff_hz=3)"
# ----------------------------------------------------------------------------------------------
_SIGNAL_NAMES = {"phi": "theta", "theta": "theta", "φ": "theta", "angle": "theta",
                 "x": "s", "s": "s", "position": "s"}


def to_spec(cfg: dict) -> str:
    """One filter as text, e.g. ``savgol(window=21,order=3)``."""
    cfg = normalize(cfg)
    if not cfg["params"]:
        return cfg["kind"]
    return f"{cfg['kind']}(" + ",".join(f"{k}={v:g}" for k, v in cfg["params"].items()) + ")"


def set_to_spec(cfg_set: dict | None) -> str:
    """Both filters as text: ``phi=<filter> x=<filter>``, or just ``<filter>`` when they are equal."""
    st = normalize_set(cfg_set)
    k = decimation(st)
    dec = f" decimate={k}" if k > 1 else ""
    if st["theta"] == st["s"]:
        return to_spec(st["theta"]) + dec
    return f"phi={to_spec(st['theta'])} x={to_spec(st['s'])}" + dec


def parse_spec(text: str) -> dict:
    """The filter set of a text from ``set_to_spec`` (or JSON as in the settings file). A filter without a signal
    name applies to both signals; parameters left out take their defaults."""
    import re
    text = (text or "").strip()
    if not text:
        raise ValueError("empty filter text")
    if text.startswith("{"):
        return normalize_set(json.loads(text))
    out: dict = {}
    m = re.search(r"(?:^|\s)decimate\s*=\s*(\d+)\s*(?=\s|$)", text, re.IGNORECASE)
    if m:
        k = int(m.group(1))
        if not 1 <= k <= DECIMATE_MAX:
            raise ValueError(f"decimate must be 1 to {DECIMATE_MAX}, got {k}")
        out["decimate"] = k
        text = (text[:m.start()] + " " + text[m.end():]).strip()
        if not text:
            return normalize_set(out)
    pos = 0
    pattern = re.compile(r"\s*(?:([^\W\d_]+)\s*=\s*)?([a-z_]+)\s*(?:\(([^)]*)\))?\s*", re.IGNORECASE)
    while pos < len(text):
        m = pattern.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read the filter text at {text[pos:]!r}")
        pos = m.end()
        sig_name, kind, args = m.group(1), m.group(2).lower(), m.group(3)
        if kind not in FILTERS:
            raise ValueError(f"unknown filter {kind!r} (one of {', '.join(FILTERS)})")
        params = {}
        for item in filter(None, (a.strip() for a in (args or "").split(","))):
            k, sep, v = item.partition("=")
            if not sep:
                raise ValueError(f"parameter {item!r} of {kind} is not name=value")
            names = {p.name for p in FILTERS[kind].params}
            if k.strip() not in names:
                raise ValueError(f"{kind} has no parameter {k.strip()!r} (it has {', '.join(sorted(names))})")
            params[k.strip()] = float(v)
        cfg = normalize({"kind": kind, "params": params})
        if sig_name is None:
            targets = list(SIGNALS)
        elif sig_name.lower() in _SIGNAL_NAMES:
            targets = [_SIGNAL_NAMES[sig_name.lower()]]
        else:
            raise ValueError(f"unknown signal {sig_name!r} (phi or x)")
        for tgt in targets:
            out[tgt] = cfg
    return normalize_set(out)


def load_settings(path: Path | None = None) -> dict:
    """The filters of the analyses, ``{"theta": ..., "s": ...}`` (``settings/filter_settings.json``, else
    Savitzky-Golay 21/3 for both)."""
    path = Path(path) if path else SETTINGS_FILE
    try:
        return normalize_set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError):
        return normalize_set(None)


def save_settings(cfg_set: dict, path: Path | None = None) -> Path:
    path = Path(path) if path else SETTINGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(normalize_set(cfg_set), indent=2), encoding="utf-8")
    return path


__all__ = ["DECIMATE_MAX", "DEFAULT", "FILTERS", "Filter", "Param", "SETTINGS_FILE", "SIGNALS", "decimate", "decimation",
           "derivative", "derivatives", "describe", "describe_decimation", "describe_set", "from_savgol", "load_settings", "normalize", "normalize_set", "pick", "save_settings",
           "savgol_set"]
