"""Joint identification of the cart (x) and swing (phi) equations of the laboratory crane.

The swing models of ``identify.py`` take the measured trolley acceleration as an input and leave the
cart out. This module identifies both equations of motion together, driven by what the rig actually
commands, so the result is a complete simulator of the crane under its servo:

  cart   m x'' = u - F(v, s) + kappa (omega^2 sin(theta) - theta'' cos(theta))      [equivalent volts]
  swing  theta'' = -(g/l) sin(theta) - d(omega) - (x''/l) cos(theta)

* ``u``      voltage written to the amplifier. In servo segments it is recomputed every 10 ms by an exact
             replica of the rig's discrete servo (``rig.RigCore._servo``: P on the reference error with
             the hold deadband, D on the filtered velocity, clamped integrator, feed-forward, voltage
             clip), so the model runs in closed loop exactly like the rig. In open-loop segments (voltage
             steps) the logged voltage is replayed. ``delay`` samples of actuator dead time.
* ``m``      moving mass in V s^2/m (M_total / k_f); ``kappa = r l m`` (0 <= r < r_max) the pendulum
             reaction m_p l_c / k_f; both equations are solved together every step.
* ``F``      cart friction ``tanh(v/v_s) * max(g(|v|, sign v) + ripple(s), 0)``; ``g >= 0`` so friction
             never adds energy; ``ripple`` is a Fourier series in s with period ``ripple_period``
             (the 10.4 cm spatial ripple of the rail). The identified law g is one of
               ``cv``        Coulomb + viscous per direction                         (4 parameters)
               ``stribeck``  Coulomb + viscous + Stribeck peak per direction         (7)
               ``ts``        PI-TS: triangular memberships over |v| with shared learned knots and one
                             consequent per rule and direction                       (3K - 2)
               ``nn``        one hidden tanh layer of H units on (|v|/V, sign v)     (4H + 1)
* ``d``      swing damping: the laws of ``model.py`` (constant, parametric, PI-TS, neural)
* offsets    one zero offset of the angle sensor per session (the hanging angle is not exactly 0)

Joint models pair a friction law with a damping law of the same kind: ``const`` (cv + constant d),
``parametric`` (stribeck + parametric d), ``ts_K{K}`` (PI-TS with K rules in both equations) and
``nn_H{H}`` (networks with H units in both).

Fitting
  stage 1  equation error (no simulation, seconds). The cart equation on the moving samples, with
           Savitzky-Golay derivatives of s and theta, chooses the actuator delay and starts every
           friction law; the swing equation starts every damping law and the session offsets. PI-TS
           tries the partitions of eq. (24), the networks several random starts; the best start goes on.
  stage 2  output error: free-run closed-loop simulation of every record from its measured initial
           state (RK4, ``substeps`` per sample, ZOH input) and
             J = (1/E) sum_e (1/N_e) sum_n [((s^-s)/sig_s)^2 + ((th^-th)/sig_th)^2 + ((u^-u)/sig_u)^2] + lam R
           compared every ``every``-th sample (the u term only where the servo computes u), minimised
           by ``model.fit_lm`` (Levenberg-Marquardt, central differences, decreasing steps only).
  selection smallest K (H) whose validation objective is within ``selection_tolerance`` of the best.

Records: swing experiments (splits id/val/test) from the release for at most ``max_seconds``; friction
experiments cut into windows of ``window_s`` (every ``val_every``-th window validates). Breakaway ramps
are left out by default: a static friction law cannot follow stiction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from .model import DEG, ConstantLaw, Law, NeuralLaw, ParametricLaw, TriangularLaw, _logit, _sigmoid, fit_lm

G = 9.81
SERVO_SEGS = (2, 3, 4, 6, 7, 8)       # hold, move, traj, ramp/volts (their servo brake), brake
OPEN_SEGS = (6, 7)                    # ramp, volts: open loop while no reference is active
RAMP_SEG = 6
MAX_DELAY = 4
ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
@dataclass
class JointPrep:
    max_seconds: float = 30.0          # swing records: seconds after the release
    window_s: float = 20.0             # friction experiments: window length
    min_window_s: float = 4.0
    val_every: int = 3                 # every n-th friction window is a validation window
    sg_window: int = 21
    sg_order: int = 3
    theta0_samples: int = 5
    include_breakaway: bool = False    # FR_BREAK voltage ramps (stiction)
    # smoothing/differentiation filters (crane_ident/filters.py): {"theta": ..., "s": ...} or one filter for both;
    # None: Savitzky-Golay with sg_window, sg_order
    filter: dict | None = None

    def filter_cfg(self) -> dict:
        """The filter set {"theta": ..., "s": ...}."""
        from .filters import normalize_set, savgol_set
        return normalize_set(self.filter) if self.filter else savgol_set(self.sg_window, self.sg_order)


@dataclass
class JointConfig:
    K_list: tuple[int, ...] = (2, 3, 5)
    H_list: tuple[int, ...] = (2, 3, 5)
    powers: tuple[float, ...] = (1.0, 2.0, 3.0)
    nn_starts: int = 3
    harmonics: int = 1                 # ripple harmonics (0 = no position dependence)
    ripple_period: float = 0.104       # m
    sigma_s: float = 0.001             # m
    sigma_theta: float = 0.002         # rad
    sigma_u: float = 0.1               # V
    lam: float = 1e-4
    substeps: int = 2
    every: int = 5                     # output-error residuals every n-th sample
    max_iter: int = 60                 # stage 2 (joint output error)
    max_iter_eq: int = 80              # stage 1 (equation error)
    delay: int | None = None           # actuator delay [samples]; None = from the equation error
    v_min_eq: float = 0.01             # cart equation error on samples with |v| above this
    vs0: float = 0.01                  # initial friction smoothing speed [m/s]
    vs_min: float = 0.005
    vs_max: float = 0.05
    r_max: float = 0.5
    l: float = 0.8
    dmin: float = 0.001
    dmax: float = 2.0
    delta: float = 0.005
    gmin: float = 0.0                  # bounds of the learned friction laws [V]
    gmax: float = 6.0
    selection_tolerance: float = 1.01
    workers: int = 0
    seed: int = 0
    progress_seconds: float = 20.0

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
@dataclass
class JointRecord:
    """One closed-loop stretch of a recording: measured outputs, servo references and initial state."""

    name: str
    split: str
    dt: float
    s: np.ndarray                 # measured rail position [m]
    theta: np.ndarray             # measured swing angle [rad] (sign-corrected)
    u: np.ndarray                 # logged command voltage [V]
    s_ref: np.ndarray             # servo reference (0 where no servo)
    v_ref: np.ndarray
    ff: np.ndarray                # servo feed-forward from the references [V]
    servo: np.ndarray             # bool: the servo computes u at this sample (else u is replayed)
    hold: np.ndarray              # bool: hold segment (deadband active)
    reset: np.ndarray             # bool: integrator reset (servo after open loop)
    x0: tuple[float, float, float, float]       # s, v, theta (measured), omega
    ctrl0: tuple[float, float, float]           # s, v_est, integrator of the previous tick
    uhist: np.ndarray             # logged voltage of the MAX_DELAY previous ticks (oldest first)
    gains: dict[str, float]
    session: int = 0
    kind: str = ""
    group: str = ""
    deriv: dict[str, np.ndarray] = field(default_factory=dict)   # v, a, om, al (Savitzky-Golay)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.s.shape[0])

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) * self.dt


def _default_settings() -> dict:
    p = ROOT / "settings" / "rig_settings.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def servo_gains(settings: dict) -> dict[str, float]:
    sv = settings.get("servo") or _default_settings().get("servo", {})
    lim = (settings.get("limits") or _default_settings().get("limits", {})).get("max_voltage", 10.0)
    return {"kp": float(sv["kp"]), "kd": float(sv["kd"]), "ki": float(sv["ki"]), "i_limit": float(sv["i_limit_v"]),
            "deadband": float(sv["deadband_m"]), "alpha": float(sv["v_filter_alpha"]), "umax": float(lim)}


def feedforward(sv: dict, s, v, a) -> np.ndarray:
    """Vectorised ``RigCore._ff``: mass, viscous, Coulomb and position-profile feed-forward."""
    s, v, a = (np.asarray(x, dtype=float) for x in (s, v, a))
    pos = v >= 0
    th = np.tanh(v / max(float(sv["ff_coulomb_speed"]), 1e-6))
    out = (float(sv["ff_mass"]) * a + np.where(pos, sv["ff_viscous_pos"], sv["ff_viscous_neg"]) * v
           + np.where(pos, sv["ff_coulomb_pos"], sv["ff_coulomb_neg"]) * th)
    px = sv.get("ff_profile_x") or []
    if px and len(sv.get("ff_profile_pos", [])) == len(px) and len(sv.get("ff_profile_neg", [])) == len(px):
        prof = np.where(pos, np.interp(s, px, sv["ff_profile_pos"]), np.interp(s, px, sv["ff_profile_neg"]))
        out = out + np.where(np.abs(v) > 1e-4, prof * th, 0.0)
    return out


def _sg(x, dt, deriv, window, order):
    from scipy.signal import savgol_filter
    w = min(window, (len(x) // 2) * 2 - 1)
    if w <= order:
        g = np.gradient(x, dt)
        return g if deriv == 1 else np.gradient(g, dt)
    return savgol_filter(x, w, order, deriv=deriv, delta=dt, mode="interp")


def _contiguous(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of the True stretches."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def run_records(run: dict, prep: JointPrep = JointPrep(), *, theta_sign: float = 1.0, session: int = 0,
                session_name: str = "") -> list[JointRecord]:
    """Joint records of one recording (``dataset.load_run`` output)."""
    from .dataset import recording_parameters, release_index
    meta, d = run["meta"], run["data"]
    spec = meta["spec"]
    split = spec.get("split")
    if split not in ("id", "val", "test", "friction"):
        return []
    dt = float(meta.get("dt", 0.01))
    settings = meta.get("settings") or {}
    sv = settings.get("servo") or _default_settings().get("servo")
    gains = servo_gains(settings)
    s = np.asarray(d["s"], dtype=float)
    th = theta_sign * np.asarray(d["theta"], dtype=float)
    u = np.asarray(d["volts"], dtype=float)
    seg = np.nan_to_num(np.asarray(d["seg"], dtype=float)).astype(int)
    s_ref, v_ref, a_ref = (np.asarray(d[k], dtype=float) for k in ("s_ref", "v_ref", "a_ref"))
    v_est = np.asarray(d["v_est"], dtype=float)
    n = len(s)
    if n < 50:
        return []
    ref_ok = np.isfinite(s_ref) & np.isfinite(v_ref) & np.isfinite(a_ref)
    # A row logs the state *after* its tick: a segment that ends during tick k (a ``segment_done`` event at
    # k) already shows the next segment in row k, so that tick ran the segment of row k-1 (programs started
    # by a command begin between ticks and need no shift). In open-loop segments the servo brake runs from
    # the tick after the reference appears (that tick still outputs 0 V).
    done_k = {int(ev["k"]) for ev in meta.get("events", []) if ev.get("type") in ("segment_done", "program_done")
              and ev.get("k") is not None}
    ticks = np.asarray(d["k"], dtype=float) if "k" in d else np.arange(len(seg), dtype=float)
    done_row = np.isin(np.nan_to_num(ticks, nan=-1).astype(np.int64), list(done_k)) if done_k else np.zeros(len(seg), bool)
    seg_used = np.where(done_row, np.concatenate([seg[:1], seg[:-1]]), seg)
    prev_ok = np.concatenate([[False], ref_ok[:-1]])
    open_seg = np.isin(seg, OPEN_SEGS)
    servo = ref_ok & np.isin(seg, SERVO_SEGS) & (~open_seg | prev_ok)
    replay = open_seg & ~servo
    if not prep.include_breakaway:
        replay &= seg != RAMP_SEG
    finite = np.isfinite(s) & np.isfinite(th) & np.isfinite(u) & np.isfinite(v_est)
    usable = (servo | replay) & finite
    sr, vr, ar = (np.where(servo, x, 0.0) for x in (s_ref, v_ref, a_ref))
    ff = np.where(servo, feedforward(sv, sr, vr, ar), 0.0)
    hold = seg_used == 2
    reset = servo & np.concatenate([[False], replay[:-1]])
    # integrator of every servo tick, reconstructed from the logged voltage (u = P + D + I + FF)
    e = sr - s
    db = gains["deadband"]
    e_eff = np.where(hold, np.where(np.abs(e) < db, 0.0, e - np.copysign(db, e)), e)
    integ = np.where(servo, np.clip(u - (gains["kp"] * e_eff + gains["kd"] * (vr - v_est) + ff),
                                    -gains["i_limit"], gains["i_limit"]), 0.0)
    integ = np.nan_to_num(integ)
    # integrator resets the log does not mark (every new program starts with I = 0, e.g. at the release):
    # the reconstructed integrator equals one increment from zero instead of continuing the recursion
    inc = np.where(hold & (np.abs(e) < db), 0.0, gains["ki"] * np.nan_to_num(e) * dt)
    lim_i = gains["i_limit"]
    cont = np.clip(np.concatenate([[0.0], integ[:-1]]) + inc, -lim_i, lim_i)
    fresh = np.clip(inc, -lim_i, lim_i)
    prev_servo = np.concatenate([[False], servo[:-1]])
    reset |= servo & prev_servo & (np.abs(integ - cont) > 0.02) & (np.abs(integ - fresh) < 0.02)
    sf, thf = np.nan_to_num(s), np.nan_to_num(th)
    from .filters import derivatives
    s_s, s_v, s_a = derivatives(sf, dt, prep.filter_cfg()["s"])
    th_s, th_om, th_al = derivatives(thf, dt, prep.filter_cfg()["theta"])
    deriv_full = {"v": s_v, "a": s_a, "om": th_om, "al": th_al}
    rep = int(meta.get("rep", 1))
    # unique over sessions: experiment, repetition and the session date
    base = f"{spec['id']}_r{rep:02d}" + (f"@{session_name[:8]}" if session_name else "")
    excitation = spec.get("excitation", {}).get("type", "")

    def make(k0, k1, name, rsplit, th0, om0):
        uh = u[max(0, k0 - MAX_DELAY):k0]
        uh = np.concatenate([np.full(MAX_DELAY - len(uh), uh[0] if len(uh) else 0.0), uh])
        sl = slice(k0, k1)
        return JointRecord(
            name=name, split=rsplit, dt=dt, s=s[sl].copy(), theta=th[sl].copy(), u=u[sl].copy(),
            s_ref=sr[sl].copy(), v_ref=vr[sl].copy(), ff=ff[sl].copy(), servo=servo[sl].copy(),
            hold=hold[sl].copy(), reset=reset[sl].copy(),
            x0=(float(s[k0]), float(deriv_full["v"][k0]), float(th0), float(om0)),
            ctrl0=(float(s[k0 - 1]), float(v_est[k0 - 1]), float(integ[k0 - 1])), uhist=uh, gains=gains,
            session=session, kind=excitation, group=spec["id"],
            deriv={k: v[sl].copy() for k, v in deriv_full.items()},
            meta={"file": meta.get("file"), "session": session_name, "title": spec.get("title", ""), "rep": rep,
                  "k0": int(k0), "theta_sign": theta_sign, "settings_servo": sv,
                  **recording_parameters(meta)})

    out = []
    if split in ("id", "val", "test"):
        k0 = release_index(meta)
        if k0 is None or k0 < 1 or k0 >= n - 50 or not usable[k0]:
            return []
        k1 = min(n, k0 + int(round(prep.max_seconds / dt)) + 1)
        bad = np.flatnonzero(~usable[k0:k1])
        if bad.size:
            k1 = k0 + int(bad[0])
        if k1 - k0 < 50:
            return []
        if (meta.get("accepted_release") or {}).get("moving"):    # start moved into the motion (fix.py)
            out.append(make(k0, k1, base, split, float(th_s[k0]),
                            float(deriv_full["om"][k0])))
        else:
            lo = max(0, k0 - prep.theta0_samples + 1)
            out.append(make(k0, k1, base, split, float(np.mean(th[lo:k0 + 1])), 0.0))
        return out
    # friction experiment: windows of the usable stretches
    W, Wmin = int(round(prep.window_s / dt)), int(round(prep.min_window_s / dt))
    i = 0
    for a, b in _contiguous(usable):
        a = max(a, 1)
        for k0 in range(a, b, W):
            k1 = min(b, k0 + W)
            if b - k1 < Wmin:          # a short tail joins this window
                k1 = b
            if k1 - k0 < Wmin:
                continue
            quiet = (np.max(np.abs(vr[k0:k1])) < 0.005 and not replay[k0:k1].any()
                     and np.ptp(th[k0:k1]) < math.radians(0.3))
            if not quiet:
                rsplit = "val" if prep.val_every and i % prep.val_every == prep.val_every - 1 else "id"
                wname = base.replace("@", f"_w{i:02d}@") if "@" in base else f"{base}_w{i:02d}"
                out.append(make(k0, k1, wname, rsplit, float(thf[k0]), float(deriv_full["om"][k0])))
                i += 1
            if k1 == b:
                break
    return out


def theta_sign_check(runs: Sequence[dict], l: float = 0.8, prep: JointPrep = JointPrep()) -> dict[str, Any]:
    """Sign of the angle relative to the cart: regress theta'' + (g/l) sin(theta) + c omega on a cos(theta).

    With the right sign the coefficient is -1/l (the load lags the cart); ``k_l`` = coefficient * l is
    then about -1. A positive ``k_l`` means the angle was recorded with the wrong ``theta_sign``."""
    from .dataset import release_index
    X, Y = [], []
    for run in runs:
        meta, d = run["meta"], run["data"]
        dt = float(meta.get("dt", 0.01))
        s = np.nan_to_num(np.asarray(d["s"], dtype=float))
        th = np.nan_to_num(np.asarray(d["theta"], dtype=float))
        if len(s) < 50:
            continue
        from .filters import derivatives
        a = derivatives(s, dt, prep.filter_cfg()["s"])[2]
        _, om, al = derivatives(th, dt, prep.filter_cfg()["theta"])
        k0 = release_index(meta) if meta["spec"].get("split") in ("id", "val", "test") else 0
        if k0 is None:
            continue
        sl = slice(k0 + 25, len(s) - 25)
        X.append(np.c_[a[sl] * np.cos(th[sl]), om[sl]])
        Y.append(al[sl] + G / l * np.sin(th[sl]))
    if not X:
        return {"k_l": None, "sign": 1.0, "n": 0}
    X, Y = np.vstack(X), np.concatenate(Y)
    excited = np.abs(X[:, 0]) > 0.05
    if excited.sum() < 200:
        return {"k_l": None, "sign": 1.0, "n": int(excited.sum())}
    coef = np.linalg.lstsq(X[excited], Y[excited], rcond=None)[0]
    k_l = float(coef[0] * l)
    return {"k_l": k_l, "sign": -1.0 if k_l > 0.3 else 1.0, "n": int(excited.sum())}


def load_joint_records(paths, prep: JointPrep = JointPrep(), *, l: float = 0.8, theta_sign: str = "auto",
                       backend: str | None = None, log=print) -> tuple[list[JointRecord], dict[str, Any]]:
    """Joint records of every recording under ``paths``, one session per folder. ``theta_sign``:
    ``auto`` corrects a session whose angle sign is reversed (see ``theta_sign_check``), ``keep`` never."""
    from .dataset import find_runs, load_run
    files = find_runs(paths)
    by_session: dict[str, list[dict]] = {}
    for f in files:
        run = load_run(f)
        if backend and run["meta"].get("backend") != backend:
            continue
        by_session.setdefault(f.parent.name, []).append(run)
    records: list[JointRecord] = []
    sessions = {}
    for si, (name, runs) in enumerate(sorted(by_session.items())):
        chk = theta_sign_check(runs, l, prep)
        sign = chk["sign"] if theta_sign == "auto" else 1.0
        sessions[name] = {"index": si, "runs": len(runs), "theta_check": chk, "theta_sign_applied": sign}
        if chk["k_l"] is not None:
            log(f"  session {name}: angle-sign check k*l = {chk['k_l']:+.2f} (expected about -1)"
                + ("  -> angle NEGATED (recorded with the wrong theta_sign)" if sign < 0 else
                   ("  -> REVERSED, not corrected (--theta-sign keep)" if chk["sign"] < 0 else "")))
        n0 = len(records)
        for run in runs:
            try:
                records += run_records(run, prep, theta_sign=sign, session=si, session_name=name)
            except Exception as error:     # noqa: BLE001
                log(f"  skip {run['path'].name}: {error}")
        sessions[name]["records"] = len(records) - n0
    order = {"id": 0, "val": 1, "test": 2}
    records.sort(key=lambda r: (order.get(r.split, 3), r.session, r.name))
    return records, sessions


# ----------------------------------------------------------------------------------------------
# Friction laws g(|v|, direction) >= 0 [V]
# ----------------------------------------------------------------------------------------------
def _exp(q):
    return np.exp(np.clip(q, -30.0, 5.0))


class FrictionLaw:
    name = "friction"
    n_params = 0

    def evaluator(self, P):
        raise NotImplementedError

    def regularization(self, P):
        return np.zeros((np.atleast_2d(P).shape[0], 0))

    def curve(self, p, z, positive: bool) -> np.ndarray:
        z = np.asarray(z, dtype=float)[None, :]
        return self.evaluator(np.atleast_2d(p)).g(z, np.full(z.shape, positive))[0]

    def describe(self, p) -> dict[str, Any]:
        return {"params": [float(v) for v in np.ravel(p)]}


class CVLaw(FrictionLaw):
    """g = c_dir + b_dir |v| (Coulomb + viscous per direction)."""

    name = "cv"
    n_params = 4

    def coef(self, P):
        E = _exp(np.atleast_2d(P)[:, :4])
        return E[:, 0], E[:, 1], E[:, 2], E[:, 3]

    def evaluator(self, P):
        cp, cn, bp, bn = (x[:, None] for x in self.coef(P))

        class _E:
            @staticmethod
            def g(z, pos):
                return np.where(pos, cp + bp * z, cn + bn * z)
        return _E()

    @staticmethod
    def init_params(cp, cn, bp, bn):
        return np.log(np.maximum([cp, cn, bp, bn], 1e-3))

    def describe(self, p):
        cp, cn, bp, bn = (float(x[0]) for x in self.coef(p))
        return {"coulomb_pos": cp, "coulomb_neg": cn, "viscous_pos": bp, "viscous_neg": bn}


class StribeckLaw(FrictionLaw):
    """g = c + (s - c) exp(-(|v|/v_st)^2) + b |v| per direction, s = c (1 + e^q) >= c."""

    name = "stribeck"
    n_params = 7
    VST = (0.002, 0.1)

    def coef(self, P):
        P = np.atleast_2d(P)
        c = _exp(P[:, 0:2])
        b = _exp(P[:, 2:4])
        st = c * (1.0 + _exp(P[:, 4:6]))
        vst = self.VST[0] + (self.VST[1] - self.VST[0]) * _sigmoid(P[:, 6])
        return c, b, st, vst

    def evaluator(self, P):
        c, b, st, vst = self.coef(P)
        iv = (1.0 / vst)[:, None]
        cp, cn, bp, bn, sp, sn = (x[:, None] for x in (c[:, 0], c[:, 1], b[:, 0], b[:, 1], st[:, 0], st[:, 1]))

        class _E:
            @staticmethod
            def g(z, pos):
                ex = np.exp(-(z * iv) ** 2)
                return np.where(pos, cp + (sp - cp) * ex + bp * z, cn + (sn - cn) * ex + bn * z)
        return _E()

    def init_params(self, cp, cn, bp, bn, peak=0.2, vst=0.012):
        q = _logit((vst - self.VST[0]) / (self.VST[1] - self.VST[0]))
        return np.concatenate([np.log(np.maximum([cp, cn, bp, bn], 1e-3)), [math.log(peak)] * 2, [q]])

    def describe(self, p):
        c, b, st, vst = self.coef(p)
        return {"coulomb_pos": float(c[0, 0]), "coulomb_neg": float(c[0, 1]), "viscous_pos": float(b[0, 0]),
                "viscous_neg": float(b[0, 1]), "static_pos": float(st[0, 0]), "static_neg": float(st[0, 1]),
                "v_stribeck": float(vst[0])}


def _softmax_knots(R, K, V, delta):
    B = R.shape[0]
    r = np.concatenate([R, np.zeros((B, 1))], axis=1)
    r = r - r.max(axis=1, keepdims=True)
    p = np.exp(r)
    p /= p.sum(axis=1, keepdims=True)
    gaps = delta + (V - (K - 1) * delta) * p
    xi = np.concatenate([np.zeros((B, 1)), np.cumsum(gaps, axis=1)], axis=1)
    xi[:, -1] = V
    return xi


class TSFrictionLaw(FrictionLaw):
    """PI-TS friction: g_dir(|v|) = sum_j mu_j(|v|; xi) eta_j^dir, triangular memberships on [0, V] with
    shared knots (learned through a softmax of the gaps, as eq. (21)), constant beyond V."""

    name = "ts"

    def __init__(self, K: int, V: float, *, gmin=0.0, gmax=6.0, delta=0.002, learn_knots=True, knots=None):
        if K < 2:
            raise ValueError("K must be >= 2")
        self.K, self.V = int(K), float(V)
        self.gmin, self.gmax, self.delta = float(gmin), float(gmax), float(delta)
        self.learn_knots = bool(learn_knots) and K > 2
        self.fixed_knots = np.linspace(0, self.V, self.K) if knots is None else np.asarray(knots, dtype=float)
        self.n_params = 2 * self.K + (self.K - 2 if self.learn_knots else 0)

    def eta(self, P):
        P = np.atleast_2d(P)
        K = self.K
        f = self.gmin + (self.gmax - self.gmin) * _sigmoid(P[:, :2 * K])
        return f[:, :K], f[:, K:]

    def knots(self, P):
        P = np.atleast_2d(P)
        if not self.learn_knots:
            return np.broadcast_to(self.fixed_knots, (P.shape[0], self.K)).copy()
        return _softmax_knots(P[:, 2 * self.K:], self.K, self.V, self.delta)

    def evaluator(self, P):
        ep, en = self.eta(P)
        xi = self.knots(P)
        left = xi[:, None, :-1]
        inv = (1.0 / np.maximum(np.diff(xi, axis=1), 1e-12))[:, None, :]
        sp, sn = np.diff(ep, axis=1), np.diff(en, axis=1)
        bp, bn = ep[:, :1], en[:, :1]

        class _E:
            @staticmethod
            def g(z, pos):
                ramps = np.clip((z[:, :, None] - left) * inv, 0.0, 1.0)
                gp = bp + np.einsum("bek,bk->be", ramps, sp)
                gn = bn + np.einsum("bek,bk->be", ramps, sn)
                return np.where(pos, gp, gn)
        return _E()

    def init_params(self, eta_pos, eta_neg, knots=None):
        span = self.gmax - self.gmin
        q = _logit((np.concatenate([np.broadcast_to(eta_pos, (self.K,)), np.broadcast_to(eta_neg, (self.K,))])
                    - self.gmin) / span)
        if not self.learn_knots:
            return q
        knots = self.fixed_knots if knots is None else np.asarray(knots, dtype=float)
        p = np.clip((np.diff(knots) - self.delta) / (self.V - (self.K - 1) * self.delta), 1e-9, None)
        r = np.log(p) - np.log(p[-1])
        return np.concatenate([q, r[:-1]])

    def regularization(self, P):
        ep, en = self.eta(P)
        w = (self.gmax - self.gmin) * np.sqrt(np.diff(self.knots(P), axis=1) / self.V)
        return np.concatenate([np.diff(ep, axis=1) / w, np.diff(en, axis=1) / w], axis=1)

    def describe(self, p):
        ep, en = self.eta(p)
        return {"K": self.K, "V": self.V, "learn_knots": self.learn_knots, "xi": self.knots(p)[0].tolist(),
                "eta_pos": ep[0].tolist(), "eta_neg": en[0].tolist()}


class NNFrictionLaw(FrictionLaw):
    """g = gmin + (gmax - gmin) sigmoid(b2 + sum_j w2_j tanh(w1_j |v|/V + c1_j sign(v) + b1_j))."""

    name = "nn"

    def __init__(self, H: int, V: float, *, gmin=0.0, gmax=6.0, weight_scale=10.0):
        self.H, self.V = int(H), float(V)
        self.gmin, self.gmax, self.weight_scale = float(gmin), float(gmax), float(weight_scale)
        self.n_params = 4 * self.H + 1

    def _split(self, P):
        P = np.atleast_2d(P)
        H = self.H
        return P[:, :H], P[:, H:2 * H], P[:, 2 * H:3 * H], P[:, 3 * H:4 * H], P[:, 4 * H]

    def evaluator(self, P):
        w1, c1, b1, w2, b2 = self._split(P)
        w1, c1, b1, w2 = (x[:, None, :] for x in (w1, c1, b1, w2))
        b2 = b2[:, None]
        lo, span, V = self.gmin, self.gmax - self.gmin, self.V

        class _E:
            @staticmethod
            def g(z, pos):
                x = (np.minimum(z, V) / V)[:, :, None]
                sd = np.where(pos, 1.0, -1.0)[:, :, None]
                q = (np.tanh(x * w1 + sd * c1 + b1) * w2).sum(axis=2) + b2
                return lo + span * _sigmoid(q)
        return _E()

    def init_params(self, g0: float, rng: np.random.Generator):
        H = self.H
        w1 = rng.choice([-1.0, 1.0], H) * rng.uniform(2.0, 6.0, H)
        b1 = -w1 * (np.arange(H) + rng.uniform(0.2, 0.8, H)) / H
        c1 = rng.normal(0.0, 0.5, H)
        w2 = rng.normal(0.0, 0.3, H)
        b2 = _logit((g0 - self.gmin) / (self.gmax - self.gmin))
        return np.concatenate([w1, c1, b1, w2, [b2]])

    def regularization(self, P):
        w1, c1, _, w2, _ = self._split(P)
        return np.concatenate([w1, c1, w2], axis=1) / self.weight_scale

    def describe(self, p):
        w1, c1, b1, w2, b2 = (np.ravel(x) for x in self._split(p))
        return {"H": self.H, "V": self.V, "w1": w1.tolist(), "c1": c1.tolist(), "b1": b1.tolist(),
                "w2": w2.tolist(), "b2": float(b2[0])}


def servo_from_measured(r: JointRecord) -> np.ndarray:
    """The servo replica of ``simulate_joint`` fed with the *measured* positions: reproduces the logged
    voltage up to its resolution if the replica matches the rig (a check of the closed-loop model)."""
    g = r.gains
    sprev, vest, integ = r.ctrl0
    u = np.empty(r.n)
    for k in range(r.n):
        s = r.s[k]
        vest = g["alpha"] * (s - sprev) / r.dt + (1.0 - g["alpha"]) * vest
        sprev = s
        if not r.servo[k]:
            u[k] = r.u[k]
            continue
        if r.reset[k]:
            integ = 0.0
        e = r.s_ref[k] - s
        inside = bool(r.hold[k]) and abs(e) < g["deadband"]
        e_eff = (0.0 if inside else e - math.copysign(g["deadband"], e)) if r.hold[k] else e
        integ = min(max(integ + (0.0 if inside else g["ki"] * e * r.dt), -g["i_limit"]), g["i_limit"])
        u[k] = min(max(g["kp"] * e_eff + g["kd"] * (r.v_ref[k] - vest) + integ + r.ff[k], -g["umax"]), g["umax"])
    return u


# ----------------------------------------------------------------------------------------------
# Joint model
# ----------------------------------------------------------------------------------------------
class JointModel:
    """Parameter layout: [log m, q_r, q_vs, ripple (2 h), offsets (sessions), friction, damping]."""

    def __init__(self, friction: FrictionLaw, damping: Law, *, l: float, n_sessions: int = 1, harmonics: int = 1,
                 ripple_period: float = 0.104, vs_min=0.005, vs_max=0.05, r_max=0.5, name: str = ""):
        self.friction, self.damping = friction, damping
        self.l, self.n_sessions, self.harmonics = float(l), int(n_sessions), int(harmonics)
        self.ripple_period = float(ripple_period)
        self.vs_min, self.vs_max, self.r_max = float(vs_min), float(vs_max), float(r_max)
        self.n_common = 3 + 2 * self.harmonics + self.n_sessions
        self.n_params = self.n_common + friction.n_params + damping.n_params
        self.name = name or f"{friction.name}+{damping.name}"

    def parts(self, P):
        P = np.atleast_2d(P)
        h, ns, nc = self.harmonics, self.n_sessions, self.n_common
        nf = self.friction.n_params
        return {"m": np.exp(np.clip(P[:, 0], -5.0, 3.0)),
                "r": self.r_max * _sigmoid(P[:, 1]),
                "vs": self.vs_min + (self.vs_max - self.vs_min) * _sigmoid(P[:, 2]),
                "ra": P[:, 3:3 + h], "rb": P[:, 3 + h:3 + 2 * h],
                "off": P[:, 3 + 2 * h:nc],
                "Pf": P[:, nc:nc + nf], "Pd": P[:, nc + nf:]}

    def init_params(self, *, m, kappa, vs, ripple_a=(), ripple_b=(), offsets=(), pf, pd) -> np.ndarray:
        r = min(max(kappa / (self.l * m), 1e-4), 0.9 * self.r_max)
        ra = np.zeros(self.harmonics)
        rb = np.zeros(self.harmonics)
        ra[:min(len(ripple_a), self.harmonics)] = list(ripple_a)[:self.harmonics]
        rb[:min(len(ripple_b), self.harmonics)] = list(ripple_b)[:self.harmonics]
        off = np.zeros(self.n_sessions)
        off[:min(len(offsets), self.n_sessions)] = list(offsets)[:self.n_sessions]
        vs = min(max(vs, self.vs_min * 1.01), self.vs_max * 0.99)
        return np.concatenate([[math.log(m), _logit(r / self.r_max),
                                _logit((vs - self.vs_min) / (self.vs_max - self.vs_min))], ra, rb, off,
                               np.asarray(pf, dtype=float), np.asarray(pd, dtype=float)])

    def regularization(self, P):
        pr = self.parts(P)
        return np.concatenate([self.friction.regularization(pr["Pf"]), self.damping.regularization(pr["Pd"])], axis=1)

    def ripple(self, p, s) -> np.ndarray:
        pr = self.parts(p)
        s = np.asarray(s, dtype=float)
        out = np.zeros_like(s)
        for h in range(self.harmonics):
            k = 2 * math.pi * (h + 1) / self.ripple_period
            out = out + pr["ra"][0, h] * np.cos(k * s) + pr["rb"][0, h] * np.sin(k * s)
        return out

    def describe(self, p) -> dict[str, Any]:
        pr = self.parts(p)
        m, r = float(pr["m"][0]), float(pr["r"][0])
        return {"model": self.name, "m_eq": m, "kappa": r * self.l * m, "r": r, "v_s": float(pr["vs"][0]),
                "ripple_period": self.ripple_period, "ripple_a": pr["ra"][0].tolist(),
                "ripple_b": pr["rb"][0].tolist(), "theta_offsets_deg": (pr["off"][0] * DEG).tolist(),
                "friction": self.friction.describe(pr["Pf"][0]), "damping": self.damping.describe(pr["Pd"][0])}


# ----------------------------------------------------------------------------------------------
# Closed-loop simulation
# ----------------------------------------------------------------------------------------------
class JointBatch:
    """Records padded to a common length, time-major for the simulation loop."""

    def __init__(self, records: Sequence[JointRecord], *, substeps: int = 2, delay: int = 0, every: int = 1):
        if not records:
            raise ValueError("No records")
        self.records = list(records)
        self.dt = float(records[0].dt)
        self.substeps, self.delay, self.every = int(substeps), int(delay), max(1, int(every))
        if not 0 <= self.delay <= MAX_DELAY:
            raise ValueError(f"delay must be in 0..{MAX_DELAY}")
        E = self.E = len(records)
        N = self.N = max(r.n for r in records)
        self.lengths = np.array([r.n for r in records])

        def tm(attr, fill=0.0, dtype=float):
            A = np.full((N, E), fill, dtype=dtype)
            for e, r in enumerate(records):
                A[:r.n, e] = getattr(r, attr)
            return A
        self.SREF, self.VREF, self.FF, self.ULOG = tm("s_ref"), tm("v_ref"), tm("ff"), tm("u")
        self.SERVO = tm("servo", False, bool)
        self.HOLD = tm("hold", False, bool)
        self.RESET = tm("reset", False, bool)
        x0 = np.array([r.x0 for r in records])
        c0 = np.array([r.ctrl0 for r in records])
        self.s0, self.v0, self.th0, self.om0 = x0.T
        self.sprev0, self.vest0, self.integ0 = c0.T
        self.uhist = np.array([r.uhist for r in records]).T          # (MAX_DELAY, E)
        self.session = np.array([r.session for r in records], dtype=int)
        gk = ("kp", "kd", "ki", "i_limit", "deadband", "alpha", "umax")
        self.gains = {k: np.array([r.gains[k] for r in records], dtype=float) for k in gk}
        # compared samples
        idx = np.arange(0, N, self.every)
        self.cmp_index = idx
        self.mask = np.zeros((E, idx.size), dtype=bool)
        self.umask = np.zeros((E, idx.size), dtype=bool)
        self.S = np.zeros((E, idx.size))
        self.TH = np.zeros((E, idx.size))
        self.U = np.zeros((E, idx.size))
        for e, r in enumerate(records):
            k = idx[idx < r.n]
            self.mask[e, :k.size] = True
            self.umask[e, :k.size] = r.servo[k]
            self.S[e, :k.size], self.TH[e, :k.size], self.U[e, :k.size] = r.s[k], r.theta[k], r.u[k]
        ncmp = np.maximum(self.mask.sum(axis=1), 1)
        self.weight = 1.0 / np.sqrt(E * ncmp)[:, None]


def simulate_joint(model: JointModel, P, batch: JointBatch):
    """Closed-loop simulation of every record for every parameter row: (s, theta, u), each (B, E, Ncmp)
    at the compared samples. Diverging trial rows give large finite outputs (the fit rejects them)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _simulate_joint(model, P, batch)


def _simulate_joint(model: JointModel, P, batch: JointBatch):
    P = np.atleast_2d(np.asarray(P, dtype=float))
    B, E, N, S, D = P.shape[0], batch.E, batch.N, batch.substeps, batch.delay
    pr = model.parts(P)
    m = pr["m"][:, None]
    r = pr["r"][:, None]
    kap = r * model.l * m
    ivs = (1.0 / pr["vs"])[:, None]
    gfun = model.friction.evaluator(pr["Pf"]).g
    dfun = model.damping.evaluator(pr["Pd"]).d
    H = model.harmonics
    ks = [2 * math.pi * (h + 1) / model.ripple_period for h in range(H)]
    ra = [pr["ra"][:, h:h + 1] for h in range(H)]
    rb = [pr["rb"][:, h:h + 1] for h in range(H)]
    off = pr["off"][:, batch.session] if model.n_sessions else np.zeros((B, E))
    gl, il = G / model.l, 1.0 / model.l
    dt = batch.dt
    h_ = dt / S
    h2, h6 = 0.5 * h_, h_ / 6.0
    sin, cos, tanh, where = np.sin, np.cos, np.tanh, np.where
    gn = batch.gains
    kp, kd, ki, ilim, db, alpha, umax = (gn[k] for k in ("kp", "kd", "ki", "i_limit", "deadband", "alpha", "umax"))

    def tile(x):
        return np.broadcast_to(x, (B, E)).astype(float).copy()
    s, v, om = tile(batch.s0), tile(batch.v0), tile(batch.om0)
    th = batch.th0[None, :] - off
    sprev, vest, integ = tile(batch.sprev0), tile(batch.vest0), tile(batch.integ0)
    ubuf = [tile(batch.uhist[MAX_DELAY - D + j]) for j in range(D)]
    nc = batch.cmp_index.size
    out_s, out_th, out_u = np.empty((B, E, nc)), np.empty((B, E, nc)), np.empty((B, E, nc))

    def accel(s_, v_, th_, om_, u_):
        sn, c = sin(th_), cos(th_)
        d = dfun(om_)
        g = gfun(np.abs(v_), v_ >= 0)
        if H:
            rip = ra[0] * cos(ks[0] * s_) + rb[0] * sin(ks[0] * s_)
            for j in range(1, H):
                rip = rip + ra[j] * cos(ks[j] * s_) + rb[j] * sin(ks[j] * s_)
            g = np.maximum(g + rip, 0.0)
        acc = (u_ - tanh(v_ * ivs) * g + kap * (om_ * om_ * sn + c * (gl * sn + d))) / (m * (1.0 - r * c * c))
        return acc, -gl * sn - d - il * acc * c

    every = batch.every
    j = 0
    idt = 1.0 / dt
    for n in range(N):
        # --- the rig's servo tick (RigCore.tick / _servo)
        vest = alpha * (s - sprev) * idt + (1.0 - alpha) * vest
        sprev = s
        srv = batch.SERVO[n]
        e = batch.SREF[n] - s
        hold = batch.HOLD[n]
        inside = hold & (np.abs(e) < db)
        e_eff = where(hold, where(inside, 0.0, e - np.copysign(db, e)), e)
        integ = where(batch.RESET[n], 0.0, integ)
        integ = where(srv, np.clip(integ + where(inside, 0.0, ki * e * dt), -ilim, ilim), integ)
        u = where(srv, kp * e_eff + kd * (batch.VREF[n] - vest) + integ + batch.FF[n], batch.ULOG[n])
        u = np.clip(u, -umax, umax)
        if n % every == 0:
            out_s[:, :, j], out_th[:, :, j], out_u[:, :, j] = s, th + off, u
            j += 1
        if n == N - 1:
            break
        if D:
            ubuf.append(u)
            ua = ubuf.pop(0)
        else:
            ua = u
        # --- plant over one sample, ZOH input, RK4
        for _ in range(S):
            a1, b1 = accel(s, v, th, om, ua)
            s2, v2, t2, o2 = s + h2 * v, v + h2 * a1, th + h2 * om, om + h2 * b1
            a2, b2 = accel(s2, v2, t2, o2, ua)
            s3, v3, t3, o3 = s + h2 * v2, v + h2 * a2, th + h2 * o2, om + h2 * b2
            a3, b3 = accel(s3, v3, t3, o3, ua)
            s4, v4, t4, o4 = s + h_ * v3, v + h_ * a3, th + h_ * o3, om + h_ * b3
            a4, b4 = accel(s4, v4, t4, o4, ua)
            s = s + h6 * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v = v + h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            th = th + h6 * (om + 2.0 * o2 + 2.0 * o3 + o4)
            om = om + h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        np.clip(v, -5.0, 5.0, out=v)
        np.clip(om, -60.0, 60.0, out=om)
        np.clip(s, -10.0, 10.0, out=s)
    for A, big in ((out_s, 10.0), (out_th, 10.0), (out_u, 100.0)):
        bad = ~np.isfinite(A)
        if bad.any():
            A[bad] = big
    return out_s, out_th, out_u


class JointObjective:
    """Output-error residuals of the joint model (duck-typed for ``model.fit_lm``)."""

    def __init__(self, model: JointModel, batch: JointBatch, *, sigma_s=0.001, sigma_theta=0.002, sigma_u=0.1,
                 lam=1e-4):
        self.law, self.batch, self.plant = model, batch, None
        self.sig = (float(sigma_s), float(sigma_theta), float(sigma_u))
        self.lam = float(lam)
        self.evaluations = 0
        b = batch
        self._idx = [np.flatnonzero(b.mask.ravel()), np.flatnonzero(b.mask.ravel()), np.flatnonzero(b.umask.ravel())]

    def channels(self, P):
        """Weighted residuals per channel (s, theta, u), each (B, E, Ncmp), zero where not compared."""
        b = self.batch
        Sh, Th, Uh = simulate_joint(self.law, P, b)
        w = b.weight[None]
        return (((Sh - b.S[None]) / self.sig[0]) * w * b.mask[None], ((Th - b.TH[None]) / self.sig[1]) * w * b.mask[None],
                ((Uh - b.U[None]) / self.sig[2]) * w * b.umask[None])

    def residuals(self, P):
        P = np.atleast_2d(P)
        self.evaluations += P.shape[0]
        ch = self.channels(P)
        B = P.shape[0]
        r = np.concatenate([c.reshape(B, -1)[:, i] for c, i in zip(ch, self._idx)], axis=1)
        if self.lam > 0:
            reg = self.law.regularization(P)
            if reg.shape[1]:
                r = np.concatenate([r, math.sqrt(self.lam) * reg], axis=1)
        return r

    def value(self, P):
        r = self.residuals(P)
        return np.einsum("bm,bm->b", r, r)


# ----------------------------------------------------------------------------------------------
# Stage 1: equation error
# ----------------------------------------------------------------------------------------------
class _Wrap:
    """Minimal ``law`` for fit_lm's result bookkeeping."""

    def __init__(self, reg, describe=None):
        self._reg, self._describe = reg, describe

    def regularization(self, P):
        return self._reg(P)

    def describe(self, p):
        return self._describe(p) if self._describe else {}


class CartEqError:
    """Cart equation residual (m a + tanh(v/v_s) max(g + ripple, 0) - kappa(om^2 sin - al cos) - u_eff) / sig_u
    on moving samples. Parameters: [log m, q_r, ripple (2h), friction]."""

    def __init__(self, data: dict, friction: FrictionLaw, *, l, harmonics, ripple_period, vs, r_max, sigma_u, lam):
        self.d, self.friction = data, friction
        self.l, self.h, self.period, self.vs, self.r_max = l, harmonics, ripple_period, vs, r_max
        self.sig, self.lam = sigma_u, lam
        self.w = 1.0 / math.sqrt(max(len(data["a"]), 1))
        self.evaluations = 0
        self.plant = None
        self.n_common = 2 + 2 * harmonics
        self.law = _Wrap(lambda P: friction.regularization(np.atleast_2d(P)[:, self.n_common:]))

    def predict_u(self, P):
        P = np.atleast_2d(P)
        d, h = self.d, self.h
        m = np.exp(np.clip(P[:, :1], -5, 3))
        kap = self.r_max * _sigmoid(P[:, 1:2]) * self.l * m
        g = self.friction.evaluator(P[:, self.n_common:]).g(np.abs(d["v"])[None], (d["v"] >= 0)[None])
        for j in range(h):
            k = 2 * math.pi * (j + 1) / self.period
            g = g + P[:, 2 + j:3 + j] * np.cos(k * d["s"])[None] + P[:, 2 + h + j:3 + h + j] * np.sin(k * d["s"])[None]
        g = np.maximum(g, 0.0)
        return m * d["a"][None] + np.tanh(d["v"] / self.vs)[None] * g - kap * d["pend"][None]

    def residuals(self, P):
        P = np.atleast_2d(P)
        self.evaluations += P.shape[0]
        r = (self.predict_u(P) - self.d["u"][None]) / self.sig * self.w
        if self.lam > 0:
            reg = self.law.regularization(P)
            if reg.shape[1]:
                r = np.concatenate([r, math.sqrt(self.lam) * reg], axis=1)
        return r


class SwingEqError:
    """Swing equation residual al + (g/l) sin(th - off) + (a/l) cos(th - off) + d(om) on all samples.
    Parameters: [offsets (sessions), damping]."""

    def __init__(self, data: dict, damping: Law, *, l, n_sessions, lam):
        self.d, self.damping, self.l, self.ns, self.lam = data, damping, l, n_sessions, lam
        self.w = 1.0 / math.sqrt(max(len(data["al"]), 1))
        self.evaluations = 0
        self.plant = None
        self.law = _Wrap(lambda P: damping.regularization(np.atleast_2d(P)[:, self.ns:]))

    def residuals(self, P):
        P = np.atleast_2d(P)
        self.evaluations += P.shape[0]
        d = self.d
        th = d["th"][None] - P[:, :self.ns][:, d["session"]]
        dd = self.damping.evaluator(P[:, self.ns:]).d(np.broadcast_to(d["om"], (P.shape[0], d["om"].size)))
        r = (d["al"][None] + G / self.l * np.sin(th) + d["a"][None] / self.l * np.cos(th) + dd) * self.w
        if self.lam > 0:
            reg = self.law.regularization(P)
            if reg.shape[1]:
                r = np.concatenate([r, math.sqrt(self.lam) * reg], axis=1)
        return r


def _cart_samples(records, delay, v_min, stride, edge=12):
    keys = ("a", "v", "s", "pend", "u")
    out = {k: [] for k in keys}
    for r in records:
        if r.n < 3 * edge:
            continue
        d = r.deriv
        u_all = np.concatenate([r.uhist, r.u])               # index MAX_DELAY + k = sample k
        k = np.arange(edge, r.n - edge)
        ue = 0.5 * (u_all[MAX_DELAY + k - delay] + u_all[MAX_DELAY + k - delay - 1])
        th = r.theta
        pend = d["om"] ** 2 * np.sin(th) - d["al"] * np.cos(th)
        sel = np.abs(d["v"][k]) > v_min
        k, ue = k[sel], ue[sel]
        out["a"].append(d["a"][k])
        out["v"].append(d["v"][k])
        out["s"].append(r.s[k])
        out["pend"].append(pend[k])
        out["u"].append(ue)
    data = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    if stride > 1:
        data = {k: v[::stride] for k, v in data.items()}
    return data


def _swing_samples(records, stride, edge=12):
    keys = ("al", "om", "a", "th", "session")
    out = {k: [] for k in keys}
    for r in records:
        if r.n < 3 * edge:
            continue
        k = np.arange(edge, r.n - edge)
        out["al"].append(r.deriv["al"][k])
        out["om"].append(r.deriv["om"][k])
        out["a"].append(r.deriv["a"][k])
        out["th"].append(r.theta[k])
        out["session"].append(np.full(k.size, r.session))
    data = {k: np.concatenate(v) for k, v in out.items()}
    data["session"] = data["session"].astype(int)
    if stride > 1:
        data = {k: v[::stride] for k, v in data.items()}
    return data


def _cv_lstsq(data, vs, harmonics, period):
    """Linear least squares of the cart equation with Coulomb + viscous per direction."""
    v, s = data["v"], data["s"]
    pos = v >= 0
    t = np.tanh(v / vs)
    cols = [data["a"], t * pos, t * ~pos, v * pos, v * ~pos, -data["pend"]]
    for j in range(harmonics):
        k = 2 * math.pi * (j + 1) / period
        cols.append(t * np.cos(k * s))
    for j in range(harmonics):
        k = 2 * math.pi * (j + 1) / period
        cols.append(t * np.sin(k * s))
    X = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(X, data["u"], rcond=None)
    rms = float(np.sqrt(np.mean((X @ coef - data["u"]) ** 2)))
    return coef, rms


def _friction_family(kind: str, size: int | None, V: float, cfg: JointConfig, knots=None) -> FrictionLaw:
    if kind == "cv":
        return CVLaw()
    if kind == "stribeck":
        return StribeckLaw()
    if kind == "ts":
        return TSFrictionLaw(size, V, gmin=cfg.gmin, gmax=cfg.gmax, knots=knots)
    if kind == "nn":
        return NNFrictionLaw(size, V, gmin=cfg.gmin, gmax=cfg.gmax)
    raise ValueError(kind)


def _damping_family(kind: str, size: int | None, Omega: float, cfg: JointConfig, knots=None) -> Law:
    if kind == "constant":
        return ConstantLaw(cfg.dmin, cfg.dmax)
    if kind == "parametric":
        return ParametricLaw()
    if kind == "triangular":
        return TriangularLaw(size, Omega, learn_knots=True, knots=knots, dmin=cfg.dmin, dmax=cfg.dmax, delta=cfg.delta)
    if kind == "neural":
        return NeuralLaw(size, Omega, dmin=cfg.dmin, dmax=cfg.dmax)
    raise ValueError(kind)


def model_specs(cfg: JointConfig) -> list[dict]:
    specs = [{"name": "const", "friction": ("cv", None), "damping": ("constant", None), "family": "const"},
             {"name": "parametric", "friction": ("stribeck", None), "damping": ("parametric", None),
              "family": "parametric"}]
    specs += [{"name": f"ts_K{K}", "friction": ("ts", K), "damping": ("triangular", K), "family": "ts", "size": K}
              for K in cfg.K_list]
    specs += [{"name": f"nn_H{H}", "friction": ("nn", H), "damping": ("neural", H), "family": "nn", "size": H}
              for H in cfg.H_list]
    return specs


def stage1(records: Sequence[JointRecord], cfg: JointConfig, *, V: float, Omega: float, n_sessions: int,
           log=print) -> dict[str, Any]:
    """Equation-error starts for every friction and damping law; chooses the actuator delay."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    id_recs = [r for r in records if r.split == "id"]
    h, period = cfg.harmonics, cfg.ripple_period
    # --- actuator delay from Coulomb + viscous least squares
    delays = [cfg.delay] if cfg.delay is not None else list(range(0, MAX_DELAY))
    scan = {}
    for D in delays:
        data = _cart_samples(id_recs, D, cfg.v_min_eq, 1)
        if data["a"].size < 50:
            raise ValueError("Too few moving samples for the cart equation")
        scan[D] = _cv_lstsq(data, cfg.vs0, h, period)
    delay = min(scan, key=lambda D: scan[D][1])
    log(f"  actuator delay: " + ", ".join(f"{D}: {scan[D][1]:.4f} V" for D in scan) + f"  -> {delay} sample(s)")
    coef, rms_cv = scan[delay]
    m0 = float(max(coef[0], 0.05))
    cp, cn, bp, bn = (float(max(x, 1e-3)) for x in coef[1:5])
    kap0 = float(max(coef[5], 0.0))
    ra0, rb0 = coef[6:6 + h].tolist(), coef[6 + h:6 + 2 * h].tolist()
    log(f"  cart LS: m_eq={m0:.3f} V s2/m  Coulomb +{cp:.3f}/-{cn:.3f} V  viscous +{bp:.3f}/-{bn:.3f} V s/m  "
        f"kappa={kap0:.4f}  rms {rms_cv:.3f} V")
    cdata = _cart_samples(id_recs, delay, cfg.v_min_eq, max(1, sum(r.n for r in id_recs) // 60000))
    sdata = _swing_samples(id_recs, max(1, sum(r.n for r in id_recs) // 60000))

    def common0(m, kap):
        r = min(max(kap / (cfg.l * m), 1e-4), 0.9 * cfg.r_max)
        return np.concatenate([[math.log(m), _logit(r / cfg.r_max)], ra0, rb0])

    def cart_fit(law, pf0, label):
        obj = CartEqError(cdata, law, l=cfg.l, harmonics=h, ripple_period=period, vs=cfg.vs0, r_max=cfg.r_max,
                          sigma_u=cfg.sigma_u, lam=cfg.lam)
        res = fit_lm(obj, np.concatenate([common0(m0, kap0), pf0]), max_iter=cfg.max_iter_eq, label=label)
        rms = float(np.sqrt(np.mean((obj.predict_u(res.p)[0] - cdata["u"]) ** 2)))
        return {"p": res.p, "J": res.objective, "rms_V": rms, "iterations": res.iterations}

    def swing_fit(law, pd0, off0, label):
        obj = SwingEqError(sdata, law, l=cfg.l, n_sessions=n_sessions, lam=cfg.lam)
        res = fit_lm(obj, np.concatenate([off0, pd0]), max_iter=cfg.max_iter_eq, label=label)
        return {"p": res.p, "J": res.objective, "iterations": res.iterations}

    fr: dict[str, dict] = {}
    sw: dict[str, dict] = {}
    # friction laws
    cv = CVLaw()
    fr["cv"] = cart_fit(cv, cv.init_params(cp, cn, bp, bn), "eq cv")
    st = StribeckLaw()
    fr["stribeck"] = cart_fit(st, st.init_params(cp, cn, bp, bn), "eq stribeck")
    for K in cfg.K_list:
        best = None
        for pw in cfg.powers:
            knots = TriangularLaw.initial_partition(K, V, pw, 0.002)
            law = TSFrictionLaw(K, V, gmin=cfg.gmin, gmax=cfg.gmax, knots=knots)
            eta_p = np.clip(cp + bp * knots, cfg.gmin + 0.01, cfg.gmax - 0.01)
            eta_n = np.clip(cn + bn * knots, cfg.gmin + 0.01, cfg.gmax - 0.01)
            f = cart_fit(law, law.init_params(eta_p, eta_n, knots), f"eq ts K{K} p{pw:g}")
            f["power"] = pw
            if best is None or f["J"] < best["J"]:
                best = f
        fr[f"ts{K}"] = best
    for H in cfg.H_list:
        best = None
        law = NNFrictionLaw(H, V, gmin=cfg.gmin, gmax=cfg.gmax)
        for k in range(cfg.nn_starts):
            f = cart_fit(law, law.init_params(0.5 * (cp + cn) + 0.5 * (bp + bn) * V / 2, rng), f"eq nn H{H} s{k}")
            f["start"] = k
            if best is None or f["J"] < best["J"]:
                best = f
        fr[f"nn{H}"] = best
    # damping laws (offsets first with a constant d)
    cl = ConstantLaw(cfg.dmin, cfg.dmax)
    sw["constant"] = swing_fit(cl, cl.init_params(0.1), np.zeros(n_sessions), "eq constant")
    off0 = sw["constant"]["p"][:n_sessions]
    c0 = float(cl.value(sw["constant"]["p"][None, n_sessions:])[0])
    pl = ParametricLaw()
    sw["parametric"] = swing_fit(pl, pl.init_params(bv=max(c0, 0.01)), off0, "eq parametric")
    for K in cfg.K_list:
        best = None
        for pw in cfg.powers:
            knots = TriangularLaw.initial_partition(K, Omega, pw, cfg.delta)
            law = TriangularLaw(K, Omega, learn_knots=True, knots=knots, dmin=cfg.dmin, dmax=cfg.dmax, delta=cfg.delta)
            f = swing_fit(law, law.init_params(np.full(K, c0), knots), off0, f"eq tri K{K} p{pw:g}")
            f["power"] = pw
            if best is None or f["J"] < best["J"]:
                best = f
        sw[f"tri{K}"] = best
    for H in cfg.H_list:
        best = None
        law = NeuralLaw(H, Omega, dmin=cfg.dmin, dmax=cfg.dmax)
        for k in range(cfg.nn_starts):
            f = swing_fit(law, law.init_params(c0, rng), off0, f"eq neural H{H} s{k}")
            f["start"] = k
            if best is None or f["J"] < best["J"]:
                best = f
        sw[f"nn{H}"] = best
    log(f"  equation error: cart rms " + ", ".join(f"{k} {v['rms_V']:.3f} V" for k, v in fr.items())
        + f"; theta offsets {', '.join(f'{x * DEG:+.2f}' for x in off0)} deg; constant d = {c0:.4f} 1/s"
        + f"  ({time.perf_counter() - t0:.1f}s)")
    return {"delay": delay, "delay_scan_rms_V": {str(D): scan[D][1] for D in scan}, "m0": m0, "kappa0": kap0,
            "cv_lstsq": {"coulomb_pos": cp, "coulomb_neg": cn, "viscous_pos": bp, "viscous_neg": bn, "rms_V": rms_cv,
                         "ripple_a": ra0, "ripple_b": rb0},
            "friction": fr, "damping": sw, "offsets": off0.tolist(), "d_const": c0,
            "seconds": time.perf_counter() - t0}


def _start_vector(spec, s1, model: JointModel, cfg: JointConfig) -> np.ndarray:
    """Joint start: common terms and friction from the cart fit, offsets and damping from the swing fit."""
    fk, fsz = spec["friction"]
    dk, dsz = spec["damping"]
    key_f = {"cv": "cv", "stribeck": "stribeck", "ts": f"ts{fsz}", "nn": f"nn{fsz}"}[fk]
    key_d = {"constant": "constant", "parametric": "parametric", "triangular": f"tri{dsz}", "neural": f"nn{dsz}"}[dk]
    pc, ps = s1["friction"][key_f]["p"], s1["damping"][key_d]["p"]
    h, ns = cfg.harmonics, model.n_sessions
    nc_eq = 2 + 2 * h
    vs = min(max(cfg.vs0, cfg.vs_min * 1.01), cfg.vs_max * 0.99)
    return np.concatenate([pc[:2], [_logit((vs - cfg.vs_min) / (cfg.vs_max - cfg.vs_min))], pc[2:nc_eq],
                           ps[:ns], pc[nc_eq:], ps[ns:]])


def build_model(spec: dict, cfg: JointConfig, *, V: float, Omega: float, n_sessions: int, knots_f=None,
                knots_d=None) -> JointModel:
    fk, fsz = spec["friction"]
    dk, dsz = spec["damping"]
    return JointModel(_friction_family(fk, fsz, V, cfg, knots_f), _damping_family(dk, dsz, Omega, cfg, knots_d),
                      l=cfg.l, n_sessions=n_sessions, harmonics=cfg.harmonics, ripple_period=cfg.ripple_period,
                      vs_min=cfg.vs_min, vs_max=cfg.vs_max, r_max=cfg.r_max, name=spec["name"])


# ----------------------------------------------------------------------------------------------
# Stage 2: joint output error (worker job)
# ----------------------------------------------------------------------------------------------
def _joint_fit_job(job: dict) -> dict:
    import os
    from .identify import _report
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = JointConfig(**job["cfg"])
    model = build_model(job["spec"], cfg, V=job["V"], Omega=job["Omega"], n_sessions=job["n_sessions"],
                        knots_f=job.get("knots_f"), knots_d=job.get("knots_d"))
    batch = JointBatch(job["records"], substeps=cfg.substeps, delay=job["delay"], every=cfg.every)
    obj = JointObjective(model, batch, sigma_s=cfg.sigma_s, sigma_theta=cfg.sigma_theta, sigma_u=cfg.sigma_u,
                         lam=cfg.lam)
    every = float(job.get("progress_seconds", 0.0))
    t0 = time.perf_counter()
    last = [t0]

    def progress(it, J):
        now = time.perf_counter()
        if every > 0 and now - last[0] >= every:
            last[0] = now
            _report(f"    .. {job['label']:<24s} it {it:3d}/{job['max_iter']}  J={J:.6g}  {now - t0:.0f}s")
    J0 = float(obj.value(np.asarray(job["p0"]))[0])
    res = fit_lm(obj, np.asarray(job["p0"], dtype=float), max_iter=job["max_iter"], label=job["label"],
                 progress=progress)
    return {"label": job["label"], "p": res.p.tolist(), "objective": res.objective, "J_start": J0,
            "iterations": res.iterations, "evaluations": res.evaluations, "seconds": res.seconds,
            "history": res.history}


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
def evaluate(model: JointModel, p, records: Sequence[JointRecord], cfg: JointConfig, delay: int):
    """Full-rate simulation of every record: metrics per record and the predicted (s, theta, u)."""
    batch = JointBatch(records, substeps=cfg.substeps, delay=delay, every=1)
    Sh, Th, Uh = simulate_joint(model, np.atleast_2d(p), batch)
    per, preds = {}, {}
    for e, r in enumerate(records):
        n = r.n
        s_, t_, u_ = Sh[0, e, :n], Th[0, e, :n], Uh[0, e, :n]
        srv = r.servo
        es, et = s_ - r.s, t_ - r.theta
        eu = (u_ - r.u)[srv]
        J = (np.sum((es / cfg.sigma_s) ** 2) + np.sum((et / cfg.sigma_theta) ** 2)
             + np.sum((eu / cfg.sigma_u) ** 2)) / n
        per[r.name] = {"split": r.split, "J": float(J), "rmse_theta_deg": float(np.sqrt(np.mean(et ** 2)) * DEG),
                       "rmse_s_mm": float(np.sqrt(np.mean(es ** 2)) * 1000),
                       "rmse_u_V": float(np.sqrt(np.mean(eu ** 2))) if eu.size else None}
        preds[r.name] = (s_.copy(), t_.copy(), u_.copy())
    return per, preds


def _split_means(per: dict) -> dict:
    out = {}
    for split in ("id", "val", "test"):
        rows = [v for v in per.values() if v["split"] == split]
        if not rows:
            continue
        out[split] = {k: float(np.mean([x[k] for x in rows if x[k] is not None]))
                      for k in ("J", "rmse_theta_deg", "rmse_s_mm", "rmse_u_V")
                      if any(x[k] is not None for x in rows)}
        out[split]["records"] = len(rows)
    return out


def _peak(records, key):
    vals = [np.max(np.abs(r.deriv[key])) for r in records if r.split == "id" and r.n > 30]
    return float(max(vals)) if vals else 0.0


# ----------------------------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------------------------
def identify_joint(records: Sequence[JointRecord], cfg: JointConfig, *, n_sessions: int = 1,
                   log=print) -> dict[str, Any]:
    """Stage 1 + stage 2 + selection + evaluation. Returns a JSON-ready dict plus ``_predictions``."""
    from .identify import _fmt_time, _run_jobs
    t_start = time.perf_counter()
    records = list(records)
    id_recs = [r for r in records if r.split == "id"]
    if not id_recs:
        raise ValueError("No identification records")
    V = float(math.ceil(1.1 * max(_peak(records, "v"), 0.1) * 20.0) / 20.0)
    Omega = float(math.ceil(1.1 * max(_peak(records, "om"), 0.2) * 10.0) / 10.0)
    log(f"Joint identification: {len(records)} records (" + ", ".join(
        f"{s}={sum(r.split == s for r in records)}" for s in ("id", "val", "test")) + f"), l={cfg.l:.4f} m, "
        f"V={V:g} m/s, Omega={Omega:g} rad/s")
    rep = np.concatenate([(servo_from_measured(r) - r.u)[r.servo] for r in records] or [np.zeros(1)])
    replica = {"rms_V": float(np.sqrt(np.mean(rep ** 2))), "max_V": float(np.max(np.abs(rep))),
               "samples": int(rep.size)}
    log(f"Servo replica on the measured positions: rms {replica['rms_V']:.2e} V, max {replica['max_V']:.3f} V "
        f"over {replica['samples']} servo samples" + ("" if replica["max_V"] < 0.05 else
        "  (WARNING: the replica does not reproduce the logged voltage; check the rig's servo code)"))
    log("Stage 1/3, equation error (starts, actuator delay)")
    s1 = stage1(records, cfg, V=V, Omega=Omega, n_sessions=n_sessions, log=log)
    delay = s1["delay"]
    specs = model_specs(cfg)
    jobs = []
    for spec in specs:
        fk, fsz = spec["friction"]
        dk, dsz = spec["damping"]
        knots_f = knots_d = None
        if fk == "ts":
            knots_f = TriangularLaw.initial_partition(fsz, V, s1["friction"][f"ts{fsz}"]["power"], 0.002).tolist()
        if dk == "triangular":
            knots_d = TriangularLaw.initial_partition(dsz, Omega, s1["damping"][f"tri{dsz}"]["power"],
                                                      cfg.delta).tolist()
        model = build_model(spec, cfg, V=V, Omega=Omega, n_sessions=n_sessions, knots_f=knots_f, knots_d=knots_d)
        p0 = _start_vector(spec, s1, model, cfg)
        assert p0.size == model.n_params, (spec["name"], p0.size, model.n_params)
        jobs.append({"label": spec["name"], "spec": spec, "cfg": cfg.to_dict(), "V": V, "Omega": Omega,
                     "n_sessions": n_sessions, "knots_f": knots_f, "knots_d": knots_d, "records": id_recs,
                     "delay": delay, "p0": p0.tolist(), "max_iter": cfg.max_iter})
    fits = _run_jobs(jobs, cfg.workers, log, title="Stage 2/3, joint output error (closed-loop simulation)",
                     progress_seconds=cfg.progress_seconds, fn=_joint_fit_job)
    log(f"Stage 3/3, evaluation: {len(jobs)} models on {len(records)} records")
    models, preds = {}, {}
    for job, fit in zip(jobs, fits):
        spec = job["spec"]
        model = build_model(spec, cfg, V=V, Omega=Omega, n_sessions=n_sessions, knots_f=job["knots_f"],
                            knots_d=job["knots_d"])
        p = np.asarray(fit["p"])
        per, pr = evaluate(model, p, records, cfg, delay)
        preds[spec["name"]] = pr
        models[spec["name"]] = {"family": spec["family"], "size": spec.get("size"), "n_params": model.n_params,
                                "spec": {k: list(v) if isinstance(v, tuple) else v for k, v in spec.items()},
                                "knots_f": job["knots_f"], "knots_d": job["knots_d"],
                                "params": describe_json(model.describe(p)), "p": fit["p"],
                                "fit": {k: fit[k] for k in ("objective", "J_start", "iterations", "evaluations",
                                                            "seconds", "history")},
                                "hit_limit": fit["iterations"] >= cfg.max_iter,
                                "metrics": _split_means(per), "per_record": per}
        mm = models[spec["name"]]["metrics"]
        log(f"  {spec['name']:<12s} n={model.n_params:3d}  J {fit['J_start']:.4g} -> {fit['objective']:.4g}  "
            + "  ".join(f"{s}: th {v['rmse_theta_deg']:.3f} deg, s {v['rmse_s_mm']:.2f} mm, u "
                        f"{v.get('rmse_u_V', float('nan')):.3f} V" for s, v in mm.items()))
    selection = {}
    for fam, sym in (("ts", "K"), ("nn", "H")):
        cand = {m["size"]: m["metrics"].get("val", m["metrics"].get("id", {})).get("J") for m in models.values()
                if m["family"] == fam}
        cand = {k: v for k, v in cand.items() if v is not None}
        if cand:
            best = min(cand.values())
            pick = min(k for k, v in cand.items() if v <= cfg.selection_tolerance * best)
            selection[fam] = {sym: pick, "model": f"{fam}_{sym}{pick}", "validation_J": {str(k): v for k, v in cand.items()},
                              "minimum": best}
    log("Selection: " + ", ".join(f"{v['model']}" for v in selection.values()))
    res = {"config": cfg.to_dict(), "V": V, "Omega": Omega, "delay": delay, "n_sessions": n_sessions,
           "servo_replica": replica,
           "stage1": stage1_json(s1), "models": models, "selection": selection,
           "records": [{"name": r.name, "split": r.split, "group": r.group, "kind": r.kind, "n": r.n, "dt": r.dt,
                        "session": r.meta.get("session"), "title": r.meta.get("title", ""),
                        "theta0_deg": r.x0[2] * DEG, "cable_length_m": r.meta.get("cable_length_m"),
                        "load_mass_kg": r.meta.get("load_mass_kg"), "pendulum_length_m": r.meta.get("pendulum_length_m")}
                       for r in records],
           "seconds": time.perf_counter() - t_start}
    log(f"Joint identification finished in {_fmt_time(res['seconds'])}")
    res["_predictions"] = preds
    return res


def describe_json(d):
    if isinstance(d, dict):
        return {k: describe_json(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [describe_json(v) for v in d]
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d


def stage1_json(s1):
    out = dict(s1)
    out["friction"] = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                       for k, v in s1["friction"].items()}
    out["damping"] = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                      for k, v in s1["damping"].items()}
    return describe_json(out)


def rebuild_model(name: str, res: dict) -> tuple[JointModel, np.ndarray]:
    """The fitted model ``name`` of a results dict (as saved in joint_results.json)."""
    m = res["models"][name]
    spec = {k: tuple(v) if isinstance(v, list) else v for k, v in m["spec"].items()}
    cfg = JointConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in res["config"].items()})
    model = build_model(spec, cfg, V=res["V"], Omega=res["Omega"], n_sessions=res["n_sessions"],
                        knots_f=m.get("knots_f"), knots_d=m.get("knots_d"))
    return model, np.asarray(m["p"])


# ----------------------------------------------------------------------------------------------
# Synthetic data (tests): the joint model itself under the servo
# ----------------------------------------------------------------------------------------------
def synthetic_records(model: JointModel, p, *, n_multisine=3, n_decay=2, seconds=12.0, dt=0.01, delay=1,
                      noise=(2e-5, 2e-4), seed=0, settings: dict | None = None) -> list[JointRecord]:
    """Closed-loop records simulated with ``model`` (multisine trajectories and held free decays)."""
    rng = np.random.default_rng(seed)
    settings = settings or _default_settings()
    sv, gains = settings["servo"], servo_gains(settings)
    n = int(round(seconds / dt)) + 1
    t = np.arange(n) * dt
    base = []
    for i in range(n_multisine + n_decay):
        if i < n_multisine:
            sr = np.zeros(n)
            for f_ in rng.uniform(0.2, 1.2, 3):
                A = 0.012 / max(f_, 0.5)
                sr += A * np.sin(2 * math.pi * f_ * t + rng.uniform(0, 2 * math.pi))
            sr = (sr - sr[0]) * np.minimum(t / 1.0, 1.0)
            sr += 0.4
            th0, hold = 0.0, np.zeros(n, bool)
        else:
            sr = np.full(n, 0.4)
            th0, hold = math.radians(rng.choice([-1, 1]) * rng.uniform(8, 25)), np.ones(n, bool)
        vr = np.gradient(sr, dt)
        ar = np.gradient(vr, dt)
        ff = feedforward(sv, sr, vr, ar)
        rec = JointRecord(name=f"syn{i:02d}", split="id", dt=dt, s=np.zeros(n), theta=np.zeros(n), u=np.zeros(n),
                          s_ref=sr, v_ref=vr, ff=ff, servo=np.ones(n, bool), hold=hold, reset=np.zeros(n, bool),
                          x0=(0.4, 0.0, th0, 0.0), ctrl0=(0.4, 0.0, 0.0), uhist=np.zeros(MAX_DELAY), gains=gains,
                          kind="multisine" if i < n_multisine else "hold", group=f"syn{i:02d}")
        base.append(rec)
    batch = JointBatch(base, substeps=2, delay=delay, every=1)
    S, Th, U = simulate_joint(model, np.atleast_2d(p), batch)
    out = []
    for e, r in enumerate(base):
        r.s = S[0, e] + rng.normal(0, noise[0], n)
        r.theta = Th[0, e] + rng.normal(0, noise[1], n)
        r.u = U[0, e].copy()
        r.deriv = {"v": _sg(r.s, dt, 1, 21, 3), "a": _sg(r.s, dt, 2, 21, 3), "om": _sg(r.theta, dt, 1, 21, 3),
                   "al": _sg(r.theta, dt, 2, 21, 3)}
        out.append(r)
    return out


# ----------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------
FAMILY_STYLE = {"const": ("#f2a600", (0, (3, 1.5)), "Coulomb+viscous / constant d"),
                "parametric": ("#6a4ce2", (0, (6, 2)), "Stribeck / parametric d"),
                "ts": ("#257de0", "-", "PI-TS"),
                "nn": ("#ec4647", (0, (5, 1.5, 1, 1.5)), "Neural net")}


def save_joint(res: dict, records: Sequence[JointRecord], out: Path, log=print) -> list[str]:
    """joint_results.json, joint_predictions.npz, figures and SUMMARY.md in ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    preds = res.pop("_predictions")
    (out / "joint_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    arrays = {}
    for r in records:
        arrays[f"measured_s|{r.name}"], arrays[f"measured_theta|{r.name}"] = r.s, r.theta
        arrays[f"measured_u|{r.name}"], arrays[f"servo|{r.name}"] = r.u, r.servo
    for name, pr in preds.items():
        for rn, (s_, t_, u_) in pr.items():
            arrays[f"{name}_s|{rn}"], arrays[f"{name}_theta|{rn}"], arrays[f"{name}_u|{rn}"] = s_, t_, u_
    np.savez_compressed(out / "joint_predictions.npz", **arrays)
    from .model_store import export_joint
    export_joint(res, out)                  # models/<name>.json: every model, loadable on its own (Transfer tab)
    files = plot_joint(res, records, preds, out / "figures")
    (out / "SUMMARY.md").write_text(summary_text(res), encoding="utf-8")
    res["_predictions"] = preds
    log(f"Joint results in {out}")
    return files


def _key_models(res) -> list[str]:
    names = [n for n in ("const", "parametric") if n in res["models"]]
    names += [v["model"] for v in res.get("selection", {}).values()]
    return names


def plot_joint(res: dict, records: Sequence[JointRecord], preds: dict, out: Path) -> list[str]:
    from .plots import MEASURED, _save, _style
    import matplotlib.pyplot as plt
    _style()
    files = []
    keys = _key_models(res)
    V, Om = res["V"], res["Omega"]
    # friction and damping laws
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    z = np.linspace(0.0, V, 300)
    w = np.linspace(1e-3, Om, 300)
    top = 0.0
    for name in keys:
        model, p = rebuild_model(name, res)
        col, ls, _ = FAMILY_STYLE[res["models"][name]["family"]]
        pr = model.parts(p)
        for ax, pos in ((axes[0], True), (axes[1], False)):
            ax.plot(z, model.friction.curve(pr["Pf"][0], z, pos), color=col, ls=ls, label=name)
        rho = model.damping.rho(pr["Pd"][0], w)[0]
        axes[2].plot(w, rho, color=col, ls=ls, label=name)
        top = max(top, float(np.max(rho[w > 0.1 * Om])))
    if top > 0:
        axes[2].set_ylim(0.0, 1.5 * top)          # a Coulomb term makes rho_d -> inf at omega -> 0
    axes[0].set_title("Cart friction, + direction", loc="left")
    axes[1].set_title("Cart friction, - direction", loc="left")
    axes[2].set_title("Swing damping", loc="left")
    for ax in axes[:2]:
        ax.set_xlabel("|v| (m/s)")
    axes[0].set_ylabel("g(|v|) (equivalent V)")
    axes[2].set_xlabel("|omega| (rad/s)")
    axes[2].set_ylabel("rho_d (1/s)")
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    files += _save(fig, out, "fig_joint_laws")
    plt.close(fig)
    # validation objective per model
    names = list(res["models"])
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for i, n in enumerate(names):
        m = res["models"][n]
        col = FAMILY_STYLE[m["family"]][0]
        for split, mk in (("id", "o"), ("val", "s"), ("test", "^")):
            v = m["metrics"].get(split, {}).get("J")
            if v is not None:
                ax.plot([i], [v], marker=mk, color=col, ls="none", ms=4, mfc="white" if split == "id" else col)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Objective J (o id, s val, ^ test)")
    fig.tight_layout()
    files += _save(fig, out, "fig_joint_objective")
    plt.close(fig)
    # test (else validation) records: s, theta, u
    show = [r for r in records if r.split == "test"] or [r for r in records if r.split == "val"]
    for r in show[:16]:
        fig, axes = plt.subplots(3, 1, figsize=(7.16, 4.2), sharex=True)
        t = r.t
        axes[0].plot(t, r.theta * DEG, color=MEASURED, lw=1.6, label="measured")
        axes[1].plot(t, r.s * 1000, color=MEASURED, lw=1.6)
        axes[2].plot(t, r.u, color=MEASURED, lw=1.0)
        for name in keys:
            col, ls, _ = FAMILY_STYLE[res["models"][name]["family"]]
            s_, th_, u_ = preds[name][r.name]
            pm = res["models"][name]["per_record"][r.name]
            axes[0].plot(t, th_ * DEG, color=col, ls=ls, lw=1.0, label=f"{name} ({pm['rmse_theta_deg']:.2f} deg)")
            axes[1].plot(t, s_ * 1000, color=col, ls=ls, lw=1.0)
            axes[2].plot(t, u_, color=col, ls=ls, lw=0.8)
        axes[0].set_ylabel("theta (deg)")
        axes[1].set_ylabel("s (mm)")
        axes[2].set_ylabel("u (V)")
        axes[2].set_xlabel("Time (s)")
        axes[0].set_title(f"{r.name} ({r.split}): closed-loop simulation from the measured initial state", loc="left")
        axes[0].legend(ncol=3, fontsize=6, loc="upper right")
        fig.tight_layout()
        files += _save(fig, out, "fig_joint_" + r.name.replace("@", "_"))
        plt.close(fig)
    return files


def summary_text(res: dict) -> str:
    L = ["# Joint cart + swing identification", "",
         f"Records: " + ", ".join(f"{s} {sum(r['split'] == s for r in res['records'])}" for s in ("id", "val", "test"))
         + f"; l = {res['config']['l']:.4f} m, V = {res['V']:g} m/s, Omega = {res['Omega']:g} rad/s, "
         f"actuator delay {res['delay']} sample(s); {res['seconds'] / 60:.1f} min.", "",
         "| model | n | J id | J val | J test | theta test [deg] | s test [mm] | u test [V] | m_eq | v_s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in res["models"].items():
        mt = m["metrics"]

        def g(split, key, fmt):
            v = mt.get(split, {}).get(key)
            return format(v, fmt) if v is not None else "-"
        L.append(f"| {n}{' (!)' if m['hit_limit'] else ''} | {m['n_params']} | {g('id', 'J', '.4g')} | "
                 f"{g('val', 'J', '.4g')} | {g('test', 'J', '.4g')} | {g('test', 'rmse_theta_deg', '.3f')} | "
                 f"{g('test', 'rmse_s_mm', '.2f')} | {g('test', 'rmse_u_V', '.3f')} | {m['params']['m_eq']:.3f} | "
                 f"{m['params']['v_s']:.4f} |")
    L += ["", "(!) stopped at the iteration limit.", "",
          "Selection: " + ", ".join(f"{v['model']}" for v in res.get("selection", {}).values())]
    return "\n".join(L) + "\n"


__all__ = ["CVLaw", "JointBatch", "JointConfig", "JointModel", "JointObjective", "JointPrep", "JointRecord",
           "NNFrictionLaw", "StribeckLaw", "TSFrictionLaw", "evaluate", "feedforward", "identify_joint",
           "load_joint_records", "rebuild_model", "run_records", "save_joint", "servo_from_measured", "servo_gains", "simulate_joint",
           "synthetic_records", "theta_sign_check"]
