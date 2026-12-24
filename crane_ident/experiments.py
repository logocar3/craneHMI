"""Experiment protocol, program builders and the operator-guiding experiment runner.

The runner is a state machine fed with telemetry (``update(rows, events, status)``). It never
blocks and keeps time with the telemetry clock, so it runs identically against the real rig
(``ProcessRig``), the simulator in real time, or the simulator inline (``SyncRig``) in tests.

Per experiment::

    moving   -> cart to the start position (servo hold afterwards)
    rest     -> "Stop the pole and let it hang still"          (rest detector)
    angle    -> "Set the pole to +30.0 deg - now 15.2 deg"      (only with an initial angle)
    release  -> "NOW RELEASE (29.8 deg)"; logging runs from here (release detector)
    countdown-> "Hands off" (experiments that start from rest)
    measure  -> excitation program; automatic end (swing decayed / program done / max time)
                (a ``pump`` experiment starts from rest, pumps the swing up to its target angle by energy
                feedback (``pump.py``, closed loop in the rig process) and then records the free decay;
                ``method: resonant`` runs a precomputed oscillation instead, for which the runner updates
                the pendulum length and the damping scale after each pump. ``startup: {type: pump,
                ...}`` puts the same pump before the excitation of any swing experiment - hold, multisine,
                pulse - so it starts from rest, swings up to about the target and then runs its excitation;
                the end conditions count from the end of the pump)
    review   -> record saved with the suggested release instant; auto-advance to the next one

``planning`` precedes ``moving``. With ``background=True`` (the GUI) planning and writing files run in worker
threads: ``update`` is called from the thread that sends the heartbeat of the rig and must never block.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np

from .pump import pump_limits
from .detection import at_rest, detect_release, refine_release, steady_near, swing_amplitude_deg
from .rig import TEL_FIELDS
from .safety import barrier_distance, barrier_excess, planning_margin
from .settings import PROCEDURES_DIR, RUNS_DIR, Calibration, now_iso
from .trajectories import (G, PAPER_MULTISINES, PUMP_DAMPING, fit_multisine, fit_pump_damping_scale, plan_pump,
                           position_sine, pulse_position, swing_period)

DEG = 180.0 / math.pi
COL = {name: i for i, name in enumerate(TEL_FIELDS)}


def cable_summary(cable) -> dict | None:
    """Measured cable length of one recording: start, mean, min, max [m] (None without a hoist). The cable is
    set before the sequence and not moved during it, so min and max should agree to the encoder resolution."""
    if cable is None:
        return None
    c = np.asarray(cable, dtype=float)
    c = c[np.isfinite(c)]
    if not c.size:
        return None
    return {"length_m": float(np.mean(c)), "start_m": float(c[0]), "min_m": float(c.min()), "max_m": float(c.max())}
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocols"
DEFAULT_PROTOCOL = PROTOCOL_DIR / "default_protocol.yaml"


# ----------------------------------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------------------------------
def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    import yaml
    path = Path(path or DEFAULT_PROTOCOL)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    exps = []
    for raw in data["experiments"]:
        spec = copy.deepcopy(defaults)
        for k, v in raw.items():
            if isinstance(v, dict) and isinstance(spec.get(k), dict):
                spec[k] = {**spec[k], **v}
            else:
                spec[k] = v
        spec.setdefault("enabled", True)
        spec.setdefault("title", spec["id"])
        startup_spec(spec)                  # a wrong startup fails here, not in the middle of a campaign
        exps.append(spec)
    data["experiments"] = exps
    data["path"] = str(path)
    return data


def initial_angle(spec) -> float | None:
    a = spec.get("initial_angle", "rest")
    return None if a in (None, "rest") else float(a)


# ----------------------------------------------------------------------------------------------
# Programs
# ----------------------------------------------------------------------------------------------
PUMP_METHODS = ("energy", "resonant")
STARTUP_KINDS = ("hold", "multisine", "pulse")     # excitations that can start with a pump (``startup``)


def startup_spec(spec) -> dict | None:
    """The ``startup`` of an experiment ({"type": "pump", ...}), None without one. Only a pump from rest before a
    swing excitation (``STARTUP_KINDS``) is allowed."""
    st = spec.get("startup")
    if not st or st in ("none", "rest"):
        return None
    if not isinstance(st, dict) or st.get("type", "pump") != "pump":
        raise ValueError(f"{spec.get('id')}: startup must be {{type: pump, target_deg: ...}}, got {st!r}")
    kind = spec.get("excitation", {}).get("type", "hold")
    if kind not in STARTUP_KINDS:
        raise ValueError(f"{spec.get('id')}: a pump startup goes before {', '.join(STARTUP_KINDS)} only, not {kind}")
    if initial_angle(spec) is not None:
        raise ValueError(f"{spec.get('id')}: a pump startup starts from rest; remove initial_angle")
    _pump_method(st)
    return {"type": "pump", **st}


def _pump_method(ex: dict) -> str:
    method = ex.get("method", "energy")
    if method not in PUMP_METHODS:
        raise ValueError(f"pump method must be one of {', '.join(PUMP_METHODS)}, got {method!r}")
    return method


def _energy_pump(ex: dict, s0: float, lo: float, hi: float, L: float, lim: dict, l_eff: float,
                 pump: dict | None) -> tuple[dict, dict]:
    """(segment, plan) of the closed-loop energy pump around ``s0`` (keys target_deg, cycles, l, max_speed,
    max_accel, max_pump_s). Nothing is simulated: the rig closes the loop on the measured swing and identifies the
    length itself, ``l`` only sets the frequency of the first cycle."""
    l = float(ex.get("l") or (pump or {}).get("l") or l_eff)
    target, cycles = abs(float(ex.get("target_deg", 15.0))), float(ex.get("cycles", 5.0))
    vmax = float(ex.get("max_speed", 0.6 * float(lim["max_speed"])))
    amax = float(ex.get("max_accel", 0.8 * float(lim["max_accel"])))
    edge = min(s0, L - s0)
    for _ in range(12):             # near an end stop: slower, so that the barrier leaves room to oscillate
        travel = min(0.95 * min(s0 - lo, hi - s0), edge - float(barrier_distance(vmax, lim)) - 0.002)
        if travel >= 0.1:
            break
        vmax *= 0.8
    if travel < 0.01:
        raise ValueError(f"no room for a pump at s = {s0:.3f} m (rail {L:.3f} m)")
    f = math.sqrt(G / l) / (2 * math.pi)
    s_max, limits = pump_limits(l, travel, vmax, amax)
    par = {"target_deg": target, "l": l, "cycles": cycles, "travel": travel, "vmax": vmax, "amax": amax,
           "stop_loss_deg": (pump or {}).get("stop_loss_deg"),
           "max_s": float(ex.get("max_pump_s") or 4.0 * max(cycles, 1.0) / f)}
    plan = {"method": "energy", "frequency_hz": f, "amplitude_max": s_max, "limits": limits, **par}
    return {"kind": "traj", "pump": par, "label": f"energy pump to {target:.0f} deg (about {cycles:g} cycles)"}, plan


def _pump_plan(ex: dict, s0: float, lo: float, hi: float, L: float, lim: dict, dt: float, l_eff: float,
               pump: dict | None) -> tuple[dict, float]:
    """(plan_pump result, rail travel used) of a pump around ``s0``: ``ex`` holds the pump keys (target_deg,
    cycles, ramp_cycles, damping, l, adapt, max_speed, max_accel)."""
    state = pump or {}
    l_pump = float(ex.get("l") or state.get("l") or l_eff)
    damping = {**PUMP_DAMPING, **(ex.get("damping") or {})}
    scale = float(state.get("scale", 1.0)) if ex.get("adapt", True) else 1.0
    travel = 0.95 * min(s0 - lo, hi - s0)
    for _ in range(30):                     # shrink until the reference stays out of the edge barrier
        pp = plan_pump(float(ex.get("target_deg", 15.0)), l=l_pump, dt=dt, travel=travel,
                       vmax=float(ex.get("max_speed", 0.6 * float(lim["max_speed"]))),
                       amax=float(ex.get("max_accel", 0.8 * float(lim["max_accel"]))),
                       cycles=float(ex.get("cycles", 5.0)), ramp_cycles=float(ex.get("ramp_cycles", 1.0)),
                       damping=damping, scale=scale)
        if barrier_excess(s0 + pp["s"], pp["v"], L, lim) <= -0.002:
            break
        travel *= 0.93
    return pp, travel


PUMP_PLAN_KEYS = ("target_deg", "predicted_peak_deg", "reachable", "amplitude", "frequency_hz", "l", "cycles",
                  "ramp_cycles", "damping", "damping_scale", "limits", "peak_s", "peak_v", "peak_a")


def build_program(spec: dict, *, L: float, settings: dict, dt: float, l_eff: float,
                  pump: dict | None = None) -> tuple[float, list[dict], dict]:
    """(start position s0, segments of the excitation program, plan diagnostics) for one experiment. ``pump``: the
    runner's adapted pump state, {"l": pendulum length measured in the last pump (None: ``l_eff``), "scale":
    damping scale}. With a ``startup`` pump the program is the pump (one ``traj`` segment, ``plan["startup"]``)
    followed by the excitation, which is planned for a start at the pump's target angle."""
    st = startup_spec(spec)
    if st is None:
        return _excitation_program(spec, L=L, settings=settings, dt=dt, l_eff=l_eff, pump=pump)
    s0, segs, plan = _excitation_program(spec, L=L, settings=settings, dt=dt, l_eff=l_eff, pump=pump,
                                         theta0_deg=float(st.get("target_deg", 15.0)))
    lim = settings["limits"]
    m = planning_margin(lim)
    if _pump_method(st) == "energy":
        seg, plan["startup"] = _energy_pump(st, s0, m, L - m, L, lim, l_eff, pump)
        return s0, [{**seg, "label": "startup: " + seg["label"], "role": "startup"}] + segs, plan
    pp, travel = _pump_plan(st, s0, m, L - m, L, lim, dt, l_eff, pump)
    plan["startup"] = {**{k: pp[k] for k in PUMP_PLAN_KEYS}, "barrier_travel": travel, "dt": dt,
                       "adapt": bool(st.get("adapt", True))}
    label = f"startup: pump to {pp['target_deg']:.0f} deg ({pp['cycles']:g} cycles at {pp['frequency_hz']:.3f} Hz)"
    pump_seg = {"kind": "traj", "s": pp["s"].tolist(), "v": pp["v"].tolist(), "a": pp["a"].tolist(),
                "label": label, "role": "startup"}
    return s0, [pump_seg] + segs, plan


def _excitation_program(spec: dict, *, L: float, settings: dict, dt: float, l_eff: float, pump: dict | None = None,
                        theta0_deg: float | None = None) -> tuple[float, list[dict], dict]:
    """``build_program`` without the startup; ``theta0_deg``: the starting angle the excitation is planned for
    (default: the experiment's initial angle)."""
    lim = settings["limits"]
    m = planning_margin(lim)
    lo, hi = m, L - m
    center = 0.5 * L
    ex = spec.get("excitation", {"type": "hold"})
    kind = ex.get("type", "hold")
    th0 = theta0_deg if theta0_deg is not None else (initial_angle(spec) or 0.0)
    start = spec.get("start", "center")
    s0 = center if start == "center" else (float(start["fraction"]) * L if isinstance(start, dict) else float(start))
    plan: dict[str, Any] = {"type": kind}
    if kind == "hold":
        return s0, [{"kind": "hold", "target": None, "duration": None, "label": "hold (free decay)"}], plan
    if kind == "multisine":
        comps = ex.get("components") or PAPER_MULTISINES[ex.get("signal", "a1")]
        travel = 0.95 * min(s0 - lo, hi - s0)
        for _ in range(30):                     # shrink until the reference stays out of the edge barrier
            fit = fit_multisine(comps, float(ex.get("duration", 40.0)), dt, float(ex.get("ramp", 3.0)),
                                travel=travel, vmax=float(ex.get("max_speed", 0.6 * float(lim["max_speed"]))),
                                amax=float(ex.get("max_accel", 0.8 * float(lim["max_accel"]))),
                                swing_limit_deg=float(ex.get("swing_limit_deg", 30.0)), theta0_deg=th0, l=l_eff,
                                d_guess=float(ex.get("damping_guess", 0.05)), level=float(ex.get("level", 1.0)))
            if barrier_excess(s0 + fit["s"], fit["v"], L, lim) <= -0.002:
                break
            travel *= 0.93
        plan["barrier_travel"] = travel
        plan.update({k: fit[k] for k in ("scale", "peak_swing_deg", "peak_s", "peak_v", "peak_a")})
        plan["limits"] = fit["limits"]
        segs = [{"kind": "traj", "s": fit["s"].tolist(), "v": fit["v"].tolist(), "a": fit["a"].tolist(),
                 "label": f"multisine {ex.get('signal', 'custom')} x{fit['scale']:.3f}"},
                {"kind": "hold", "target": None, "duration": None, "label": "hold after excitation"}]
        return s0, segs, plan
    if kind == "pulse":
        D = min(float(ex.get("distance", 0.5)), 0.95 * (hi - lo))
        T = float(ex.get("period", 3.0))
        for _ in range(30):                     # shrink until the reference stays out of the edge barrier
            s0 = center - 0.5 * D if spec.get("start", "center") == "center" else s0
            s0 = max(lo, min(hi - D, s0))
            t, s, v, a, A = pulse_position(D, T, dt)
            if barrier_excess(s0 + s, v, L, lim) <= -0.002:
                break
            D *= 0.95
        plan.update({"distance": D, "period": T, "amplitude": A})
        return s0, [{"kind": "traj", "s": s.tolist(), "v": v.tolist(), "a": a.tolist(), "label": f"pulse D={D:.2f}"},
                    {"kind": "hold", "target": None, "duration": None, "label": "hold after pulse"}], plan
    if kind == "pump" and _pump_method(ex) == "energy":
        seg, pp = _energy_pump(ex, s0, lo, hi, L, lim, l_eff, pump)
        plan.update(pp)
        return s0, [seg, {"kind": "hold", "target": None, "duration": None, "label": "free decay after the pump"}], plan
    if kind == "pump":
        pp, travel = _pump_plan(ex, s0, lo, hi, L, lim, dt, l_eff, pump)
        plan.update({k: pp[k] for k in PUMP_PLAN_KEYS})
        plan.update({"barrier_travel": travel, "dt": dt, "adapt": bool(ex.get("adapt", True))})
        label = f"pump to {pp['target_deg']:.0f} deg ({pp['cycles']:g} cycles at {pp['frequency_hz']:.3f} Hz)"
        return s0, [{"kind": "traj", "s": pp["s"].tolist(), "v": pp["v"].tolist(), "a": pp["a"].tolist(),
                     "label": label},
                    {"kind": "hold", "target": None, "duration": None, "label": "free decay after the pump"}], plan
    if kind == "breakaway":
        n = int(ex.get("positions", 9))
        pos = np.linspace(lo + 0.03, hi - 0.03, n)
        segs = []
        for p in pos:
            for d in (+1, -1):
                segs += [{"kind": "move", "target": float(p), "label": f"to {p:.3f}"},
                         {"kind": "hold", "target": None, "duration": float(ex.get("settle_s", 1.0)), "label": "settle"},
                         {"kind": "ramp", "direction": d, "rate": float(ex.get("rate_v_s", 0.4)),
                          "max_voltage": float(ex.get("max_voltage", 4.0)), "label": f"breakaway {d:+d} @ {p:.3f}",
                          "position": float(p)}]
        segs.append({"kind": "move", "target": s0, "label": "return"})
        plan["positions"] = pos.tolist()
        return s0, segs, plan
    if kind == "velocity_sweep":
        segs = []
        a_max = float(ex.get("accel", 1.0))
        for v in ex.get("speeds", [0.04, 0.1, 0.2, 0.3, 0.4, 0.5]):
            segs += [{"kind": "move", "target": lo + 0.01, "label": "to left"},
                     {"kind": "hold", "target": None, "duration": 1.0, "label": "settle"},
                     {"kind": "move", "target": hi - 0.01, "speed": float(v), "accel": a_max,
                      "label": f"sweep +{v:g}", "sweep_speed": float(v), "direction": 1},
                     {"kind": "hold", "target": None, "duration": 1.0, "label": "settle"},
                     {"kind": "move", "target": lo + 0.01, "speed": float(v), "accel": a_max,
                      "label": f"sweep -{v:g}", "sweep_speed": float(v), "direction": -1}]
        segs.append({"kind": "move", "target": s0, "label": "return"})
        return s0, segs, plan
    if kind == "voltage_steps":
        segs = []
        for V in ex.get("volts", [1.5, 2.5, 3.5]):
            for d in (+1, -1):
                start_s = lo + 0.03 if d > 0 else hi - 0.03
                segs += [{"kind": "move", "target": start_s, "label": "to start"},
                         {"kind": "hold", "target": None, "duration": 1.5, "label": "settle"},
                         {"kind": "volts", "value": d * float(V), "duration": float(ex.get("duration", 3.0)),
                          "stop_distance": float(ex.get("stop_distance", 0.6 * (hi - lo))),
                          "label": f"step {d * float(V):+.2f} V"},
                         {"kind": "hold", "target": None, "duration": 1.0, "label": "settle"}]
        segs.append({"kind": "move", "target": s0, "label": "return"})
        return s0, segs, plan
    if kind == "reversal":
        segs = []
        n = int(ex.get("positions", 3))
        amp = float(ex.get("amplitude", 0.002))
        for p in np.linspace(lo + 0.1, hi - 0.1, n):
            t, s, v, a = position_sine(amp, float(ex.get("frequency_hz", 0.5)), float(ex.get("cycles", 4)), dt)
            segs += [{"kind": "move", "target": float(p), "label": f"to {p:.3f}"},
                     {"kind": "hold", "target": None, "duration": 1.0, "label": "settle"},
                     {"kind": "traj", "s": s.tolist(), "v": v.tolist(), "a": a.tolist(),
                      "label": f"reversal sine {amp * 1000:.1f} mm @ {p:.3f}", "position": float(p)},
                     {"kind": "hold", "target": None, "duration": 1.0, "label": "settle"}]
        segs.append({"kind": "move", "target": s0, "label": "return"})
        return s0, segs, plan
    raise ValueError(f"Unknown excitation type {kind}")


# ----------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------
class Runner:
    STATES = ("idle", "planning", "moving", "rest", "angle", "release", "countdown", "measure", "review", "paused", "proc")

    def __init__(self, rig, settings: dict, protocol: dict, *, backend: str, calibration: Calibration | None = None,
                 session_dir: Path | None = None, sim_operator: bool = False, log: Callable[[str], None] = print,
                 auto_advance: bool = True, review_s: float = 2.0, background: bool = False):
        self.rig, self.settings, self.protocol = rig, settings, protocol
        self.backend = backend
        self.cal = calibration or Calibration()
        self.session_dir = Path(session_dir) if session_dir else None
        self.sim_operator = sim_operator
        self.log = log
        self.auto_advance = auto_advance
        self.review_s = review_s
        self.dt = None
        self.buf = np.zeros((0, len(TEL_FIELDS)))
        self.rec: list[np.ndarray] = []
        self.recording = False
        self.state = "idle"
        self.queue: list[tuple[dict, int]] = []
        self.current: tuple[dict, int] | None = None
        self.instruction = {"title": "Idle", "text": "", "color": "idle", "value": ""}
        self.status: dict[str, Any] = {}
        self.events_log: list[dict] = []
        self.saved: list[dict] = []
        self.last_saved: dict | None = None
        self.on_saved: Callable[[dict], None] | None = None
        self._st: dict[str, Any] = {}
        self._proc: dict[str, Any] | None = None
        self._rng = random.Random(7)
        # adapted after every pump experiment: the pendulum length from the free decay's period (None: the nominal
        # l_eff) and the scale of the planning damping that reproduces the angle reached
        self.pump_state: dict[str, Any] = {"l": None, "scale": 1.0, "stop_loss_deg": None}
        self.last_arrays: dict[str, np.ndarray] = {}      # signals of the last saved record
        # load mass and length entered by the operator (keys of dataset.PARAMETERS), saved with every record
        self.parameters: dict[str, Any] = {}
        # separate workers: a slow disk must not delay the next plan; one writer keeps the files in order
        self._planner = ThreadPoolExecutor(1, "igor-plan") if background else None
        self._writer = ThreadPoolExecutor(1, "igor-save") if background else None
        self._writes: list[tuple[Future, str, dict | None]] = []

    # ------------------------------------------------------------------ background work
    @staticmethod
    def _submit(pool: ThreadPoolExecutor | None, fn, *args) -> Future:
        """``fn(*args)`` in ``pool``, or at once without one."""
        if pool is not None:
            return pool.submit(fn, *args)
        out: Future = Future()
        try:
            out.set_result(fn(*args))
        except Exception as error:          # noqa: BLE001 - reported where the result is collected
            out.set_exception(error)
        return out

    def _write(self, fn, *args, name: str, meta: dict | None = None):
        self._writes.append((self._submit(self._writer, fn, *args), name, meta))
        self._check_writes()

    def _check_writes(self):
        """Report finished writes that failed; such a record counts as not done."""
        done, self._writes = ([w for w in self._writes if w[0].done()], [w for w in self._writes if not w[0].done()])
        for future, name, meta in done:
            error = future.exception()
            if error is not None:
                self.log(f"SAVING FAILED: {name}: {type(error).__name__}: {error}")
                if meta is not None:
                    meta["status"] = "save_failed"
                    self.log("  this run is not counted as done; use 'Redo last record' or start the campaign again")

    def close(self):
        """Wait until every file is written (before the program or the session ends)."""
        for pool in (self._planner, self._writer):
            if pool is not None:
                pool.shutdown(wait=True)
        self._check_writes()

    # ------------------------------------------------------------------ helpers
    @property
    def cal_entry(self):
        return self.cal.get(self.backend)

    @property
    def L(self):
        r = self.status.get("rail")
        return None if not r or r[1] is None else float(r[1] - r[0])

    def _t(self):
        return float(self.buf[-1, COL["t"]]) if len(self.buf) else 0.0

    def _k(self):
        return int(self.buf[-1, COL["k"]]) if len(self.buf) else 0

    def _theta_window(self, seconds):
        if not len(self.buf):
            return np.zeros(0)
        t = self.buf[:, COL["t"]]
        return self.buf[t >= t[-1] - seconds, COL["theta"]]

    def theta_now(self):
        return float(self.buf[-1, COL["theta"]]) if len(self.buf) else 0.0

    def _say(self, title, text="", color="action", value=""):
        self.instruction = {"title": title, "text": text, "color": color, "value": value}

    def _set_state(self, state, **st):
        self.state = state
        self._st = {"t_enter": self._t(), "k_enter": self._k(), **st}

    def _program(self, segments, tag):
        self.rig.send({"op": "program", "segments": segments, "tag": tag})

    def _sim(self, action, angle=None):
        if self.sim_operator:
            self.rig.send({"op": "sim_operator", "action": action, "angle_deg": angle})

    def l_eff(self) -> float:
        return float(self.settings["pole"]["l_eff_nominal"])

    # ------------------------------------------------------------------ public control
    def items(self, only_enabled=True):
        out = []
        for spec in self.protocol["experiments"]:
            if only_enabled and not spec.get("enabled", True):
                continue
            for rep in range(1, int(spec.get("repeats", 1)) + 1):
                out.append((spec, rep))
        return out

    def done_keys(self):
        return {(m["spec"]["id"], m["rep"]) for m in self.saved if m.get("status") in ("ok", "manual_finish")}

    def start(self, items=None):
        if self.L is None:
            self.log("Rail not calibrated: run the rail calibration first.")
            return False
        if "pole" not in self.cal_entry:
            self.log("Pendulum zero not calibrated in this session: run 'Pendulum zero' first.")
            return False
        if self.session_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = RUNS_DIR / f"{stamp}_{self.backend}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        done = self.done_keys()
        self.queue = [it for it in (items or self.items()) if (it[0]["id"], it[1]) not in done]
        self.log(f"Campaign: {len(self.queue)} experiment run(s) queued in {self.session_dir}")
        self._next()
        return True

    def stop(self, reason="stopped by operator"):
        self.rig.send({"op": "stop", "reason": reason})
        if self.recording and self.current is not None:
            self._save(status="aborted")
        self.recording = False
        self.queue = []
        self.current = None
        if self._proc is not None:
            self._proc = None
            self._save_proc_log(status="stopped")
        self._set_state("idle")
        self._say("Stopped", reason, "idle")

    def finish_manual(self):
        if self.state == "measure":
            self._finish("manual_finish")
        elif self.state in ("release", "countdown"):
            self.log("Nothing measured yet; use Skip to leave this experiment.")

    def skip(self):
        if self.current is not None:
            self.log(f"Skipped {self.current[0]['id']} r{self.current[1]}")
        self.recording = False
        self.current = None
        self._next()

    def redo(self):
        if self.last_saved is not None:
            spec, rep = self.last_saved["spec"], self.last_saved["rep"]
            self.queue.insert(0, (spec, rep))
            if self.current is not None:
                self.queue.insert(1, self.current)
            self.recording = False
            self.current = None
            self.log(f"Redo {spec['id']} r{rep}")
            self._next()

    def accept(self):
        if self.state == "review":
            self._next()

    # ------------------------------------------------------------------ procedures
    def procedure(self, name: str):
        """rail_full, rail_left, pole_zero, center, direction_check."""
        cal = self.cal_entry
        self._proc_log = {"name": name, "rows": [], "events": [], "start": datetime.now()}
        if name == "direction_check":
            vmax = float(self.settings["homing"]["max_voltage"])
            self._proc = {"name": name, "ramps": []}
            ramp = {"kind": "ramp", "rate": 0.5, "max_voltage": vmax, "break_distance": 0.002, "relative": True,
                    "brake": False}
            self._program([{**ramp, "direction": +1, "label": "ramp +"}, {"kind": "idle", "duration": 1.0},
                           {**ramp, "direction": -1, "label": "ramp -"}], name)
            self._set_state("proc")
            self._say("Direction check", f"Slow open-loop voltage ramps (+ then -, up to {vmax:.1f} V) until the "
                      "cart moves 2 mm. Keep clear; the cart is not position-controlled during this check.", "busy")
            return
        if name == "rail_full":
            self._proc = {"name": name, "left": None, "right": None}
            self._program([{"kind": "home", "direction": -1, "assign": "left", "label": "home left"},
                           {"kind": "home", "direction": +1, "assign": "right", "label": "home right"},
                           {"kind": "move", "target": "center", "label": "to center"}], "rail_full")
            self._set_state("proc")
            self._say("Rail calibration", "Moving slowly to the left end stop, then to the right one. Keep clear.",
                      "busy")
        elif name == "rail_left":
            L = (cal.get("rail") or {}).get("length")
            if not L:
                self.log("No saved rail length: run the full rail calibration.")
                return
            self._proc = {"name": name, "left": None, "length": L}
            self._program([{"kind": "home", "direction": -1, "assign": "left", "length": L, "label": "home left"},
                           {"kind": "move", "target": "center", "label": "to center"}], "rail_left")
            self._set_state("proc")
            self._say("Homing", f"Moving to the left end stop (saved rail length {L:.4f} m).", "busy")
        elif name == "pole_zero":
            self._proc = {"name": name}
            self._set_state("proc", phase="rest")
            self._sim("stop_pole")
            self._say("Pendulum zero", "Stop the pole and let it hang completely still.", "action")
        elif name == "center":
            self._proc = {"name": name}
            self._program([{"kind": "move", "target": "center", "label": "to center"}], "center")
            self._set_state("proc")
            self._say("Moving", "Cart to the rail centre.", "busy")

    def _update_proc(self, events):
        p = self._proc
        for ev in events:
            if ev["type"] == "home_done":
                if ev.get("assign") == "left":
                    p["left"] = ev["x"]
                elif ev.get("assign") == "right":
                    p["right"] = ev["x"]
            if ev["type"] == "fault":
                self.log(f"Procedure {p['name']} aborted: {ev['reason']}")
                self._proc = None
                self._set_state("idle")
                self._say("Fault", ev["reason"], "fault")
                return
            if ev["type"] == "segment_done" and ev.get("kind") == "ramp" and p["name"] == "direction_check":
                p["ramps"].append(ev.get("result", {}))
            if ev["type"] == "program_done" and ev.get("tag") == p["name"]:
                if p["name"] == "direction_check":
                    self._report_direction(p["ramps"])
                    self._proc = None
                    self._set_state("idle")
                    return
                if p["name"] == "rail_full":
                    rail = {"x_left": p["left"], "x_right": p["right"], "length": p["right"] - p["left"],
                            "method": "both_ends"}
                    if rail["length"] < 0.2:
                        msg = (f"Rail length {rail['length']:.4f} m is implausibly short: a false end stop "
                               "(friction above homing.max_voltage?). NOT saved. Check the procedure log, "
                               "raise homing.max_voltage or repeat.")
                        self.log(msg)
                        self._proc = None
                        self._set_state("idle")
                        self._say("Rail calibration rejected", msg, "fault")
                        return
                    old_L = (self.cal_entry.get("rail") or {}).get("length")
                    if old_L and abs(rail["length"] - old_L) > 0.02 * old_L:
                        self.log(f"Note: the new rail length {rail['length']:.4f} m differs from the previous "
                                 f"{old_L:.4f} m by more than 2 %; the previous value stays in the history.")
                    self.cal.update(self.backend, "rail", rail)
                    self.rig.send({"op": "set_calibration", "calibration": self.cal_entry})
                    self.log(f"Rail calibrated: length {rail['length']:.4f} m (saved as default)")
                elif p["name"] == "rail_left":
                    rail = {"x_left": p["left"], "x_right": p["left"] + p["length"], "length": p["length"],
                            "method": "left_end_saved_length"}
                    self.cal.update(self.backend, "rail", rail)
                    self.rig.send({"op": "set_calibration", "calibration": self.cal_entry})
                    self.log(f"Homed: left end found, rail length {p['length']:.4f} m from the saved calibration")
                self._proc = None
                self._set_state("idle")
                self._say("Ready", f"{p['name']} done.", "ok")
                return
        if p["name"] == "pole_zero" and self.dt:
            st = self._st
            win = self._theta_window(float(self.settings["pole"]["rest_time_s"]))
            if st.get("phase") == "rest":
                if at_rest(win, self.dt, p2p_deg=2 * float(self.settings["pole"]["rest_deg"]),
                           rate_deg_s=float(self.settings["pole"]["rest_rate_deg_s"])):
                    st.update(phase="avg", t_avg=self._t())
                    self._say("Pendulum zero", "Averaging the hanging angle - do not touch.", "busy")
            elif st.get("phase") == "avg":
                if self._t() - st["t_avg"] >= 4.0:
                    t = self.buf[:, COL["t"]]
                    seg = self.buf[t >= st["t_avg"], COL["theta"]]
                    if np.ptp(seg) * DEG > 3 * float(self.settings["pole"]["rest_deg"]):
                        st["phase"] = "rest"
                        self._say("Pendulum zero", "The pole moved - let it hang still again.", "action")
                        return
                    old = float((self.cal_entry.get("pole") or {}).get("theta_offset", 0.0))
                    new = math.atan2(math.sin(old + float(np.mean(seg))), math.cos(old + float(np.mean(seg))))
                    self.cal.update(self.backend, "pole", {"theta_offset": new, "rest_std_deg": float(np.std(seg) * DEG)})
                    self.rig.send({"op": "set_calibration", "calibration": self.cal_entry})
                    self.log(f"Pendulum zero: offset {new * DEG:+.3f} deg (rest std {np.std(seg) * DEG:.3f} deg)")
                    self._proc = None
                    self._set_state("idle")
                    self._say("Ready", "Pendulum zero calibrated.", "ok")

    def _report_direction(self, ramps):
        vmax = float(self.settings["homing"]["max_voltage"])
        lines, ok = [], bool(ramps)
        for r in ramps:
            d = r.get("direction") or 1.0
            ub, ds = r.get("u_break"), r.get("ds")
            if ub is None or ds is None:
                lines.append(f"{'+' if d > 0 else '-'} ramp: no motion up to {vmax:.1f} V (raise homing.max_voltage)")
                ok = False
                continue
            good = ds * d > 0
            ok &= good
            lines.append(f"{ub:+.2f} V moved the cart {ds * 1000:+.1f} mm on the encoder: {'OK' if good else 'WRONG SIGN'}")
            if abs(ub) > 0.7 * vmax:
                lines.append(f"  breakaway {abs(ub):.2f} V is close to homing.max_voltage {vmax:.1f} V: raise it")
        if ramps and all(r.get("ds") is not None and r["ds"] * (r.get("direction") or 1.0) < 0 for r in ramps):
            lines.append("Positive voltage moves the encoder toward -x: set output.invert (or flip encoders.cart_sign) "
                         "in the CHAT_SAC hardware config, reconnect and repeat the check.")
        for line in lines:
            self.log("Direction check: " + line)
        self._say("Direction check " + ("passed" if ok else "FAILED"), "\n".join(lines), "ok" if ok else "fault")

    def _save_proc_log(self, status="done"):
        log = getattr(self, "_proc_log", None)
        self._proc_log = None
        if not log or not log["rows"]:
            return
        self._write(self._write_proc_log, log, status, copy.deepcopy(self.settings), name=f"procedure {log['name']}")

    def _write_proc_log(self, log: dict, status: str, settings: dict):
        rec = np.concatenate(log["rows"])
        PROCEDURES_DIR.mkdir(parents=True, exist_ok=True)
        base = PROCEDURES_DIR / f"{log['start']:%Y%m%d_%H%M%S}_{self.backend}_{log['name']}"
        np.savez_compressed(base.with_suffix(".npz"), **{n: rec[:, i] for i, n in enumerate(TEL_FIELDS)})
        meta = {"procedure": log["name"], "backend": self.backend, "status": status, "saved_utc": now_iso(),
                "events": log["events"], "settings": settings, "fields": list(TEL_FIELDS)}
        base.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")

    # ------------------------------------------------------------------ main update
    def update(self, rows: np.ndarray, events: list[dict], status: dict):
        if self._writes:
            self._check_writes()
        if status:
            self.status = status
        if rows is not None and len(rows):
            if self.dt is None and len(rows) > 1:
                self.dt = float(np.median(np.diff(rows[:, COL["t"]]))) or 0.01
            self.buf = np.concatenate([self.buf, rows])[-3000:]
            if self.recording:
                self.rec.append(rows)
            if self._proc is not None and getattr(self, "_proc_log", None) is not None:
                self._proc_log["rows"].append(rows)
        if self.dt is None:
            self.dt = 0.01
        for ev in events:
            self.events_log.append(ev)
            if self.recording:
                self._st.setdefault("events", []).append(ev)
            if ev["type"] == "fault":
                self.log(f"FAULT: {ev['reason']}")
                if self.current is not None:
                    if self.recording:
                        self._save(status="aborted")
                    self.recording = False
                    self.queue.insert(0, self.current)
                    self.current = None
                    self._set_state("paused")
                    self._say("Fault - campaign paused", ev["reason"] + "  Reset the fault, then Resume.", "fault")
            elif ev["type"] == "error":
                self.log(f"Rig: {ev.get('message')}")
        if self._proc is not None:
            if getattr(self, "_proc_log", None) is not None:
                self._proc_log["events"].extend(events)
            self._update_proc(events)
            if self._proc is None:
                self._save_proc_log()
            return
        if self.current is None or self.state in ("idle", "paused"):
            return
        getattr(self, f"_on_{self.state}")(events)

    def resume(self):
        if self.state == "paused":
            self._next()

    # ------------------------------------------------------------------ experiment flow
    def _next(self):
        self.recording = False
        if not self.queue:
            self.current = None
            self._set_state("idle")
            self._say("Campaign complete", f"{len(self.saved)} record(s) in {self.session_dir}", "ok")
            self.log("All queued experiments done.")
            return
        spec, rep = self.queue.pop(0)
        self.current = (spec, rep)
        self._plan = {}
        self._set_state("planning", future=self._submit(
            self._planner, lambda kw: build_program(spec, **kw),
            {"L": self.L, "settings": copy.deepcopy(self.settings), "dt": self.dt or 0.01, "l_eff": self.l_eff(),
             "pump": dict(self.pump_state)}))
        self._say(f"{spec['id']}  (repeat {rep}/{spec.get('repeats', 1)})", "Planning the experiment", "busy")
        self._on_planning([])

    def _on_planning(self, events):
        future = self._st["future"]
        if not future.done():
            return
        spec, rep = self.current
        L = self.L
        try:
            s0, segs, plan = future.result()
        except Exception as error:          # noqa: BLE001 - shown to the operator; the campaign can go on
            self.log(f"{spec['id']} cannot be planned: {type(error).__name__}: {error}")
            self.current = None
            self._set_state("paused")
            self._say(f"{spec['id']} cannot be planned", f"{error}\nResume continues with the next experiment.", "fault")
            return
        self._plan = {"s0": s0, "segments": segs, "plan": plan}
        self._program([{"kind": "move", "target": s0, "label": "to start"}], "prep")
        self._set_state("moving")
        th = initial_angle(spec)
        self._say(f"{spec['id']}  (repeat {rep}/{spec.get('repeats', 1)})",
                  f"{spec.get('title', '')}\nMoving the cart to s = {s0:.3f} m"
                  + (f" ({s0 - L / 2:+.3f} m from centre)" if L else ""), "busy")
        self.log(f"--- {spec['id']} r{rep}: {spec.get('title', '')}; start s0={s0:.3f} m, theta0="
                 f"{'rest' if th is None else f'{th:+.1f} deg'}; {plan}")

    def _on_moving(self, events):
        if any(ev["type"] == "program_done" and ev.get("tag") == "prep" for ev in events):
            self._set_state("rest")
            self._sim("stop_pole")

    def _on_rest(self, events):
        spec = self.current[0]
        pole = self.settings["pole"]
        win = self._theta_window(float(pole["rest_time_s"]))
        th = self.theta_now() * DEG
        self._say("Stop the pole", "Stop the pole and let it hang still; keep your hands away.", "action",
                  f"{th:+.1f}°")
        ok = (self._t() - self._st["t_enter"] > float(pole["rest_time_s"])
              and at_rest(win, self.dt, p2p_deg=2 * float(pole["rest_deg"]), rate_deg_s=float(pole["rest_rate_deg_s"])))
        if ok:
            rest = float(np.mean(win))
            if abs(rest) * DEG > 2.0:
                self.log(f"Warning: rest angle {rest * DEG:+.2f} deg - consider recalibrating the pendulum zero")
            self._rest_angle = rest
            if initial_angle(spec) is None:
                self._begin_recording()
                self._set_state("countdown")
            else:
                self._set_state("angle")
                self._sim("hold", initial_angle(spec))

    def _on_angle(self, events):
        target = initial_angle(self.current[0]) / DEG
        op = self.settings["operator"]
        th = self.theta_now()
        self._say(f"Set the pole to {target * DEG:+.1f}°", f"now {th * DEG:+.1f}°", "action", f"{th * DEG:+.1f}°")
        win = self._theta_window(float(op["steady_time_s"]))
        if (self._t() - self._st["t_enter"] > float(op["steady_time_s"])
                and steady_near(win, self.dt, target, float(op["angle_tolerance_deg"]))):
            self._theta_hold = float(np.mean(win))
            self._begin_recording()
            self._set_state("release", release_at=self._t() + self._rng.uniform(1.0, 2.0))

    def _on_release(self, events):
        target = initial_angle(self.current[0]) / DEG
        op = self.settings["operator"]
        th = self.theta_now()
        inside = abs(th - target) * DEG <= 1.5 * float(op["angle_tolerance_deg"])
        self._say("NOW RELEASE", f"current {th * DEG:+.1f}°  (target {target * DEG:+.1f}°)  - logging",
                  "go" if inside else "action", f"{th * DEG:+.1f}°")
        if self.sim_operator and self._t() >= self._st["release_at"] and not self._st.get("released"):
            self._sim("release")
            self._st["released"] = True
        rec = np.concatenate(self.rec) if self.rec else np.zeros((0, len(TEL_FIELDS)))
        if len(rec) < 3:
            return
        # update the hold reference while the operator is still holding
        idx = detect_release(rec[:, COL["theta"]], self._theta_hold, threshold_deg=float(op["release_threshold_deg"]))
        if idx is None:
            if len(rec) > int(0.5 / self.dt):
                recent = rec[-int(0.5 / self.dt):, COL["theta"]]
                if np.ptp(recent) * DEG < 0.3:
                    self._theta_hold = float(np.mean(recent))
            return
        k_sug, t_sug = refine_release(rec[:, COL["t"]], rec[:, COL["theta"]], idx, self._theta_hold)
        self._release = {"index_detect": int(idx), "index_suggest": int(k_sug), "t_suggest": float(t_sug),
                         "k_detect": int(rec[idx, COL["k"]]), "k_suggest": int(rec[k_sug, COL["k"]]),
                         "theta_hold": self._theta_hold}
        self.log(f"Release detected; suggested release at t = {t_sug:.3f} s "
                 f"({(rec[idx, COL['t']] - t_sug) * 1000:.0f} ms before detection)")
        self._start_excitation()

    def _on_countdown(self, events):
        left = 2.0 - (self._t() - self._st["t_enter"])
        self._say("Hands off", f"measurement starts in {max(left, 0):.1f} s", "busy", f"{self.theta_now() * DEG:+.1f}°")
        if left <= 0:
            rec = np.concatenate(self.rec)
            i = len(rec) - 1
            self._release = {"index_detect": i, "index_suggest": i, "t_suggest": float(rec[i, COL["t"]]),
                             "k_detect": int(rec[i, COL["k"]]), "k_suggest": int(rec[i, COL["k"]]),
                             "theta_hold": float(rec[i, COL["theta"]]), "from_rest": True}
            self._start_excitation()

    def _begin_recording(self):
        self.rec = [self.buf[-1:].copy()] if len(self.buf) else []
        self.recording = True

    def _start_excitation(self):
        for seg in self._plan["segments"]:
            if seg.get("pump"):                 # the angle feedback starts from the hanging angle just measured
                seg["pump"]["theta_rest"] = float(getattr(self, "_rest_angle", 0.0) or 0.0)
        self._program(self._plan["segments"], "excite")
        startup = bool(self._plan["plan"].get("startup"))
        self._set_state("measure", t_start=self._t(), traj_done_t=None, program_done=False,
                        startup=startup, startup_done_t=None, events=self._st.get("events", []))

    def _on_measure(self, events):
        spec = self.current[0]
        end = spec.get("end", {})
        st = self._st
        for ev in events:
            if ev["type"] == "segment_done" and ev.get("kind") == "traj" and ev.get("index", 0) == 0 \
                    and "amplitude_deg" in (ev.get("result") or {}):
                self._report_pump(ev["result"])
            if ev["type"] == "segment_done" and ev.get("kind") == "traj":
                if st.get("startup") and st["startup_done_t"] is None and ev.get("index", 0) == 0:
                    st["startup_done_t"] = self._t()        # the pump of the startup; the excitation follows
                    self.log(f"Startup pump done after {self._t() - st['t_start']:.1f} s, swing "
                             f"{swing_amplitude_deg(self._theta_window(1.5 * self._pump_period())):.1f} deg")
                else:
                    st["traj_done_t"] = self._t()
            if ev["type"] == "program_done" and ev.get("tag") == "excite":
                st["program_done"] = True
        elapsed = self._t() - st["t_start"]
        kind = spec.get("excitation", {}).get("type", "hold")
        amp = swing_amplitude_deg(self._theta_window(float(end.get("window_s", 3.0))))
        pumping = st.get("startup") and st["startup_done_t"] is None
        self._say(f"{'Pumping' if pumping else 'Measuring'}  {spec['id']} r{self.current[1]}",
                  f"{elapsed:5.1f} s   swing amplitude {amp:.2f}°", "measure", f"{self.theta_now() * DEG:+.1f}°")
        if elapsed >= float(end.get("max_s", 120.0)):
            self._finish("ok", reason="max duration")
            return
        if pumping:                             # the end conditions count from the end of the startup pump
            return
        if kind == "hold":
            since = self._t() - (st["startup_done_t"] if st.get("startup") else st["t_start"])
            if since >= float(end.get("min_s", 8.0)) and amp <= float(end.get("amp_deg", 0.5)):
                self._finish("ok", reason=f"swing below {end.get('amp_deg', 0.5)} deg")
        elif kind == "pump":                    # the free decay after the pump runs until the swing has died out
            if (st["traj_done_t"] is not None and self._t() - st["traj_done_t"] >= float(end.get("settle_s", 6.0))
                    and amp <= float(end.get("amp_deg", 0.5))):
                self._finish("ok", reason="pumped, swing decayed")
        elif kind in ("multisine", "pulse"):
            if st["traj_done_t"] is not None:
                after = self._t() - st["traj_done_t"]
                if after >= float(end.get("settle_s", 6.0)) and (
                        amp <= float(end.get("amp_deg", 0.5)) or after >= float(end.get("tail_s", 20.0))):
                    self._finish("ok", reason="excitation finished and swing settled")
        else:   # friction programs
            if st["program_done"]:
                self._finish("ok", reason="program done")

    def _finish(self, status, reason=""):
        self.log(f"Finished ({reason or status})")
        pump = None
        if status == "ok" and (self.current[0].get("excitation", {}).get("type") == "pump"
                               or self._plan["plan"].get("startup")):
            try:
                pump = self._adapt_pump()
            except Exception as error:      # noqa: BLE001 - the record is still saved
                self.log(f"Pump adaptation failed: {error}")
        meta = self._save(status=status, reason=reason, pump=pump)
        self.recording = False
        self._set_state("review", t_review=self._t())
        self._say("Saved", f"{Path(meta['file']).name}\n{reason}\nNext experiment follows automatically"
                  if self.auto_advance else f"{Path(meta['file']).name}\n{reason}\nPress Next", "ok")

    def _on_review(self, events):
        if self.auto_advance and self._t() - self._st["t_review"] >= self.review_s:
            self._next()

    def _report_pump(self, result: dict):
        """Log the end of an energy pump and what to check if it missed its target."""
        self._st["pump_result"] = result
        target = float((self._plan["plan"].get("startup") or self._plan["plan"])["target_deg"])
        amp = float(result["amplitude_deg"])
        self.log(f"Energy pump done after {result['duration_s']:.1f} s: swing {amp:.1f} deg (target {target:.1f}), "
                 f"identified l = {result['l']:.3f} m, pivot friction {2 * result['friction'] / G * DEG:.1f} deg per half swing"
                 + (f", {result['top_ups']} top-up(s)" if result.get("top_ups") else ""))
        if result.get("angle_sign") == -1:
            self.log("WARNING: the measured swing angle is REVERSED (cart and pole move as if θ had the other sign). The "
                     "pump took this into account, but the recording has the wrong sign: change 'Invert θ sign' in the "
                     "tab '1  Rail & pendulum' and redo the pendulum zero.")
        if result.get("reason") == "no swing response":
            self.log("WARNING: the pole did not respond to the cart. Check that the cart moves (grey against orange line in "
                     "the position plot), that the angle encoder works and that nothing holds the pole.")
        elif result.get("reason") == "timeout" or abs(amp - target) > 0.3 * target:
            self.log("WARNING: the pump missed its target. Check that nothing touches the pole and that the cart follows "
                     "its reference; more cycles or a higher max_pump_s give a pole with high friction more time.")

    def _pump_period(self) -> float:
        """Swing period [s] the current pump (or startup pump) was planned for (2 s without one)."""
        plan = self._plan["plan"]
        plan = plan.get("startup") or plan
        return 2 * math.pi * math.sqrt(plan["l"] / G) if plan.get("l") else 2.0

    def _adapt_pump(self) -> dict | None:
        """After a pump (a ``pump`` experiment or a ``startup`` pump). Energy pump: the largest angle of the free swing
        after it (before an excitation: the amplitude the rig observed at its end) and the length, from the period
        of the free swing or else as identified while pumping, which starts the next pump. Resonant pump: the angle reached, the swing period of the free
        decay and from them the pendulum length and the damping scale for the next pump plan (``pump_state``). After
        a startup the angle is the largest within a quarter period of the pump's end (the excitation follows), and
        the period is measured only when a free swing follows (excitation ``hold``)."""
        st = self._st
        startup = self._plan["plan"].get("startup")
        plan = startup or self._plan["plan"]
        done = st.get("startup_done_t") if startup else st.get("traj_done_t")
        if done is None or not self.rec:
            return None
        rec = np.concatenate(self.rec)
        t = rec[:, COL["t"]]
        th = rec[:, COL["theta"]] - float(getattr(self, "_rest_angle", 0.0) or 0.0)
        period_plan = 2 * math.pi * math.sqrt(plan["l"] / G)
        free_follows = not startup or self.current[0].get("excitation", {}).get("type", "hold") == "hold"
        if plan.get("method") == "energy":
            res = st.get("pump_result") or {}
            after = (t > done) & (t <= done + period_plan)
            reached = (float(np.max(np.abs(th[after]))) * DEG if free_follows and after.any()
                       else res.get("amplitude_deg"))
            free = t > done
            period = swing_period(t[free], th[free], math.radians(1.0)) if free_follows and free.any() else None
            l_free = G * (period / (2 * math.pi)) ** 2 if period else None
            missed = res.get("reason") != "target" or reached is None or \
                abs(reached - plan["target_deg"]) > 0.3 * plan["target_deg"]
            if not missed:                      # a pump that missed its target may have identified a wrong length
                self.pump_state["l"] = l_free or res.get("l") or plan["l"]
                self.pump_state["stop_loss_deg"] = res.get("stop_loss_deg")
            self.log(f"Pump: target {plan['target_deg']:.1f} deg, reached "
                     + (f"{reached:.1f} deg" if reached is not None else "?")
                     + (f"; free swing period {period:.3f} s -> l = {l_free:.3f} m" if l_free else ""))
            return {"method": "energy", "target_deg": plan["target_deg"], "reached_deg": reached, "period_s": period,
                    "l": l_free, "l_pump": res.get("l"), "friction": res.get("friction"), "reason": res.get("reason"),
                    "angle_sign": res.get("angle_sign"), "top_ups": res.get("top_ups"),
                    "stop_loss_deg": res.get("stop_loss_deg"),
                    "startup": bool(startup), "done_s": float(done - t[0])}
        reached = float(np.max(np.abs(th[t <= done + (period_plan if free_follows else 0.25 * period_plan)]))) * DEG
        free = (t > done) & free_follows
        period = swing_period(t[free], th[free], math.radians(1.0)) if free.any() else None
        l_new = G * (period / (2 * math.pi)) ** 2 if period else None
        if l_new is not None and not 0.05 <= l_new <= 5.0:
            l_new = None
        l_model = l_new or plan["l"]
        out = {"target_deg": plan["target_deg"], "reached_deg": reached, "predicted_deg": plan["predicted_peak_deg"],
               "period_s": period, "l": l_new, "scale_before": plan["damping_scale"],
               "startup": bool(startup), "done_s": float(done - t[0])}
        if plan.get("adapt", True):
            a = np.asarray(self._plan["segments"][0]["a"], dtype=float)
            scale = fit_pump_damping_scale(a, float(plan["dt"]), l_model, plan["damping"], reached,
                                           scale=plan["damping_scale"])
            self.pump_state.update(l=l_model, scale=scale)
            out["scale_after"] = scale
        self.log(f"{'Startup pump' if startup else 'Pump'}: target {plan['target_deg']:.1f} deg, reached "
                 f"{reached:.1f} deg"
                 + (f"; free swing period {period:.3f} s -> l = {l_new:.3f} m" if l_new else "; period not measured")
                 + (f"; damping scale {out['scale_before']:.2f} -> {out['scale_after']:.2f}" if "scale_after" in out
                    else ""))
        return out

    # ------------------------------------------------------------------ saving
    def _save(self, status="ok", reason="", pump: dict | None = None) -> dict:
        spec, rep = self.current
        rec = np.concatenate(self.rec) if self.rec else np.zeros((0, len(TEL_FIELDS)))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        base = self.session_dir / f"{spec['id']}_r{rep:02d}_{stamp}"
        arrays = {name: rec[:, i] for i, name in enumerate(TEL_FIELDS)}
        release = getattr(self, "_release", None) if status != "aborted" or hasattr(self, "_release") else None
        spec_copy = {k: v for k, v in spec.items()}
        meta = {"file": str(base.with_suffix(".npz")), "spec": spec_copy, "rep": rep, "status": status,
                "reason": reason, "saved_utc": now_iso(), "backend": self.backend, "dt": self.dt,
                "calibration": self.cal_entry, "release": release, "accepted_release": None,
                "plan": {k: v for k, v in self._plan.get("plan", {}).items()} if hasattr(self, "_plan") else {},
                "start_s": self._plan.get("s0") if hasattr(self, "_plan") else None,
                "rest_angle": getattr(self, "_rest_angle", None),
                "segments": [{k: v for k, v in s.items() if k not in ("s", "v", "a")} for s in
                             (self._plan.get("segments", []) if hasattr(self, "_plan") else [])],
                "events": [e for e in self._st.get("events", []) if e.get("type") != "telemetry"],
                "settings": copy.deepcopy({k: self.settings[k] for k in ("servo", "limits", "pole", "theta_sign",
                                                                         "hardware_config")}),
                "fields": list(TEL_FIELDS), "cable": cable_summary(arrays.get("cable"))}
        if pump is not None:
            meta["pump"] = pump
        if self.parameters:
            from .dataset import apply_parameters
            apply_parameters(meta, self.parameters, "entered in the Experiments tab")
        self.saved.append(meta)
        self.last_saved = meta
        self.last_arrays = arrays
        self._write(_write_record, base, arrays, dict(meta), name=base.name, meta=meta)
        if hasattr(self, "_release"):
            del self._release
        if meta["status"] != "save_failed":
            self.log(f"Saved {base.name} ({len(rec)} samples, {status})")
        if self.on_saved:
            self.on_saved(meta)
        return meta

    def set_release(self, meta: dict, index: int):
        """Operator correction of the release sample (index into the saved arrays)."""
        meta["accepted_release"] = {"index": int(index), "by": "operator", "utc": now_iso()}
        path = Path(meta["file"]).with_suffix(".json")
        self._write(_write_json, path, dict(meta), name=path.name)


def _write_json(path: Path, meta: dict):
    path.write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")


def _write_record(base: Path, arrays: dict[str, np.ndarray], meta: dict, attempts: int = 4):
    """Signals (.npz), then the metadata (.json); retried, as a sync tool or virus scanner can lock a new file."""
    for i in range(attempts):
        try:
            np.savez_compressed(base.with_suffix(".npz"), **arrays)
            _write_json(base.with_suffix(".json"), meta)
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(0.5 * (i + 1))


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


__all__ = ["COL", "DEFAULT_PROTOCOL", "Runner", "STARTUP_KINDS", "build_program", "initial_angle", "load_protocol",
           "startup_spec"]
