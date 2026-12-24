"""Real-time trolley control for the identification experiments.

``RigCore`` is a tick-driven controller (one ``tick()`` per control period: read, control, write)
that owns the backend and all safety logic. It executes *programs*: lists of segments

=========  ======================================================================================
idle       0 V for ``duration`` s
hold       position servo at ``target`` (rail coordinate s, m; None = where the reference is)
move       smooth point-to-point move to ``target`` (``speed``, ``accel``)
traj       follow a reference (``s`` relative to the start point, ``v``, ``a``) sampled at dt, or, with
           ``pump`` instead of the samples, the reference the closed-loop energy pump generates from the
           measured swing (``pump.py``: ``target_deg``, ``l``, ``cycles``, ``travel``, ``vmax``, ``amax``)
home       creep toward an end stop (``direction`` -1/+1): position servo on a slowly advancing
           reference with a bounded lead (robust to stick-slip), contact when the cart stalls at the
           voltage cap, then wait until the position is stable; optional ``assign`` = "left"/"right"
           sets the rail calibration, then backs off
ramp       open-loop voltage ramp from 0 V (``direction``, ``rate`` V/s) until the cart breaks away
           (breakaway voltage reported), then brakes and holds
volts      constant open-loop voltage for ``duration`` or until ``stop_distance`` is covered, then
           brakes and holds
=========  ======================================================================================

After the last segment the cart keeps holding its final reference. ``stop`` writes 0 V at once.

Edge barrier (``safety.py``, every segment except homing, once the rail is known): when the distance to
the end stop ahead is below clearance + v*latency + v^2/(2*decel) the cart brakes at ``barrier_decel``
and the rig then faults; within ``barrier_hard`` of an end stop the output is 0 V at once. Programs
whose reference would enter the barrier are refused.

Rail coordinate: s = x - x_left (x is the backend's raw position), 0 at the end stop found by
homing toward -x and L at the other end stop. Without a rail calibration only ``home``, ``hold``
and ``idle`` run. Swing angle theta: manuscript convention (0 hanging, + toward +s).

``ProcessRig`` runs a RigCore at the control period in a separate process (absolute deadlines,
1 ms timer resolution on Windows), so plotting in the GUI never delays a control tick; ``SyncRig``
runs it inline for tests and offline rehearsal.
"""
from __future__ import annotations

import gc
import math
import faulthandler
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback
from typing import Any

import numpy as np

from . import safety
from .hw import IGOR_ROOT, IdentSimBackend, load_config_checked, make_backend, swing_angle
from .pump import SwingPump
from .trajectories import smooth_move

SEG_CODES = {"none": 0, "idle": 1, "hold": 2, "move": 3, "traj": 4, "home": 5, "ramp": 6, "volts": 7, "brake": 8}
MODES = ("disconnected", "idle", "program", "fault")
TEL_FIELDS = ("k", "t", "s", "x", "theta", "volts", "s_ref", "v_ref", "a_ref", "v_est", "mode", "seg", "flags",
              "period_ms", "io_ms", "phi", "cable")      # cable: measured cable length [m], NaN without a hoist
F_OVERRUN, F_IOERR, F_CLIP, F_LIMIT = 1, 2, 4, 8
RIG_LOG = IGOR_ROOT / "data" / "logs" / "rig_process.log"     # rewritten at every rig process start


class RigFault(RuntimeError):
    pass


class RigCore:
    def __init__(self, settings: dict[str, Any], calibration: dict[str, Any] | None = None):
        self.settings = settings
        self.cfg, self.config_warnings = load_config_checked(settings["hardware_config"], settings.get("backend"))
        self.backend_name = self.cfg.backend
        self.dt = float(self.cfg.loop.control_dt)
        self.backend = None
        self.mode = "disconnected"
        self.fault_reason = ""
        self.k = 0
        self.t0 = None
        self.events: list[dict[str, Any]] = []
        self.calibration = dict(calibration or {})
        self.rail: tuple[float, float] | None = None
        self.theta_offset = 0.0
        self.cable = math.nan                  # measured cable length [m] (NaN without a hoist)
        self.cable_raw: int | None = None
        self.hoist_run: dict[str, Any] | None = None   # manual cable move: volts, t_end (ticks)
        self.apply_calibration(self.calibration)
        self._reset_control()
        for warning in self.config_warnings:
            self.event("warning", message=warning)

    # ------------------------------------------------------------------ setup
    def _reset_control(self):
        self.program: list[dict] = []
        self.seg_i = -1
        self.seg: dict | None = None
        self.st: dict[str, Any] = {}
        self.ref = None                # (s, v, a) of the active servo reference or None
        self.integ = 0.0
        self.v_est = 0.0
        self.last_s = None
        self.theta = 0.0               # swing angle of this tick (feedback of the energy pump)
        self.volts = 0.0
        self.io_failures = 0

    def apply_calibration(self, cal: dict[str, Any]):
        self.calibration = dict(cal or {})
        rail = self.calibration.get("rail") or {}
        if "x_left" in rail and "x_right" in rail:
            self.rail = (float(rail["x_left"]), float(rail["x_right"]))
        elif "x_left" in rail and rail.get("length"):
            self.rail = (float(rail["x_left"]), float(rail["x_left"]) + float(rail["length"]))
        else:
            self.rail = None
        self.theta_offset = float((self.calibration.get("pole") or {}).get("theta_offset", 0.0))

    @property
    def length(self) -> float | None:
        return None if self.rail is None else self.rail[1] - self.rail[0]

    def s_limits(self) -> tuple[float, float] | None:
        if self.rail is None:
            return None
        m = safety.planning_margin(self.settings["limits"])
        return (m, self.length - m)

    def connect(self):
        if self.backend is not None:
            return
        backend = make_backend(self.cfg, self.settings.get("sim"))
        try:
            backend.open()
            backend.write_voltage(0.0)
            backend.set_enabled(False)
        except Exception as error:     # noqa: BLE001 - reported to the operator with a diagnosis
            # Keep no half-open backend: the loop would tick it and fault on every period.
            try:
                backend.close()
            except Exception:          # noqa: BLE001 - the open error is the one to report
                pass
            from .diagnose import connection_report
            self.event("connect_failed", message=f"{type(error).__name__}: {error}",
                       diagnosis=connection_report(self.cfg), trace=traceback.format_exc())
            return
        self.backend = backend
        self.mode = "idle"
        self.k = 0
        self.t0 = None
        self._reset_control()
        self.event("connected", backend=self.backend_name, info=_safe_info(self.backend))

    def disconnect(self):
        if self.backend is None:
            return
        self._stop_hoist("disconnect")
        try:
            self.backend.write_voltage(0.0)
            self.backend.set_enabled(False)
        finally:
            self.backend.close()
            self.backend = None
            self.mode = "disconnected"
            self.event("disconnected")

    def event(self, etype: str, /, **data):
        self.events.append({"type": etype, "k": self.k, **data})

    # ------------------------------------------------------------------ commands
    def command(self, cmd: dict[str, Any]):
        op = cmd.get("op")
        if op == "connect":
            self.connect()
        elif op == "disconnect":
            self.disconnect()
        elif op == "stop":
            self.stop(cmd.get("reason", "operator stop"))
        elif op == "reset_fault":
            if self.mode == "fault":
                self.mode = "idle" if self.backend is not None else "disconnected"
                self.fault_reason = ""
                self.event("fault_reset")
        elif op == "program":
            self.start_program(cmd["segments"], cmd.get("tag", ""))
        elif op == "set_settings":
            self.set_settings(cmd["settings"])
        elif op == "set_calibration":
            self.apply_calibration(cmd["calibration"])
            self.event("calibration_applied", rail=self.rail, theta_offset=self.theta_offset)
        elif op == "sim_operator":
            if isinstance(self.backend, IdentSimBackend):
                self.backend.operator(cmd["action"], cmd.get("angle_deg"), cmd.get("speed_deg_s", 15.0))
        elif op == "hoist":
            self.start_hoist(cmd.get("volts", 0.0), cmd.get("duration_s", 1.0))
        elif op == "hoist_stop":
            self._stop_hoist(cmd.get("reason", "operator"))
        elif op == "set_hoist_length":
            self.set_hoist_length(cmd.get("length_m"))
        elif op == "heartbeat":
            pass
        else:
            self.event("error", message=f"unknown command {op}")

    def set_settings(self, new: dict[str, Any]):
        """Live update (servo, limits, homing, ...): takes effect on the next tick. The hardware
        configuration and the backend only change on reconnect."""
        fixed = ("hardware_config", "backend")
        changed_fixed = [k for k in fixed if k in new and new[k] != self.settings.get(k)]
        self.settings = {**new, **{k: self.settings[k] for k in fixed if k in self.settings}}
        self.event("settings_applied", needs_reconnect=changed_fixed)

    # ------------------------------------------------------------------ cable hoist (manual, cart idle)
    def _hoist_problem(self, volts: float) -> str | None:
        h = self.cfg.hoist
        if self.backend is None:
            return "not connected"
        if not h.enabled:
            return "no cable hoist in the hardware configuration (hoist.enabled)"
        if self.backend_name == "pokeys" and self.cfg.hoist_mode == "none":
            return "no cable output is mapped (hoist.output_mode, or output.mode for 'same', is none)"
        if self.mode != "idle":
            return f"the cable moves only while the rig is idle (mode {self.mode})"
        if not math.isfinite(self.cable):
            return "no cable length measurement yet"
        if volts > 0 and self.cable >= h.max_length_m:
            return f"the cable is at {self.cable:.3f} m, the longest allowed (hoist.max_length_m)"
        if volts < 0 and self.cable <= h.min_length_m:
            return f"the cable is at {self.cable:.3f} m, the shortest allowed (hoist.min_length_m)"
        return None

    def start_hoist(self, volts, duration_s):
        """Drive the cable at ``volts`` (+ lengthens) for ``duration_s`` (at most the manual limits)."""
        h = self.cfg.hoist
        volts, duration = float(volts), float(duration_s)
        problem = self._hoist_problem(volts)
        if problem is None and not (math.isfinite(volts) and abs(volts) <= h.manual_max_voltage + 1e-9):
            problem = f"|V| must be <= {h.manual_max_voltage:g} V (hoist.manual_max_voltage)"
        if problem is None and not 0.0 < duration <= self.cfg.safety.max_manual_duration_s + 1e-9:
            problem = f"duration must be in (0, {self.cfg.safety.max_manual_duration_s:g}] s"
        if problem:
            self.event("error", message=f"cable: {problem}")
            return
        if self.hoist_run is None:
            self.backend.set_enabled(True)
        self.hoist_run = {"volts": volts, "k_end": self.k + int(round(duration / self.dt))}
        self.event("hoist_started", volts=volts, duration_s=duration, length_m=self.cable)

    def _stop_hoist(self, reason: str) -> None:
        """Cable output to 0 V (never raises)."""
        if self.hoist_run is None:
            return
        self.hoist_run = None
        try:
            self.backend.write_hoist_voltage(0.0)
            if self.mode != "program":
                self.backend.set_enabled(False)
        except Exception:               # noqa: BLE001 - stopping must not fail
            pass
        self.event("hoist_stopped", reason=reason, length_m=None if not math.isfinite(self.cable) else self.cable)

    def _tick_hoist(self) -> None:
        run = self.hoist_run
        if run is None:
            return
        if self.mode != "idle":
            self._stop_hoist(f"rig {self.mode}")
        elif self.k >= run["k_end"]:
            self._stop_hoist("duration reached")
        elif self._hoist_problem(run["volts"]):
            self._stop_hoist(self._hoist_problem(run["volts"]))
        else:
            try:
                self.backend.write_hoist_voltage(run["volts"])
            except Exception as error:  # noqa: BLE001
                self._stop_hoist(f"cable output failed: {error}")

    def set_hoist_length(self, length_m):
        """The cable is ``length_m`` now: the reference (raw counts, length) of the measurement. The GUI saves it in
        the hardware configuration (event ``hoist_reference``)."""
        if self.hoist_run is not None or self.backend is None or not self.cfg.hoist.enabled or self.cable_raw is None:
            self.event("error", message="cable: set the length with a connected, configured and still hoist")
            return
        length = float(length_m)
        self.cfg = self.cfg.with_section("hoist", ref_counts=int(self.cable_raw), ref_length_m=length)
        self.backend.set_hoist_reference(self.cfg.hoist)
        self.cable = length
        self.event("hoist_reference", ref_counts=int(self.cable_raw), ref_length_m=length)

    def stop(self, reason="stop"):
        self._stop_hoist(reason)
        keep = (self.last_s, self.v_est)
        self._reset_control()
        self.last_s, self.v_est = keep
        if self.backend is not None:
            self._write(0.0)
            self.backend.set_enabled(False)
            if self.mode != "fault":
                self.mode = "idle"
        self.event("stopped", reason=reason)

    def fault(self, reason: str):
        self._stop_hoist(f"fault: {reason}")
        self._reset_control()
        if self.backend is not None:
            try:
                self._write(0.0)
                self.backend.set_enabled(False)
            except Exception:           # noqa: BLE001 - already faulting
                pass
        self.mode = "fault"
        self.fault_reason = reason
        self.event("fault", reason=reason)

    def start_program(self, segments: list[dict], tag: str = ""):
        self._stop_hoist("a program started")
        if self.backend is None:
            self.event("error", message="not connected")
            return
        if self.mode == "fault":
            self.event("error", message=f"in fault: {self.fault_reason}")
            return
        needs_rail = {"move", "traj", "ramp", "volts"}
        rail_known = self.rail is not None
        for seg in segments:
            if seg["kind"] not in SEG_CODES:
                self.event("error", message=f"unknown segment {seg['kind']}")
                return
            if seg["kind"] == "home" and seg.get("assign") in ("left", "right"):
                rail_known = True
            if seg["kind"] in needs_rail and not rail_known and not seg.get("relative"):
                self.event("error", message="rail not calibrated: home the cart first")
                return
        keep = (self.ref, self.last_s, self.v_est)
        self._reset_control()
        self.ref, self.last_s, self.v_est = keep      # a new program never forgets the measured state
        self.program = list(segments)
        self.tag = tag
        self.mode = "program"
        self.backend.set_enabled(True)
        self._next_segment()

    # ------------------------------------------------------------------ segments
    def _next_segment(self):
        try:
            self._advance_segment()
        except RigFault as error:
            self.fault(str(error))

    def _advance_segment(self):
        if self.seg is not None:
            self.event("segment_done", index=self.seg_i, kind=self.seg["kind"], tag=getattr(self, "tag", ""),
                       label=self.seg.get("label", ""), result=self.st.get("result", {}))
        self.seg_i += 1
        if self.seg_i >= len(self.program):
            self.event("program_done", tag=getattr(self, "tag", ""))
            if self.ref is not None:
                self.seg = {"kind": "hold", "target": None, "duration": None, "label": "final hold"}
                self.program.append(self.seg)
                self._start_segment(self.seg)
            else:
                self.seg = None
                self.program = []
                self.mode = "idle"
                self._write(0.0)
            return
        self.seg = self.program[self.seg_i]
        self._start_segment(self.seg)

    def _s_now(self):
        return self.last_s if self.last_s is not None else 0.0

    def _ref_start(self):
        return self.ref[0] if self.ref is not None else self._s_now()

    def _clamp_target(self, s):
        lim = self.s_limits()
        if lim is None:
            return s
        return min(max(s, lim[0]), lim[1])

    def _start_segment(self, seg):
        kind = seg["kind"]
        self.st = {"n": 0, "result": {}}
        if kind == "idle":
            self.ref = None
        elif kind == "hold":
            tgt = seg.get("target")
            s0 = self._ref_start() if tgt is None else self._clamp_target(float(tgt))
            self.ref = (s0, 0.0, 0.0)
        elif kind == "move":
            mv = self.settings["move"]
            s0 = self._ref_start()
            target = seg["target"]
            if target == "center":
                if self.rail is None:
                    raise RigFault("move to center needs a rail calibration")
                tgt = 0.5 * self.length
            elif isinstance(target, dict) and "fraction" in target:
                if self.rail is None:
                    raise RigFault("move to a rail fraction needs a rail calibration")
                tgt = float(target["fraction"]) * self.length
            else:
                tgt = float(target) if not seg.get("relative") else s0 + float(target)
            tgt = self._clamp_target(tgt)
            _, s, v, a = smooth_move(s0, tgt, float(seg.get("speed", mv["speed"])), float(seg.get("accel", mv["accel"])),
                                     self.dt)
            if self.rail is not None:
                excess = safety.barrier_excess(s, v, self.length, self.settings["limits"])
                if excess > 0:
                    raise RigFault(f"move to {tgt:.3f} m would enter the edge barrier by {excess * 1000:.0f} mm "
                                   "(lower move speed/accel)")
            self.st.update(s=s, v=v, a=a)
            self.ref = (s[0], v[0], a[0])
        elif kind == "traj" and seg.get("pump"):
            self._start_pump(seg)
        elif kind == "traj":
            s_rel = np.asarray(seg["s"], dtype=float)
            s0 = self._ref_start() if seg.get("start") is None else float(seg["start"])
            lim = self.s_limits()
            if lim is not None and (s0 + s_rel.min() < lim[0] - 1e-6 or s0 + s_rel.max() > lim[1] + 1e-6):
                self.fault(f"trajectory leaves the rail ({s0 + s_rel.min():.3f}..{s0 + s_rel.max():.3f} m, "
                           f"allowed {lim[0]:.3f}..{lim[1]:.3f})")
                return
            if self.rail is not None:
                excess = safety.barrier_excess(s0 + s_rel, np.asarray(seg["v"], dtype=float), self.length,
                                               self.settings["limits"])
                if excess > 0:
                    self.fault(f"trajectory would enter the edge barrier by {excess * 1000:.0f} mm "
                               "(reduce the amplitude/speed or the barrier settings)")
                    return
            self.st.update(s=s0 + s_rel, v=np.asarray(seg["v"], dtype=float), a=np.asarray(seg["a"], dtype=float))
            self.ref = (self.st["s"][0], self.st["v"][0], self.st["a"][0])
            self.st["result"] = {"start_k": self.k + 1, "s0": s0}
        elif kind == "home":
            self.ref = None
            self.st.update(phase="wait", t_phase=0.0, integ=0.0, hist=[], t=0.0)
        elif kind in ("ramp", "volts"):
            self.ref = None
            self.st.update(phase="drive", s0=self.last_s, u=0.0, t=0.0, still=0.0)   # None: set on the first tick
        elif kind == "brake":
            if seg.get("barrier"):
                hard = safety.barrier_params(self.settings["limits"])[3]
                self._start_brake(float(self.settings["limits"].get("barrier_decel", 2.0)),
                                  clip=(hard, self.length - hard))
            else:
                self._start_brake()

    def _start_pump(self, seg):
        """Closed-loop energy pump around the present reference position. Its reference never leaves +-travel nor
        exceeds vmax, so it is refused unless even vmax at the ends of the travel stays out of the edge barrier."""
        s0, p = self._ref_start(), seg["pump"]
        travel, vmax = float(p["travel"]), float(p["vmax"])
        if self.rail is None:
            raise RigFault("the pump needs a rail calibration")
        lim = self.s_limits()
        excess = safety.barrier_excess([s0 - travel, s0 + travel], [-vmax, vmax], self.length, self.settings["limits"])
        if s0 - travel < lim[0] - 1e-6 or s0 + travel > lim[1] + 1e-6 or excess > 0:
            raise RigFault(f"pump: +-{travel:.3f} m at up to {vmax:.2f} m/s around s = {s0:.3f} m does not stay clear "
                           "of the edge barrier")
        self.ref = (s0, 0.0, 0.0)
        self.st.update(gen=SwingPump(self.dt, **p), s0=s0)
        self.st["result"] = {"start_k": self.k + 1, "s0": s0}

    def _start_brake(self, decel: float | None = None, clip=None):
        a_b = float(decel if decel is not None else self.settings["limits"]["max_accel"])
        v0 = self.v_est
        T = abs(v0) / a_b if a_b > 0 else 0.0
        n = max(1, int(math.ceil(T / self.dt)))
        t = np.arange(n + 1) * self.dt
        sg = 1.0 if v0 >= 0 else -1.0
        tt = np.minimum(t, T)
        s = self._s_now() + v0 * tt - 0.5 * sg * a_b * tt ** 2
        v = v0 - sg * a_b * tt
        a = np.where(t < T, -sg * a_b, 0.0)
        lim = clip if clip is not None else self.s_limits()
        if lim is not None:
            s = np.clip(s, *lim)            # never brake toward a point outside the safe range
        self.st.update(s=s, v=v, a=a, phase="brake", n=0)
        self.ref = (s[0], v[0], a[0])

    # ------------------------------------------------------------------ control
    def _servo(self, s, v, ref, holding):
        sv = self.settings["servo"]
        s_r, v_r, a_r = ref
        e = s_r - s
        db = float(sv["deadband_m"]) if holding else 0.0
        e_eff = 0.0 if abs(e) < db else e - math.copysign(db, e)
        if not (holding and abs(e) < db):
            self.integ += float(sv["ki"]) * e * self.dt
        il = float(sv["i_limit_v"])
        self.integ = max(-il, min(il, self.integ))
        u = float(sv["kp"]) * e_eff + float(sv["kd"]) * (v_r - v) + self.integ + self._ff(s_r, v_r, a_r)
        return u, e

    def _ff(self, s, v, a):
        sv = self.settings["servo"]
        pos = v >= 0
        visc = float(sv["ff_viscous_pos"] if pos else sv["ff_viscous_neg"])
        coul = float(sv["ff_coulomb_pos"] if pos else sv["ff_coulomb_neg"])
        u = float(sv["ff_mass"]) * a + visc * v + coul * math.tanh(v / max(float(sv["ff_coulomb_speed"]), 1e-6))
        px = sv.get("ff_profile_x") or []
        if px and abs(v) > 1e-4:
            prof = sv["ff_profile_pos"] if pos else sv["ff_profile_neg"]
            if len(prof) == len(px):
                u += float(np.interp(s, px, prof)) * math.tanh(v / max(float(sv["ff_coulomb_speed"]), 1e-6))
        return u

    def _write(self, u):
        lim = float(self.settings["limits"]["max_voltage"])
        flags = 0
        if abs(u) > lim:
            u = math.copysign(lim, u)
            flags |= F_CLIP
        self.volts = self.backend.write_voltage(u)
        return flags

    def tick(self, now: float | None = None):
        """One control period. Returns the telemetry row (tuple in TEL_FIELDS order)."""
        if self.backend is None:
            return None
        flags = 0
        t_io0 = time.perf_counter()
        try:
            meas = self.backend.read()
            self.io_failures = 0
        except Exception as error:     # noqa: BLE001
            self.io_failures += 1
            if self.io_failures >= 3:
                self.fault(f"I/O failure: {error}")
            return None
        cable = getattr(meas, "hoist", None)
        self.cable = math.nan if cable is None else float(cable)
        self.cable_raw = getattr(meas, "hoist_raw", None)
        if self.t0 is None:
            self.t0 = meas.t
        t = meas.t - self.t0 if not getattr(self.backend, "simulated", False) else self.k * self.dt
        x = meas.x
        s = x - self.rail[0] if self.rail is not None else x
        theta = swing_angle(meas.phi, float(self.settings.get("theta_sign", 1)), self.theta_offset)
        if self.last_s is None:
            self.v_est = 0.0
        else:
            alpha = float(self.settings["servo"]["v_filter_alpha"])
            self.v_est = alpha * (s - self.last_s) / self.dt + (1 - alpha) * self.v_est
        self.last_s = s
        self.theta = theta
        u = 0.0
        if self.mode == "program" and self.seg is not None and self.rail is not None and self.seg["kind"] != "home":
            self._check_barrier(s)
        if self.mode == "program" and self.seg is not None:
            try:
                u, flags = self._run_segment(s, x)
            except RigFault as error:
                self.fault(str(error))
                u = 0.0
        if self.mode != "program":
            u = 0.0
        try:
            flags |= self._write(u)
        except Exception as error:     # noqa: BLE001
            flags |= F_IOERR
            self.fault(f"write failed: {error}")
        io_ms = (time.perf_counter() - t_io0) * 1000.0
        ref = self.ref or (math.nan, math.nan, math.nan)
        self._tick_hoist()
        row = (self.k, t, s, x, theta, self.volts, ref[0], ref[1], ref[2], self.v_est, MODES.index(self.mode),
               SEG_CODES[self.seg["kind"]] if (self.seg is not None and self.mode == "program") else 0, flags,
               0.0, io_ms, meas.phi, self.cable)
        self.k += 1
        return row

    def _check_barrier(self, s):
        lims = self.settings["limits"]
        if self.st.get("phase") == "brake" or self.seg["kind"] == "brake":
            lims = {**lims, "barrier_latency_s": 0.0}  # already braking: trip only if the brake underperforms
        what, dist, b = safety.check(s, self.v_est, self.length, lims)
        if what == "hard":
            self.fault(f"edge: cart {dist * 1000:.0f} mm from an end stop (hard limit "
                       f"{float(lims.get('barrier_hard', 0.01)) * 1000:.0f} mm)")
            return
        if what == "barrier" and not self.seg.get("barrier"):
            reason = (f"edge barrier: {dist * 1000:.0f} mm from the end stop at {abs(self.v_est):.2f} m/s "
                      f"(needs {b * 1000:.0f} mm)")
            self.event("barrier", s=s, v=self.v_est, distance=dist, needed=b,
                       segment=self.seg.get("label", self.seg["kind"]))
            self.program = [{"kind": "brake", "barrier": True, "reason": reason, "label": "edge barrier brake"}]
            self.seg_i, self.seg = 0, self.program[0]
            self.integ = 0.0
            self._start_segment(self.seg)

    def _guard_rail(self, s, kind):
        lim = self.s_limits()
        if lim is None:
            return
        tol = 0.5 * float(self.settings["limits"]["rail_margin"])
        if s < lim[0] - tol or s > lim[1] + tol:
            raise RigFault(f"cart outside the allowed rail range in {kind} (s = {s:.3f} m)")

    def _run_segment(self, s, x):
        seg, st, kind = self.seg, self.st, self.seg["kind"]
        st["n"] += 1
        lims = self.settings["limits"]
        if kind == "idle":
            if seg.get("duration") is not None and st["n"] * self.dt >= float(seg["duration"]):
                self._next_segment()
            return 0.0, 0
        if kind == "hold":
            u, e = self._servo(s, self.v_est, self.ref, holding=True)
            if abs(e) > float(lims["max_tracking_error"]):
                raise RigFault(f"hold error {e * 1000:.1f} mm")
            if seg.get("duration") is not None and st["n"] * self.dt >= float(seg["duration"]):
                self._next_segment()
            return u, 0
        if kind in ("move", "traj", "brake"):
            if "gen" in st:                     # energy pump: the reference is computed from the measured swing
                s_r, v_r, a_r, done = st["gen"].step(self.theta, s - st["s0"])
                self.ref = (st["s0"] + s_r, v_r, a_r)
            else:
                i = min(st["n"] - 1, len(st["s"]) - 1)
                self.ref = (float(st["s"][i]), float(st["v"][i]), float(st["a"][i]))
                done = st["n"] >= len(st["s"])
            if self.rail is not None and not seg.get("barrier"):
                self._guard_rail(s, kind)
            u, e = self._servo(s, self.v_est, self.ref, holding=False)
            if abs(e) > float(lims["max_tracking_error"]) and not seg.get("barrier"):
                raise RigFault(f"{kind} tracking error {e * 1000:.1f} mm")
            if done:
                if seg.get("barrier"):          # stopped by the edge barrier: stop and report
                    if abs(self.v_est) > 0.01 and st["n"] < len(st["s"]) + int(1.0 / self.dt):
                        return u, 0
                    self.fault(seg["reason"])
                    return 0.0, 0
                if kind == "traj":
                    st["result"]["end_k"] = self.k
                if "gen" in st:
                    st["result"].update(st["gen"].result())
                self.ref = (self.ref[0], 0.0, 0.0)
                self._next_segment()
            return u, 0
        if kind == "home":
            return self._run_home(s, x)
        if kind in ("ramp", "volts"):
            return self._run_open_loop(s)
        return 0.0, 0

    def _run_home(self, s, x):
        """Homing toward an end stop with stick-slip friction.

        wait    0 V until the cart has stood still for ``start_settle_s``.
        creep   position servo (P + I) on a reference that advances at ``speed`` from where the cart
                stood. The output only ever pushes toward the stop: the reference never leads the cart
                by more than ``max_lead``, and once the cart catches up after a breakaway the push and
                the integrator drop to zero, so friction stops it and the average speed is ``speed``
                however large the stick-slip jumps are; above ``overspeed`` the output is 0 V.
                Contact = reference at full lead, output at the voltage cap and no motion for
                ``stall_window_s``.
        settle  constant ``settle_voltage`` against the stop until the position has been stable for
                ``settle_s``; the end-stop position is the mean over that window.
        backoff smooth relative move away from the stop.
        """
        seg, st, hp = self.seg, self.st, self.settings["homing"]
        st["t"] += self.dt
        d = 1.0 if float(seg.get("direction", -1)) > 0 else -1.0
        vmax = min(float(seg.get("max_voltage", hp["max_voltage"])), float(self.settings["limits"]["max_voltage"]))
        tol = float(hp["stall_distance"])
        offset = x - s                                   # raw x minus the reported coordinate
        st["hist"].append((st["t"], x))
        keep = max(float(hp["stall_window_s"]), float(hp["settle_s"]), float(hp["start_settle_s"])) + 0.1
        while st["hist"] and st["hist"][0][0] < st["t"] - keep:
            st["hist"].pop(0)

        def still(window):
            xs = [h[1] for h in st["hist"] if h[0] >= st["t"] - window]
            return st["t"] - st["t_phase"] >= window and (max(xs) - min(xs)) < tol

        def enter(phase):
            st["phase"], st["t_phase"] = phase, st["t"]

        ph = st["phase"]
        if ph == "wait":
            self.ref = None
            if still(float(hp["start_settle_s"])) or st["t"] - st["t_phase"] > 10.0:
                st.update(x0=x, x_ref=x, integ=0.0)
                enter("creep")
            return 0.0, 0
        if ph == "creep":
            speed = float(seg.get("speed", hp["speed"]))
            lead_max = float(hp["max_lead"])
            st["x_ref"] += d * speed * self.dt
            lead = d * (st["x_ref"] - x)
            if lead > lead_max:                          # cart is stuck: the reference waits for it
                st["x_ref"] = x + d * lead_max
                lead = lead_max
            e = st["x_ref"] - x
            if d * e <= 0.0:                             # cart passed the reference: no push, friction stops it
                st["integ"] = 0.0
                u = 0.0
            else:
                st["integ"] = d * min(vmax, max(0.0, d * st["integ"] + float(hp["ki"]) * abs(e) * self.dt))
                u = d * min(vmax, d * (float(hp["kp"]) * e + st["integ"]))   # only ever toward the stop
            if d * self.v_est > float(hp["overspeed"]):  # breakaway jump: coast
                u, st["integ"] = 0.0, 0.0
            progress = d * (x - st["x0"])
            if progress < -float(hp["wrong_way_distance"]):
                raise RigFault(f"homing: cart moved {abs(progress) * 1000:.1f} mm opposite to the commanded "
                               "direction; check output.invert / encoders.cart_sign in the hardware config")
            if progress > float(hp["max_travel"]):
                raise RigFault(f"homing: no end stop within {hp['max_travel']} m")
            if st["t"] - st["t_phase"] > float(hp["timeout_s"]):
                raise RigFault("homing timeout (no end stop found)")
            self.ref = (st["x_ref"] - offset, d * speed, 0.0)
            if lead >= 0.95 * lead_max and abs(u) >= 0.95 * vmax and still(float(hp["stall_window_s"])):
                enter("settle")
                st["settle_v"] = d * min(float(hp["settle_voltage"]), vmax)
                return st["settle_v"], 0
            return u, 0
        if ph == "settle":
            win = float(hp["settle_s"])
            if still(win):
                xs = [h[1] for h in st["hist"] if h[0] >= st["t"] - win]
                x_end = float(np.mean(xs))
                self._home_found(seg, st, hp, d, x_end, x)
                return 0.0, 0
            if st["t"] - st["t_phase"] > 5.0 * win + 2.0:
                raise RigFault("homing: the position at the end stop does not settle")
            return st["settle_v"], 0
        # back-off phase
        st["bk"] = st.get("bk", 0) + 1
        i = min(st["bk"] - 1, len(st["s"]) - 1)
        self.ref = (float(st["s"][i]), float(st["v"][i]), float(st["a"][i]))
        u, e = self._servo(s, self.v_est, self.ref, holding=False)
        if abs(e) > float(self.settings["limits"]["max_tracking_error"]):
            raise RigFault(f"homing back-off tracking error {e * 1000:.1f} mm")
        if st["bk"] >= len(st["s"]) + 20:
            self.ref = (float(st["s"][-1]), 0.0, 0.0)
            self._next_segment()
        return u, 0

    def _home_found(self, seg, st, hp, d, x_end, x_now):
        st["result"] = {"direction": d, "x": x_end, "time": st["t"]}
        assign = seg.get("assign")
        if assign == "left":
            L = seg.get("length")
            right = (x_end + float(L)) if L else (self.rail[1] if self.rail else None)
            self.rail = (x_end, right) if right is not None else (x_end, x_end + 10.0)
            if not L and self.rail[1] - self.rail[0] > 5.0:
                self.rail = (x_end, x_end + 10.0)   # provisional until the right end is found
        elif assign == "right":
            left = self.rail[0] if self.rail else None
            if left is None:
                raise RigFault("assign right needs the left end first")
            self.rail = (left, x_end)
        self.event("home_done", direction=d, x=x_end, rail=self.rail, assign=assign)
        back = float(seg.get("backoff", hp["backoff"]))
        s_now = x_now - self.rail[0] if self.rail is not None else x_now
        self.last_s = s_now
        self.integ = 0.0
        _, ss, vv, aa = smooth_move(s_now, s_now - d * back, 0.05, 0.2, self.dt)
        st.update(phase="backoff", s=ss, v=vv, a=aa, bk=0)

    def _run_open_loop(self, s):
        seg, st = self.seg, self.st
        st["t"] += self.dt
        lim = self.s_limits()
        d = 1.0 if float(seg.get("direction", 1)) > 0 else -1.0
        vmax = min(float(seg.get("max_voltage", 6.0)), float(self.settings["limits"]["max_voltage"]))
        near = lim is not None and ((d > 0 and s > lim[1] - 0.01) or (d < 0 and s < lim[0] + 0.01))
        if st.get("s0") is None:
            st["s0"] = s
        if st["phase"] == "drive":
            if seg["kind"] == "ramp":
                st["u"] = min(vmax, st["u"] + float(seg.get("rate", 0.5)) * self.dt)
                moved = abs(s - st["s0"]) > float(seg.get("break_distance", 0.0005))
                if moved and "u_break" not in st["result"]:
                    st["result"].update(u_break=d * st["u"], s0=st["s0"], t_break=st["t"], direction=d)
                    self.event("breakaway", u=d * st["u"], s=st["s0"], direction=d)
                done = moved or st["u"] >= vmax - 1e-9 or near
                if moved:
                    st["phase"] = "coast"
                    st["tc"] = 0.0
                    return 0.0, 0
                if done:
                    st["result"].setdefault("u_break", None)
                    st["result"]["ds"] = None
                    if seg.get("brake", True):
                        self._begin_brake()
                    else:
                        self.ref = None
                        self._next_segment()
                    return 0.0, 0
                return d * st["u"], 0
            # constant voltage
            st["u"] = float(seg["value"])
            dist = abs(s - st["s0"])
            # stop driving 2 cm before the edge barrier would trip (it brakes at the barrier deceleration)
            L = self.length
            v_pred = 1.1 * abs(self.v_est) + 0.02          # still accelerating: plan with a faster cart
            stop_room = float(safety.barrier_distance(v_pred, self.settings["limits"])) + 0.02
            if (st["t"] >= float(seg.get("duration", 1.0)) or dist >= float(seg.get("stop_distance", 0.2)) or
                    (L is not None and ((st["u"] > 0 and L - s < stop_room) or (st["u"] < 0 and s < stop_room)))):
                st["result"].update(s0=st["s0"], s1=s, t=st["t"], u=st["u"])
                self._begin_brake()
                return 0.0, 0
            return st["u"], 0
        if st["phase"] == "coast":            # after breakaway: 0 V until the cart stops
            st["tc"] += self.dt
            if abs(self.v_est) < 0.002 or st["tc"] > 1.0 or near:
                st["result"]["ds"] = s - st["s0"]
                if seg.get("brake", True):
                    self._begin_brake()
                else:                         # sign check: never close a loop of unknown sign
                    self.ref = None
                    self._next_segment()
            return 0.0, 0
        # braking with the servo
        i = min(st["n_b"], len(st["s"]) - 1)
        st["n_b"] += 1
        self.ref = (float(st["s"][i]), float(st["v"][i]), float(st["a"][i]))
        u, _ = self._servo(s, self.v_est, self.ref, holding=False)
        if st["n_b"] >= len(st["s"]) + int(0.3 / self.dt):
            self.ref = (float(st["s"][-1]), 0.0, 0.0)
            self._next_segment()
        return u, 0

    def _begin_brake(self):
        st = self.st
        res = st.get("result", {})
        self._start_brake(float(self.settings["limits"].get("barrier_decel", 2.0)))
        st["result"] = res
        st["phase"] = "brake"
        st["n_b"] = 0
        self.integ = 0.0

    def status(self) -> dict[str, Any]:
        h = self.cfg.hoist
        return {"mode": self.mode, "fault": self.fault_reason, "rail": self.rail, "length": self.length,
                "cable": None if not math.isfinite(self.cable) else self.cable, "cable_raw": self.cable_raw,
                "hoist": None if not h.enabled else {"moving": self.hoist_run is not None,
                                                     "volts": self.hoist_run["volts"] if self.hoist_run else 0.0,
                                                     "min_length_m": h.min_length_m, "max_length_m": h.max_length_m,
                                                     "manual_max_voltage": h.manual_max_voltage,
                                                     # the length coefficients, for the check in the GUI
                                                     "meters_per_count": h.meters_per_count, "sign": h.sign,
                                                     "ref_counts": h.ref_counts, "ref_length_m": h.ref_length_m},
                "theta_offset": self.theta_offset, "backend": self.backend_name,
                "segment": None if self.seg is None else {"index": self.seg_i, "kind": self.seg["kind"],
                                                          "label": self.seg.get("label", ""),
                                                          "count": len(self.program)}}


def _safe_info(backend):
    try:
        return backend.info()
    except Exception:                  # noqa: BLE001
        return {}


# ======================================================================================
# Inline and process runners with one interface: send(cmd); poll() -> (rows, events, status)
# ======================================================================================
class SyncRig:
    """Runs RigCore inline (tests, offline rehearsal). ``advance(n)`` executes n ticks."""

    def __init__(self, settings, calibration=None):
        self.core = RigCore(settings, calibration)
        self._rows: list[tuple] = []

    def send(self, cmd):
        self.core.command(cmd)

    def advance(self, n=1):
        for _ in range(n):
            row = self.core.tick()
            if row is not None:
                self._rows.append(row)

    def poll(self):
        rows, self._rows = self._rows, []
        ev, self.core.events = self.core.events, []
        return (np.array(rows, dtype=float) if rows else np.zeros((0, len(TEL_FIELDS)))), ev, self.core.status()

    def close(self):
        self.core.disconnect()


def _process_main(settings, calibration, cmd_q, tel_q, log_path=None):
    """Rig process entry: logs to ``log_path`` (stdout, stderr and native crash dumps via faulthandler) and,
    if the loop dies, sends a last ``process_error`` event with the traceback before exiting."""
    if log_path:
        try:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            log = open(log_path, "w", buffering=1, encoding="utf-8")      # noqa: SIM115 - lives with the process
            sys.stdout = sys.stderr = log
            faulthandler.enable(log)
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} rig process {os.getpid()} started: backend "
                  f"{settings.get('backend')}, hardware config {settings.get('hardware_config')}")
        except OSError:
            pass
    try:
        _process_loop(settings, calibration, cmd_q, tel_q)
    except BaseException as error:     # noqa: BLE001 - reported, then re-raised to end the process
        trace = traceback.format_exc()
        print(trace, flush=True)
        try:
            tel_q.put(("tel", None, [{"type": "process_error", "k": 0, "message": f"{type(error).__name__}: {error}",
                                      "trace": trace}], {"mode": "disconnected"}), timeout=1.0)
        except Exception:              # noqa: BLE001
            pass
        raise


def _process_loop(settings, calibration, cmd_q, tel_q):
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x80)
        except Exception:              # noqa: BLE001
            pass
    core = RigCore(settings, calibration)
    dt = core.dt
    rows: list[tuple] = []
    last_cmd = time.perf_counter()
    last_send = 0.0
    next_t = time.perf_counter()
    running = True
    hb_timeout = float(settings["limits"]["heartbeat_timeout_s"])
    period_prev = None
    while running:
        try:
            while True:
                cmd = cmd_q.get_nowait()
                last_cmd = time.perf_counter()
                if cmd.get("op") == "quit":
                    running = False
                    break
                try:
                    core.command(cmd)
                except Exception as error:         # noqa: BLE001
                    core.event("error", message=f"{type(error).__name__}: {error}", trace=traceback.format_exc())
                    if core.mode == "program":
                        core.fault(f"command failed: {error}")
        except queue.Empty:
            pass
        if not running:
            break
        now = time.perf_counter()
        if core.backend is not None:
            if (core.mode == "program" or core.hoist_run is not None) and now - last_cmd > hb_timeout:
                core.fault(f"GUI heartbeat lost (nothing from the GUI for {now - last_cmd:.2f} s, limit "
                           f"{hb_timeout:g} s)")
            gc.disable() if core.mode == "program" else gc.enable()
            try:
                row = core.tick()
            except Exception as error:             # noqa: BLE001
                core.fault(f"tick failed: {type(error).__name__}: {error}")
                row = None
            if row is not None:
                tnow = time.perf_counter()
                period = (tnow - period_prev) * 1000.0 if period_prev is not None else dt * 1000.0
                period_prev = tnow
                row = row[:13] + (period,) + row[14:]
                if period > 1.5 * dt * 1000.0:
                    row = row[:12] + (row[12] + F_OVERRUN,) + row[13:]
                rows.append(row)
            next_t += dt
            if now - next_t > 5 * dt:                  # fell behind: resynchronise, never burst
                next_t = now + dt
        else:
            next_t = now + 0.02
            period_prev = None
        if rows and (now - last_send > 0.05 or len(rows) >= 10) or core.events:
            try:
                tel_q.put_nowait(("tel", np.array(rows, dtype=float) if rows else None, core.events, core.status()))
                rows, core.events = [], []
                last_send = now
            except queue.Full:
                pass
        # wait for the next deadline: sleep, then spin
        while True:
            rem = next_t - time.perf_counter()
            if rem <= 0:
                break
            if rem > 0.002:
                time.sleep(rem - 0.0015)
    core.disconnect()
    try:
        tel_q.put(("tel", None, core.events + [{"type": "process_exit"}], core.status()), timeout=1.0)
    except Exception:                  # noqa: BLE001
        pass


class ProcessRig:
    """RigCore in a separate process; telemetry arrives in batches through a queue."""

    def __init__(self, settings, calibration=None, log_path: Path | None = RIG_LOG):
        ctx = mp.get_context("spawn")
        self.cmd_q = ctx.Queue()
        self.tel_q = ctx.Queue()           # unbounded: a slow GUI must never lose recorded samples
        self.log_path = Path(log_path) if log_path else None
        self.proc = ctx.Process(target=_process_main, args=(settings, calibration, self.cmd_q, self.tel_q,
                                                            str(self.log_path) if self.log_path else None),
                                daemon=True, name="igor-rig")
        self.proc.start()
        self.status: dict[str, Any] = {"mode": "disconnected"}

    def send(self, cmd):
        self.cmd_q.put(cmd)

    def poll(self):
        rows, events = [], []
        while True:
            try:
                kind, r, ev, status = self.tel_q.get_nowait()
            except queue.Empty:
                break
            if r is not None and len(r):
                rows.append(r)
            events.extend(ev)
            self.status = status
        arr = np.concatenate(rows) if rows else np.zeros((0, len(TEL_FIELDS)))
        return arr, events, self.status

    def alive(self):
        return self.proc.is_alive()

    @property
    def exitcode(self):
        return self.proc.exitcode

    def log_tail(self, n: int = 20) -> list[str]:
        """The last lines of the rig process log (empty if there is none)."""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
        except (AttributeError, OSError):
            return []

    def close(self, timeout=3.0):
        if self.proc.is_alive():
            self.send({"op": "stop"})
            self.send({"op": "quit"})
            self.proc.join(timeout)
            if self.proc.is_alive():
                self.proc.terminate()


__all__ = ["MODES", "ProcessRig", "RigCore", "SEG_CODES", "SyncRig", "TEL_FIELDS"]
