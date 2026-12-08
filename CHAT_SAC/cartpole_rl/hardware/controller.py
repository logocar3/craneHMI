"""The separate 100 Hz control process: state machine, safety, policy execution and UDP server.

``ControllerCore`` is socket-free and clock-injected, so it is unit-testable.
Each ``tick(now)`` does, in this order::

    read sensors -> safety checks -> mode logic -> write the command -> record

Modes: ``disconnected`` (no I/O), ``idle`` (0 V, sensors still read for display),
``policy`` (the exported actor closes the loop), ``manual`` (constant voltage
for a bounded time), ``test`` (open-loop pulse / square / sine), ``fault``
(latched 0 V until ``reset_fault``).

The optional cable hoist (``config.hoist``) moves only by hand while the cart is
idle: ``hoist_voltage`` drives it for a bounded time, stopped early by ``stop``,
a fault, a lost heartbeat or the cable-length limits; ``set_hoist_length``
stores the reference of the length measurement.

Policy ticks reproduce the training environment exactly: the observation is
built from the measurement of this tick and the normalized action that was
actually sent on the previous tick (see ``policy.ObservationBuilder``); the
command is written in the same tick with no added delay.

``ControllerServer`` owns the UDP socket and the real-time loop (absolute
deadlines, sleep then spin, missed ticks skipped and counted, no file I/O in
moving ticks). Whatever happens -- stop, fault, exception, Ctrl+C, GUI gone --
the output goes to 0 V and the amplifier enable line drops.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import gc
import json
import logging
import math
import os
from pathlib import Path
import random
import signal
import socket
import time
from typing import Any, Callable

import numpy as np

from .backends import Backend, Measurement, make_backend, wrap_angle
from .config import HardwareConfig
from .protocol import (
    COMMANDS, FLAG_IO_ERROR, FLAG_LIMIT, FLAG_OVERRUN, FLAG_RAMPING, FLAG_RECORDING, FLAG_REFERENCE_CHANGED,
    MAX_DATAGRAM_BYTES, MAX_SAMPLES_PER_PACKET, MODE_CODES, REFERENCE_PROGRAMS, TELEMETRY_FIELDS, TEST_PROFILES,
    decode_command, encode_json, encode_telemetry,
)

VERSION = "1.0"
LOGGER = logging.getLogger(__name__)
MOVING_MODES = ("policy", "manual", "test")
REFERENCE_MARGIN = 0.02          # set_reference keeps x_ref this far inside the soft limit (m)
REST_WINDOW_S = 0.1              # finite-difference window for the rest check
IO_REFRESH_S = 0.25              # live I/O snapshot period while idle


class CommandError(ValueError):
    """A command that cannot be executed in the current state (answered with ok=false)."""


def _number(name: str, value: Any, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CommandError(f"{name} must be a finite number")
    value = float(value)
    if minimum is not None and value < minimum:
        raise CommandError(f"{name} must be >= {minimum:g}")
    if maximum is not None and value > maximum:
        raise CommandError(f"{name} must be <= {maximum:g}")
    return value


class Recorder:
    """Preallocated per-run telemetry store; files are written only after the run, at 0 V."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.data = np.full((self.capacity, len(TELEMETRY_FIELDS)), np.nan)
        self.count = 0
        self.active = False
        self.truncated = False
        self.meta: dict[str, Any] = {}

    def start(self, meta: dict[str, Any]) -> None:
        self.count, self.active, self.truncated, self.meta = 0, True, False, dict(meta)

    def append(self, row: tuple) -> None:
        if not self.active:
            return
        if self.count >= self.capacity:
            self.truncated = True
            return
        self.data[self.count] = row
        self.count += 1

    def finish(self, reason: str) -> dict[str, Any] | None:
        if not self.active:
            return None
        self.active = False
        if not self.count:
            return None
        return {"rows": self.data[:self.count].copy(), "meta": {**self.meta, "ended": reason,
                                                                 "truncated": self.truncated, "samples": self.count}}


class ControllerCore:
    """Socket-free controller state machine; see the module docstring."""

    def __init__(self, config: HardwareConfig, *, project_root: Path | None = None,
                 backend_factory: Callable[..., Backend] = make_backend,
                 wall_clock: Callable[[], float] = time.monotonic):
        self.config = config.validate()
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.backend_factory = backend_factory
        self.wall_clock = wall_clock
        self.backend: Backend | None = None
        self.mode = "disconnected"
        self.fault: str | None = None
        self.bundle = None
        self.bundle_path: str | None = None
        self.builder = None
        self.reference: float | None = None
        self.reward_inputs: list[float] | None = None    # raw values the policy observes (tuning knobs)
        self._reward_input_changes: list[dict[str, Any]] = []
        self.program: dict[str, Any] = {"mode": "manual"}
        self.recording = True
        self.last_record: str | None = None
        self.logs: deque[dict[str, Any]] = deque(maxlen=500)
        self.last_heartbeat: float | None = None
        self.seq = 0
        self.start_time: float | None = None          # control clock of the first tick
        self._last_now: float | None = None
        self._last_measurement: Measurement | None = None
        self._history: deque[tuple[float, float, float]] = deque(maxlen=64)
        self._volts = 0.0
        self._io_failures = 0
        self._overruns_in_row = 0
        self._ramp: tuple[float, float] | None = None   # (start volts, start time) of a stop ramp
        self._hoist_run: dict[str, Any] | None = None    # manual cable move: volts, start, duration
        self._hoist_volts = 0.0
        self._run: dict[str, Any] = {}
        self._fresh_policy = False
        self._program_next = math.inf
        self._program_index = 0
        self._rng = random.Random(0)
        self._pending_save: dict[str, Any] | None = None
        self._reference_changed = False
        self.io: dict[str, Any] | None = None
        self._io_time = -math.inf
        self._io_error_logged = False
        capacity = int(math.ceil(self.config.loop.record_max_seconds / self.config.loop.control_dt)) + 1
        self.recorder = Recorder(capacity)
        self.timing = {"ticks": 0, "overruns": 0, "missed": 0, "period_sum": 0.0, "period_max": 0.0,
                       "io_sum": 0.0, "io_max": 0.0, "compute_max": 0.0, "periods": 0}

    # ------------------------------------------------------------------ logging
    def log(self, message: str, level: str = "info") -> None:
        """Queue a log line for the GUI and the process log."""
        entry = {"level": level, "message": message, "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        self.logs.append(entry)
        getattr(LOGGER, "warning" if level == "warning" else "error" if level == "error" else "info")(message)

    @property
    def moving(self) -> bool:
        """True while an output may be non-zero (a moving mode, a stop ramp or a cable move)."""
        return self.mode in MOVING_MODES or self._ramp is not None or self._hoist_run is not None

    # ------------------------------------------------------------------ cable hoist
    def hoist_voltage(self, now: float, *, volts: Any, duration_s: Any = 1.0) -> dict[str, Any]:
        """Drive the cable for ``duration_s`` (cart idle only); + volts lengthen the cable."""
        hoist = self.config.hoist
        if not hoist.enabled:
            raise CommandError("No cable hoist is configured (hoist.enabled is false)")
        if self.mode != "idle" or self._ramp is not None:
            raise CommandError(f"Move the cable only while the cart is idle (mode is {self.mode})")
        volts = _number("volts", volts)
        if abs(volts) > hoist.manual_max_voltage + 1e-9:
            raise CommandError(f"|V| must be <= {hoist.manual_max_voltage:g} V (hoist.manual_max_voltage)")
        duration = _number("duration_s", duration_s, minimum=0.0, maximum=self.config.safety.max_manual_duration_s)
        problem = self._hoist_limit(volts)
        if problem:
            raise CommandError(problem)
        if self._hoist_run is None:
            self.backend.set_enabled(True)
        self._hoist_run = {"volts": volts, "start": now, "duration": duration}
        self.log(f"Cable {volts:+.2f} V for {duration:g} s")
        return {"volts": volts, "duration_s": duration}

    def _hoist_limit(self, volts: float) -> str | None:
        """Why a cable command of this sign must not run now (None: it may)."""
        m = self._last_measurement
        hoist = self.config.hoist
        if m is None or m.hoist is None:
            return "No cable length measurement"
        if volts > 0 and m.hoist >= hoist.max_length_m:
            return f"The cable is at {m.hoist:.3f} m, the longest allowed (hoist.max_length_m {hoist.max_length_m:g})"
        if volts < 0 and m.hoist <= hoist.min_length_m:
            return f"The cable is at {m.hoist:.3f} m, the shortest allowed (hoist.min_length_m {hoist.min_length_m:g})"
        return None

    def _stop_hoist(self, reason: str) -> None:
        """Cable output to 0 V (never raises); the amplifier stays enabled only for a moving cart."""
        if self._hoist_run is None and not self._hoist_volts:
            return
        was = self._hoist_run is not None
        self._hoist_run = None
        self._hoist_volts = 0.0
        if self.backend is None:
            return
        try:
            self.backend.write_hoist_voltage(0.0)
            if self.mode not in MOVING_MODES and self._ramp is None:
                self.backend.set_enabled(False)
        except Exception as error:
            self.log(f"Could not reach the cable output while stopping it: {error}", "error")
        if was:
            self.log(f"Cable stopped ({reason})")

    def set_hoist_length(self, length_m: Any) -> dict[str, Any]:
        """The cable is ``length_m`` now: store the reference (raw counts, length) of the length measurement."""
        if not self.config.hoist.enabled:
            raise CommandError("No cable hoist is configured (hoist.enabled is false)")
        if self._hoist_run is not None:
            raise CommandError("Stop the cable first")
        length = _number("length_m", length_m, minimum=0.0, maximum=100.0)
        m = self._last_measurement
        if m is None or m.hoist_raw is None:
            raise CommandError("No cable measurement yet")
        self.config = self.config.with_section("hoist", ref_counts=int(m.hoist_raw), ref_length_m=length)
        self.backend.set_hoist_reference(self.config.hoist)
        self._last_measurement = self.backend.read()
        self.log(f"Cable length set to {length:.4f} m at raw count {m.hoist_raw}; save the configuration to keep it")
        return {"ref_counts": int(m.hoist_raw), "ref_length_m": length}

    # ------------------------------------------------------------------ connection
    def connect(self) -> dict[str, Any]:
        if self.mode != "disconnected":
            raise CommandError("Already connected; disconnect first")
        backend = self.backend_factory(self.config, project_root=self.project_root)
        try:
            backend.open()
            measurement = backend.read()
        except Exception:
            try:
                backend.close()
            except Exception:
                pass
            raise
        self.backend = backend
        self._last_measurement = measurement
        self._history.clear()
        self.mode, self.fault = "idle", None
        self._io_failures = self._overruns_in_row = 0
        self.io, self._io_time, self._io_error_logged = None, -math.inf, False
        self.log(f"Connected to the {backend.name} backend")
        for note in getattr(backend, "notes", ()):
            self.log(note, "warning")
        if self.config.output.mode == "none":
            self.log("No command output is mapped (output.mode none): monitoring only, motion is refused", "warning")
        return backend.info()

    def disconnect(self) -> None:
        if self.backend is None:
            self.mode = "disconnected"
            return
        self._end_run("disconnect")
        self._safe_output()
        try:
            self.backend.close()
        finally:
            self.backend = None
            self.mode = "disconnected"
            self.log("Disconnected; output at 0 V")

    def _safe_output(self) -> None:
        """Best effort: 0 V on the cart and the cable, amplifier disabled (never raises)."""
        self._ramp = None
        self._volts = 0.0
        self._hoist_run = None
        self._hoist_volts = 0.0
        if self.backend is None:
            return
        for action in (lambda: self.backend.write_voltage(0.0), lambda: self.backend.write_hoist_voltage(0.0),
                       lambda: self.backend.set_enabled(False)):
            try:
                action()
            except Exception as error:     # a dead device must not stop the shutdown
                self.log(f"Could not reach the output while making it safe: {error}", "error")

    # ------------------------------------------------------------------ faults
    def trip(self, reason: str) -> None:
        """Latch a fault: 0 V, amplifier off, end the run."""
        was = self.mode
        self._end_run(f"fault: {reason}")
        self._safe_output()
        self.mode, self.fault = "fault", reason
        if was != "fault":
            self.log(f"FAULT: {reason}", "error")

    def reset_fault(self) -> None:
        if self.mode != "fault":
            raise CommandError("There is no fault to reset")
        if self.backend is None:
            self.mode, self.fault = "disconnected", None
            return
        try:
            measurement = self.backend.read()
        except Exception as error:
            raise CommandError(f"The device still does not answer: {error}") from error
        if abs(measurement.x) > self.config.safety.soft_x_limit:
            raise CommandError(f"The cart is at x = {measurement.x:+.3f} m, outside the soft limit "
                               f"±{self.config.safety.soft_x_limit:.3f} m; move it back by hand first")
        self._last_measurement = measurement
        self._io_failures = self._overruns_in_row = 0
        self.mode, self.fault = "idle", None
        self.log("Fault reset; idle at 0 V")

    # ------------------------------------------------------------------ policy
    def load_policy(self, path: str) -> dict[str, Any]:
        if self.moving:
            raise CommandError("Stop the current motion before loading a policy")
        from .policy import load_policy_bundle

        resolved = Path(path).expanduser()
        if not resolved.is_absolute():
            resolved = self.project_root / resolved
        bundle = load_policy_bundle(resolved)
        if abs(bundle.control_dt - self.config.loop.control_dt) > 1e-9:
            self.log(f"The policy was trained at {1000 * bundle.control_dt:g} ms but the loop runs at "
                     f"{1000 * self.config.loop.control_dt:g} ms; it cannot be started", "warning")
        for warning in bundle.metadata.get("warnings") or ():
            self.log(f"Policy note: {warning}", "warning")
        self.bundle, self.bundle_path = bundle, str(resolved.resolve())
        self.builder = bundle.observation_builder()
        self.reward_inputs = list(bundle.default_reward_inputs()) or None
        if bundle.layout.reward_inputs and bundle.reward_input_ranges is None:
            self.log("This bundle does not record its reward-input ranges; its exported values are fixed. "
                     "Re-export it to tune them here", "warning")
        if bundle.layout.tracking and self.reference is None:
            self.reference = 0.0
        self.log(f"Loaded policy {resolved.name}" + (
            "" if not self.reward_inputs else
            ", reward inputs " + ", ".join(f"input{i + 1} = {value:g}" for i, value in enumerate(self.reward_inputs))))
        return self.policy_summary()

    def set_reward_inputs(self, values: Any, now: float | None = None) -> list[float]:
        """Set the raw reward inputs the policy observes (live; validated against the trained ranges)."""
        from .policy import normalize_reward_inputs

        if self.bundle is None:
            raise CommandError("Load a policy bundle first")
        ranges = self.bundle.reward_input_ranges
        if not self.bundle.layout.reward_inputs:
            raise CommandError("This policy has no reward inputs")
        if ranges is None:
            raise CommandError("This bundle does not record its reward-input ranges; re-export it to tune them")
        if isinstance(values, (int, float)) and not isinstance(values, bool):
            values = [values]
        if not isinstance(values, (list, tuple)):
            raise CommandError("set_reward_inputs needs a list of values")
        try:
            normalized = normalize_reward_inputs(ranges, list(values))
        except ValueError as error:
            raise CommandError(str(error)) from None
        raw = [float(value) for value in values]
        self.builder.set_reward_inputs(normalized)
        if raw != self.reward_inputs:
            self.reward_inputs = raw
            text = ", ".join(f"input{i + 1} = {value:g}" for i, value in enumerate(raw))
            if self.mode == "policy" and self._run:
                if now is not None:
                    self._reward_input_changes.append({"t": now - self._run["start"], "values": raw})
                self.log(f"Reward inputs changed during the run: {text}")
            else:
                self.log(f"Reward inputs: {text}")
        return raw

    def policy_summary(self) -> dict[str, Any] | None:
        if self.bundle is None:
            return None
        layout = self.bundle.layout
        summary = {"path": self.bundle_path, "architecture": self.bundle.policy.architecture,
                   "hidden": self.bundle.policy.hidden, "observation_dim": layout.observation_dim,
                   "voltage_limit": self.bundle.voltage_limit, "control_dt": self.bundle.control_dt,
                   "reference_range": self.bundle.reference_range,
                   "reference_min_step": self.bundle.reference_min_step, "include_time": layout.include_time,
                   "max_steps": layout.max_steps, "tracking": layout.tracking,
                   "reward_input_ranges": (None if self.bundle.reward_input_ranges is None
                                           else [list(pair) for pair in self.bundle.reward_input_ranges])}
        for key in ("algorithm", "run_id", "checkpoint_id", "stage_index"):
            if key in self.bundle.metadata:
                summary[key] = self.bundle.metadata[key]
        return summary

    def _rest_problem(self) -> str | None:
        safety = self.config.safety
        m = self._last_measurement
        if m is None:
            return "No measurement yet"
        if abs(m.x) > safety.soft_x_limit:
            return f"the cart is outside the soft limit (x = {m.x:+.3f} m)"
        sway = math.degrees(abs(wrap_angle(m.phi - math.pi)))
        if sway > safety.rest_sway_deg:
            return f"the pole is {sway:.1f}° from hanging (limit {safety.rest_sway_deg:g}°)"
        if len(self._history) >= 2:
            t_new, x_new, p_new = self._history[-1]
            old = next((item for item in self._history if t_new - item[0] <= REST_WINDOW_S + 1e-9), self._history[0])
            span = t_new - old[0]
            if span > 0:
                speed = abs(x_new - old[1]) / span
                rate = abs(wrap_angle(p_new - old[2])) / span
                if speed > safety.rest_speed or rate > safety.rest_speed:
                    return f"the rig is still moving ({speed:.3f} m/s, {rate:.3f} rad/s)"
        return None

    def start_policy(self, now: float, *, duration_s: float = 0.0, reference: float | None = None,
                     skip_rest_check: bool = False, reward_inputs: Any = None) -> dict[str, Any]:
        if self.mode != "idle" or self._ramp is not None:
            raise CommandError(f"A policy can only start from idle (mode is {self.mode})")
        if self.bundle is None:
            raise CommandError("Load a policy bundle first")
        if abs(self.bundle.control_dt - self.config.loop.control_dt) > 1e-9:
            raise CommandError(f"The policy needs a {1000 * self.bundle.control_dt:g} ms loop; this controller runs "
                               f"at {1000 * self.config.loop.control_dt:g} ms")
        duration = _number("duration_s", duration_s, minimum=0.0, maximum=24 * 3600.0)
        layout = self.bundle.layout
        if layout.include_time:
            duration = layout.max_steps * self.bundle.control_dt
        if reference is not None:
            self._set_reference(reference)
        if reward_inputs is not None and layout.reward_inputs:
            self.set_reward_inputs(reward_inputs)
        if layout.tracking and self.reference is None:
            self.reference = 0.0
        if not skip_rest_check and self.config.safety.start_requires_rest:
            problem = self._rest_problem()
            if problem:
                raise CommandError(f"Not at rest: {problem}. Wait, or tick 'skip rest check' if you are sure")
        self.mode = "policy"
        self._fresh_policy = True
        self._run = {"mode": "policy", "start": now, "duration": duration}
        self._program_index = 0
        self._program_next = now + self.program.get("period_s", math.inf) if self.program["mode"] != "manual" else math.inf
        if self.program["mode"] != "manual":
            self._advance_program(now, first=True)
        self._reward_input_changes = []
        self._begin_run(now, {"policy": self.policy_summary(), "duration_s": duration,
                              "reward_inputs": None if self.reward_inputs is None else list(self.reward_inputs)})
        self.backend.set_enabled(True)
        self.log(f"Policy started" + (f" for {duration:g} s" if duration else " (until stop)") +
                 (f", x_ref = {self.reference:+.3f} m" if layout.tracking else "") +
                 ("" if not self.reward_inputs else
                  ", " + ", ".join(f"input{i + 1} = {value:g}" for i, value in enumerate(self.reward_inputs))))
        return {"duration_s": duration, "reference": self.reference, "reward_inputs": self.reward_inputs}

    # ------------------------------------------------------------------ reference
    def _set_reference(self, value: Any) -> float:
        value = _number("x_ref", value)
        limit = self.config.safety.soft_x_limit - REFERENCE_MARGIN
        clamped = max(-limit, min(limit, value))
        if clamped != value:
            self.log(f"x_ref {value:+.3f} m clamped to {clamped:+.3f} m (soft limit)", "warning")
        trained = self.bundle.reference_range if self.bundle is not None else None
        if trained is not None and abs(clamped) > trained + 1e-9:
            self.log(f"x_ref {clamped:+.3f} m is outside the trained range ±{trained:.3f} m", "warning")
        if self.reference is None or abs(clamped - self.reference) > 1e-12:
            self._reference_changed = True
        self.reference = clamped
        return clamped

    def set_reference(self, value: Any) -> float:
        self.program = {"mode": "manual"}
        self._program_next = math.inf
        return self._set_reference(value)

    def reference_program(self, now: float, *, mode: str = "manual", period_s: float = 5.0,
                          values: list | None = None, amplitude: float | None = None,
                          seed: int | None = None) -> dict[str, Any]:
        if mode not in REFERENCE_PROGRAMS:
            raise CommandError(f"Reference program must be one of {', '.join(REFERENCE_PROGRAMS)}")
        program: dict[str, Any] = {"mode": mode}
        if mode != "manual":
            program["period_s"] = _number("period_s", period_s, minimum=0.5, maximum=3600.0)
            default = self.bundle.reference_range if self.bundle is not None and self.bundle.reference_range else 0.2
            program["amplitude"] = _number("amplitude", default if amplitude is None else amplitude,
                                           minimum=0.0, maximum=self.config.safety.soft_x_limit - REFERENCE_MARGIN)
        if mode == "sequence":
            if not isinstance(values, list) or not values or len(values) > 1000:
                raise CommandError("A sequence needs 1..1000 reference values")
            program["values"] = [_number("values[]", value) for value in values]
        if mode == "random":
            if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
                raise CommandError("seed must be an integer")
            program["seed"] = 0 if seed is None else seed
            self._rng = random.Random(program["seed"])
        self.program = program
        self._program_index = 0
        if mode == "manual":
            self._program_next = math.inf
        elif self.mode == "policy":
            self._advance_program(now, first=True)
        return program

    def _advance_program(self, now: float, *, first: bool = False) -> None:
        program = self.program
        mode = program["mode"]
        if mode == "manual":
            return
        amplitude = program["amplitude"]
        if mode == "square":
            value = amplitude if self._program_index % 2 == 0 else -amplitude
        elif mode == "sequence":
            value = program["values"][self._program_index % len(program["values"])]
        else:
            x = self._last_measurement.x if self._last_measurement else 0.0
            step = self.bundle.reference_min_step if self.bundle is not None else 0.0
            value = self._rng.uniform(-amplitude, amplitude)
            for _ in range(100):
                if abs(value - x) >= step:
                    break
                value = self._rng.uniform(-amplitude, amplitude)
        self._program_index += 1
        self._set_reference(value)
        self._program_next = now + program["period_s"]
        if not first:
            self.log(f"Reference program: x_ref = {self.reference:+.3f} m")

    # ------------------------------------------------------------------ manual / test
    def manual_voltage(self, now: float, *, volts: Any, duration_s: Any = 1.0) -> dict[str, Any]:
        if self.mode not in ("idle", "manual") or self._ramp is not None:
            raise CommandError(f"Manual voltage needs idle (mode is {self.mode})")
        safety = self.config.safety
        volts = _number("volts", volts)
        if abs(volts) > safety.manual_max_voltage + 1e-9:
            raise CommandError(f"|V| must be <= {safety.manual_max_voltage:g} V (safety.manual_max_voltage)")
        duration = _number("duration_s", duration_s, minimum=0.0, maximum=safety.max_manual_duration_s)
        new_run = self.mode != "manual"
        self.mode = "manual"
        self._run = {"mode": "manual", "start": now, "duration": duration, "volts": volts}
        if new_run:
            self._begin_run(now, {"manual_volts": volts, "duration_s": duration})
            self.backend.set_enabled(True)
        self.log(f"Manual {volts:+.2f} V for {duration:g} s")
        return {"volts": volts, "duration_s": duration}

    def test_move(self, now: float, *, profile: str = "pulse", amplitude_v: Any = 1.0, duration_s: Any = 1.0,
                  period_s: Any = 1.0) -> dict[str, Any]:
        if self.mode != "idle" or self._ramp is not None:
            raise CommandError(f"A test move needs idle (mode is {self.mode})")
        if profile not in TEST_PROFILES:
            raise CommandError(f"profile must be one of {', '.join(TEST_PROFILES)}")
        safety = self.config.safety
        amplitude = _number("amplitude_v", amplitude_v)
        if abs(amplitude) > safety.manual_max_voltage + 1e-9:
            raise CommandError(f"|amplitude| must be <= {safety.manual_max_voltage:g} V (safety.manual_max_voltage)")
        duration = _number("duration_s", duration_s, minimum=0.01, maximum=safety.max_manual_duration_s)
        period = _number("period_s", period_s, minimum=2 * self.config.loop.control_dt, maximum=60.0)
        self.mode = "test"
        self._run = {"mode": "test", "start": now, "duration": duration, "profile": profile,
                     "amplitude": amplitude, "period": period}
        self._begin_run(now, {"profile": profile, "amplitude_v": amplitude, "duration_s": duration,
                              "period_s": period})
        self.backend.set_enabled(True)
        self.log(f"Test move: {profile} {amplitude:+.2f} V, {duration:g} s" +
                 ("" if profile == "pulse" else f", period {period:g} s"))
        return dict(profile=profile, amplitude_v=amplitude, duration_s=duration, period_s=period)

    def _test_volts(self, elapsed: float) -> float:
        run = self._run
        if run["profile"] == "pulse":
            return run["amplitude"]
        phase = elapsed / run["period"]
        if run["profile"] == "square":
            return run["amplitude"] if (phase % 1.0) < 0.5 else -run["amplitude"]
        return run["amplitude"] * math.sin(2 * math.pi * phase)

    # ------------------------------------------------------------------ stop / runs
    def stop(self, now: float, reason: str = "stop") -> None:
        """Bring the output to 0 V (ramp if configured) and return to idle; stops the cable too."""
        self._stop_hoist(reason)
        if self.mode in MOVING_MODES:
            ramp = self.config.safety.ramp_down_s
            self.mode = "idle"
            if ramp > 0 and abs(self._volts) > 1e-9:
                self._ramp = (self._volts, now)
            else:
                self._end_run(reason)
                self._safe_output()
            self.log(f"Stopped ({reason})")
        elif self._ramp is not None and reason != "stop":
            self._end_run(reason)
            self._safe_output()

    def _begin_run(self, now: float, meta: dict[str, Any]) -> None:
        self._ramp = None
        if self.recording:
            self.recorder.start({"mode": self.mode, "started_utc": datetime.now(timezone.utc).isoformat(),
                                 "start_time": now, **meta})
        gc.disable()

    def _end_run(self, reason: str) -> None:
        finished = self.recorder.finish(reason)
        if finished is not None:
            finished["meta"].update(config=self.config.to_dict(), backend=self.backend.info() if self.backend else None,
                                    timing=self.timing_summary())
            if self._reward_input_changes:
                finished["meta"]["reward_input_changes"] = list(self._reward_input_changes)
            self._pending_save = finished
        self._reward_input_changes = []
        self._run = {}
        self._fresh_policy = False
        gc.enable()

    def save_pending(self) -> str | None:
        """Write a finished recording (call only while not moving). Returns the .npz path."""
        if self._pending_save is None or self.moving:
            return None
        from cartpole_rl.research.atomic_io import cleanup_temporary, replace_file, temporary_sibling, write_json_atomic

        item, self._pending_save = self._pending_save, None
        folder = Path(self.config.record_dir).expanduser()
        if not folder.is_absolute():
            folder = self.project_root / folder
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = folder / f"{stamp}_{item['meta'].get('mode', 'run')}.npz"
        rows = item["rows"]
        columns = {name: rows[:, index] for index, name in enumerate(TELEMETRY_FIELDS)}
        temporary = temporary_sibling(path)
        try:
            with temporary.open("xb") as handle:
                np.savez(handle, **columns)
            replace_file(temporary, path)
        finally:
            cleanup_temporary(temporary)
        write_json_atomic(path.with_suffix(".json"), json.loads(json.dumps(item["meta"], default=str)))
        self.last_record = str(path)
        self.log(f"Recorded {len(rows)} samples to {path}")
        return str(path)

    # ------------------------------------------------------------------ other commands
    def zero_encoders(self) -> None:
        if self.mode != "idle" or self._ramp is not None:
            raise CommandError("Zero the encoders only while idle")
        self.backend.zero_encoders()
        self._last_measurement = self.backend.read()
        self._history.clear()
        self.log("Encoders zeroed: cart position is now x = 0, pole angle = "
                 f"{self.config.encoders.pole_zero}")

    def measure_latency(self, samples: Any = 200) -> dict[str, Any]:
        if self.mode != "idle" or self._ramp is not None:
            raise CommandError("Measure latency only while idle")
        if isinstance(samples, bool) or not isinstance(samples, int) or not 1 <= samples <= 2000:
            raise CommandError("samples must be an integer 1..2000")
        result = self.backend.latency(samples)
        self.log("Latency: read {read_mean_ms:.2f} ms (max {read_max_ms:.2f}), write {write_mean_ms:.2f} ms "
                 "(max {write_max_ms:.2f}), cycle {cycle_mean_ms:.2f} ms (p99 {cycle_p99_ms:.2f})".format(**result))
        return result

    def set_config(self, values: Any) -> dict[str, Any]:
        if self.moving:
            raise CommandError("Stop before changing the configuration")
        if not isinstance(values, dict):
            raise CommandError("config must be an object")
        new = HardwareConfig.from_dict(values)
        reconnect = self.mode in ("idle", "fault") and self.backend is not None
        if reconnect:
            self.disconnect()
        old_dt = self.config.loop.control_dt
        self.config = new
        capacity = int(math.ceil(new.loop.record_max_seconds / new.loop.control_dt)) + 1
        if capacity != self.recorder.capacity:
            self.recorder = Recorder(capacity)
        if new.loop.control_dt != old_dt:
            self.log(f"Loop period changed to {1000 * new.loop.control_dt:g} ms", "warning")
        self.log("Configuration applied" + ("; reconnecting" if reconnect else ""))
        if reconnect:
            self.connect()
        return {"reconnected": reconnect}

    def handle(self, cmd: str, args: dict[str, Any], now: float) -> Any:
        """Execute one protocol command; raises CommandError/ValueError for a refused command."""
        if cmd not in COMMANDS:
            raise CommandError(f"Unknown command {cmd}")
        self.last_heartbeat = self.wall_clock()
        if cmd in ("heartbeat", "status"):
            return None
        if cmd == "connect":
            return self.connect()
        if cmd == "disconnect":
            self.disconnect()
            return None
        if cmd == "set_config":
            return self.set_config(args.get("config"))
        if cmd == "load_policy":
            path = args.get("path")
            if not isinstance(path, str) or not path:
                raise CommandError("load_policy needs a path")
            return self.load_policy(path)
        if cmd == "stop":
            self.stop(now)
            return None
        if cmd == "reset_fault":
            self.reset_fault()
            return None
        if cmd == "set_reference":
            return {"x_ref": self.set_reference(args.get("x_ref"))}
        if cmd == "set_reward_inputs":
            return {"reward_inputs": self.set_reward_inputs(args.get("values"), now)}
        if cmd == "reference_program":
            return self.reference_program(now, **args)
        if cmd == "set_recording":
            self.recording = bool(args.get("enabled", True))
            return {"recording": self.recording}
        if cmd == "shutdown":
            return None                       # the server stops after acknowledging
        if self.backend is None or self.mode == "disconnected":
            raise CommandError(f"{cmd} needs a connected backend")
        if self.mode == "fault":
            raise CommandError(f"Fault latched ({self.fault}); reset it first")
        if cmd in ("start_policy", "manual_voltage", "test_move") and self.config.output.mode == "none":
            raise CommandError("No command output is mapped (output.mode is none). Map the output in the "
                               "PoKeys I/O tab and apply the configuration first")
        if cmd == "hoist_voltage" and self.config.hoist.enabled and self.config.hoist_mode == "none":
            raise CommandError("No cable output is mapped (hoist.output_mode, or output.mode for 'same', is none)")
        if cmd in ("start_policy", "manual_voltage", "test_move") and self._hoist_run is not None:
            raise CommandError("The cable is moving; stop it first")
        if cmd == "hoist_voltage":
            return self.hoist_voltage(now, volts=args.get("volts"), duration_s=args.get("duration_s", 1.0))
        if cmd == "set_hoist_length":
            return self.set_hoist_length(args.get("length_m"))
        if cmd == "start_policy":
            return self.start_policy(now, duration_s=args.get("duration_s", 0.0), reference=args.get("reference"),
                                     skip_rest_check=bool(args.get("skip_rest_check", False)),
                                     reward_inputs=args.get("reward_inputs"))
        if cmd == "manual_voltage":
            return self.manual_voltage(now, volts=args.get("volts"), duration_s=args.get("duration_s", 1.0))
        if cmd == "test_move":
            return self.test_move(now, **args)
        if cmd == "zero_encoders":
            self.zero_encoders()
            return None
        if cmd == "measure_latency":
            return self.measure_latency(args.get("samples", 200))
        raise CommandError(f"Unhandled command {cmd}")

    # ------------------------------------------------------------------ the tick
    def tick(self, now: float, *, overrun: bool = False) -> tuple | None:
        """Run one control tick at control time ``now``; returns the telemetry row (None when disconnected)."""
        if self.backend is None or self.mode == "disconnected":
            self._last_now = now
            return None
        if self.start_time is None:
            self.start_time = now
        flags = 0
        period_ms = math.nan if self._last_now is None else (now - self._last_now) * 1000.0
        self._last_now = now
        if overrun:
            flags |= FLAG_OVERRUN
            self.timing["overruns"] += 1
            self._overruns_in_row += 1
        else:
            self._overruns_in_row = 0
        # 1. read
        io_start = time.perf_counter()
        try:
            measurement = self.backend.read()
            if not (math.isfinite(measurement.x) and math.isfinite(measurement.phi)):
                raise ValueError("non-finite measurement")
            self._last_measurement = measurement
            self._history.append((now, measurement.x, measurement.phi))
            read_ok = True
        except Exception as error:
            read_ok = False
            flags |= FLAG_IO_ERROR
            self._io_failures += 1
            measurement = self._last_measurement or Measurement(math.nan, math.nan, now)
            if self._io_failures == 1 or self._io_failures > self.config.safety.max_io_failures:
                self.log(f"Sensor read failed: {error}", "warning")
        io_ms = (time.perf_counter() - io_start) * 1000.0
        # 2. safety
        safety = self.config.safety
        if self.mode != "fault":
            if self._io_failures > safety.max_io_failures:
                self.trip(f"{self._io_failures} consecutive I/O failures")
            elif self.moving and self._overruns_in_row > safety.max_consecutive_overruns:
                self.trip(f"{self._overruns_in_row} consecutive late ticks (the loop cannot keep "
                          f"{1000 * self.config.loop.control_dt:g} ms)")
            elif self.moving and read_ok and abs(measurement.x) > safety.soft_x_limit:
                self.trip(f"cart at x = {measurement.x:+.3f} m beyond the soft limit ±{safety.soft_x_limit:.3f} m")
            elif self.moving and getattr(self.backend, "rail_hit", False):
                self.trip("the simulated cart hit an end stop")
        if read_ok:
            self._io_failures = 0
        if (self.mode in MOVING_MODES or self._hoist_run is not None) and self.last_heartbeat is not None and \
                self.wall_clock() - self.last_heartbeat > safety.heartbeat_timeout_s:
            self.stop(now, "GUI heartbeat lost")
        # 3. mode logic
        compute_start = time.perf_counter()
        action = math.nan
        volts = 0.0
        elapsed = now - self._run["start"] if self._run else 0.0
        duration = self._run.get("duration", 0.0) if self._run else 0.0
        if self.mode in MOVING_MODES and duration and elapsed >= duration - 1e-9:
            self.stop(now, "duration reached")
        if self.mode == "policy" and read_ok:
            if now >= self._program_next:
                self._advance_program(now)
            if self._fresh_policy:
                self.builder.reset(measurement.x, measurement.phi)
                self._fresh_policy = False
            observation = self.builder.observe(measurement.x, measurement.phi, self.reference)
            action = self.bundle.policy.act(observation)
            requested = action * self.bundle.voltage_limit
            cap = min(self.config.voltage_cap, self.bundle.voltage_limit)
            volts = max(-cap, min(cap, requested))
            if volts != requested:
                flags |= FLAG_LIMIT
            self.builder.commit(volts / self.bundle.voltage_limit)
        elif self.mode == "policy":
            volts = 0.0                       # no fresh measurement: hold 0 V this tick
            if self.builder is not None and self.builder.armed and not self._fresh_policy:
                self.trip("sensor read failed during a policy run")
        elif self.mode == "manual":
            volts = self._run["volts"]
        elif self.mode == "test":
            volts = self._test_volts(elapsed)
        elif self._ramp is not None:
            start_volts, start_time = self._ramp
            fraction = (now - start_time) / self.config.safety.ramp_down_s
            if fraction >= 1.0:
                self._ramp = None
                self._end_run("stop")
                volts = 0.0
                try:
                    self.backend.set_enabled(False)
                except Exception as error:
                    self.log(f"Could not disable the amplifier: {error}", "error")
            else:
                volts = start_volts * (1.0 - fraction)
                flags |= FLAG_RAMPING
        if self.mode in ("manual", "test"):
            cap = min(self.config.safety.manual_max_voltage, self.config.voltage_cap)
            if abs(volts) > cap:
                volts = math.copysign(cap, volts)
                flags |= FLAG_LIMIT
        compute_ms = (time.perf_counter() - compute_start) * 1000.0
        # 4. write
        if self.mode != "fault":
            io_start = time.perf_counter()
            try:
                volts = self.backend.write_voltage(volts)
                self._volts = volts
            except Exception as error:
                flags |= FLAG_IO_ERROR
                self._io_failures += 1
                self.log(f"Output write failed: {error}", "warning")
                if self._io_failures > safety.max_io_failures:
                    self.trip(f"{self._io_failures} consecutive I/O failures")
            io_ms += (time.perf_counter() - io_start) * 1000.0
        else:
            volts = 0.0
        # 4b. the cable (manual moves only)
        if self._hoist_run is not None and self.mode != "fault":
            run = self._hoist_run
            if self.mode != "idle":
                self._stop_hoist("the cart started moving")
            elif not read_ok:
                self._stop_hoist("sensor read failed")
            elif now - run["start"] >= run["duration"] - 1e-9:
                self._stop_hoist("duration reached")
            elif self._hoist_limit(run["volts"]):
                self._stop_hoist(self._hoist_limit(run["volts"]))
            else:
                try:
                    self._hoist_volts = self.backend.write_hoist_voltage(run["volts"])
                except Exception as error:
                    self.log(f"Cable output write failed: {error}", "warning")
                    self._stop_hoist("output write failed")
        # 5. bookkeeping
        if self._reference_changed:
            flags |= FLAG_REFERENCE_CHANGED
            self._reference_changed = False
        if self.recorder.active:
            flags |= FLAG_RECORDING
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        t = now - self.start_time
        x_ref = self.reference if (self.bundle is not None and self.bundle.layout.tracking
                                   and self.reference is not None) else math.nan
        row = (self.seq, t, measurement.x, measurement.phi, volts, x_ref, action, period_ms, io_ms,
               compute_ms, MODE_CODES[self.mode], flags)
        self.recorder.append(row)
        self._update_timing(period_ms, io_ms, compute_ms)
        return row

    def refresh_io(self, now: float) -> None:
        """Refresh the live I/O snapshot (only while idle; several device requests)."""
        if self.mode != "idle" or self._ramp is not None or self.backend is None or self._hoist_run is not None:
            return
        snapshot = getattr(self.backend, "io_snapshot", None)
        if snapshot is None or now - self._io_time < IO_REFRESH_S:
            return
        self._io_time = now
        try:
            self.io = snapshot()
            self._io_error_logged = False
        except Exception as error:
            if not self._io_error_logged:
                self.log(f"Live I/O read failed: {error}", "warning")
                self._io_error_logged = True

    def note_missed(self, count: int) -> None:
        """Account for ticks the scheduler skipped because the loop fell behind."""
        self.timing["missed"] += count
        self.timing["overruns"] += count
        self._overruns_in_row += count

    def _update_timing(self, period_ms: float, io_ms: float, compute_ms: float) -> None:
        t = self.timing
        t["ticks"] += 1
        if math.isfinite(period_ms):
            t["periods"] += 1
            t["period_sum"] += period_ms
            t["period_max"] = max(t["period_max"], period_ms)
        t["io_sum"] += io_ms
        t["io_max"] = max(t["io_max"], io_ms)
        t["compute_max"] = max(t["compute_max"], compute_ms)

    def timing_summary(self) -> dict[str, Any]:
        t = self.timing
        return {"ticks": t["ticks"], "overruns": t["overruns"], "missed": t["missed"],
                "period_mean_ms": t["period_sum"] / t["periods"] if t["periods"] else None,
                "period_max_ms": t["period_max"] if t["periods"] else None,
                "io_mean_ms": t["io_sum"] / t["ticks"] if t["ticks"] else None,
                "io_max_ms": t["io_max"] if t["ticks"] else None,
                "compute_max_ms": t["compute_max"] if t["ticks"] else None}

    def reset_timing(self) -> None:
        for key in self.timing:
            self.timing[key] = 0.0 if isinstance(self.timing[key], float) else 0

    def status(self, now: float, uptime: float) -> dict[str, Any]:
        """The "S" status payload (see protocol and client)."""
        m = self._last_measurement
        elapsed = now - self._run["start"] if self._run else None
        return {
            "version": VERSION, "mode": self.mode, "connected": self.backend is not None,
            "backend": self.config.backend, "fault": self.fault, "policy": self.policy_summary(),
            "reference": self.reference, "reference_program": dict(self.program), "recording": self.recording,
            "reward_inputs": None if self.reward_inputs is None else list(self.reward_inputs),
            "last_record": self.last_record, "config": self.config.to_dict(), "timing": self.timing_summary(),
            "uptime_s": uptime, "run_elapsed_s": elapsed, "run_duration_s": self._run.get("duration") if self._run else None,
            "ramping": self._ramp is not None, "volts": self._volts,
            "measurement": None if m is None else {"x": m.x, "phi": m.phi,
                                                   "raw_counts": list(m.raw) if m.raw is not None else None},
            "hoist": None if not self.config.hoist.enabled else {
                "length_m": None if m is None else m.hoist, "raw": None if m is None else m.hoist_raw,
                "volts": self._hoist_volts, "moving": self._hoist_run is not None,
                "min_length_m": self.config.hoist.min_length_m, "max_length_m": self.config.hoist.max_length_m},
            "backend_info": self.backend.info() if self.backend is not None else None,
            "io": self.io if self.mode == "idle" else None,
        }

    def emergency_off(self) -> None:
        """0 V, amplifier off and close the backend (used on exit; never raises)."""
        try:
            self._end_run("shutdown")
        except Exception:
            pass
        self._safe_output()
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception as error:
                self.log(f"Backend close failed: {error}", "error")
            self.backend = None
        self.mode = "disconnected"


class _WindowsTiming:
    """timeBeginPeriod(1) and a high priority class for the lifetime of the loop (Windows only)."""

    def __init__(self, high_priority: bool):
        self.active = False
        self.high_priority = high_priority

    def __enter__(self):
        if os.name == "nt":
            import ctypes
            try:
                ctypes.WinDLL("winmm").timeBeginPeriod(1)
                self.active = True
            except OSError:
                pass
            if self.high_priority:
                kernel = ctypes.WinDLL("kernel32")
                kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00000080)   # HIGH_PRIORITY_CLASS
        return self

    def __exit__(self, *exc):
        if self.active:
            import ctypes
            ctypes.WinDLL("winmm").timeEndPeriod(1)


class ControllerServer:
    """Real-time loop plus the local UDP command/telemetry endpoint."""

    def __init__(self, core: ControllerCore, *, port: int | None = None, realtime: bool = True,
                 max_seconds: float | None = None, echo_logs: bool = True):
        self.core = core
        self.port = core.config.network.command_port if port is None else int(port)
        self.realtime = realtime
        self.max_seconds = max_seconds
        self.echo_logs = echo_logs
        self.peer: tuple[str, int] | None = None
        self.running = False
        self._telemetry: list[tuple] = []
        self._last_status = -math.inf
        self._last_mode: str | None = None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                self.socket.ioctl(socket.SIO_UDP_CONNRESET, False)
            except (OSError, ValueError):
                pass
        try:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
        except OSError:
            pass
        self.socket.bind((core.config.network.host if core.config.network.host != "localhost" else "127.0.0.1",
                          self.port))
        self.socket.setblocking(False)
        self.port = self.socket.getsockname()[1]

    # -- datagrams ---------------------------------------------------------------------
    def _send(self, data: bytes) -> None:
        if self.peer is None:
            return
        try:
            self.socket.sendto(data, self.peer)
        except (BlockingIOError, OSError):
            pass                               # never block or fail the loop for telemetry

    def _poll_commands(self, now: float, limit: int = 20) -> bool:
        """Handle up to ``limit`` pending commands; returns False when shutdown was requested."""
        keep_running = True
        for _ in range(limit):
            try:
                data, address = self.socket.recvfrom(MAX_DATAGRAM_BYTES + 1024)
            except (BlockingIOError, InterruptedError):
                break
            except (ConnectionResetError, OSError):
                continue
            if address[0] != "127.0.0.1":
                continue
            try:
                command_id, cmd, args = decode_command(data)
            except (ValueError, UnicodeError) as error:
                self.peer = address
                self._send(encode_json("A", {"id": None, "ok": False, "error": f"Malformed command: {error}"}))
                continue
            self.peer = address
            ack: dict[str, Any] = {"id": command_id, "cmd": cmd, "ok": True, "error": None, "result": None}
            try:
                ack["result"] = _json_safe(self.core.handle(cmd, args, now))
            except Exception as error:         # every refusal is reported, the loop keeps running
                ack["ok"], ack["error"] = False, f"{type(error).__name__}: {error}" if not isinstance(
                    error, CommandError) else str(error)
            self._send(encode_json("A", ack))
            if cmd != "heartbeat":
                self._last_status = -math.inf  # publish the effect right away
            if cmd == "shutdown" and ack["ok"]:
                keep_running = False
                break
        return keep_running

    def _flush(self, now: float, uptime: float, *, force: bool = False) -> None:
        decimation = self.core.config.loop.telemetry_decimation
        if self._telemetry and (force or len(self._telemetry) >= decimation):
            for start in range(0, len(self._telemetry), MAX_SAMPLES_PER_PACKET):
                self._send(encode_telemetry(self._telemetry[start:start + MAX_SAMPLES_PER_PACKET]))
            self._telemetry.clear()
        while self.core.logs:
            entry = self.core.logs.popleft()
            if self.echo_logs:
                print(f"[{entry['level']}] {entry['message']}", flush=True)
            self._send(encode_json("L", entry))
        if force or self.core.mode != self._last_mode or uptime - self._last_status >= 0.2:
            self._last_status = uptime
            self._last_mode = self.core.mode
            try:
                self._send(encode_json("S", _json_safe(self.core.status(now, uptime))))
            except ValueError as error:
                LOGGER.error("Could not encode status: %s", error)

    # -- loop --------------------------------------------------------------------------
    def run(self) -> int:
        core = self.core
        self.running = True
        wall_start = time.perf_counter()
        sim_time = 0.0
        next_deadline = wall_start
        last_gc = wall_start
        exit_code = 0
        dt = core.config.loop.control_dt
        with _WindowsTiming(core.config.loop.high_priority):
            try:
                while self.running:
                    if core.config.loop.control_dt != dt:
                        dt = core.config.loop.control_dt
                        next_deadline = time.perf_counter() + dt
                    if self.realtime:
                        _wait_until(next_deadline, core.config.loop.busy_wait_s)
                        wall = time.perf_counter()
                        now = wall - wall_start
                        overrun = wall - next_deadline > 0.5 * dt
                    else:
                        wall = time.perf_counter()
                        now = sim_time
                        overrun = False
                    row = core.tick(now, overrun=overrun)
                    if row is not None and self.peer is not None:
                        self._telemetry.append(row)
                    uptime = wall - wall_start
                    if not self._poll_commands(now):
                        self.running = False
                    if not core.moving:
                        core.refresh_io(now)
                        core.save_pending()
                        if wall - last_gc > 5.0:
                            gc.collect()
                            last_gc = wall
                    self._flush(now, uptime, force=not self.running)
                    sim_time += dt
                    next_deadline += dt
                    if self.realtime:
                        behind = time.perf_counter() - next_deadline
                        if behind > dt:
                            missed = int(behind // dt)
                            next_deadline += missed * dt
                            core.note_missed(missed)
                    if self.max_seconds is not None and uptime >= self.max_seconds:
                        core.log(f"--max-seconds {self.max_seconds:g} reached; shutting down")
                        self.running = False
            except KeyboardInterrupt:
                core.log("Interrupted; output to 0 V", "warning")
            except Exception as error:
                exit_code = 1
                core.log(f"Controller crashed: {type(error).__name__}: {error}", "error")
                LOGGER.exception("Controller loop failed")
            finally:
                core.emergency_off()
                try:
                    core.save_pending()
                except Exception as error:
                    core.log(f"Could not save the last recording: {error}", "error")
                self._flush(time.perf_counter() - wall_start, time.perf_counter() - wall_start, force=True)
                self.socket.close()
                gc.enable()
        return exit_code


def _wait_until(deadline: float, busy_wait_s: float) -> None:
    """Sleep until shortly before ``deadline``, then spin (time.sleep is high-resolution on Py3.11+ Windows)."""
    remaining = deadline - time.perf_counter() - busy_wait_s
    if remaining > 0:
        time.sleep(remaining)
    while time.perf_counter() < deadline:
        pass


def _json_safe(value: Any) -> Any:
    """Make a result JSON-ready: numpy scalars to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Path):
        return str(value)
    return value


def install_signal_handlers() -> None:
    """Turn SIGBREAK (Ctrl+Break, console close on Windows) and SIGTERM into KeyboardInterrupt."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), interrupt)
            except (ValueError, OSError):
                pass


__all__ = ["CommandError", "ControllerCore", "ControllerServer", "MOVING_MODES", "Recorder", "VERSION",
           "install_signal_handlers"]
