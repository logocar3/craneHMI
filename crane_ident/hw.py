"""Hardware access, reused from CHAT_SAC (PoKeys57 backends, hardware JSON configuration).

The PoKeys I/O, the encoder/voltage conventions and the output stage (PWM, PoKeys57Industrial
analog output, Pendl analog output) are exactly those of ``CHAT_SAC/cartpole_rl/hardware``; this
module only adds:

* ``IdentSimBackend``: the CHAT_SAC PS600 simulator with physical end stops (the cart stops at the
  rail ends instead of terminating), an unknown encoder offset (no absolute position, as on the
  rig), optional position-dependent cart friction, configurable pivot damping and an emulated
  operator who can hold the pole at an angle, release it or stop it.
* angle conversion to the manuscript's swing angle theta (0 hanging, + toward +s).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

IGOR_ROOT = Path(__file__).resolve().parents[1]
# A copy made by deploy_gui.py carries the needed part of CHAT_SAC inside igor_ident; a development
# checkout has the full CHAT_SAC next to it.
_BUNDLED_CHAT_SAC = IGOR_ROOT / "CHAT_SAC"
CHAT_SAC_ROOT = (_BUNDLED_CHAT_SAC if (_BUNDLED_CHAT_SAC / "cartpole_rl").is_dir()
                 else IGOR_ROOT.parent / "CHAT_SAC").resolve()
if str(CHAT_SAC_ROOT) not in sys.path:
    sys.path.insert(0, str(CHAT_SAC_ROOT))

from cartpole_rl.hardware.backends import (Backend, Measurement, PoKeysBackend, SimulatedBackend,  # noqa: E402
                                           wrap_angle)
from cartpole_rl.hardware.config import HardwareConfig, load_hardware_config  # noqa: E402

TWO_PI = 2.0 * math.pi


def swing_angle(phi: float, sign: float = 1.0, offset: float = 0.0) -> float:
    """Manuscript theta from the CHAT_SAC pole angle phi (0 upright, +/-pi hanging).

    With the CHAT_SAC convention the pole equation is I phi'' = mgl sin(phi) - ml cos(phi) x'' , so
    theta = -(phi - pi) gives l theta'' + g sin(theta) + a cos(theta) = 0 with theta > 0 toward +x.
    """
    return wrap_angle(sign * (-wrap_angle(phi - math.pi)) - offset)


def resolve_config_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    full = (IGOR_ROOT / p).resolve()
    # "../CHAT_SAC/..." also finds the bundled copy of a deployed folder
    if not full.exists() and p.parts[:2] == ("..", "CHAT_SAC"):
        alt = CHAT_SAC_ROOT.joinpath(*p.parts[2:])
        if alt.exists():
            return alt
    return full


def load_config(path: str | Path, backend: str | None = None) -> HardwareConfig:
    return load_config_checked(path, backend)[0]


# What igor_ident uses of a hardware configuration that an older CHAT_SAC copy may lack: stand-ins (disabled).
_NO_HOIST = SimpleNamespace(enabled=False, source="", meters_per_count=0.0, sign=1, ref_counts=0, ref_length_m=0.0,
                            output_mode="none", output_channel=2, invert=False, manual_max_voltage=0.0,
                            min_length_m=0.0, max_length_m=0.0)


def load_config_checked(path: str | Path, backend: str | None = None) -> tuple[HardwareConfig, list[str]]:
    """The hardware configuration and plain-language warnings instead of errors where defaults will do:

    * a section or key missing from the file takes the default of this CHAT_SAC version;
    * a section or key this CHAT_SAC version does not know (file written by a newer version) is ignored;
    * an attribute igor_ident needs but this CHAT_SAC version lacks (e.g. ``hoist`` in an old deployed copy)
      gets a disabled stand-in.
    Invalid values are still errors."""
    file = resolve_config_path(path)
    warnings: list[str] = []
    raw = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{file.name}: the hardware config must be a JSON object")
    defaults = HardwareConfig().to_dict()
    for key in [k for k in raw if k not in defaults]:
        warnings.append(f"{file.name}: '{key}' is unknown to the CHAT_SAC code in {CHAT_SAC_ROOT} (older version?): "
                        "ignored")
        del raw[key]
    for name, default in defaults.items():
        if name not in raw:
            if isinstance(default, dict):
                hint = " (no cable hoist)" if name == "hoist" else ""
                warnings.append(f"{file.name}: no '{name}' section: defaults used{hint}")
            elif name not in ("schema_version",):
                warnings.append(f"{file.name}: no '{name}': default {default!r} used")
            continue
        if isinstance(default, dict) and isinstance(raw[name], dict):
            extra = [k for k in raw[name] if k not in default]
            for k in extra:
                del raw[name][k]
            if extra:
                warnings.append(f"{file.name}: {name}.{', '.join(extra)} unknown to the CHAT_SAC code in "
                                f"{CHAT_SAC_ROOT} (older version?): ignored")
            missing = [k for k in default if k not in raw[name]]
            if missing:
                warnings.append(f"{file.name}: missing in '{name}': "
                                + ", ".join(f"{k} (default {default[k]!r})" for k in missing))
    if backend:
        raw["backend"] = backend
    cfg = HardwareConfig.from_dict(raw)
    if not hasattr(cfg, "hoist"):
        object.__setattr__(cfg, "hoist", _NO_HOIST)
        warnings.append(f"The CHAT_SAC code in {CHAT_SAC_ROOT} is older than igor_ident (no cable hoist): the hoist "
                        "is disabled. Run deploy_gui.py again to update CHAT_SAC/cartpole_rl.")
    if not hasattr(cfg, "hoist_mode"):
        object.__setattr__(cfg, "hoist_mode", "none")
    return cfg, warnings


class IdentSimBackend(SimulatedBackend):
    """CHAT_SAC simulator with end stops, unknown encoder offset and an emulated operator."""

    name = "sim"

    def __init__(self, config: HardwareConfig, sim_settings: dict[str, Any] | None = None):
        super().__init__(config, project_root=CHAT_SAC_ROOT)
        self.s = dict(sim_settings or {})
        self.encoder_offset = float(self.s.get("encoder_offset", 0.237))
        self._hold: dict[str, Any] | None = None
        self._rng = np.random.default_rng(int(self.s.get("seed", 1)))
        self._t_sim = 0.0

    def open(self) -> None:
        import dataclasses
        from cartpole_rl.simulators.model_file import load_plant_model
        from cartpole_rl.simulators.registry import make_scalar, scale_friction

        model = load_plant_model(self._plant_path())
        plant = scale_friction(model.config, float(self.s.get("friction_scale", self.config.simulation.friction_scale)))
        over = {}
        names = {f.name for f in dataclasses.fields(plant)}
        for key in ("pole_viscous", "pole_coulomb", "pole_smooth_speed", "input_delay_samples"):
            if key in self.s and key in names:
                over[key] = self.s[key]
        for key, sub in (("pole_viscous", ("pole_viscous_positive", "pole_viscous_negative")),
                         ("pole_coulomb", ("pole_coulomb_positive", "pole_coulomb_negative"))):
            if key in self.s:
                for name in sub:
                    if name in names:
                        over[name] = self.s[key]
        ratio = float(self.s.get("static_ratio", 1.0))
        if ratio != 1.0:
            for sign in ("positive", "negative"):
                coul = getattr(plant, f"cart_coulomb_{sign}", None)
                if coul is not None and f"cart_static_{sign}" in names:
                    over[f"cart_static_{sign}"] = ratio * coul
        if over:
            plant = dataclasses.replace(plant, **over)
        self.sim = make_scalar(plant)
        self.plant_name = self._plant_path().name
        self.limit = float(self.sim.config.position_limit)
        x0 = float(self.s.get("initial_x", 0.1))
        self.sim.reset(seed=0, initial_state=[x0, 0.0, math.pi, 0.0])
        self._time = 0.0

    # -- operator emulation (simulation only) -------------------------------------------------
    def operator(self, action: str, angle_deg: float | None = None, speed_deg_s: float = 15.0) -> None:
        if action == "hold":
            th = self._theta()
            self._hold = {"target": math.radians(angle_deg if angle_deg is not None else 0.0), "theta": th,
                          "speed": math.radians(speed_deg_s), "release_at": None}
        elif action == "stop_pole":
            self._hold = {"target": 0.0, "theta": self._theta(), "speed": math.radians(30.0), "release_at": 0.0,
                          "auto_release": True}
        elif action == "release":
            self._hold = None
        else:
            raise ValueError(f"Unknown operator action {action}")

    def _theta(self) -> float:
        return -wrap_angle(float(self.sim._state[2]) - math.pi)

    def _apply_hold(self, dt: float) -> None:
        h = self._hold
        if h is None:
            return
        err = h["target"] - h["theta"]
        step = max(-h["speed"] * dt, min(h["speed"] * dt, err))
        h["theta"] += step
        tremor = math.radians(0.03) * math.sin(2 * math.pi * 1.7 * self._t_sim) + math.radians(0.01) * self._rng.normal()
        th = h["theta"] + tremor
        self.sim._state[2] = math.pi - th
        self.sim._state[3] = -step / dt
        if h.get("auto_release") and abs(err) < 1e-4:
            self.sim._state[3] = 0.0
            self._hold = None
        self.sim._sample_sensors()

    # -- I/O -------------------------------------------------------------------------------------
    def read(self) -> Measurement:
        x, phi = self.sim.measure()
        extra = self._hoist_fields() if hasattr(self, "_hoist_fields") else {}     # older CHAT_SAC: no hoist
        return Measurement(float(x) + self.encoder_offset, wrap_angle(float(phi)), self._time, **extra)

    def write_voltage(self, volts: float) -> float:
        volts = float(volts)
        if not math.isfinite(volts):
            raise ValueError("Command voltage must be finite")
        limit = min(self.config.output.amplifier_voltage_limit, self.sim.config.input_voltage_limit)
        volts = max(-limit, min(limit, volts))
        applied = volts
        prof = self.s.get("spatial_friction_v")
        if prof:
            # position- and direction-dependent extra Coulomb friction, in equivalent volts
            x, v = float(self.sim._state[0]), float(self.sim._state[1])
            amp, wavelength, bias_pos, bias_neg = prof
            extra = amp * math.sin(TWO_PI * x / wavelength) + (bias_pos if v >= 0 else bias_neg)
            applied = volts - math.tanh(v / 0.005) * max(extra, 0.0)
        self.sim.step_voltage(applied)
        if self.sim._rail_hit:                       # physical end stop
            self.sim._state[0] = math.copysign(self.limit - 1e-5, self.sim._state[0])
            self.sim._state[1] = 0.0
            self.sim._rail_hit = False
            self.sim._sample_sensors()
        dt = self.sim.config.control_dt
        self._t_sim += dt
        self._apply_hold(dt)
        if hasattr(self, "_advance_hoist"):
            self._advance_hoist(dt)
        self._volts = volts
        self._time += dt
        return volts

    @property
    def true_state(self) -> list[float]:
        return [float(v) for v in self.sim._state]


def make_backend(config: HardwareConfig, sim_settings: dict[str, Any] | None = None) -> Backend:
    config.validate()
    if config.backend == "sim":
        return IdentSimBackend(config, sim_settings)
    return PoKeysBackend(config)


__all__ = ["Backend", "CHAT_SAC_ROOT", "HardwareConfig", "IGOR_ROOT", "IdentSimBackend", "Measurement",
           "PoKeysBackend", "load_config", "load_config_checked", "make_backend", "resolve_config_path", "swing_angle", "wrap_angle"]
