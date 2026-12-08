"""Rig settings (servo, safety, homing, simulation) and the persistent rail / pole calibration."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from .hw import IGOR_ROOT

SETTINGS_PATH = IGOR_ROOT / "settings" / "rig_settings.json"
CALIBRATION_PATH = IGOR_ROOT / "data" / "rig_calibration.json"
RUNS_DIR = IGOR_ROOT / "data" / "runs"
PROCEDURES_DIR = IGOR_ROOT / "data" / "procedures"     # telemetry of homing and checks, for diagnosis

DEFAULTS: dict[str, Any] = {
    "hardware_config": "../CHAT_SAC/configs/hardware_pokeys57industrial.json",
    "backend": "sim",
    "theta_sign": 1,
    "servo": {
        "kp": 150.0,                    # V/m
        "kd": 14.0,                     # V s/m
        "ki": 250.0,                    # V/(m s)
        "i_limit_v": 2.5,
        "deadband_m": 0.0003,           # position error inside which P and I are frozen while holding
        "v_filter_alpha": 0.4,
        "ff_mass": 0.81,                # V per m/s^2  ((M+m)/k_f); FR_STEP on the rig, 29 Nov 2026
        "ff_viscous_pos": 1.80,         # V per m/s (FR_SWEEP on the rig)
        "ff_viscous_neg": 1.83,
        "ff_coulomb_pos": 1.19,         # V, 90 % of the measured 1.32 V
        "ff_coulomb_neg": 1.57,         # 90 % of the measured 1.75 V
        "ff_coulomb_speed": 0.01,       # m/s, tanh smoothing
        "ff_profile_x": [],             # optional position-dependent Coulomb correction [V] ...
        "ff_profile_pos": [],           # ... sampled at rail coordinates ff_profile_x (m)
        "ff_profile_neg": []
    },
    "limits": {
        "max_voltage": 8.0,
        "rail_margin": 0.04,            # m kept from each end stop in every non-homing segment
        "max_speed": 0.8,
        "max_accel": 3.0,
        "max_tracking_error": 0.06,     # m; larger error during a move/trajectory faults
        "heartbeat_timeout_s": 1.0,
        "barrier_clearance": 0.03,      # m, edge barrier (safety.py): b(v) = clearance + v*latency + v^2/(2 decel)
        "barrier_latency_s": 0.06,
        "barrier_decel": 2.0,           # m/s^2 braking when the barrier trips (and for open-loop segments)
        "barrier_hard": 0.01            # m from an end stop: 0 V and fault
    },
    "homing": {
        "speed": 0.03,                  # m/s, average creep speed of the reference
        "max_voltage": 3.0,             # V, cap while homing (must exceed the breakaway voltage)
        "kp": 250.0,                    # V/m on the reference lead
        "ki": 100.0,                    # V/(m s)
        "max_lead": 0.02,               # m, the reference never leads the cart by more than this
        "overspeed": 0.08,              # m/s, 0 V above this speed toward the end stop
        "stall_window_s": 0.5,
        "stall_distance": 0.0003,       # m, "no motion" = position range below this
        "settle_voltage": 1.5,          # V pushed against the stop while the position settles
        "settle_s": 1.0,
        "start_settle_s": 0.5,          # s at rest (0 V) before creeping
        "wrong_way_distance": 0.005,    # m moved against the commanded direction -> fault (sign check)
        "max_travel": 1.6,              # m without an end stop -> fault
        "timeout_s": 300.0,
        "backoff": 0.06                 # m moved away from the end stop after it is found (> rail_margin)
    },
    "move": {"speed": 0.3, "accel": 0.6},
    "pole": {"l_eff_nominal": 0.52, "rest_deg": 0.3, "rest_rate_deg_s": 2.0, "rest_time_s": 1.5},
    "operator": {"angle_tolerance_deg": 1.0, "steady_time_s": 0.6, "release_threshold_deg": 0.4},
    "sim": {
        "friction_scale": 0.5,
        "pole_viscous": 0.004,          # N m s/rad (CHAT_SAC model: 0.00145)
        "pole_coulomb": 0.002,          # N m
        "pole_smooth_speed": 0.05,
        "encoder_offset": 0.237,
        "initial_x": 0.12,
        "spatial_friction_v": [0.12, 0.31, 0.05, 0.0],  # amplitude V, wavelength m, extra bias +dir, -dir
        "static_ratio": 1.0,            # cart static / Coulomb friction (>1 adds a breakaway jump)
        "seed": 1,
        "auto_operator": True
    }
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings(path: Path | None = None, warnings: list[str] | None = None) -> dict[str, Any]:
    """The settings file merged over DEFAULTS. Keys missing from the file take their default and keys this
    version does not use are dropped; both are described in ``warnings`` (when a list is given)."""
    path = Path(path or SETTINGS_PATH)
    data = {}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if warnings is not None:
            warnings.extend(_settings_differences(DEFAULTS, data, path.name))
    out = _merge(DEFAULTS, data)
    for section, defaults in DEFAULTS.items():      # drop keys a newer version no longer uses
        if isinstance(defaults, dict) and isinstance(out.get(section), dict):
            out[section] = {k: v for k, v in out[section].items() if k in defaults}
    return out


def _settings_differences(defaults: dict, data: dict, name: str) -> list[str]:
    missing, unknown = [], []
    for key, default in defaults.items():
        if key not in data:
            missing.append(key if isinstance(default, dict) else f"{key} (default {default!r})")
        elif isinstance(default, dict) and isinstance(data[key], dict):
            missing += [f"{key}.{k} (default {v!r})" for k, v in default.items() if k not in data[key]]
            unknown += [f"{key}.{k}" for k in data[key] if k not in default]
    out = []
    if missing:
        out.append(f"{name}: missing, defaults used: " + ", ".join(missing))
    if unknown:
        out.append(f"{name}: not used by this version, ignored: " + ", ".join(unknown))
    return out


def save_settings(settings: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or SETTINGS_PATH)
    _atomic_write(path, json.dumps(settings, indent=2))
    return path


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Calibration:
    """Rail ends and pole zero, stored per backend (``sim`` / ``pokeys``) in data/rig_calibration.json.

    Positions are in the backend's raw coordinate x (encoder counts times scale, no software zero),
    so they stay valid while the PoKeys keeps its counters (no power cycle). The rail coordinate
    used everywhere else is s = x - x_left (0 at the first end stop found, L at the other one).
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path or CALIBRATION_PATH)
        self.data: dict[str, Any] = {}
        if self.path.is_file():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    def get(self, backend: str) -> dict[str, Any]:
        return copy.deepcopy(self.data.get(backend, {}))

    def update(self, backend: str, section: str, values: dict[str, Any]) -> dict[str, Any]:
        entry = self.data.setdefault(backend, {})
        old = entry.get(section)
        if old:
            entry.setdefault("history", []).append({"section": section, **old})
            entry["history"] = entry["history"][-20:]
        entry[section] = {**values, "timestamp": now_iso()}
        _atomic_write(self.path, json.dumps(self.data, indent=2))
        return self.get(backend)


__all__ = ["CALIBRATION_PATH", "Calibration", "DEFAULTS", "PROCEDURES_DIR", "RUNS_DIR", "SETTINGS_PATH", "load_settings",
           "now_iso", "save_settings"]
