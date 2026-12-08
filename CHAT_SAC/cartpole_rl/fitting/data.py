"""Explicit, inspectable MAT signal import for manual simulator fitting.

Importing a file never assigns physical meaning as an accepted operation.
Suggestions and remembered mappings are drafts; the GUI must ask the user to
confirm them. All transformed recording arrays use SI units and a relative
time axis, while their source identities and original time origin are kept.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
POSITION_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "counts": None}
ANGLE_UNITS = {"rad": 1.0, "deg": math.pi / 180.0, "turns": 2.0 * math.pi, "counts": None}
INPUT_UNITS = ("command_v", "motor_v", "force_n", "normalized")


def _array(values, name="signal"):
    result = np.array(values, dtype=np.float64, copy=True)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional signal")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MatSignal:
    key: str
    label: str
    values: np.ndarray
    source_path: str
    source_shape: tuple[int, ...]
    suggested_time_key: str | None = None

    @property
    def shape(self):
        return self.source_shape

    @property
    def sample_count(self):
        return len(self.values)


@dataclass(frozen=True)
class MatRecording:
    path: str
    signals: dict[str, MatSignal]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SignalMapping:
    time_key: str | None = None
    input_key: str | None = None
    position_key: str | None = None
    angle_key: str | None = None
    time_unit: str = "s"
    sample_dt: float = 0.002
    input_unit: str = "command_v"
    position_unit: str = "m"
    angle_unit: str = "rad"
    angle_zero: str = "upright"
    input_scale: float = 1.0
    input_offset: float = 0.0
    input_sign: int = 1
    position_scale: float = 1.0
    position_offset: float = 0.0
    position_sign: int = 1
    angle_scale: float = 1.0
    angle_offset: float = 0.0
    angle_sign: int = 1
    amplifier_gain: float = 3.5
    position_count_size: float = 0.18 / 4096
    angle_counts_per_turn: float = 16384.0

    def validate(self):
        for key in ("time_key", "input_key", "position_key", "angle_key"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{key} must be a signal key or empty")
        for name, choices in (("time_unit", TIME_UNITS), ("position_unit", POSITION_UNITS),
                              ("angle_unit", ANGLE_UNITS), ("input_unit", INPUT_UNITS),
                              ("angle_zero", ("upright", "downward"))):
            if getattr(self, name) not in choices:
                raise ValueError(f"Unknown {name}: {getattr(self, name)!r}")
        for name in ("input_scale", "input_offset", "position_scale", "position_offset",
                     "angle_scale", "angle_offset", "sample_dt", "amplifier_gain",
                     "position_count_size", "angle_counts_per_turn"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in ("sample_dt", "amplifier_gain", "position_count_size", "angle_counts_per_turn") and value <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("input_sign", "position_sign", "angle_sign"):
            if isinstance(getattr(self, name), bool) or getattr(self, name) not in (-1, 1):
                raise ValueError(f"{name} must be +1 or -1")
        return self

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]):
        if not isinstance(values, Mapping):
            raise ValueError("Signal mapping must be an object")
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError("Unknown mapping settings: " + ", ".join(sorted(unknown)))
        return cls(**dict(values)).validate()


@dataclass(frozen=True)
class PreparedRecording:
    time: np.ndarray
    input_voltage: np.ndarray
    position: np.ndarray | None
    angle: np.ndarray | None
    mapping: SignalMapping
    source_path: str
    metadata: dict[str, Any]
    warnings: tuple[str, ...] = ()
    input_force: np.ndarray | None = None


def schema_fingerprint(recording: MatRecording) -> str:
    """Identify selectable channel layout independently of filename/length."""
    # HDF5 reference allocation names are implementation details and can
    # change after a new MATLAB save. The selectable semantic keys are stable.
    channels = sorted(recording.signals)
    encoded = json.dumps(channels, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        return "".join(str(x) for x in value.ravel()).strip()
    return None


def _matlab_dimensions(values):
    """MATLAB v7.3 stores HDF5 dimensions in the reverse order."""
    return values.transpose(tuple(reversed(range(values.ndim)))) if values.ndim > 1 else values


def _load_hdf5(path):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("MATLAB v7.3 files require h5py. Install requirements-fitting.txt in this Python environment.") from exc
    metadata = {"format": "MATLAB v7.3 / HDF5", "warnings": [], "opaque_variables": []}
    with h5py.File(path, "r") as handle:
        def decode(node, stack=()):
            if node.name in stack:
                raise ValueError(f"Cyclic MATLAB references cannot be imported: {node.name}")
            if len(stack) >= 48:
                raise ValueError("MATLAB object nesting exceeds the supported depth")
            stack = (*stack, node.name)
            if node.attrs.get("MATLAB_empty", 0):
                return np.empty(0)
            matlab_class = _text(node.attrs.get("MATLAB_class", b"")) or ""
            if node.attrs.get("MATLAB_object_decode", 0):
                metadata["opaque_variables"].append({"path": node.name, "class": matlab_class})
                return None
            if isinstance(node, h5py.Group):
                if "MATLAB_sparse" in node.attrs:
                    metadata["warnings"].append(f"Skipped sparse matrix {node.name}; export the selected signals as full arrays.")
                    return None
                return {str(key): decode(value, stack) for key, value in node.items() if not key.startswith("#")}
            if node.size > 20_000_000:
                raise ValueError(f"MATLAB array {node.name} is too large; export a smaller recording window")
            values = node[()]
            if h5py.check_dtype(ref=node.dtype) is not None:
                values = _matlab_dimensions(values)
                objects = np.empty(values.shape, dtype=object)
                for index in np.ndindex(values.shape):
                    reference = values[index]
                    objects[index] = decode(handle[reference], stack) if reference else None
                return objects.item() if objects.size == 1 else objects
            values = _matlab_dimensions(np.asarray(values))
            if matlab_class == "char":
                if values.dtype.kind in "ui":
                    return values.astype("<u2", copy=False).ravel(order="F").tobytes().decode("utf-16-le", errors="replace").rstrip("\x00")
                return _text(values)
            return values
        result = {key: decode(value) for key, value in handle.items() if not key.startswith("#")}

        # MATLAB classdef/timeseries handles are not ordinary numeric arrays.
        # For a single opaque timeseries, recover only an unambiguous stored
        # time vector + sample-compatible matrix. Every channel stays unnamed
        # physically. Do not expose MCOS handle bytes as measured data.
        timeseries = [entry for entry in metadata["opaque_variables"] if entry["class"] == "timeseries"]
        if len(timeseries) == 1 and len(metadata["opaque_variables"]) == 1 and "#subsystem#" in handle:
            numeric = []
            if "#refs#" in handle:
                def collect(name, node):
                    if not isinstance(node, h5py.Dataset) or node.attrs.get("MATLAB_empty", 0):
                        return
                    klass = _text(node.attrs.get("MATLAB_class", b"")) or ""
                    if (klass not in ("double", "single") or node.attrs.get("MATLAB_object_decode", 0) or
                            node.size < 8 or node.size > 20_000_000):
                        return
                    values = _matlab_dimensions(np.asarray(node[()])).squeeze()
                    if values.dtype.kind in "fiu" and values.ndim in (1, 2) and np.isfinite(values).all():
                        numeric.append((node.name, values))
                handle["#refs#"].visititems(collect)
            vectors = [(name, value) for name, value in numeric if value.ndim == 1 and
                       len(value) >= 8 and np.all(np.diff(value) > 0)]
            pairs = []
            for time_name, times in vectors:
                for data_name, values in numeric:
                    if values.ndim == 2 and len(times) in values.shape and min(values.shape) <= 256:
                        if values.shape[0] == values.shape[1]:
                            continue
                        pairs.append((time_name, times, data_name, values))
            if len(pairs) == 1:
                time_name, times, data_name, values = pairs[0]
                root_key = timeseries[0]["path"].lstrip("/")
                result[root_key] = {"recovered_time": times, "recovered_channels": values}
                metadata["recovered_timeseries"] = {
                    "variable": root_key, "time_source_path": time_name,
                    "data_source_path": data_name, "sample_count": len(times),
                    "physical_roles_known": False,
                    "note": "Unique time-compatible payload recovered from an opaque MATLAB timeseries; confirm physical roles and units."}
                metadata["warnings"].append(
                    "This MAT file contains an opaque MATLAB timeseries. A unique time vector and compatible channel matrix "
                    "were recovered from its storage. Channel roles, physical units and angle zero are not known; "
                    "choose and confirm them before comparison.")
            else:
                metadata["warnings"].append(
                    "The opaque MATLAB timeseries could not be recovered unambiguously. "
                    "Export its Time and Data as plain numeric variables or a struct.")
        return result, metadata


def _load_classic(path):
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError("Classic MAT files require SciPy. Install requirements-fitting.txt in this Python environment.") from exc
    try:
        loaded = loadmat(path, simplify_cells=True)
    except NotImplementedError as exc:
        raise ValueError("This MAT object format is unsupported; export Time and Data as numeric variables") from exc
    return {key: value for key, value in loaded.items() if not key.startswith("__")}, {
        "format": "MATLAB level 4/5 (SciPy)", "warnings": [], "opaque_variables": []}


def _time_name(key):
    token = key.rsplit(".", 1)[-1].lower().strip("_")
    return token in ("time", "t", "tout", "timestamp", "timestamps", "recovered_time")


def _extract_signals(tree, metadata):
    signals = {}
    notes = metadata["warnings"]
    def add(key, values, shape, source, label=None):
        if len(signals) >= 2048:
            raise ValueError("More than 2,048 channels found; export a smaller selection of signals")
        signals[key] = MatSignal(key, label or key, _array(values), source, tuple(shape))
    def walk(value, path, label=None, depth=0):
        if depth > 48:
            raise ValueError("MATLAB structure nesting exceeds the supported depth")
        if value is None or isinstance(value, (str, bytes)):
            return
        if type(value).__name__ in ("MatlabOpaque", "MatlabFunction"):
            metadata["opaque_variables"].append({"path": path, "class": type(value).__name__})
            notes.append(f"Skipped opaque MATLAB object {path}; export its measurements as numeric Time and Data variables.")
            return
        if isinstance(value, Mapping):
            own_label = None
            for name in ("label", "Label", "name", "Name", "blockName"):
                candidate = _text(value.get(name))
                if candidate:
                    own_label = candidate
                    break
            for name, child in value.items():
                walk(child, f"{path}.{name}" if path else str(name), own_label or label, depth + 1)
            return
        if hasattr(value, "_fieldnames"):
            walk({key: getattr(value, key) for key in value._fieldnames}, path, label, depth + 1)
            return
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]", label, depth + 1)
            return
        values = np.asarray(value)
        if values.dtype.names:
            for name in values.dtype.names:
                walk(values[name], f"{path}.{name}", label, depth + 1)
            return
        if values.dtype.kind == "O":
            if values.size == 1:
                walk(values.item(), path, label, depth + 1)
            else:
                for index in np.ndindex(values.shape):
                    suffix = ",".join(str(i) for i in index)
                    walk(values[index], f"{path}[{suffix}]", label, depth + 1)
            return
        if values.dtype.kind not in "biuf":
            if values.dtype.kind == "c" and values.size > 1:
                notes.append(f"Skipped complex signal {path}; physical fitting requires real signals.")
            return
        original_shape = values.shape
        values = values.squeeze()
        if values.size < 2:
            return
        if values.ndim == 1:
            add(path, values, original_shape, path, f"{label} · {path}" if label else path)
        elif values.ndim == 2:
            samples_axis = 0 if values.shape[0] >= values.shape[1] else 1
            channels = values.shape[1 - samples_axis]
            if channels > 256:
                notes.append(f"Skipped {path}: both dimensions are large; export channels with an explicit time dimension.")
                return
            if values.shape[0] == values.shape[1]:
                notes.append(f"For square matrix {path}, rows were treated as samples. Confirm the matrix orientation.")
            for index in range(channels):
                suffix = f"[:,{index}]" if samples_axis == 0 else f"[{index},:]"
                vector = values[:, index] if samples_axis == 0 else values[index, :]
                add(path + suffix, vector, original_shape, path,
                    f"{label or path} · channel {index + 1}")
        else:
            notes.append(f"Skipped {path} with {values.ndim} dimensions; export a vector or sample-by-channel matrix.")
    walk(tree, "")
    time_keys = [key for key, signal in signals.items() if _time_name(key) and
                 np.isfinite(signal.values).all() and np.all(np.diff(signal.values) > 0)]
    for key, signal in list(signals.items()):
        compatible = [candidate for candidate in time_keys if len(signals[candidate].values) == len(signal.values)]
        parent = key.rsplit(".", 1)[0]
        nearby = [candidate for candidate in compatible if candidate.rsplit(".", 1)[0] == parent]
        chosen = nearby[0] if len(nearby) == 1 else compatible[0] if len(compatible) == 1 else None
        source = signal.source_path
        recovery = metadata.get("recovered_timeseries")
        if recovery and key.startswith(recovery["variable"] + "."):
            source = recovery["time_source_path"] if _time_name(key) else recovery["data_source_path"]
        signals[key] = MatSignal(signal.key, signal.label, signal.values, source, signal.source_shape, chosen)
    return signals


def load_mat(path) -> MatRecording:
    """Read classic or v7.3 MAT data into selectable real numeric vectors."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MAT file does not exist: {path}")
    if path.stat().st_size > 1_000_000_000:
        raise ValueError("The MAT file exceeds 1 GB; export a smaller measurement window")
    with path.open("rb") as handle:
        header = handle.read(1024)
    hdf5 = (header.startswith(b"\x89HDF\r\n\x1a\n") or
            b"MATLAB 7.3 MAT-file" in header[:128] or header[512:520] == b"\x89HDF\r\n\x1a\n")
    try:
        tree, metadata = _load_hdf5(path) if hdf5 else _load_classic(path)
        signals = _extract_signals(tree, metadata)
    except (OSError, TypeError, IndexError) as exc:
        raise ValueError(f"Could not read numeric signals from this MAT file: {exc}") from exc
    if not signals:
        extra = " ".join(metadata.get("warnings", []))
        raise ValueError("No supported real numeric signal vectors were found. "
                         "Export MATLAB timeseries as numeric Time and Data variables. " + extra)
    metadata.update({"file_bytes": path.stat().st_size, "signal_count": len(signals),
                     "signal_keys": list(signals)})
    return MatRecording(str(path), signals, metadata)


def suggest_mapping(recording: MatRecording) -> SignalMapping:
    """Prefill only unambiguous semantic names, never unknown channel roles."""
    aliases = {"input_key": {"u", "input", "voltage", "command", "command_voltage", "input_voltage", "force"},
               "position_key": {"x", "position", "cart_position", "cartposition"},
               "angle_key": {"phi", "fi", "theta", "angle", "pendulum_angle"}}
    result = {}
    for role, names in aliases.items():
        found = [key for key, signal in recording.signals.items()
                 if key.rsplit(".", 1)[-1].lower().strip("_") in names or signal.label.lower() in names]
        if len(found) == 1:
            result[role] = found[0]
    times = [key for key, signal in recording.signals.items() if _time_name(key) and
             np.isfinite(signal.values).all() and np.all(np.diff(signal.values) > 0)]
    if len(times) == 1:
        result["time_key"] = times[0]
    elif result:
        candidates = {recording.signals[key].suggested_time_key for key in result.values()} - {None}
        if len(candidates) == 1:
            result["time_key"] = candidates.pop()
    if result.get("input_key", "").rsplit(".", 1)[-1].lower() == "force":
        result["input_unit"] = "force_n"
    return SignalMapping(**result)


def map_recording(recording: MatRecording, mapping: SignalMapping, *,
                  force_per_volt: float = 2.25, voltage_limit: float = 10.0,
                  position_limit: float | None = None) -> PreparedRecording:
    """Validate a proposed mapping and return SI arrays, without accepting it.

    Calibration order is ``(sign * scale * raw + offset) * unit_factor``.
    Offsets therefore use the selected source unit. The angle zero convention
    is applied after conversion to radians, followed by circular wrapping.
    Input is retained unclipped: the simulator handles actuator saturation.
    """
    if not isinstance(mapping, SignalMapping):
        mapping = SignalMapping.from_dict(mapping)
    mapping.validate()
    for name, value in (("force_per_volt", force_per_volt), ("voltage_limit", voltage_limit)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if mapping.input_key is None:
        raise ValueError("Choose the measured actuator input signal")
    if mapping.position_key is None and mapping.angle_key is None:
        raise ValueError("Choose at least a measured cart position or pendulum angle")
    roles = {"time": mapping.time_key, "input": mapping.input_key,
             "position": mapping.position_key, "angle": mapping.angle_key}
    selected = {}
    for role, key in roles.items():
        if key is None:
            continue
        if key not in recording.signals:
            raise ValueError(f"The selected {role} signal is missing: {key}")
        values = recording.signals[key].values
        if len(values) < 2:
            raise ValueError(f"The selected {role} needs at least two samples")
        if not np.isfinite(values).all():
            count = int(np.count_nonzero(~np.isfinite(values)))
            raise ValueError(f"The selected {role} contains {count} non-finite samples; choose a clean signal")
        selected[role] = values
    lengths = {name: len(values) for name, values in selected.items()}
    if len(set(lengths.values())) != 1:
        details = ", ".join(f"{name}={count}" for name, count in lengths.items())
        raise ValueError(f"Mapped signals must share the same sample count ({details}). "
                         "Select signals from the same acquisition/time base.")
    count = lengths["input"]
    warnings = []
    if "time" in selected:
        raw_time = selected["time"] * TIME_UNITS[mapping.time_unit]
        time_origin = float(raw_time[0])
        time = raw_time - time_origin
        if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("Time must be finite and strictly increasing; repeated or reversed timestamps are not accepted")
    else:
        time_origin = 0.0
        time = np.arange(count, dtype=np.float64) * mapping.sample_dt
        warnings.append(f"No time channel selected: using the explicitly chosen {mapping.sample_dt:g} s sample interval.")
    intervals = np.diff(time)
    median_dt = float(np.median(intervals))
    max_jitter = float(np.max(np.abs(intervals - median_dt)))
    if max_jitter > max(1e-9, median_dt * 0.01):
        warnings.append("Timestamps are nonuniform; simulation comparison will use the recorded time axis.")
    def calibrated(role):
        return (getattr(mapping, role + "_sign") * getattr(mapping, role + "_scale") * selected[role]
                + getattr(mapping, role + "_offset"))
    source_input = calibrated("input")
    input_force = None
    if mapping.input_unit == "command_v":
        voltage = source_input
    elif mapping.input_unit == "motor_v":
        voltage = source_input / mapping.amplifier_gain
    elif mapping.input_unit == "normalized":
        voltage = source_input * voltage_limit
    else:
        input_force = _array(source_input, "input force")
        voltage = source_input / force_per_volt
    position_factor = (mapping.position_count_size if mapping.position_unit == "counts"
                       else POSITION_UNITS[mapping.position_unit])
    angle_factor = (2.0 * math.pi / mapping.angle_counts_per_turn if mapping.angle_unit == "counts"
                    else ANGLE_UNITS[mapping.angle_unit])
    position = None if "position" not in selected else calibrated("position") * position_factor
    angle = None if "angle" not in selected else calibrated("angle") * angle_factor
    if angle is not None:
        if mapping.angle_zero == "downward":
            angle = angle - math.pi
        angle = (angle + math.pi) % (2.0 * math.pi) - math.pi
    for role, values in (("input voltage", voltage), ("position", position), ("angle", angle)):
        if values is not None and not np.isfinite(values).all():
            raise ValueError(f"The {role} conversion produced non-finite values; check scale, offset and units")
    clipped_count = int(np.count_nonzero(np.abs(voltage) > voltage_limit + 1e-12))
    if clipped_count:
        warnings.append(f"{clipped_count:,} input samples exceed ±{voltage_limit:g} command V. "
                        "The simulator will saturate them; check input selection, units and calibration.")
    if position is not None and position_limit is not None:
        if not math.isfinite(position_limit) or position_limit <= 0:
            raise ValueError("position_limit must be finite and positive")
        outside = int(np.count_nonzero(np.abs(position) > position_limit))
        if outside:
            warnings.append(f"{outside:,} position samples lie outside the configured ±{position_limit:g} m rails; "
                            "check position units, offset and rail limits.")
    metadata = {"source_format": recording.metadata.get("format"),
                "schema_fingerprint": schema_fingerprint(recording),
                "source_time_origin_seconds": time_origin, "time_axis": "seconds relative to first mapped sample",
                "sample_count": count, "duration_seconds": float(time[-1]),
                "median_sample_dt": median_dt, "max_interval_deviation": max_jitter,
                "input_samples_outside_limit": clipped_count,
                "force_per_volt_at_mapping": float(force_per_volt),
                "voltage_limit_at_mapping": float(voltage_limit),
                "selected_signals": {role: {"key": key, "label": recording.signals[key].label,
                    "source_shape": list(recording.signals[key].source_shape)}
                    for role, key in roles.items() if key is not None}}
    return PreparedRecording(_array(time, "time"), _array(voltage, "input voltage"),
        None if position is None else _array(position, "position"),
        None if angle is None else _array(angle, "angle"), mapping, recording.path,
        metadata, tuple(warnings), input_force)


__all__ = ["MatSignal", "MatRecording", "SignalMapping", "PreparedRecording", "load_mat",
           "map_recording", "suggest_mapping", "schema_fingerprint", "TIME_UNITS",
           "POSITION_UNITS", "ANGLE_UNITS", "INPUT_UNITS"]
