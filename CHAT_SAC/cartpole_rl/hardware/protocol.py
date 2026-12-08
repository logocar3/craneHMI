"""UDP message formats between the operator GUI and the control process.

Transport: local UDP only. The controller binds ``127.0.0.1:command_port``.
The GUI sends JSON commands from its own ephemeral socket; the controller sends
every reply, status and telemetry datagram back to the address of the most
recent command (heartbeats included), so no second port is configured.

Datagram kinds (first byte):

- ``C`` + JSON  GUI -> controller command ``{"id": int, "cmd": str, ...args}``.
- ``A`` + JSON  controller -> GUI acknowledgement ``{"id", "ok", "error", "result"}``.
- ``S`` + JSON  controller -> GUI status snapshot (about 5 Hz and on change).
- ``L`` + JSON  controller -> GUI log line ``{"level", "message", "time"}``.
- ``T`` + binary  controller -> GUI telemetry: a header and up to
  ``MAX_SAMPLES_PER_PACKET`` packed ``TELEMETRY_SAMPLE`` rows.

Telemetry never blocks the control loop: sends are non-blocking and a full
socket buffer drops the datagram.
"""
from __future__ import annotations

import json
import math
import struct
from typing import Any

PROTOCOL_VERSION = 1
MAX_DATAGRAM_BYTES = 60000

# Controller modes (status["mode"] and the telemetry mode byte).
MODES = ("idle", "policy", "manual", "test", "fault", "disconnected")
MODE_CODES = {name: index for index, name in enumerate(MODES)}

# Commands and their arguments (all optional unless stated). The controller
# validates every argument and answers with an "A" datagram.
COMMANDS = {
    "heartbeat": (),                                   # also registers the GUI address
    "status": (),                                      # forces an immediate "S" datagram
    "connect": (),                                     # open the backend from the current config
    "disconnect": (),                                  # 0 V, release the device
    "set_config": ("config",),                         # full HardwareConfig dict; idle/disconnected only
    "load_policy": ("path",),                          # exported .npz bundle; idle only
    "start_policy": ("duration_s", "reference", "skip_rest_check", "reward_inputs"),
    "stop": (),                                        # any motion -> 0 V (ramp if configured), idle
    "set_reference": ("x_ref",),                       # metres; policy mode
    "set_reward_inputs": ("values",),                  # raw input1.. values in their trained ranges; live
    "reference_program": ("mode", "period_s", "values", "amplitude", "seed"),
    "manual_voltage": ("volts", "duration_s"),         # constant command, auto 0 V after duration
    "hoist_voltage": ("volts", "duration_s"),          # cable: constant command (cart idle), auto 0 V after it
    "set_hoist_length": ("length_m",),                 # the cable is this long now (stores the reference)
    "test_move": ("profile", "amplitude_v", "duration_s", "period_s"),
    "zero_encoders": (),                               # idle only; the pole must hang at rest
    "reset_fault": (),
    "measure_latency": ("samples",),                   # idle only; returns read/write timings
    "set_recording": ("enabled",),
    "shutdown": (),                                    # 0 V, disconnect, exit the process
}
REFERENCE_PROGRAMS = ("manual", "random", "square", "sequence")
TEST_PROFILES = ("pulse", "square", "sine")

# One telemetry row, little-endian:
# seq u32, t f64 (s since controller start), x f32 (m), phi f32 (rad),
# volts f32 (sent), x_ref f32 (m, NaN if none), action f32 (normalized, NaN if
# not a policy tick), period_ms f32, io_ms f32 (read + write), compute_ms f32,
# mode u8, flags u8.
TELEMETRY_SAMPLE = struct.Struct("<Idfffffff f BB")
TELEMETRY_HEADER = struct.Struct("<BBH")             # protocol version, reserved, sample count
MAX_SAMPLES_PER_PACKET = 32
TELEMETRY_FIELDS = ("seq", "t", "x", "phi", "volts", "x_ref", "action", "period_ms",
                    "io_ms", "compute_ms", "mode", "flags")

# Telemetry flag bits.
FLAG_OVERRUN = 1 << 0        # this tick started more than half a period late
FLAG_IO_ERROR = 1 << 1       # read or write failed this tick (last good sample repeated)
FLAG_LIMIT = 1 << 2          # the command was clipped by a voltage cap
FLAG_RECORDING = 1 << 3
FLAG_REFERENCE_CHANGED = 1 << 4
FLAG_RAMPING = 1 << 5


def _finite_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant {value}")


def encode_json(kind: str, payload: dict[str, Any]) -> bytes:
    if kind not in ("C", "A", "S", "L"):
        raise ValueError(f"Unknown JSON datagram kind {kind!r}")
    data = kind.encode("ascii") + _finite_json(payload).encode("utf-8")
    if len(data) > MAX_DATAGRAM_BYTES:
        raise ValueError("Datagram too large")
    return data


def encode_command(command_id: int, cmd: str, **args: Any) -> bytes:
    if cmd not in COMMANDS:
        raise ValueError(f"Unknown command {cmd!r}")
    unknown = set(args) - set(COMMANDS[cmd])
    if unknown:
        raise ValueError(f"Unknown arguments for {cmd}: {', '.join(sorted(unknown))}")
    return encode_json("C", {"id": int(command_id), "cmd": cmd, **args})


def decode_json(data: bytes) -> tuple[str, dict[str, Any]]:
    if not data or len(data) > MAX_DATAGRAM_BYTES:
        raise ValueError("Empty or oversized datagram")
    kind = chr(data[0])
    if kind not in ("C", "A", "S", "L"):
        raise ValueError(f"Not a JSON datagram: {kind!r}")
    payload = json.loads(data[1:].decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict):
        raise ValueError("Datagram payload must be an object")
    return kind, payload


def decode_command(data: bytes) -> tuple[int, str, dict[str, Any]]:
    kind, payload = decode_json(data)
    if kind != "C":
        raise ValueError("Not a command datagram")
    command_id, cmd = payload.pop("id", None), payload.pop("cmd", None)
    if isinstance(command_id, bool) or not isinstance(command_id, int):
        raise ValueError("Command id must be an integer")
    if cmd not in COMMANDS:
        raise ValueError(f"Unknown command {cmd!r}")
    unknown = set(payload) - set(COMMANDS[cmd])
    if unknown:
        raise ValueError(f"Unknown arguments for {cmd}: {', '.join(sorted(unknown))}")
    return command_id, cmd, payload


def encode_telemetry(rows: list[tuple]) -> bytes:
    """Pack up to MAX_SAMPLES_PER_PACKET rows (tuples in TELEMETRY_FIELDS order)."""
    if not 0 < len(rows) <= MAX_SAMPLES_PER_PACKET:
        raise ValueError("Telemetry packet needs 1..MAX_SAMPLES_PER_PACKET rows")
    body = b"".join(TELEMETRY_SAMPLE.pack(*row) for row in rows)
    return b"T" + TELEMETRY_HEADER.pack(PROTOCOL_VERSION, 0, len(rows)) + body


def decode_telemetry(data: bytes) -> list[tuple]:
    if not data or data[:1] != b"T":
        raise ValueError("Not a telemetry datagram")
    version, _, count = TELEMETRY_HEADER.unpack_from(data, 1)
    if version != PROTOCOL_VERSION:
        raise ValueError(f"Telemetry protocol {version} is not supported")
    offset = 1 + TELEMETRY_HEADER.size
    if len(data) != offset + count * TELEMETRY_SAMPLE.size:
        raise ValueError("Telemetry datagram length does not match its sample count")
    return [TELEMETRY_SAMPLE.unpack_from(data, offset + i * TELEMETRY_SAMPLE.size) for i in range(count)]


def nan_if_none(value: float | None) -> float:
    return math.nan if value is None else float(value)


__all__ = [
    "COMMANDS", "FLAG_IO_ERROR", "FLAG_LIMIT", "FLAG_OVERRUN", "FLAG_RAMPING", "FLAG_RECORDING",
    "FLAG_REFERENCE_CHANGED", "MAX_DATAGRAM_BYTES", "MAX_SAMPLES_PER_PACKET", "MODES", "MODE_CODES",
    "PROTOCOL_VERSION", "REFERENCE_PROGRAMS", "TELEMETRY_FIELDS", "TELEMETRY_HEADER", "TELEMETRY_SAMPLE",
    "TEST_PROFILES", "decode_command", "decode_json", "decode_telemetry", "encode_command", "encode_json",
    "encode_telemetry", "nan_if_none",
]
