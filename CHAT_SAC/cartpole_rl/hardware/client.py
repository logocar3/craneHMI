"""Qt-free UDP client for the hardware control process, plus GUI helpers.

The operator GUI talks to ``hardware_controller.py`` through local UDP (see
``protocol``). ``ControllerClient`` owns one non-blocking socket, numbers and
sends commands, tracks which commands still wait for an acknowledgement (and
reports the ones that timed out), sends heartbeats and decodes every datagram
the controller sends back. Nothing here blocks, so the GUI can poll it from a
timer; nothing here imports Qt or torch, so it is unit-testable on its own.

Also here, because they need neither Qt nor torch:

- ``TelemetryBuffer``  bounded ring of telemetry rows for live plots.
- ``launch_detached``  start a Python script as an independent process
  (the GUI never holds a pipe to it and never kills it).
- ``controller_arguments`` / ``export_arguments``  the exact command lines.
- ``bundle_summary``   read the summary of an exported policy bundle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

from .protocol import (
    COMMANDS, MAX_DATAGRAM_BYTES, MODES, TELEMETRY_FIELDS, decode_json, decode_telemetry, encode_command,
)

DEFAULT_PORT = 47810
DEFAULT_ACK_TIMEOUT_S = 2.0
# Commands that legitimately take longer than an ordinary acknowledgement.
COMMAND_ACK_TIMEOUTS_S = {
    "connect": 10.0, "disconnect": 5.0, "set_config": 5.0, "load_policy": 10.0,
    "measure_latency": 30.0, "zero_encoders": 5.0, "shutdown": 5.0,
}
HEARTBEAT_INTERVAL_S = 0.2
# The controller sends a status datagram at about 5 Hz; silence for longer
# than this means the link (or the controller) is gone.
LINK_TIMEOUT_S = 1.5
MAX_PENDING = 1024
TELEMETRY_INDEX = {name: index for index, name in enumerate(TELEMETRY_FIELDS)}


class PollResult(NamedTuple):
    """Everything received since the previous poll, in arrival order."""

    acks: list[dict[str, Any]]
    statuses: list[dict[str, Any]]
    logs: list[dict[str, Any]]
    telemetry: list[tuple]


@dataclass
class PendingCommand:
    """A sent command still waiting for its "A" datagram."""

    command_id: int
    cmd: str
    sent_at: float
    deadline: float
    args: dict[str, Any] = field(default_factory=dict)


class ControllerClient:
    """Non-blocking UDP endpoint that commands one controller process.

    ``send`` returns the command id immediately; ``poll`` drains the socket
    and returns acknowledgements (each enriched with ``cmd`` and
    ``latency_s``), status snapshots, log lines and telemetry rows. A command
    whose acknowledgement does not arrive before its deadline is reported
    once by ``poll`` as a synthetic failed ack with ``timeout=True``.
    Datagrams from any address other than the controller are ignored.
    """

    def __init__(self, port: int = DEFAULT_PORT, host: str = "127.0.0.1", *,
                 ack_timeout_s: float = DEFAULT_ACK_TIMEOUT_S,
                 clock: Callable[[], float] = time.monotonic):
        if ack_timeout_s <= 0:
            raise ValueError("ack_timeout_s must be positive")
        self.ack_timeout_s = float(ack_timeout_s)
        self._clock = clock
        self._target = _resolve_target(host, port)
        self._next_id = 1
        self._pending: dict[int, PendingCommand] = {}
        self._last_heartbeat: float | None = None
        self.last_receive: float | None = None
        self.last_status: dict[str, Any] | None = None
        self.datagrams_received = 0
        self.decode_errors = 0
        self.foreign_datagrams = 0
        self.send_errors = 0
        self._socket: socket.socket | None = None
        self._open_socket()

    # -- socket ------------------------------------------------------------
    def _open_socket(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        except OSError:
            pass
        # Windows reports an ICMP "port unreachable" (controller not running)
        # as ConnectionResetError on the next recv; switch that off.
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                sock.ioctl(socket.SIO_UDP_CONNRESET, False)
            except (OSError, ValueError):
                pass
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
        self._socket = sock

    @property
    def closed(self) -> bool:
        """True after ``close``."""
        return self._socket is None

    @property
    def target(self) -> tuple[str, int]:
        """The controller's (host, port)."""
        return self._target

    @property
    def local_address(self) -> tuple[str, int] | None:
        """This client's bound (host, port), or None when closed."""
        return None if self._socket is None else self._socket.getsockname()

    def set_target(self, port: int, host: str = "127.0.0.1") -> None:
        """Talk to a controller on another port; pending commands are dropped."""
        target = _resolve_target(host, port)
        if target != self._target:
            self._target = target
            self._pending.clear()
            self.last_receive = None
            self.last_status = None

    def close(self) -> None:
        """Release the socket (idempotent). The controller is not signalled."""
        sock, self._socket = self._socket, None
        if sock is not None:
            sock.close()
        self._pending.clear()

    # -- sending -----------------------------------------------------------
    def send(self, cmd: str, *, ack_timeout_s: float | None = None, **args: Any) -> int:
        """Send one protocol command and return its id (raises ValueError/OSError)."""
        if self._socket is None:
            raise OSError("The controller client is closed")
        command_id = self._next_id
        data = encode_command(command_id, cmd, **args)
        self._next_id = 1 if self._next_id >= 2**31 - 1 else self._next_id + 1
        try:
            self._socket.sendto(data, self._target)
        except BlockingIOError as error:
            self.send_errors += 1
            raise OSError(f"Could not send {cmd}: the socket buffer is full") from error
        except OSError:
            self.send_errors += 1
            raise
        now = self._clock()
        timeout = ack_timeout_s if ack_timeout_s is not None else COMMAND_ACK_TIMEOUTS_S.get(cmd, self.ack_timeout_s)
        if len(self._pending) >= MAX_PENDING:
            self._pending.pop(next(iter(self._pending)))
        self._pending[command_id] = PendingCommand(command_id, cmd, now, now + float(timeout), dict(args))
        return command_id

    def heartbeat(self, now: float | None = None, *, interval_s: float = HEARTBEAT_INTERVAL_S) -> int | None:
        """Send a heartbeat when ``interval_s`` has elapsed; returns its id or None."""
        now = self._clock() if now is None else now
        if self._last_heartbeat is not None and now - self._last_heartbeat < interval_s:
            return None
        self._last_heartbeat = now
        try:
            return self.send("heartbeat")
        except OSError:
            return None

    @property
    def pending(self) -> dict[int, PendingCommand]:
        """Commands still waiting for an acknowledgement (read-only view)."""
        return dict(self._pending)

    # -- receiving ---------------------------------------------------------
    def poll(self, *, max_datagrams: int = 2000) -> PollResult:
        """Drain the socket without blocking and expire overdue commands."""
        result = PollResult([], [], [], [])
        sock = self._socket
        if sock is None:
            return result
        for _ in range(max_datagrams):
            try:
                data, address = sock.recvfrom(MAX_DATAGRAM_BYTES + 1024)
            except (BlockingIOError, InterruptedError):
                break
            except ConnectionResetError:
                continue      # ICMP port unreachable on Windows; the controller is not up yet
            except OSError:
                break
            if _resolve_target(address[0], address[1]) != self._target:
                self.foreign_datagrams += 1
                continue
            self._receive(data, result)
        self._expire(result.acks)
        return result

    def _receive(self, data: bytes, result: PollResult) -> None:
        try:
            if data[:1] == b"T":
                rows = decode_telemetry(data)
                result.telemetry.extend(rows)
            else:
                kind, payload = decode_json(data)
                if kind == "A":
                    result.acks.append(self._acknowledge(payload))
                elif kind == "S":
                    self.last_status = payload
                    result.statuses.append(payload)
                elif kind == "L":
                    result.logs.append(payload)
                else:
                    raise ValueError(f"Unexpected datagram kind {kind!r} from the controller")
        except (ValueError, UnicodeError, IndexError, TypeError) as error:
            self.decode_errors += 1
            result.logs.append({"level": "warning", "message": f"Ignored a malformed datagram: {error}",
                                "time": None, "local": True})
            return
        self.datagrams_received += 1
        self.last_receive = self._clock()

    def _acknowledge(self, payload: dict[str, Any]) -> dict[str, Any]:
        ack = {"id": payload.get("id"), "ok": bool(payload.get("ok", False)),
               "error": payload.get("error"), "result": payload.get("result")}
        pending = self._pending.pop(ack["id"], None) if isinstance(ack["id"], int) else None
        ack["cmd"] = pending.cmd if pending else payload.get("cmd")
        ack["latency_s"] = None if pending is None else max(0.0, self._clock() - pending.sent_at)
        ack["timeout"] = False
        return ack

    def _expire(self, acks: list[dict[str, Any]]) -> None:
        now = self._clock()
        overdue = [item for item in self._pending.values() if now >= item.deadline]
        for item in overdue:
            del self._pending[item.command_id]
            acks.append({"id": item.command_id, "ok": False, "cmd": item.cmd, "result": None,
                         "error": f"No answer to {item.cmd} within {item.deadline - item.sent_at:g} s",
                         "latency_s": None, "timeout": True})

    # -- link state --------------------------------------------------------
    def seconds_since_receive(self, now: float | None = None) -> float:
        """Seconds since the last valid datagram (inf if none yet)."""
        if self.last_receive is None:
            return math.inf
        return (self._clock() if now is None else now) - self.last_receive

    def is_alive(self, timeout_s: float = LINK_TIMEOUT_S, now: float | None = None) -> bool:
        """True while the controller has answered within ``timeout_s``."""
        return self.seconds_since_receive(now) <= timeout_s

    def __enter__(self) -> "ControllerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _resolve_target(host: str, port: int) -> tuple[str, int]:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("The controller port must be an integer in 1..65535")
    host = "127.0.0.1" if host in ("localhost", "") else host
    return host, int(port)


class TelemetryBuffer:
    """Bounded chronological ring of telemetry rows for live plots.

    Rows whose sequence number does not advance are dropped (duplicates or
    reordering); a controller restart (time jumps back) clears the buffer.
    """

    def __init__(self, capacity: int = 4096):
        if capacity < 2:
            raise ValueError("capacity must be at least 2")
        self.capacity = int(capacity)
        self._data = np.full((self.capacity, len(TELEMETRY_FIELDS)), np.nan)
        self._count = 0
        self._head = 0           # next write position
        self.total = 0
        self.restarts = 0

    def __len__(self) -> int:
        return self._count

    def clear(self) -> None:
        """Forget every stored row."""
        self._count = self._head = 0

    def extend(self, rows: Sequence[Sequence[float]]) -> int:
        """Append rows (TELEMETRY_FIELDS order); returns how many were stored."""
        stored = 0
        for row in rows:
            if len(row) != len(TELEMETRY_FIELDS):
                continue
            if self._count:
                last = self._data[(self._head - 1) % self.capacity]
                if float(row[1]) < last[1] - 0.5:
                    self.clear()
                    self.restarts += 1
                elif row[0] <= last[0]:
                    continue
            self._data[self._head] = row
            self._head = (self._head + 1) % self.capacity
            self._count = min(self._count + 1, self.capacity)
            stored += 1
        self.total += stored
        return stored

    def latest(self) -> dict[str, float] | None:
        """The newest row as a field -> value dict, or None when empty."""
        if not self._count:
            return None
        row = self._data[(self._head - 1) % self.capacity]
        return {name: float(row[index]) for index, name in enumerate(TELEMETRY_FIELDS)}

    def array(self) -> np.ndarray:
        """All stored rows, oldest first (a copy)."""
        if self._count < self.capacity:
            return self._data[:self._count].copy()
        return np.concatenate((self._data[self._head:], self._data[:self._head]))

    def window(self, seconds: float) -> dict[str, np.ndarray]:
        """Columns of the rows within ``seconds`` of the newest one."""
        data = self.array()
        if len(data) and math.isfinite(seconds):
            start = np.searchsorted(data[:, 1], data[-1, 1] - seconds, side="left")
            data = data[start:]
        return {name: data[:, index] for index, name in enumerate(TELEMETRY_FIELDS)}


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap radians to [-pi, pi)."""
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi if isinstance(angle, np.ndarray) \
        else (float(angle) + math.pi) % (2 * math.pi) - math.pi


def sway_degrees(phi: float | np.ndarray) -> float | np.ndarray:
    """Pole angle measured from the hanging position, in degrees (0 = hanging at rest)."""
    if isinstance(phi, np.ndarray):
        return np.degrees(wrap_angle(phi - math.pi))
    return math.degrees(wrap_angle(float(phi) - math.pi))


def mode_name(code: float | int) -> str:
    """Telemetry mode byte -> protocol mode name."""
    try:
        return MODES[int(code)]
    except (ValueError, IndexError, TypeError, OverflowError):
        return "unknown"


@dataclass
class DetachedJob:
    """A process started by ``launch_detached`` (inspection only; never killed)."""

    process: subprocess.Popen
    log_path: Path
    kind: str

    @property
    def pid(self) -> int:
        return self.process.pid

    def running(self) -> bool:
        """True while the process has not exited."""
        return self.process.poll() is None


def launch_detached(arguments: Sequence[str | Path], *, project_root: Path, log_path: Path,
                    kind: str) -> DetachedJob:
    """Run ``python -u <arguments>`` detached, stdout/stderr to ``log_path``.

    Mirrors ``research.viewer.launch_detached`` without importing it: Windows
    uses a detached process group, POSIX a new session; the GUI holds no pipe.
    """
    if isinstance(arguments, (str, bytes)) or not arguments:
        raise ValueError("Use a nonempty argument sequence, never a shell command")
    project_root = Path(project_root).expanduser().resolve()
    log_path = Path(log_path).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = dict(cwd=project_root, stdin=subprocess.DEVNULL,
                                  stderr=subprocess.STDOUT, shell=False, close_fds=True)
    if os.name == "nt":
        # Hidden own console: no CMD window for the child or its console children.
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    with log_path.open("ab", buffering=0) as handle:
        kwargs["stdout"] = handle
        process = subprocess.Popen([sys.executable, "-u", *(os.fspath(arg) for arg in arguments)], **kwargs)
    return DetachedJob(process, log_path, kind)


def controller_arguments(*, config: str | Path, backend: str, port: int,
                         policy: str | Path | None = None) -> list[str]:
    """Arguments (after ``python -u``) that start the controller process."""
    if backend not in ("sim", "pokeys"):
        raise ValueError("backend must be sim or pokeys")
    _resolve_target("127.0.0.1", port)
    arguments = ["hardware_controller.py", "--config", os.fspath(config), "--backend", backend, "--port", str(port)]
    if policy:
        arguments += ["--policy", os.fspath(policy)]
    return arguments


def export_arguments(*, snapshot: str | Path, output: str | Path,
                     reward_inputs: Sequence[float] | None = None) -> list[str]:
    """Arguments (after ``python -u``) that export a snapshot to a NumPy bundle."""
    arguments = ["hardware_export.py", "--snapshot", os.fspath(snapshot), "--output", os.fspath(output)]
    if reward_inputs:
        values = [float(value) for value in reward_inputs]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Reward inputs must be finite numbers")
        arguments += ["--reward-inputs", *(repr(value) for value in values)]
    return arguments


def parse_numbers(text: str) -> list[float]:
    """Parse comma/space separated finite numbers ('' -> [])."""
    values = []
    for token in text.replace(",", " ").replace(";", " ").split():
        try:
            value = float(token)
        except ValueError:
            raise ValueError(f"{token!r} is not a number") from None
        if not math.isfinite(value):
            raise ValueError(f"{token!r} is not a finite number")
        values.append(value)
    return values


SUMMARY_KEYS = ("path", "architecture", "observation_dim", "voltage_limit", "control_dt", "reference_range",
                "reference_min_step", "include_time", "max_steps")


def bundle_summary(path: str | Path) -> dict[str, Any]:
    """Summarize an exported policy bundle (.npz) without torch.

    Uses ``policy.load_policy_bundle`` when available, else reads the bundle's
    JSON ``meta`` array directly. Keys match the controller's status summary.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Policy bundle {path} does not exist")
    try:
        from .policy import load_policy_bundle
    except ImportError:
        load_policy_bundle = None
    if load_policy_bundle is not None:
        bundle = load_policy_bundle(path)
        layout = bundle.layout
        summary = {
            "path": str(path), "architecture": getattr(bundle.policy, "architecture", None),
            "hidden": list(getattr(bundle.policy, "hidden", []) or []),
            "observation_dim": layout.observation_dim, "voltage_limit": bundle.voltage_limit,
            "control_dt": bundle.control_dt, "reference_range": bundle.reference_range,
            "reference_min_step": bundle.reference_min_step, "include_time": layout.include_time,
            "max_steps": layout.max_steps, "tracking": layout.tracking,
        }
        metadata = bundle.metadata if isinstance(bundle.metadata, dict) else {}
        for key in ("algorithm", "run_id", "checkpoint_id", "stage"):
            if key in metadata:
                summary[key] = metadata[key]
        return summary
    with np.load(path, allow_pickle=False) as data:
        if "meta" not in data.files:
            raise ValueError(f"{path.name} is not a policy bundle (no meta array)")
        meta = data["meta"]
        text = bytes(meta.astype(np.uint8)).decode("utf-8") if meta.dtype.kind in "ui" else \
            "".join(str(item) for item in np.asarray(meta).ravel())
    metadata = json.loads(text)
    if not isinstance(metadata, dict):
        raise ValueError(f"{path.name} has malformed metadata")
    layout = metadata.get("layout") if isinstance(metadata.get("layout"), dict) else {}
    summary = {key: metadata.get(key, layout.get(key)) for key in SUMMARY_KEYS}
    summary["path"] = str(path)
    return summary


def describe_bundle(summary: dict[str, Any] | None) -> str:
    """One readable line for a bundle summary dict (tolerates missing keys)."""
    if not isinstance(summary, dict):
        return "No policy"
    parts = []
    name = Path(str(summary.get("path"))).name if summary.get("path") else "policy"
    parts.append(name)
    architecture = summary.get("architecture")
    hidden = summary.get("hidden")
    if architecture:
        parts.append(str(architecture) + (f" {list(hidden)}" if hidden else ""))
    if summary.get("algorithm"):
        parts.append(str(summary["algorithm"]).upper())
    if isinstance(summary.get("observation_dim"), (int, float)):
        parts.append(f"obs {int(summary['observation_dim'])}")
    if _number(summary.get("voltage_limit")) is not None:
        parts.append(f"±{float(summary['voltage_limit']):g} V")
    if _number(summary.get("control_dt")) is not None:
        parts.append(f"dt {1000 * float(summary['control_dt']):g} ms")
    if _number(summary.get("reference_range")) is not None:
        step = _number(summary.get("reference_min_step"))
        parts.append(f"x_ref ±{float(summary['reference_range']):.3f} m" +
                     (f" (min step {step:.3f} m)" if step else ""))
    else:
        parts.append("no tracking reference")
    if summary.get("include_time"):
        steps = summary.get("max_steps")
        parts.append(f"time input, {int(steps):,} steps" if isinstance(steps, (int, float)) else "time input")
    return " · ".join(parts)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


__all__ = [
    "COMMAND_ACK_TIMEOUTS_S", "ControllerClient", "DEFAULT_ACK_TIMEOUT_S", "DEFAULT_PORT", "DetachedJob",
    "HEARTBEAT_INTERVAL_S", "LINK_TIMEOUT_S", "PendingCommand", "PollResult", "SUMMARY_KEYS", "TELEMETRY_INDEX",
    "TelemetryBuffer", "bundle_summary", "controller_arguments", "describe_bundle", "export_arguments",
    "launch_detached", "mode_name", "parse_numbers", "sway_degrees", "wrap_angle",
]
