"""Raw PoKeys protocol layer over USB HID or Ethernet (UDP/TCP 20055); no PoKeysLib, no ctypes.

Only the standard library is imported at module level. The optional ``hidapi``
package (cython-hidapi, module ``hid``) is imported lazily when a real device
is enumerated or opened, so everything else (including the tests, which use
:class:`cartpole_rl.hardware.pokeys_fake.FakePoKeys`) works without it.

Guarantees:

- Every HID read passes ``timeout_ms > 0``; a dead or unplugged device can never
  block the control loop (PoKeysLib's own ``hid_read`` blocks forever).
- A reply is accepted only when its header is 0xAA, its request ID equals the
  ID of the request just sent and its checksum is correct. Anything else
  (late replies to an earlier request, corrupted reports) is drained and
  counted in :attr:`PoKeysDevice.stats`.
- After ``1 + retries`` attempts without a valid reply :class:`PoKeysTimeout`
  is raised; every attempt uses a fresh request ID, so a late reply to an
  earlier attempt is never mistaken for the current one.
- The commands 0x50 (save configuration) and 0x51 (save and lock) are never sent.

Network devices (PoKeys57E, PoKeys57Industrial) use the same 64-byte packets
without the USB report-ID byte, on UDP or TCP port 20055
(PoKeysLib/PoKeysLibCoreSockets.c:456-488 connect, :580-716 SendEthRequest).
Discovery is an empty UDP datagram to port 20055 (:252-292); devices answer with
a 14-byte summary, the PoKeys57Industrial with 19 bytes whose byte 19 is its
hardware type 45 (PoKeysLibDevicePoKeys57Industrial.c PK57i_SearchDevice).

Sources cited in the comments (scratchpad copies of the vendor documents):

- ``spec.txt``: PoKeys protocol specification, PoLabs, 21.12.2016 (firmware 4.2.19).
- ``PoKeysLib/<file>.c``: the official PoKeysLib C source (github PoLabsEE/PoKeysLib b4945fd).

Byte numbers in the specification are 1-based; Python indices are 0-based
(spec "byte 7" is ``packet[6]``). PoKeys pin numbers in the public API are the
1-based numbers printed on the board; the protocol uses 0-based pin IDs.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import logging
import math
import statistics
import threading
import time
from typing import Any

LOGGER = logging.getLogger(__name__)

# USB identity (spec.txt:18-24; PoKeysLib/PoKeysLibCore.c:29-35 PKI_CheckInterface, :43 hid_enumerate).
VENDOR_ID = 0x1DC3
PRODUCT_ID = 0x1001
INTERFACE_NUMBER = 1                  # interface 1 = PoKeys communication ("mi_01" in the Windows path)

PACKET_SIZE = 64
REQUEST_HEADER = 0xBB
RESPONSE_HEADER = 0xAA
MAX_PAYLOAD = PACKET_SIZE - 8         # spec bytes 9-64

PIN_COUNT = 55                        # PoKeys57: pins 1..55 -> pin IDs 0..54
ENCODER_SLOTS = 13                    # 0xCD option 0 returns encoders 1-13
ULTRAFAST_INDEX = 13                  # read_encoders(ultrafast=True)[13]
PWM_CHANNELS = 6
PWM_CHANNEL_PINS = (22, 21, 20, 19, 18, 17)   # PWM1..PWM6 (spec.txt:2417-2422; PoKeysLibIO PWM_PK_pins)

# Hardware IDs reported by 0x00 byte 19 (spec "Series 57" table; PoKeysLib.h:174 PK_DeviceID_57U = 30,
# :184 PK_DeviceID_57U_v0 = 28).
HW_IDS_57U = (28, 30)
HW_ID_57INDUSTRIAL = 45            # PoKeysLibDevicePoKeys57Industrial.c: DeviceType == 45
HW_NAMES = {28: "PoKeys57U", 29: "PoKeys57E", 30: "PoKeys57U v1.1", 31: "PoKeys57E v1.1", 32: "PoKeys57CNC",
            33: "PoKeys57CNCpro4x25", 38: "PoKeys57CNCdb25", HW_ID_57INDUSTRIAL: "PoKeys57Industrial"}
NETWORK_PORT = 20055
INDUSTRIAL_CHANNELS = 8            # 57Industrial: 8 digital in/out, 8 analog in/out (PK57i_Update)
ANALOG_PINS_57 = tuple(range(41, 48))   # PoKeys57 analog inputs on pins 41-47 (PoKeysLibIO.c PK_AnalogIOGet)

# "Pendl device over USB" (the rig's original MATLAB/Simulink interface, PoKeysIOInterface_mex.mexw64,
# recovered by static disassembly -- binary-verified, NOT hardware-validated; see
# docs/HARDWARE_CONTROL.md). Command 0x3F carries four SIGNED int16 analog outputs (+-10 V, 0 V = 0x0000)
# at payload bytes 16-23; bytes 2-5 and 8-15 are zero. The reply has eight signed int16 analog inputs at
# 16-31 (x 10/32768 V) and three int32 encoder values at 32-43. This differs from the PoKeys57Industrial
# layout of the same command code (industrial_io below): never mix the two on one device.
PENDL_AOUT_COUNT = 4
PENDL_AOUT_OFFSET = 16
PENDL_FULL_SCALE_V = 10.0
PENDL_AI_SCALE = 10.0 / 32768.0

# Command codes used by this module.
CMD_DEVICE_DATA = 0x00
CMD_PIN_FUNCTION = 0x10
CMD_ANALOG_INPUTS = 0x3A           # option 1: 7 analog inputs, big-endian 16 bit (PoKeysLibIO.c:491-497)
CMD_INDUSTRIAL_IO = 0x3F           # PoKeys57Industrial: write all outputs, read all inputs (PK57i_Update)
CMD_ULTRAFAST_ENCODER = 0x1C
CMD_DIGITAL_OUTPUT = 0x40
CMD_FAILSAFE = 0x81
CMD_PWM = 0xCB
CMD_ENCODER_VALUES = 0xCD
CMD_FAST_ENCODERS = 0xCE
CMD_TICK_COUNTER = 0xCF
# Never sent by this module: 0x50 needs magic bytes and persists the setup;
# 0x51 additionally locks the configuration (research_3 section B).
FORBIDDEN_COMMANDS = frozenset({0x50, 0x51})

# 0x10 pin settings bits (spec.txt:925-932).
PIN_SPECIAL = 1 << 0
PIN_DIGITAL_INPUT = 1 << 1
PIN_DIGITAL_OUTPUT = 1 << 2
PIN_ANALOG_INPUT = 1 << 3
PIN_ANALOG_OUTPUT = 1 << 4
PIN_TRIGGERED_INPUT = 1 << 5
PIN_DIGITAL_COUNTER = 1 << 6
PIN_INVERT = 1 << 7

# 0xCE fast-encoder option byte (spec.txt:1565-1583, rendered table p.35).
FAST_ENCODER_CONFIG_1 = 1             # pins 1-2 / 3-4 / 15-16 (not available on the 57)
FAST_ENCODER_CONFIG_2 = 10            # pins 1-2 / 5-6 / 15-16
FAST_ENCODER_READ = 2
FAST_ENCODER_DISABLE_4X = 1 << 4
FAST_ENCODER_INVERT = (1 << 5, 1 << 6, 1 << 7)

# 0x1C ultra-fast encoder (spec.txt:1591-1630).
ULTRAFAST_READ = 0xFF
ULTRAFAST_INVERT = 1 << 0
ULTRAFAST_DIRECTION_CLOCK = 1 << 1
ULTRAFAST_4X = 1 << 2

# 0x81 failsafe peripheral bits (spec.txt:5962-5968).
FAILSAFE_DIGITAL_IO = 1 << 0
FAILSAFE_POEXTBUS = 1 << 1
FAILSAFE_PWM = 1 << 2
FAILSAFE_PULSE_ENGINE = 1 << 3

# spec.txt:1822-1823: "Early design decision led to digital output values to be inverted. Writing a
# state 0 to an uninverted output pin results in pin outputting 3.3 V and writing a 1 results in 0 V."
# PoKeysLib (PoKeysLibIO.c:461) passes the value through unchanged, and the behaviour of current 57U
# firmware is unverified. VERIFY ON THE BENCH with a multimeter: call set_digital_output(pin, True) and
# measure. If the pin reads 0 V, set this to True (or pass digital_output_inverted=True to PoKeysDevice).
DIGITAL_OUTPUT_INVERTED = False

_MAX_READS_PER_ATTEMPT = 64           # bound on drained reports per attempt (device flooding)


class PoKeysError(RuntimeError):
    """A PoKeys transfer or device-reported error."""


class PoKeysTimeout(PoKeysError):
    """No valid reply arrived within the timeout after all retries."""


def checksum(packet: bytes | bytearray) -> int:
    """Return the protocol checksum: sum of bytes 1-7 modulo 256 (PoKeysLibCore.c:673-682)."""
    return sum(packet[0:7]) & 0xFF


def int32(value: int) -> int:
    """Interpret a 32-bit unsigned integer as two's-complement int32."""
    value &= 0xFFFFFFFF
    return value - 0x1_0000_0000 if value & 0x8000_0000 else value


def uint32(value: int) -> int:
    """Encode an int32 or uint32 value as uint32 (two's complement), rejecting wider values."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected an integer 32-bit value, got {value!r}")
    if not -0x8000_0000 <= value <= 0xFFFF_FFFF:
        raise ValueError(f"Value {value} does not fit in 32 bits")
    return value & 0xFFFFFFFF


def _byte(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFF:
        raise ValueError(f"{name} must be an integer 0..255, got {value!r}")
    return value


def _pin_id(pin: int) -> int:
    if isinstance(pin, bool) or not isinstance(pin, int) or not 1 <= pin <= PIN_COUNT:
        raise ValueError(f"PoKeys pin must be 1..{PIN_COUNT} (1-based board numbering), got {pin!r}")
    return pin - 1


def build_request(cmd: int, p1: int = 0, p2: int = 0, p3: int = 0, p4: int = 0, *,
                  request_id: int, payload: bytes | bytearray = b"") -> bytes:
    """Build one 64-byte host->device packet (spec.txt:81-100; PoKeysLibCore.c:647-660, 743-747).

    Layout: [0]=0xBB, [1]=command, [2..5]=parameters, [6]=request ID, [7]=checksum of [0..6],
    [8..63]=extended payload (reserved bytes 0).
    """
    _byte("command", cmd)
    if cmd in FORBIDDEN_COMMANDS:
        raise PoKeysError(f"Command 0x{cmd:02X} (save/lock configuration) is never sent by this tool; "
                          "use the PoKeys configuration application if you really need it")
    payload = bytes(payload)
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"Payload is {len(payload)} bytes; at most {MAX_PAYLOAD} fit in a packet")
    packet = bytearray(PACKET_SIZE)
    packet[0] = REQUEST_HEADER
    packet[1] = cmd
    packet[2] = _byte("p1", p1)
    packet[3] = _byte("p2", p2)
    packet[4] = _byte("p3", p3)
    packet[5] = _byte("p4", p4)
    packet[6] = _byte("request_id", request_id)
    packet[7] = checksum(packet)
    packet[8:8 + len(payload)] = payload
    return bytes(packet)


def pack_output_states(levels: Mapping[int, bool], *, inverted: bool | None = None) -> bytes:
    """Pack electrical output levels {1-based pin: high} into the 7-byte bit map of 0x81/0xCC.

    Pin ID n (pin n + 1) is bit n % 8 of byte n // 8 (spec.txt:5969 "bit-mapped digital outputs state";
    PoKeysLibIO.c:395-405 uses the same request[8 + i / 8] mapping for 0xCC). The same polarity rule as
    :meth:`PoKeysDevice.set_digital_output` is applied (``inverted`` defaults to DIGITAL_OUTPUT_INVERTED);
    verify the failsafe output level on the bench.
    """
    invert = DIGITAL_OUTPUT_INVERTED if inverted is None else bool(inverted)
    states = bytearray(7)
    for pin in range(1, PIN_COUNT + 1):
        high = bool(levels.get(pin, False))
        if high != invert:
            pin_id = pin - 1
            states[pin_id // 8] |= 1 << (pin_id % 8)
    for pin in levels:
        _pin_id(pin)
    return bytes(states)


def _import_hid():
    """Import the optional cython-hidapi module with an actionable error message."""
    try:
        import hid  # type: ignore[import-not-found]
    except ImportError as error:
        raise PoKeysError(
            "The PoKeys57U USB backend needs the optional 'hidapi' package (module 'hid'). Install it into "
            "this environment with:  python -m pip install -r requirements-hardware.txt  "
            "(or: python -m pip install hidapi). Do not install the unrelated package named 'hid'. "
            f"Import error: {error}"
        ) from error
    if not hasattr(hid, "device") or not hasattr(hid, "enumerate"):
        raise PoKeysError(
            "The installed 'hid' module is not cython-hidapi (it has no hid.device / hid.enumerate). "
            "Uninstall the PyPI package 'hid' and install 'hidapi' (see requirements-hardware.txt)."
        )
    return hid


def _is_pokeys_interface(info: Mapping[str, Any]) -> bool:
    if info.get("interface_number") == INTERFACE_NUMBER:
        return True
    # Some hidapi back ends report -1; fall back to the Windows path marker (spec.txt:24).
    path = info.get("path") or b""
    if isinstance(path, bytes):
        path = path.decode("ascii", "replace")
    return info.get("interface_number") in (-1, None) and "mi_01" in str(path).lower()


def enumerate_pokeys() -> list[dict]:
    """List connected PoKeys USB devices on the communication interface (interface 1 only)."""
    hid = _import_hid()
    devices = []
    for info in hid.enumerate(VENDOR_ID, PRODUCT_ID):
        if not _is_pokeys_interface(info):
            continue
        devices.append({
            "path": info.get("path"),
            "serial_number": info.get("serial_number") or "",
            "product_string": info.get("product_string") or "",
            "interface_number": info.get("interface_number"),
        })
    return devices


class HidTransport:
    """Thin wrapper around a cython-hidapi ``hid.device`` (65-byte writes, timed 64-byte reads)."""

    def __init__(self, path: bytes | str | None = None):
        self._device = None
        self.path = None
        if path is not None:
            self.open_path(path)

    def open_path(self, path: bytes | str) -> None:
        """Open the HID interface at ``path`` (from :func:`enumerate_pokeys`)."""
        hid = _import_hid()
        if self._device is not None:
            raise PoKeysError("HidTransport is already open")
        device = hid.device()
        try:
            device.open_path(path.encode() if isinstance(path, str) else path)
        except (OSError, IOError, ValueError) as error:
            raise PoKeysError(f"Cannot open PoKeys HID interface {path!r}: {error}. Is the PoKeys "
                              "configuration application still connected to the device?") from error
        self._device = device
        self.path = path

    def write(self, data: bytes) -> int:
        """Write one 65-byte report (report ID 0x00 + 64-byte packet); return bytes written or -1."""
        if self._device is None:
            raise PoKeysError("HID transport is closed")
        return int(self._device.write(bytes(data)))

    def read(self, size: int, timeout_ms: int) -> bytes:
        """Read one input report, waiting at most ``timeout_ms`` (> 0); return b"" on timeout."""
        if self._device is None:
            raise PoKeysError("HID transport is closed")
        if not isinstance(timeout_ms, int) or timeout_ms <= 0:
            # cython-hidapi treats timeout_ms=0 as a blocking read without timeout.
            raise ValueError(f"timeout_ms must be a positive integer, got {timeout_ms!r}")
        data = self._device.read(size + 1, timeout_ms)
        if not data:
            return b""
        data = bytes(data)
        # Windows hidapi strips the 0x00 report ID (PoKeysLib hid.c:646-652); other back ends may not.
        if len(data) == size + 1 and data[0] == 0x00:
            data = data[1:]
        return data[:size]

    def close(self) -> None:
        """Release the HID handle (idempotent)."""
        device, self._device = self._device, None
        if device is not None:
            device.close()


class NetworkTransport:
    """PoKeys over Ethernet: 64-byte packets on UDP (default) or TCP port 20055.

    Accepts the same 65-byte writes as :class:`HidTransport` (the leading USB
    report ID is dropped) so :class:`PoKeysDevice` works unchanged.
    """

    def __init__(self, host: str, *, port: int = NETWORK_PORT, protocol: str = "udp", connect_timeout_s: float = 2.0):
        import socket
        if protocol not in ("udp", "tcp"):
            raise ValueError("protocol must be udp or tcp")
        self.host, self.port, self.protocol = host, int(port), protocol
        kind = socket.SOCK_DGRAM if protocol == "udp" else socket.SOCK_STREAM
        self._socket = socket.socket(socket.AF_INET, kind)
        if protocol == "udp" and hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                self._socket.ioctl(socket.SIO_UDP_CONNRESET, False)
            except (OSError, ValueError):
                pass
        if protocol == "tcp":
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(connect_timeout_s)
        try:
            self._socket.connect((host, self.port))
        except OSError as error:
            self._socket.close()
            raise PoKeysError(f"Cannot reach PoKeys at {host}:{self.port} over {protocol.upper()}: {error}. "
                              "Check the IP address, cable and that this PC is on the same subnet.") from error
        self._buffer = b""

    def write(self, data: bytes) -> int:
        """Send one packet (a leading 0x00 report ID from the USB framing is removed)."""
        data = bytes(data)
        packet = data[1:] if len(data) == PACKET_SIZE + 1 else data
        try:
            self._socket.sendall(packet)
        except OSError:
            return -1
        return len(data)

    def read(self, size: int, timeout_ms: int) -> bytes:
        """Return one 64-byte reply, or b"" when none arrives within ``timeout_ms``."""
        import socket
        if not isinstance(timeout_ms, int) or timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be a positive integer, got {timeout_ms!r}")
        deadline = time.perf_counter() + timeout_ms / 1000.0
        while True:
            if self.protocol == "tcp" and len(self._buffer) >= PACKET_SIZE:
                packet, self._buffer = self._buffer[:PACKET_SIZE], self._buffer[PACKET_SIZE:]
                return packet[:size]
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return b""
            self._socket.settimeout(remaining)
            try:
                data = self._socket.recv(4096)
            except (socket.timeout, ConnectionResetError, BlockingIOError):
                return b""
            except OSError as error:
                raise PoKeysError(f"PoKeys network receive failed: {error}") from error
            if self.protocol == "udp":
                return data[:size]
            if not data:
                raise PoKeysError("PoKeys closed the TCP connection")
            self._buffer += data

    def close(self) -> None:
        """Close the socket (idempotent)."""
        try:
            self._socket.close()
        except OSError:
            pass


def parse_discovery_reply(data: bytes, address: str) -> dict | None:
    """Decode a discovery reply (14 bytes for PoKeys56E/57E, 19 bytes for the 57Industrial)."""
    if len(data) < 14:
        return None
    reply = {"ip": ".".join(str(b) for b in data[5:9]), "address": address, "user_id": data[0],
             "serial": data[1] * 256 + data[2], "firmware": f"{data[3]}.{data[4]}", "dhcp": bool(data[9]),
             "host_ip": ".".join(str(b) for b in data[10:14]), "hw_id": None}
    if len(data) >= 19:
        # PoKeysLibDevicePoKeys57Industrial.c: serial = bytes 14..17 little endian, HW type = byte 18.
        reply["serial"] = int.from_bytes(data[14:18], "little")
        reply["hw_id"] = data[18]
    reply["hw_name"] = HW_NAMES.get(reply["hw_id"], "PoKeys (network)")
    return reply


def discover_network(timeout_s: float = 0.6, targets: Iterable[str] = ("255.255.255.255",), *,
                     port: int = NETWORK_PORT) -> list[dict]:
    """Broadcast the PoKeys discovery datagram on UDP 20055 and collect the replies."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    found: dict[str, dict] = {}
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                sock.ioctl(socket.SIO_UDP_CONNRESET, False)
            except (OSError, ValueError):
                pass
        for target in targets:
            try:
                sock.sendto(b"", (target, port))
            except OSError as error:
                LOGGER.debug("Discovery to %s failed: %s", target, error)
        deadline = time.perf_counter() + timeout_s
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                data, address = sock.recvfrom(512)
            except (socket.timeout, ConnectionResetError):
                break
            except OSError:
                break
            reply = parse_discovery_reply(data, address[0])
            if reply is not None:
                found[address[0]] = reply
    finally:
        sock.close()
    return sorted(found.values(), key=lambda item: item["address"])


class PoKeysDevice:
    """One PoKeys57U spoken to over a transport with ``write(bytes65)`` / ``read(size, timeout_ms)``.

    ``timeout_ms`` bounds the wait for each attempt's reply and ``retries`` is the number of resends
    after the first attempt. Not reentrant across processes; calls are serialized by a lock.
    """

    def __init__(self, transport, *, timeout_ms: int = 20, retries: int = 1,
                 digital_output_inverted: bool | None = None):
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 1 <= timeout_ms <= 10_000:
            raise ValueError(f"timeout_ms must be an integer 1..10000 ms, got {timeout_ms!r}")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
            raise ValueError(f"retries must be an integer 0..10, got {retries!r}")
        self.transport = transport
        self.timeout_ms = timeout_ms
        self.retries = retries
        self.digital_output_inverted = digital_output_inverted
        self.info: dict | None = None
        self._request_id = 0
        self._lock = threading.Lock()
        self._closed = False
        self._pwm_mask: int | None = None
        self._pwm_period: int | None = None
        self._pwm_duties = [0] * PWM_CHANNELS
        self.stats = {"requests": 0, "resends": 0, "timeouts": 0, "stale": 0,
                      "bad_packets": 0, "write_errors": 0, "echo_mismatch": 0}

    # ------------------------------------------------------------------ connection
    @classmethod
    def open(cls, serial: int | None = None, *, timeout_ms: int = 20, retries: int = 1,
             digital_output_inverted: bool | None = None) -> "PoKeysDevice":
        """Open the first PoKeys (or the one with this 32-bit serial) and read its device data."""
        candidates = enumerate_pokeys()
        if not candidates:
            raise PoKeysError("No PoKeys device found on USB (VID 0x1DC3, PID 0x1001, interface 1). Check "
                              "the cable and that the device is not in Fast-USB-only mode.")
        seen = []
        failures = []
        for candidate in candidates:
            try:
                transport = HidTransport(candidate["path"])
            except PoKeysError as error:
                failures.append(str(error))
                continue
            device = cls(transport, timeout_ms=timeout_ms, retries=retries,
                         digital_output_inverted=digital_output_inverted)
            try:
                info = device.device_info()
            except PoKeysError as error:
                failures.append(f"{candidate['path']!r}: {error}")
                device.close()
                continue
            seen.append(info["serial"])
            if serial is None or serial_matches(info, serial):
                if info["hw_id"] not in HW_IDS_57U:
                    LOGGER.warning("PoKeys serial %s reports hardware ID %s (%s), not a PoKeys57U (28/30)",
                                   info["serial"], info["hw_id"], info["hw_name"])
                return device
            device.close()
        detail = f" Devices answering: {seen}." if seen else ""
        detail += f" Errors: {'; '.join(failures)}" if failures else ""
        wanted = f"serial {serial}" if serial is not None else "any device"
        raise PoKeysError(f"Could not open a PoKeys device ({wanted}).{detail}")

    @classmethod
    def open_network(cls, host: str, *, serial: int | None = None, protocol: str = "udp", port: int = NETWORK_PORT,
                     timeout_ms: int = 20, retries: int = 1,
                     digital_output_inverted: bool | None = None) -> "PoKeysDevice":
        """Connect to a network PoKeys at ``host``; check its serial number when one is given."""
        device = cls(NetworkTransport(host, port=port, protocol=protocol), timeout_ms=timeout_ms,
                     retries=retries, digital_output_inverted=digital_output_inverted)
        try:
            info = device.device_info()
        except PoKeysError as error:
            device.close()
            raise PoKeysError(f"PoKeys at {host} does not answer over {protocol.upper()} port {port}: {error}") from error
        if serial is not None and not serial_matches(info, serial):
            device.close()
            raise PoKeysError(f"The PoKeys at {host} reports serial {info['serial']} "
                              f"(legacy {info.get('serial16')}), not {serial}. Fix device.serial or the address.")
        return device

    def close(self) -> None:
        """Close the transport (idempotent). Outputs keep their last state; zero them first."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self.transport, "close", None)
        if close is not None:
            close()

    @property
    def closed(self) -> bool:
        """True after :meth:`close`."""
        return self._closed

    @property
    def last_request_id(self) -> int:
        """Request ID of the most recently sent packet (0..255)."""
        return self._request_id

    def __enter__(self) -> "PoKeysDevice":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ framing
    def _next_request_id(self) -> int:
        # PoKeysLibCore.c:746: request[6] = ++device->requestID (uint8, wraps 255 -> 0).
        self._request_id = (self._request_id + 1) & 0xFF
        return self._request_id

    def _valid_reply(self, data: bytes, request_id: int, cmd: int) -> bool:
        # PoKeysLibCore.c:794-796: accept response[0] == 0xAA, response[6] == requestID and a good checksum.
        if len(data) < PACKET_SIZE or data[0] != RESPONSE_HEADER or data[7] != checksum(data):
            self.stats["bad_packets"] += 1
            return False
        if data[6] != request_id:
            self.stats["stale"] += 1
            return False
        if data[1] != cmd:
            # PoKeysLib never checks the echo and the spec lists odd echoes (0xCE -> 0xCD); only count it.
            self.stats["echo_mismatch"] += 1
        return True

    def request(self, cmd: int, p1: int = 0, p2: int = 0, p3: int = 0, p4: int = 0,
                payload: bytes = b"") -> bytes:
        """Send one command and return the matching 64-byte reply (raises PoKeysTimeout / PoKeysError)."""
        build_request(cmd, p1, p2, p3, p4, request_id=0, payload=payload)   # validate before sending
        with self._lock:
            if self._closed:
                raise PoKeysError("PoKeys device is closed")
            self.stats["requests"] += 1
            write_error: Exception | None = None
            timed_out = False
            for attempt in range(self.retries + 1):
                if attempt:
                    self.stats["resends"] += 1
                request_id = self._next_request_id()
                packet = build_request(cmd, p1, p2, p3, p4, request_id=request_id, payload=payload)
                try:
                    # PoKeysLibCore.c:749-759: write 65 bytes = report ID 0x00 + 64-byte packet.
                    written = self.transport.write(b"\x00" + packet)
                except OSError as error:
                    written, write_error = -1, error
                if written is not None and written < 0:
                    self.stats["write_errors"] += 1
                    write_error = write_error or PoKeysError(f"HID write returned {written}")
                    continue
                reply = self._await_reply(request_id, cmd)
                if reply is not None:
                    return reply
                timed_out = True
            if not timed_out and write_error is not None:
                raise PoKeysError(f"PoKeys command 0x{cmd:02X} could not be written: {write_error}. "
                                  "Is the USB cable connected?") from write_error
            self.stats["timeouts"] += 1
            raise PoKeysTimeout(f"No valid PoKeys reply to command 0x{cmd:02X} after {self.retries + 1} "
                                f"attempt(s) of {self.timeout_ms} ms")

    def _await_reply(self, request_id: int, cmd: int) -> bytes | None:
        deadline = time.perf_counter() + self.timeout_ms / 1000.0
        for _ in range(_MAX_READS_PER_ATTEMPT):
            remaining_ms = math.ceil((deadline - time.perf_counter()) * 1000.0)
            if remaining_ms <= 0:
                return None
            try:
                data = self.transport.read(PACKET_SIZE, int(remaining_ms))
            except OSError as error:
                LOGGER.debug("PoKeys HID read failed: %s", error)
                return None
            if not data:
                return None          # the read consumed the remaining time
            data = bytes(data)
            if self._valid_reply(data, request_id, cmd):
                return data[:PACKET_SIZE]
        return None

    # ------------------------------------------------------------------ device data / timing
    def device_info(self) -> dict:
        """Read 0x00 device data: serial, firmware, hardware ID (28/30 = 57U), name, lock status."""
        # spec.txt:607-640; PoKeysLibDeviceData.c:320-345.
        r = self.request(CMD_DEVICE_DATA)
        extended = r[8:12] in (b"PK58", b"PKEx")
        major, minor = r[4], r[5]
        info = {
            "extended": extended,
            "firmware_major": major,
            "firmware_minor": minor,
            # PoKeysLib.h:570: major = v(1 + upper nibble).(lower nibble); e.g. 0x32, 19 -> "4.2.19".
            "firmware": f"{1 + (major >> 4)}.{major & 0x0F}.{minor}",
        }
        if extended:
            info.update({
                "serial": int.from_bytes(r[12:16], "little"),             # bytes 13-16
                "firmware_version": r[16], "firmware_revision": r[17],    # bytes 17-18
                "hw_id": r[18],                                            # byte 19
                "user_id": r[19],                                          # byte 20
                "build_date": _text(r[20:31]),                             # bytes 21-31
                "name": _text(r[31:41]),                                   # bytes 32-41
                "firmware_type": r[41],                                    # byte 42
                "product_id": r[57],                                       # byte 58
                "lock_status": r[58],                                      # byte 59
                "bootloader": bool(r[61]),                                 # byte 62
            })
        else:
            info.update({"serial": r[2] * 256 + r[3], "firmware_version": major, "firmware_revision": minor,
                         "hw_id": 0, "user_id": 0, "build_date": "", "name": "", "firmware_type": 0,
                         "product_id": 0, "lock_status": 0, "bootloader": False})
        info["serial16"] = r[2] * 256 + r[3]
        info["hw_name"] = HW_NAMES.get(info["hw_id"], f"unknown ({info['hw_id']})")
        info["is_57u"] = info["hw_id"] in HW_IDS_57U
        info["is_industrial"] = info["hw_id"] == HW_ID_57INDUSTRIAL
        self.info = info
        return dict(info)

    def tick_ms(self) -> int:
        """Return the device's free-running 32-bit millisecond tick counter (0xCF)."""
        # spec.txt:747-755: reply bytes 3-6 = 32-bit tick counter, LSB first.
        r = self.request(CMD_TICK_COUNTER)
        return int.from_bytes(r[2:6], "little")

    def measure_round_trip(self, n: int = 200) -> dict:
        """Time ``n`` 0xCF round trips; return mean/median/p99/max/min in milliseconds."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 100_000:
            raise ValueError(f"n must be an integer 1..100000, got {n!r}")
        samples = []
        for _ in range(n):
            start = time.perf_counter()
            self.tick_ms()
            samples.append((time.perf_counter() - start) * 1000.0)
        ordered = sorted(samples)
        p99 = ordered[min(len(ordered) - 1, math.ceil(0.99 * len(ordered)) - 1)]
        return {"n": n, "mean_ms": statistics.fmean(samples), "median_ms": statistics.median(samples),
                "p99_ms": p99, "max_ms": ordered[-1], "min_ms": ordered[0]}

    # ------------------------------------------------------------------ encoders
    def read_encoders(self, *, ultrafast: bool = False) -> list[int]:
        """Return encoders 1-13 as signed int32 (fast encoders are slots 0-2); index 13 = ultra-fast."""
        # spec.txt:1519-1535 (option 0 reply bytes 9-12 = encoder 1 ... 57-60 = encoder 13, LSB first);
        # PoKeysLibEncoders.c:180-185 reads *(uint32*)&response[8 + 4 * i]; the struct field is int32_t.
        r = self.request(CMD_ENCODER_VALUES, 0)
        values = [int32(int.from_bytes(r[8 + 4 * i:12 + 4 * i], "little")) for i in range(ENCODER_SLOTS)]
        if ultrafast:
            # spec.txt:1537-1552 (option 1 bytes 57-60 = ultra fast encoder RAW value);
            # PoKeysLibEncoders.c:204-211.
            r = self.request(CMD_ENCODER_VALUES, 1)
            values.append(int32(int.from_bytes(r[56:60], "little")))
        return values

    def set_encoder_values(self, values13: Iterable[int]) -> None:
        """Overwrite all 13 encoder counters 1-13 (0xCD option 10)."""
        values = list(values13)
        if len(values) != ENCODER_SLOTS:
            raise ValueError(f"set_encoder_values needs exactly {ENCODER_SLOTS} values, got {len(values)}")
        # spec.txt:1478-1492 (option 10 payload bytes 9-60); PoKeysLibEncoders.c:238-245.
        payload = b"".join(uint32(value).to_bytes(4, "little") for value in values)
        self.request(CMD_ENCODER_VALUES, 10, payload=payload)

    def zero_encoders(self, indices: Iterable[int]) -> None:
        """Zero encoder slots (0-based; 13 = ultra-fast) by read-modify-write, leaving others unchanged.

        Counts that move between the read and the write are lost on the untouched encoders, so call
        this only while the rig is at rest.
        """
        indices = sorted(set(indices))
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index <= ULTRAFAST_INDEX:
                raise ValueError(f"Encoder index must be 0..{ENCODER_SLOTS - 1} or {ULTRAFAST_INDEX} "
                                 f"(ultra-fast), got {index!r}")
        low = [index for index in indices if index < ENCODER_SLOTS]
        if low:
            values = self.read_encoders()
            for index in low:
                values[index] = 0
            self.set_encoder_values(values)
        if ULTRAFAST_INDEX in indices:
            # spec.txt:1494-1508 (option 11 sets encoders 14-25, bytes 57-60 = ultra fast encoder);
            # PoKeysLibEncoders.c:249-255.
            r = self.request(CMD_ENCODER_VALUES, 1)
            payload = bytearray(r[8:60])
            payload[48:52] = bytes(4)
            self.request(CMD_ENCODER_VALUES, 11, payload=bytes(payload))

    def configure_fast_encoders(self, *, enable: bool = True, four_x: bool = True,
                                invert: tuple[bool, bool, bool] = (False, False, False),
                                index: bool = False) -> None:
        """Enable fast encoders in configuration 2 (pins 1-2, 5-6, 15-16) or disable them (0xCE)."""
        invert = tuple(bool(flag) for flag in invert)
        if len(invert) != 3:
            raise ValueError("invert needs three flags (fast encoders 1, 2, 3)")
        # spec.txt:1559-1583: byte 3 bits 0-3 configuration (10 = configuration 2), bit 4 disable 4x,
        # bits 5-7 invert encoders 1-3; byte 4 bit 0 index inputs. PoKeysLibEncoders.c:154.
        option = FAST_ENCODER_CONFIG_2 if enable else 0
        if not four_x:
            option |= FAST_ENCODER_DISABLE_4X
        for flag, bit in zip(invert, FAST_ENCODER_INVERT):
            if flag:
                option |= bit
        self.request(CMD_FAST_ENCODERS, option, 1 if index else 0)

    def read_fast_encoder_config(self) -> dict:
        """Read the fast-encoder setup (0xCE option 2)."""
        # spec.txt:1583 "set to 2 to read setup"; PoKeysLibEncoders.c:80-84 reads response[2], response[3].
        r = self.request(CMD_FAST_ENCODERS, FAST_ENCODER_READ)
        option = r[2]
        return {"raw": option, "configuration": option & 0x0F, "enabled": (option & 0x0F) != 0,
                "four_x": not option & FAST_ENCODER_DISABLE_4X,
                "invert": tuple(bool(option & bit) for bit in FAST_ENCODER_INVERT),
                "index": bool(r[3] & 1)}

    def configure_ultrafast_encoder(self, *, enable: bool, four_x: bool = True, invert: bool = False,
                                    filter_delay: int = 0, reset_on_index: bool = False) -> None:
        """Enable or disable the ultra-fast encoder on pins 8 (A) / 12 (B) / 13 (index) (0x1C)."""
        if isinstance(filter_delay, bool) or not isinstance(filter_delay, int) or filter_delay < 0:
            raise ValueError(f"filter_delay must be a non-negative integer, got {filter_delay!r}")
        # spec.txt:1598-1611: byte 3 1 enable / 0 disable, byte 4 bit 0 invert, bit 2 4x, byte 5 reset on
        # index, bytes 9-12 filter delay. PoKeysLibEncoders.c:160-161.
        options = (ULTRAFAST_INVERT if invert else 0) | (ULTRAFAST_4X if four_x else 0)
        self.request(CMD_ULTRAFAST_ENCODER, 1 if enable else 0, options, 1 if reset_on_index else 0,
                     payload=uint32(filter_delay).to_bytes(4, "little"))

    def read_ultrafast_encoder_config(self) -> dict:
        """Read the ultra-fast encoder setup (0x1C with byte 3 = 0xFF)."""
        # spec.txt:1621-1630; PoKeysLibEncoders.c:90-95.
        r = self.request(CMD_ULTRAFAST_ENCODER, ULTRAFAST_READ)
        return {"enabled": bool(r[2]), "options": r[3], "invert": bool(r[3] & ULTRAFAST_INVERT),
                "four_x": bool(r[3] & ULTRAFAST_4X), "filter_delay": int.from_bytes(r[8:12], "little")}

    # ------------------------------------------------------------------ pins
    def set_pin_function(self, pin: int, function: int) -> None:
        """Set a pin's function bits (0x10); ``pin`` is the 1-based board number."""
        # spec.txt:918-945: byte 3 pin ID (0-based), byte 4 settings; reply byte 3: 0 OK, 1 error.
        pin_id = _pin_id(pin)
        r = self.request(CMD_PIN_FUNCTION, pin_id, _byte("function", function))
        if r[2] != 0:
            raise PoKeysError(f"PoKeys rejected the function 0x{function:02X} for pin {pin}: pin out of "
                              "range or the device configuration is locked")

    def set_digital_output(self, pin: int, high: bool) -> None:
        """Drive a digital output to the *electrical* level ``high`` (0x40); see DIGITAL_OUTPUT_INVERTED."""
        pin_id = _pin_id(pin)
        inverted = DIGITAL_OUTPUT_INVERTED if self.digital_output_inverted is None \
            else self.digital_output_inverted
        value = int(bool(high) != bool(inverted))
        # spec.txt:1825-1836: byte 3 pin ID, byte 4 value, reply byte 3 0 = OK; PoKeysLibIO.c:461-463.
        r = self.request(CMD_DIGITAL_OUTPUT, pin_id, value)
        if r[2] != 0:
            raise PoKeysError(f"PoKeys rejected setting output pin {pin} (error {r[2]}); is the pin "
                              "configured as a digital output (set_pin_function(pin, PIN_DIGITAL_OUTPUT))?")

    def read_all_encoders(self) -> list[int]:
        """Encoders 1-25 (indices 0-24) and the ultra-fast encoder (index 25); two requests."""
        low = self.read_encoders()
        r = self.request(CMD_ENCODER_VALUES, 1)
        high = [int32(int.from_bytes(r[8 + 4 * i:12 + 4 * i], "little")) for i in range(12)]
        return low + high + [int32(int.from_bytes(r[56:60], "little"))]

    # ------------------------------------------------------------------ analog / industrial I/O
    def read_analog_inputs(self) -> list[int]:
        """Raw values of the PoKeys57 analog inputs on pins 41-47 (0x3A option 1, big endian)."""
        # PoKeysLibIO.c:491-497: AnalogValue = (response[8 + 2i] << 8) + response[9 + 2i], i = 0..6.
        r = self.request(CMD_ANALOG_INPUTS, 1)
        return [(r[8 + 2 * i] << 8) | r[9 + 2 * i] for i in range(len(ANALOG_PINS_57))]

    def industrial_io(self, *, digital_outputs: int = 0, output_enable: int = 0,
                      analog_outputs: Iterable[int] = (0,) * INDUSTRIAL_CHANNELS, reset_faults: bool = False) -> dict:
        """PoKeys57Industrial: write all 8 digital and 8 analog outputs, read all inputs (0x3F).

        Every call sets *all* outputs, so callers must keep and resend the complete output state.
        """
        analog = [int(value) for value in analog_outputs]
        if len(analog) != INDUSTRIAL_CHANNELS or any(not 0 <= value <= 0xFFFF for value in analog):
            raise ValueError("analog_outputs needs 8 integers 0..65535")
        _byte("digital_outputs", digital_outputs)
        _byte("output_enable", output_enable)
        # PoKeysLibDevicePoKeys57Industrial.c PK57i_Update: CreateRequest(0x3F, 0, 0, enable, resetFaults);
        # request[8] = digital outputs; request[16 + 2i] = uint16 analog output i (little endian).
        payload = bytearray(24)
        payload[0] = digital_outputs
        for index, value in enumerate(analog):
            payload[8 + 2 * index:10 + 2 * index] = value.to_bytes(2, "little")
        r = self.request(CMD_INDUSTRIAL_IO, 0, 0, output_enable, 1 if reset_faults else 0, payload=bytes(payload))
        # Response: [4] digital output faults, [5] analog output faults, [8] digital inputs,
        # [16 + 2i] uint16 analog input i.
        return {"digital_inputs": [bool(r[8] & (1 << i)) for i in range(INDUSTRIAL_CHANNELS)],
                "analog_inputs": [int.from_bytes(r[16 + 2 * i:18 + 2 * i], "little") for i in range(INDUSTRIAL_CHANNELS)],
                "digital_output_faults": [bool(r[4] & (1 << i)) for i in range(INDUSTRIAL_CHANNELS)],
                "analog_output_faults": [bool(r[5] & (1 << i)) for i in range(INDUSTRIAL_CHANNELS)]}

    def pendl_exchange(self, counts: Iterable[int]) -> dict:
        """Pendl 0x3F: command four signed analog outputs and read the measurements back.

        A zero vector is NOT a read-only query: it commands 0 V on all four outputs.
        """
        payload = bytes(8) + pendl_output_bytes(counts)          # bytes 8-15 zero, AOUT1-4 at 16-23
        r = self.request(CMD_INDUSTRIAL_IO, payload=payload)
        raw = [int.from_bytes(r[16 + 2 * i:18 + 2 * i], "little", signed=True) for i in range(8)]
        return {"analog_inputs_raw": raw, "analog_inputs_v": [value * PENDL_AI_SCALE for value in raw],
                "encoders": [int.from_bytes(r[32 + 4 * i:36 + 4 * i], "little", signed=True) for i in range(3)],
                "tx_outputs_hex": payload[8:16].hex(" ")}

    # ------------------------------------------------------------------ PWM
    def configure_pwm(self, period_counts: int, enabled_channels: Iterable[int],
                      duties: Mapping[int, int] | None = None) -> None:
        """Configure the PWM period (25 MHz counts), enabled channels 1..6 and initial duties (0xCB)."""
        period = _period(period_counts)
        channels = set(enabled_channels)
        for channel in channels:
            _channel(channel)
        mask = 0
        for channel in channels:
            mask |= 1 << (channel - 1)
        new_duties = [0] * PWM_CHANNELS
        for channel, duty in (duties or {}).items():
            if channel not in channels:
                raise ValueError(f"PWM channel {channel} has a duty but is not enabled")
            new_duties[channel - 1] = _duty(duty, period)
        self._send_pwm(option2=0, mask=mask, period=period, duties=new_duties)
        self._pwm_mask, self._pwm_period, self._pwm_duties = mask, period, new_duties

    def set_pwm_duties(self, duties: Mapping[int, int]) -> None:
        """Update duties of enabled channels only (0xCB option2 = 1); resends the cached mask and period."""
        if self._pwm_mask is None or self._pwm_period is None:
            raise PoKeysError("Call configure_pwm() before set_pwm_duties()")
        new_duties = list(self._pwm_duties)
        for channel, duty in duties.items():
            _channel(channel)
            if not self._pwm_mask & (1 << (channel - 1)):
                raise ValueError(f"PWM channel {channel} is not enabled; configure_pwm() it first")
            new_duties[channel - 1] = _duty(duty, self._pwm_period)
        self._send_pwm(option2=1, mask=self._pwm_mask, period=self._pwm_period, duties=new_duties)
        self._pwm_duties = new_duties

    def read_pwm(self) -> dict:
        """Read the PWM configuration from the device (0xCB option 0)."""
        # spec.txt:2443-2460; PoKeysLibIO.c:647-656.
        r = self.request(CMD_PWM, 0)
        mask = r[8]
        return {"enabled_channels": {n + 1 for n in range(PWM_CHANNELS) if mask & (1 << n)},
                "duties": {n + 1: int.from_bytes(r[9 + 4 * n:13 + 4 * n], "little") for n in range(PWM_CHANNELS)},
                "period_counts": int.from_bytes(r[33:37], "little")}

    @property
    def pwm_state(self) -> dict:
        """The cached PWM configuration last written by this object."""
        return {"mask": self._pwm_mask, "period_counts": self._pwm_period,
                "duties": {n + 1: duty for n, duty in enumerate(self._pwm_duties)}}

    def _send_pwm(self, *, option2: int, mask: int, period: int, duties: list[int]) -> None:
        # spec.txt:2409-2441: byte 3 option > 0 = set, byte 4 option2 (1 = update duties only), byte 9
        # enable mask (bit 0 = PWM1 = pin 22), bytes 10-33 duties uint32 LSB first, bytes 34-37 period.
        # PoKeysLibIO.c:627-637 (configuration, option2 0) and :667-675 (update, option2 1) both fill
        # request[8] = mask, request[9 + 4n] = duty[n], request[33] = period.
        payload = bytearray(29)
        payload[0] = mask
        for n, duty in enumerate(duties):
            payload[1 + 4 * n:5 + 4 * n] = duty.to_bytes(4, "little")
        payload[25:29] = period.to_bytes(4, "little")
        self.request(CMD_PWM, 1, option2, payload=bytes(payload))

    # ------------------------------------------------------------------ failsafe
    def failsafe_get(self) -> dict:
        """Read the communication-timeout failsafe settings (0x81 read)."""
        # spec.txt:5976-5998 (reply layout); PoKeysLibFailsafe.c:29-36.
        r = self.request(CMD_FAILSAFE, 0)
        return _failsafe_dict(r)

    def failsafe_set(self, *, timeout_100ms: int, peripherals: int, io_states: bytes = bytes(7),
                     pwm_percent: bytes = bytes(6), poextbus: bytes = bytes(10)) -> dict:
        """Write the failsafe (0x81 write); ``timeout_100ms`` 0 disables it. Returns the echoed settings."""
        _byte("timeout_100ms", timeout_100ms)
        if isinstance(peripherals, bool) or not isinstance(peripherals, int) or not 0 <= peripherals <= 0x0F:
            raise ValueError("peripherals must be a bit mask 0..15 (FAILSAFE_DIGITAL_IO | FAILSAFE_PWM | ...)")
        io_states, pwm_percent, poextbus = bytes(io_states), bytes(pwm_percent), bytes(poextbus)
        if len(io_states) != 7:
            raise ValueError("io_states must be 7 bytes (bit-mapped outputs; see pack_output_states)")
        if len(poextbus) != 10:
            raise ValueError("poextbus must be 10 bytes")
        if len(pwm_percent) != 6 or any(value > 100 for value in pwm_percent):
            raise ValueError("pwm_percent must be 6 bytes with values 0..100 (percent per PWM channel)")
        # spec.txt:5955-5972: byte 3 = 1 write, byte 4 timeout x100 ms, byte 5 peripherals, bytes 9-15 IO,
        # 16-25 PoExtBus, 26-31 PWM duty percent. PoKeysLibFailsafe.c:48-56 (request[3], [4], +8, +15, +25).
        payload = io_states + poextbus + pwm_percent
        r = self.request(CMD_FAILSAFE, 1, timeout_100ms, peripherals, payload=payload)
        return _failsafe_dict(r)


def pendl_voltage_to_counts(volts: float, max_power_pct: float = 100.0) -> int:
    """MATLAB conversion: clamp(u/10, +-max_power/100) * 32768, saturated to int16, truncated toward zero.

    ``max_power_pct`` is a saturation limit, not a gain (MEX 0x18000FB40-0x18000FC8D).
    """
    volts, max_power_pct = float(volts), float(max_power_pct)
    if not math.isfinite(volts):
        raise ValueError("Non-finite analog output command")
    if not math.isfinite(max_power_pct) or not 0.0 <= max_power_pct <= 100.0:
        raise ValueError("Maximum power must be in [0, 100] %")
    limit = max_power_pct / 100.0
    normalized = max(-limit, min(limit, volts / PENDL_FULL_SCALE_V))
    return int(max(-32768.0, min(32767.0, normalized * 32768.0)))       # int() truncates toward zero


def pendl_counts_to_volts(counts: int) -> float:
    """Nominal voltage of a signed Pendl output count (the encoding scale, not a measurement)."""
    return counts * PENDL_FULL_SCALE_V / 32768.0


def pendl_output_bytes(counts: Iterable[int]) -> bytes:
    """The 8 payload bytes 16-23 for four signed output counts (little endian int16)."""
    counts = [int(value) for value in counts]
    if len(counts) != PENDL_AOUT_COUNT or any(not -32768 <= value <= 32767 for value in counts):
        raise ValueError("Pendl outputs need four int16 counts")
    return b"".join(value.to_bytes(2, "little", signed=True) for value in counts)


def serial_matches(info: Mapping[str, Any], serial: int) -> bool:
    """True when ``serial`` equals the 32-bit serial or the legacy 16-bit serial of a device."""
    return serial in (info.get("serial"), info.get("serial16"))


def _failsafe_dict(r: bytes) -> dict:
    peripherals = r[4]
    return {"timeout_100ms": r[3], "enabled": r[3] != 0, "peripherals": peripherals,
            "digital_io": bool(peripherals & FAILSAFE_DIGITAL_IO), "poextbus": bool(peripherals & FAILSAFE_POEXTBUS),
            "pwm": bool(peripherals & FAILSAFE_PWM), "pulse_engine": bool(peripherals & FAILSAFE_PULSE_ENGINE),
            "io_states": bytes(r[8:15]), "poextbus_states": bytes(r[15:25]), "pwm_percent": bytes(r[25:31])}


def _text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", "replace").strip()


def _period(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 0xFFFF_FFFF:
        raise ValueError(f"PWM period must be a positive 32-bit count of 25 MHz clock cycles, got {value!r}")
    return value


def _channel(channel: int) -> int:
    if isinstance(channel, bool) or not isinstance(channel, int) or not 1 <= channel <= PWM_CHANNELS:
        raise ValueError(f"PWM channel must be 1..{PWM_CHANNELS} (PWM1 = pin 22 ... PWM6 = pin 17), "
                         f"got {channel!r}")
    return channel


def _duty(value: int, period: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= period:
        raise ValueError(f"PWM duty must be an integer count 0..{period} (the period), got {value!r}")
    return value


__all__ = [
    "CMD_DEVICE_DATA", "CMD_DIGITAL_OUTPUT", "CMD_ENCODER_VALUES", "CMD_FAILSAFE", "CMD_FAST_ENCODERS",
    "CMD_PIN_FUNCTION", "CMD_PWM", "CMD_TICK_COUNTER", "CMD_ULTRAFAST_ENCODER", "DIGITAL_OUTPUT_INVERTED",
    "ENCODER_SLOTS", "FAILSAFE_DIGITAL_IO", "FAILSAFE_POEXTBUS", "FAILSAFE_PULSE_ENGINE", "FAILSAFE_PWM",
    "FAST_ENCODER_CONFIG_2", "FORBIDDEN_COMMANDS", "HW_IDS_57U", "HidTransport", "INTERFACE_NUMBER",
    "PACKET_SIZE", "PIN_COUNT", "PIN_DIGITAL_INPUT", "PIN_DIGITAL_OUTPUT", "PIN_INVERT", "PRODUCT_ID",
    "PWM_CHANNELS", "PWM_CHANNEL_PINS", "PoKeysDevice", "PoKeysError", "PoKeysTimeout", "ULTRAFAST_INDEX",
    "VENDOR_ID", "build_request", "checksum", "enumerate_pokeys", "int32", "pack_output_states", "uint32",
    "ANALOG_PINS_57", "CMD_ANALOG_INPUTS", "CMD_INDUSTRIAL_IO", "HW_ID_57INDUSTRIAL", "INDUSTRIAL_CHANNELS",
    "NETWORK_PORT", "NetworkTransport", "discover_network", "parse_discovery_reply", "serial_matches",
    "PENDL_AI_SCALE", "PENDL_AOUT_COUNT", "PENDL_FULL_SCALE_V", "pendl_counts_to_volts", "pendl_output_bytes",
    "pendl_voltage_to_counts",
]
