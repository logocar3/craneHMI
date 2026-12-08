"""In-memory PoKeys57U emulator speaking the HID packet protocol (for tests and dry runs).

``FakePoKeys`` implements the transport interface used by ``PoKeysDevice``
(``write(bytes65)`` / ``read(size, timeout_ms)`` / ``close()``). It validates each
request like the device (header 0xBB, checksum of bytes 1-7) and answers with a
0xAA reply carrying the request ID. It keeps encoder counters, fast/ultra-fast
encoder setup, pin functions, digital outputs, PWM state, failsafe settings and
a millisecond tick. Tests can inject timeouts, stale replies and garbage, and
can drive the encoders directly (``set_count``) to emulate a moving rig.
"""
from __future__ import annotations

from collections import deque
import time

from .pokeys import (
    CMD_ANALOG_INPUTS, CMD_DEVICE_DATA, CMD_DIGITAL_OUTPUT, CMD_INDUSTRIAL_IO, INDUSTRIAL_CHANNELS, NETWORK_PORT, CMD_ENCODER_VALUES, CMD_FAILSAFE, CMD_FAST_ENCODERS,
    CMD_PIN_FUNCTION, CMD_PWM, CMD_TICK_COUNTER, CMD_ULTRAFAST_ENCODER, ENCODER_SLOTS, PACKET_SIZE,
    PIN_COUNT, PWM_CHANNELS, REQUEST_HEADER, RESPONSE_HEADER, checksum, uint32, int32,
)

FAKE_SERIAL = 31337


class FakePoKeys:
    """Protocol-level PoKeys57U emulator; see the module docstring."""

    def __init__(self, *, serial: int = FAKE_SERIAL, hw_id: int = 30, pendl: bool = False):
        self.serial = serial
        self.hw_id = hw_id
        self.pendl = pendl                         # answer 0x3F with the MATLAB "Pendl" layout
        self.pendl_aout = [0] * 4                  # signed int16 counts last commanded
        self.pendl_ai = [0] * 8                    # signed int16 analog input counts
        self.pendl_encoders = [0] * 3
        self.pendl_frames: list[bytes] = []        # every 0x3F request payload received
        self.encoders = [0] * ENCODER_SLOTS        # signed int32 values of encoders 1-13
        self.encoders_high = [0] * 12              # encoders 14-25
        self.ultrafast = 0
        self.fast_config = 0
        self.fast_index = 0
        self.ultrafast_config = {"enabled": 0, "options": 0, "reset_on_index": 0, "filter": 0}
        self.pin_functions = [0] * PIN_COUNT
        self.outputs = [0] * PIN_COUNT              # raw protocol value written with 0x40 (pin ID index)
        self.pwm_mask = 0
        self.pwm_period = 0
        self.pwm_duties = [0] * PWM_CHANNELS
        self.analog57 = [0] * 7                    # pins 41-47 (0x3A)
        self.industrial_ai = [0] * INDUSTRIAL_CHANNELS
        self.industrial_di = [False] * INDUSTRIAL_CHANNELS
        self.industrial_ao = [0] * INDUSTRIAL_CHANNELS
        self.industrial_do = 0
        self.industrial_enable = 0
        self.failsafe = {"timeout": 0, "peripherals": 0, "io": bytes(7), "poextbus": bytes(10), "pwm": bytes(6)}
        self.requests: list[bytes] = []            # every valid 64-byte request received, in order
        self.closed = False
        self._replies: deque[bytes] = deque()
        self._start = time.perf_counter()
        # Fault injection.
        self.drop_next = 0                         # swallow this many requests (reply never comes -> timeout)
        self.stale_before_next = 0                 # queue this many stale replies before the next real one
        self.garbage_before_next = 0               # queue this many corrupt packets before the next real one
        self.fail_writes = 0                       # make this many writes return -1
        self.write_delay_s = 0.0                   # emulate USB latency per request

    # -- emulator controls --------------------------------------------------------------
    def set_count(self, slot: int, value: int) -> None:
        """Set an encoder counter (0-based slot 0..12, or 13 for the ultra-fast encoder) with int32 wrap."""
        if slot == ENCODER_SLOTS:
            self.ultrafast = int32(value)
        else:
            self.encoders[slot] = int32(value)

    def count(self, slot: int) -> int:
        """Current counter value of a slot (13 = ultra-fast)."""
        return self.ultrafast if slot == ENCODER_SLOTS else self.encoders[slot]

    def pin_output(self, pin: int) -> int:
        """Raw 0x40 value last written to a 1-based pin."""
        return self.outputs[pin - 1]

    def commands(self) -> list[int]:
        """Command bytes of all valid requests so far."""
        return [packet[1] for packet in self.requests]

    # -- transport interface ------------------------------------------------------------
    def write(self, data: bytes) -> int:
        if self.closed:
            raise OSError("fake device closed")
        if self.fail_writes:
            self.fail_writes -= 1
            return -1
        data = bytes(data)
        if len(data) != PACKET_SIZE + 1 or data[0] != 0x00:
            raise AssertionError(f"Host must write 65 bytes starting with report ID 0, got {len(data)} bytes")
        packet = data[1:]
        if packet[0] != REQUEST_HEADER or packet[7] != checksum(packet):
            return len(data)                       # the device ignores a malformed request
        self.requests.append(packet)
        if self.write_delay_s:
            time.sleep(self.write_delay_s)
        if self.drop_next:
            self.drop_next -= 1
            return len(data)
        reply = self._handle(packet)
        for _ in range(self.garbage_before_next):
            self._replies.append(bytes([0x55]) + bytes(PACKET_SIZE - 1))
        self.garbage_before_next = 0
        for index in range(self.stale_before_next):
            stale = bytearray(reply)
            stale[6] = (reply[6] - 1 - index) & 0xFF
            stale[7] = checksum(stale)
            self._replies.append(bytes(stale))
        self.stale_before_next = 0
        self._replies.append(reply)
        return len(data)

    def read(self, size: int, timeout_ms: int) -> bytes:
        if self.closed:
            raise OSError("fake device closed")
        if not isinstance(timeout_ms, int) or timeout_ms <= 0:
            raise AssertionError("PoKeysDevice must always read with a positive timeout")
        if not self._replies:
            return b""
        return self._replies.popleft()[:size]

    def close(self) -> None:
        self.closed = True

    # -- command emulation --------------------------------------------------------------
    def _reply(self, packet: bytes, payload: dict[int, int] | None = None, extended: bytes = b"") -> bytes:
        reply = bytearray(PACKET_SIZE)
        reply[0] = RESPONSE_HEADER
        reply[1] = packet[1]
        reply[2:6] = packet[2:6]
        for index, value in (payload or {}).items():
            reply[index] = value & 0xFF
        reply[6] = packet[6]
        reply[7] = checksum(reply)
        reply[8:8 + len(extended)] = extended
        return bytes(reply)

    def _handle(self, packet: bytes) -> bytes:
        cmd, p1, p2, p3 = packet[1], packet[2], packet[3], packet[4]
        body = packet[8:]
        if cmd == CMD_DEVICE_DATA:
            ext = bytearray(56)
            serial16 = self.serial & 0xFFFF
            ext[0:4] = b"PK58"
            ext[4:8] = self.serial.to_bytes(4, "little")
            ext[8], ext[9], ext[10] = 4, 19, self.hw_id
            ext[12:23] = b"Nov 25 2026"
            ext[23:31] = b"PoKeys57"
            return self._reply(packet, {2: serial16 >> 8, 3: serial16 & 0xFF, 4: 0x32, 5: 19}, bytes(ext))
        if cmd == CMD_ANALOG_INPUTS:
            ext = b"".join(value.to_bytes(2, "big") for value in self.analog57)
            return self._reply(packet, extended=ext)
        if cmd == CMD_INDUSTRIAL_IO and self.pendl:
            self.pendl_frames.append(bytes(packet))
            self.pendl_aout = [int.from_bytes(body[8 + 2 * i:10 + 2 * i], "little", signed=True) for i in range(4)]
            ext = bytearray(36)
            for i, value in enumerate(self.pendl_ai):
                ext[8 + 2 * i:10 + 2 * i] = value.to_bytes(2, "little", signed=True)
            for i, value in enumerate(self.pendl_encoders):
                ext[24 + 4 * i:28 + 4 * i] = value.to_bytes(4, "little", signed=True)
            return self._reply(packet, extended=bytes(ext))
        if cmd == CMD_INDUSTRIAL_IO:
            if self.hw_id != 45:
                return self._reply(packet)
            self.industrial_do, self.industrial_enable = body[0], p3
            self.industrial_ao = [int.from_bytes(body[8 + 2 * i:10 + 2 * i], "little") for i in range(INDUSTRIAL_CHANNELS)]
            ext = bytearray(24)
            ext[0] = sum(1 << i for i, on in enumerate(self.industrial_di) if on)
            for i, value in enumerate(self.industrial_ai):
                ext[8 + 2 * i:10 + 2 * i] = value.to_bytes(2, "little")
            return self._reply(packet, {4: 0, 5: 0}, bytes(ext))
        if cmd == CMD_TICK_COUNTER:
            tick = int((time.perf_counter() - self._start) * 1000) & 0xFFFFFFFF
            return self._reply(packet, {2 + i: (tick >> (8 * i)) & 0xFF for i in range(4)})
        if cmd == CMD_ENCODER_VALUES:
            if p1 == 0:
                return self._reply(packet, extended=b"".join(uint32(v).to_bytes(4, "little") for v in self.encoders))
            if p1 == 1:
                values = self.encoders_high + [self.ultrafast]
                return self._reply(packet, extended=b"".join(uint32(v).to_bytes(4, "little") for v in values))
            if p1 == 10:
                self.encoders = [int32(int.from_bytes(body[4 * i:4 * i + 4], "little")) for i in range(ENCODER_SLOTS)]
                return self._reply(packet)
            if p1 == 11:
                values = [int32(int.from_bytes(body[4 * i:4 * i + 4], "little")) for i in range(13)]
                self.encoders_high, self.ultrafast = values[:12], values[12]
                return self._reply(packet)
            return self._reply(packet)
        if cmd == CMD_FAST_ENCODERS:
            if p1 != 2:
                self.fast_config, self.fast_index = p1, p2
            return self._reply(packet, {2: self.fast_config, 3: self.fast_index})
        if cmd == CMD_ULTRAFAST_ENCODER:
            if p1 != 0xFF:
                self.ultrafast_config = {"enabled": p1, "options": p2, "reset_on_index": p3,
                                         "filter": int.from_bytes(body[0:4], "little")}
            c = self.ultrafast_config
            return self._reply(packet, {2: c["enabled"], 3: c["options"], 4: c["reset_on_index"]},
                               c["filter"].to_bytes(4, "little"))
        if cmd == CMD_PIN_FUNCTION:
            if p1 >= PIN_COUNT:
                return self._reply(packet, {2: 1})
            self.pin_functions[p1] = p2
            return self._reply(packet, {2: 0})
        if cmd == CMD_DIGITAL_OUTPUT:
            if p1 >= PIN_COUNT:
                return self._reply(packet, {2: 1})
            self.outputs[p1] = p2
            return self._reply(packet, {2: 0})
        if cmd == CMD_PWM:
            if p1 > 0:
                self.pwm_mask = body[0]
                self.pwm_duties = [int.from_bytes(body[1 + 4 * n:5 + 4 * n], "little") for n in range(PWM_CHANNELS)]
                self.pwm_period = int.from_bytes(body[25:29], "little")
            ext = bytearray(29)
            ext[0] = self.pwm_mask
            for n, duty in enumerate(self.pwm_duties):
                ext[1 + 4 * n:5 + 4 * n] = duty.to_bytes(4, "little")
            ext[25:29] = self.pwm_period.to_bytes(4, "little")
            return self._reply(packet, extended=bytes(ext))
        if cmd == CMD_FAILSAFE:
            if p1 == 1:
                self.failsafe = {"timeout": p2, "peripherals": p3, "io": bytes(body[0:7]),
                                 "poextbus": bytes(body[7:17]), "pwm": bytes(body[17:23])}
            f = self.failsafe
            return self._reply(packet, {3: f["timeout"], 4: f["peripherals"]}, f["io"] + f["poextbus"] + f["pwm"])
        return self._reply(packet)


class FakeNetworkPoKeys:
    """A FakePoKeys answering on a local UDP socket (port 20055 framing, no report ID) and to discovery."""

    def __init__(self, fake: FakePoKeys | None = None, *, host: str = "127.0.0.1", port: int = 0):
        import socket
        import threading
        self.fake = fake or FakePoKeys(hw_id=45)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((host, port))
        self.socket.settimeout(0.05)
        self.address = self.socket.getsockname()
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        import socket
        while self._running:
            try:
                data, peer = self.socket.recvfrom(512)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                return
            if not data:
                summary = bytearray(19)
                summary[1], summary[2] = (self.fake.serial >> 8) & 0xFF, self.fake.serial & 0xFF
                summary[3], summary[4] = 4, 19
                summary[5:9] = bytes(int(part) for part in self.address[0].split("."))
                summary[14:18] = self.fake.serial.to_bytes(4, "little")
                summary[18] = self.fake.hw_id
                self.socket.sendto(bytes(summary), peer)
                continue
            self.fake.write(b"\x00" + data)
            reply = self.fake.read(64, 1)
            if reply:
                self.socket.sendto(reply, peer)

    def close(self):
        self._running = False
        self.socket.close()
        self._thread.join(1.0)


__all__ = ["FAKE_SERIAL", "FakeNetworkPoKeys", "FakePoKeys"]
