"""Hardware configuration for the PoKeys57U cart-pole rig, persisted as JSON.

All physical quantities are SI (m, rad, V, s). The controller and the GUI share
this one schema; the GUI edits it and the controller validates it before use.

Sign conventions match the simulator the policies were trained in:

- x = 0 at the rail centre, positive in the direction a positive command
  voltage drives the cart.
- phi = 0 upright, +/-pi hanging, increasing when the pole tip moves toward +x.

Sensors can come from any PoKeys counter or analog input (``SENSOR_SOURCES``):
fast/ultra-fast encoders configured by this tool, encoders 1-25 as set up in the
PoKeys configuration application, the PoKeys57Industrial analog inputs or the
PoKeys57 analog pins. The command voltage comes from a PWM channel through an
external filter / level shifter (``pwm_linear``), PWM plus a direction pin
(``pwm_sign_magnitude``), a PoKeys57Industrial analog output (``analog_out``),
the signed +-10 V outputs of the original MATLAB "Pendl" interface
(``pendl_analog``: 0x3F, four signed int16 AOUTs, 0 V = 0x0000), or nowhere
(``none``: monitor and map the I/O; every motion is refused).

An optional hoist (``hoist`` section) sets the cable length: one more sensor input and one more output
channel (default channel 2), moved by hand from the GUI. Its output mode (``hoist.output_mode``) is the cart's
(``same``) or its own (PWM, 57Industrial AO, Pendl AOUT), with the calibration of that mode in ``output``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
# fastN / ultrafast: configured by this tool. encoderN: slot N of the device's own encoder setup
# (fast encoders replace encoders 1-3 when enabled). aiN: PoKeys57Industrial analog input N.
# adcN: PoKeys57 analog input pin N (41-47).
ENCODER_SLOT_COUNT = 25
INDUSTRIAL_CHANNELS = 8
SENSOR_SOURCES = (("fast1", "fast2", "fast3", "ultrafast")
                  + tuple(f"encoder{n}" for n in range(1, ENCODER_SLOT_COUNT + 1))
                  + tuple(f"ai{n}" for n in range(1, INDUSTRIAL_CHANNELS + 1))
                  + tuple(f"adc{pin}" for pin in range(41, 48)))
ENCODER_SOURCES = SENSOR_SOURCES      # backwards-compatible name
POLE_ZERO_MODES = ("hanging", "upright")
OUTPUT_MODES = ("pwm_linear", "pwm_sign_magnitude", "analog_out", "pendl_analog", "none")
PENDL_AOUT_COUNT = 4
CONNECTIONS = ("usb", "udp", "tcp")
BACKENDS = ("sim", "pokeys")


def source_kind(source: str) -> str:
    """'encoder' for counters (int32, unwrapped), 'analog' for analog inputs."""
    return "analog" if source.startswith(("ai", "adc")) else "encoder"
# PoKeys57 PWM channel n (1..6) is on pin PWM_PINS[n - 1] (PoKeysLib PWM_PK_pins).
PWM_PINS = (22, 21, 20, 19, 18, 17)
# Fast-encoder configuration 2 on the PoKeys57: encoder n uses these pins.
FAST_ENCODER_PINS = {"fast1": (1, 2), "fast2": (5, 6), "fast3": (15, 16)}
ULTRAFAST_ENCODER_PINS = (8, 12)
PWM_CLOCK_HZ = 25_000_000


def _finite(name, value, *, minimum=None, maximum=None, strict_minimum=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and (value <= minimum if strict_minimum else value < minimum):
        raise ValueError(f"{name} must be {'>' if strict_minimum else '>='} {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return float(value)


def _integer(name, value, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def _choice(name, value, options):
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}")
    return value


def _sign(name, value):
    if value not in (1, -1):
        raise ValueError(f"{name} must be +1 or -1")
    return value


@dataclass(frozen=True)
class DeviceConfig:
    connection: str = "usb"            # usb | udp | tcp (network PoKeys: 57E, 57Industrial)
    address: str | None = None         # IPv4 address of a network PoKeys
    port: int = 20055                  # PoKeys network port
    serial: int | None = None          # None = first device found / do not check
    timeout_ms: int = 20               # per reply; a dead device must not hang the loop
    retries: int = 1                   # resends after a timeout before declaring a fault

    def validate(self):
        _choice("device.connection", self.connection, CONNECTIONS)
        if self.connection != "usb":
            if not isinstance(self.address, str) or not _is_ipv4(self.address):
                raise ValueError("device.address must be an IPv4 address such as 192.168.88.208 for a network PoKeys")
        _integer("device.port", self.port, minimum=1, maximum=65535)
        if self.serial is not None:
            _integer("device.serial", self.serial, minimum=0)
        _integer("device.timeout_ms", self.timeout_ms, minimum=1, maximum=1000)
        _integer("device.retries", self.retries, minimum=0, maximum=5)


def _is_ipv4(text: str) -> bool:
    parts = text.split(".")
    return len(parts) == 4 and all(part.isdigit() and 0 <= int(part) <= 255 for part in parts)


@dataclass(frozen=True)
class EncoderConfig:
    cart_source: str = "fast2"
    cart_meters_per_count: float = 4.39453e-05
    cart_sign: int = 1
    pole_source: str = "fast1"
    pole_counts_per_rev: int = 16384
    pole_sign: int = 1
    pole_zero: str = "hanging"         # angle read when the encoders were zeroed
    fast_encoder_4x: bool = True
    configure_pins_as_inputs: bool = True

    def validate(self):
        _choice("encoders.cart_source", self.cart_source, SENSOR_SOURCES)
        _choice("encoders.pole_source", self.pole_source, SENSOR_SOURCES)
        if self.cart_source == self.pole_source:
            raise ValueError("Cart and pole must use different inputs")
        slots = {source: _slot(source) for source in (self.cart_source, self.pole_source)}
        if slots[self.cart_source] is not None and slots[self.cart_source] == slots[self.pole_source]:
            raise ValueError(f"{self.cart_source} and {self.pole_source} are the same PoKeys counter")
        _finite("encoders.cart_meters_per_count", self.cart_meters_per_count, minimum=0, strict_minimum=True)
        _integer("encoders.pole_counts_per_rev", self.pole_counts_per_rev, minimum=4)
        _sign("encoders.cart_sign", self.cart_sign)
        _sign("encoders.pole_sign", self.pole_sign)
        _choice("encoders.pole_zero", self.pole_zero, POLE_ZERO_MODES)


def _slot(source: str) -> int | None:
    """0-based counter slot of an encoder source (fastN = encoderN), None for other sources."""
    if source.startswith("fast"):
        return int(source[4:]) - 1
    if source.startswith("encoder"):
        return int(source[7:]) - 1
    return None


@dataclass(frozen=True)
class OutputConfig:
    mode: str = "pwm_linear"
    pwm_channel: int = 1               # 1..6 -> pins 22, 21, 20, 19, 18, 17
    pwm_frequency_hz: float = 20000.0
    # pwm_linear: amplifier command voltage at duty 0 and duty 1 (two-point calibration).
    volts_at_duty_0: float = -10.0
    volts_at_duty_1: float = 10.0
    # pwm_sign_magnitude: |V| = duty * magnitude_full_scale_volts; direction on a digital pin.
    magnitude_full_scale_volts: float = 10.0
    direction_pin: int | None = None
    direction_pin_high_for_negative: bool = True
    # Optional amplifier enable line (digital output pin, 1-based PoKeys pin number).
    enable_pin: int | None = None
    enable_active_high: bool = True
    invert: bool = False               # flip the command sign at the output stage
    amplifier_voltage_limit: float = 10.0  # the command range the amplifier accepts
    # analog_out (PoKeys57Industrial): channel 1..8, raw value range and two-point calibration.
    analog_channel: int = 1
    analog_max_counts: int = 4095
    volts_at_analog_0: float = -10.0
    volts_at_analog_max: float = 10.0
    # Optional amplifier enable on a PoKeys57Industrial digital output (1..8).
    industrial_enable_output: int | None = None
    # pendl_analog: AOUT analog_channel (1..4), fixed +-10 V signed int16 scale; this is the MATLAB
    # "maximum power" saturation limit in percent of 10 V (a clamp, not a gain).
    pendl_max_power_pct: float = 100.0

    @property
    def pwm_pin(self) -> int:
        return PWM_PINS[self.pwm_channel - 1]

    @property
    def pwm_period_counts(self) -> int:
        return int(round(PWM_CLOCK_HZ / self.pwm_frequency_hz))

    def _endpoints(self) -> tuple[float, float]:
        if self.mode == "analog_out":
            return self.volts_at_analog_0, self.volts_at_analog_max
        return self.volts_at_duty_0, self.volts_at_duty_1

    def duty_for_volts(self, volts: float) -> tuple[float, bool]:
        """Return (fraction of full scale in [0, 1], direction_negative) for a command voltage.

        Not used by pendl_analog, whose signed encoding is pokeys.pendl_voltage_to_counts.
        """
        volts = -volts if self.invert else volts
        if self.mode in ("pwm_linear", "analog_out"):
            low, high = self._endpoints()
            duty = (volts - low) / (high - low)
            return min(1.0, max(0.0, duty)), False
        if self.mode in ("none", "pendl_analog"):
            return 0.0, False
        duty = abs(volts) / self.magnitude_full_scale_volts
        return min(1.0, max(0.0, duty)), volts < 0

    def volts_for_duty(self, duty: float, negative: bool = False) -> float:
        if self.mode in ("pwm_linear", "analog_out"):
            low, high = self._endpoints()
            volts = low + duty * (high - low)
        elif self.mode in ("none", "pendl_analog"):
            volts = 0.0
        else:
            volts = (-1.0 if negative else 1.0) * duty * self.magnitude_full_scale_volts
        return -volts if self.invert else volts

    @property
    def uses_pwm(self) -> bool:
        return self.mode in ("pwm_linear", "pwm_sign_magnitude")

    @property
    def zero_duty(self) -> float:
        return self.duty_for_volts(0.0)[0]

    def validate(self):
        _choice("output.mode", self.mode, OUTPUT_MODES)
        _integer("output.pwm_channel", self.pwm_channel, minimum=1, maximum=6)
        _finite("output.pwm_frequency_hz", self.pwm_frequency_hz, minimum=400.0, maximum=1_000_000.0)
        _finite("output.volts_at_duty_0", self.volts_at_duty_0)
        _finite("output.volts_at_duty_1", self.volts_at_duty_1)
        _finite("output.magnitude_full_scale_volts", self.magnitude_full_scale_volts,
                minimum=0, strict_minimum=True)
        _finite("output.amplifier_voltage_limit", self.amplifier_voltage_limit,
                minimum=0, strict_minimum=True)
        _integer("output.analog_channel", self.analog_channel, minimum=1, maximum=INDUSTRIAL_CHANNELS)
        _integer("output.analog_max_counts", self.analog_max_counts, minimum=1, maximum=65535)
        _finite("output.volts_at_analog_0", self.volts_at_analog_0)
        _finite("output.volts_at_analog_max", self.volts_at_analog_max)
        if self.industrial_enable_output is not None:
            _integer("output.industrial_enable_output", self.industrial_enable_output, minimum=1,
                     maximum=INDUSTRIAL_CHANNELS)
        _finite("output.pendl_max_power_pct", self.pendl_max_power_pct, minimum=0.0, maximum=100.0)
        if self.mode == "pendl_analog":
            if self.analog_channel > PENDL_AOUT_COUNT:
                raise ValueError("pendl_analog has AOUT channels 1..4 (output.analog_channel)")
            if self.industrial_enable_output is not None:
                raise ValueError("output.industrial_enable_output uses the 57Industrial layout of command 0x3F and "
                                 "cannot be combined with pendl_analog")
        if self.mode in ("pwm_linear", "analog_out"):
            low, high = sorted(self._endpoints())
            names = "volts_at_analog_0/max" if self.mode == "analog_out" else "volts_at_duty_0/1"
            if high - low < 1e-6:
                raise ValueError(f"output.{names} must differ")
            if not low < 0.0 < high:
                raise ValueError(f"{self.mode} calibration ({names}) must contain 0 V strictly inside its range")
        elif self.mode == "pwm_sign_magnitude":
            if self.direction_pin is None:
                raise ValueError("pwm_sign_magnitude needs output.direction_pin")
        reserved = {self.pwm_pin} if self.uses_pwm else set()
        for name in ("direction_pin", "enable_pin"):
            pin = getattr(self, name)
            if pin is not None:
                _integer(f"output.{name}", pin, minimum=1, maximum=55)
                if pin in reserved:
                    raise ValueError(f"output.{name} {pin} is already used by the PWM output or another line")
                reserved.add(pin)


HOIST_OUTPUT_MODES = ("pwm_linear", "analog_out", "pendl_analog", "none")
HOIST_MODE_CHOICES = ("same",) + HOIST_OUTPUT_MODES      # same = output.mode of the cart


@dataclass(frozen=True)
class HoistConfig:
    """The hoist that sets the cable (pendulum) length: a second sensor and a second output channel.

    The cable output is ``output_mode`` (``same``: the cart's ``output.mode``) on its own channel
    ``output_channel`` (PWM channel, 57Industrial AO or Pendl AOUT), with its own sign; the volt calibration of
    that mode is the one in ``output`` (volts_at_duty_0/1, volts_at_analog_0/max, pendl_max_power_pct). The length is
    ``ref_length_m + sign * meters_per_count * (counts - ref_counts)`` from the raw device counts of ``source``
    (an encoder or an analog input); 'Set cable length' in the GUI stores the reference pair. Manual moves only,
    within [min_length_m, max_length_m] and at most ``manual_max_voltage``."""

    enabled: bool = False
    source: str = "encoder3"
    meters_per_count: float = 1e-5
    sign: int = 1
    ref_counts: int = 0                # raw device counts at the reference length
    ref_length_m: float = 0.5
    output_mode: str = "same"          # same (= output.mode) | pwm_linear | analog_out | pendl_analog | none
    output_channel: int = 2
    invert: bool = False               # flip the cable command sign (if +V shortens the cable instead of lengthening)
    manual_max_voltage: float = 3.0
    min_length_m: float = 0.1
    max_length_m: float = 2.0

    def length(self, counts: float) -> float:
        return self.ref_length_m + self.sign * self.meters_per_count * (counts - self.ref_counts)

    def validate(self):
        _choice("hoist.source", self.source, SENSOR_SOURCES)
        _finite("hoist.meters_per_count", self.meters_per_count, minimum=0, strict_minimum=True)
        _sign("hoist.sign", self.sign)
        _integer("hoist.ref_counts", self.ref_counts)
        _finite("hoist.ref_length_m", self.ref_length_m)
        _choice("hoist.output_mode", self.output_mode, HOIST_MODE_CHOICES)
        _integer("hoist.output_channel", self.output_channel, minimum=1, maximum=INDUSTRIAL_CHANNELS)
        _finite("hoist.manual_max_voltage", self.manual_max_voltage, minimum=0, strict_minimum=True)
        _finite("hoist.min_length_m", self.min_length_m)
        _finite("hoist.max_length_m", self.max_length_m)
        if self.max_length_m <= self.min_length_m:
            raise ValueError("hoist.max_length_m must exceed hoist.min_length_m")


@dataclass(frozen=True)
class FailsafeConfig:
    enabled: bool = True
    timeout_s: float = 0.2             # PoKeys resolution is 0.1 s; 0.1 .. 25.5 s
    # The failsafe drives the PWM to the 0 V duty (rounded to whole percent) and the
    # enable pin to its inactive level. Verify on the bench by unplugging USB.

    def validate(self):
        _finite("failsafe.timeout_s", self.timeout_s, minimum=0.1, maximum=25.5)


@dataclass(frozen=True)
class SafetyConfig:
    soft_x_limit: float = 0.42         # |x| beyond this: fault, output 0 V
    max_voltage: float = 10.0          # operator cap on |V| (also clipped by policy/amplifier limits)
    manual_max_voltage: float = 3.0    # cap for manual voltage and test moves
    max_manual_duration_s: float = 5.0
    max_consecutive_overruns: int = 5  # ticks later than 50 % of a period in a row -> fault
    max_io_failures: int = 3           # consecutive failed device reads/writes -> fault
    heartbeat_timeout_s: float = 1.0   # no GUI heartbeat while moving -> stop, 0 V
    ramp_down_s: float = 0.0           # 0 = immediate 0 V on stop
    start_requires_rest: bool = True   # policy start needs a hanging, still pole
    rest_sway_deg: float = 5.0
    rest_speed: float = 0.05           # m/s and rad/s, finite differences over 0.1 s

    def validate(self):
        _finite("safety.soft_x_limit", self.soft_x_limit, minimum=0, strict_minimum=True)
        _finite("safety.max_voltage", self.max_voltage, minimum=0, strict_minimum=True)
        _finite("safety.manual_max_voltage", self.manual_max_voltage, minimum=0, strict_minimum=True)
        _finite("safety.max_manual_duration_s", self.max_manual_duration_s, minimum=0, strict_minimum=True)
        _integer("safety.max_consecutive_overruns", self.max_consecutive_overruns, minimum=1)
        _integer("safety.max_io_failures", self.max_io_failures, minimum=1)
        _finite("safety.heartbeat_timeout_s", self.heartbeat_timeout_s, minimum=0.1)
        _finite("safety.ramp_down_s", self.ramp_down_s, minimum=0.0, maximum=5.0)
        _finite("safety.rest_sway_deg", self.rest_sway_deg, minimum=0, strict_minimum=True)
        _finite("safety.rest_speed", self.rest_speed, minimum=0, strict_minimum=True)


@dataclass(frozen=True)
class LoopConfig:
    control_dt: float = 0.01
    busy_wait_s: float = 0.0015        # spin this long before each deadline
    high_priority: bool = True
    telemetry_decimation: int = 1      # send every n-th tick to the GUI
    record_max_seconds: float = 900.0

    def validate(self):
        _finite("loop.control_dt", self.control_dt, minimum=0.001, maximum=0.1)
        _finite("loop.busy_wait_s", self.busy_wait_s, minimum=0.0, maximum=0.005)
        _integer("loop.telemetry_decimation", self.telemetry_decimation, minimum=1, maximum=100)
        _finite("loop.record_max_seconds", self.record_max_seconds, minimum=1.0, maximum=7200.0)


@dataclass(frozen=True)
class SimulationConfig:
    plant_model: str = "configs/ps600_plant_model.json"
    friction_scale: float = 0.5        # policies trained on ~0.44-0.55 of the fitted friction
    initial_x: float = 0.0
    seed: int = 0

    def validate(self):
        if not isinstance(self.plant_model, str) or not self.plant_model:
            raise ValueError("simulation.plant_model must be a path")
        _finite("simulation.friction_scale", self.friction_scale, minimum=0.0, maximum=2.0)
        _finite("simulation.initial_x", self.initial_x)
        _integer("simulation.seed", self.seed, minimum=0)


@dataclass(frozen=True)
class NetworkConfig:
    host: str = "127.0.0.1"
    command_port: int = 47810          # controller listens here; telemetry goes back to the sender

    def validate(self):
        if self.host not in ("127.0.0.1", "localhost"):
            raise ValueError("network.host must be local (127.0.0.1)")
        _integer("network.command_port", self.command_port, minimum=1024, maximum=65535)


@dataclass(frozen=True)
class HardwareConfig:
    backend: str = "sim"
    device: DeviceConfig = field(default_factory=DeviceConfig)
    encoders: EncoderConfig = field(default_factory=EncoderConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    hoist: HoistConfig = field(default_factory=HoistConfig)
    failsafe: FailsafeConfig = field(default_factory=FailsafeConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    record_dir: str = "hardware_runs"
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> "HardwareConfig":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported hardware config schema {self.schema_version}")
        _choice("backend", self.backend, BACKENDS)
        for section in (self.device, self.encoders, self.output, self.hoist, self.failsafe,
                        self.safety, self.loop, self.simulation, self.network):
            section.validate()
        if self.hoist.enabled:
            self._validate_hoist()
        if self.output.mode == "pendl_analog" or (self.hoist.enabled and self.hoist_mode == "pendl_analog"):
            for source in (self.encoders.cart_source, self.encoders.pole_source):
                if source.startswith("ai"):
                    raise ValueError(f"{source} is read through the 57Industrial layout of command 0x3F, which would "
                                     "overwrite the pendl_analog outputs; use encoder inputs with pendl_analog")
        pins = set()
        if self.backend == "pokeys":
            for source in (self.encoders.cart_source, self.encoders.pole_source):
                if source in FAST_ENCODER_PINS:
                    pins.update(FAST_ENCODER_PINS[source])
                elif source == "ultrafast":
                    pins.update(ULTRAFAST_ENCODER_PINS)
            pwm_pin = self.output.pwm_pin if self.output.uses_pwm else None
            for name, pin in (("output PWM", pwm_pin), ("direction", self.output.direction_pin),
                              ("enable", self.output.enable_pin)):
                if pin is not None and pin in pins:
                    raise ValueError(f"The {name} pin {pin} collides with an encoder input pin")
        if not isinstance(self.record_dir, str) or not self.record_dir:
            raise ValueError("record_dir must be a folder path")
        return self

    @property
    def hoist_mode(self) -> str:
        """The output mode of the cable: ``hoist.output_mode``, or the cart's ``output.mode`` for ``same``."""
        mode = self.hoist.output_mode
        return self.output.mode if mode == "same" else mode

    def hoist_output(self) -> OutputConfig:
        """The cable's output stage: its mode on its channel, with the cable's sign (calibration of ``output``)."""
        ch = self.hoist.output_channel
        return replace(self.output, mode=self.hoist_mode, invert=self.hoist.invert, analog_channel=ch,
                       pwm_channel=ch if 1 <= ch <= len(PWM_PINS) else self.output.pwm_channel)

    def _validate_hoist(self) -> None:
        hoist, out, enc = self.hoist, self.output, self.encoders
        mode = self.hoist_mode
        if hoist.source in (enc.cart_source, enc.pole_source):
            raise ValueError(f"hoist.source {hoist.source} is already the cart or pole input")
        slot = _slot(hoist.source)
        if slot is not None and slot in (_slot(enc.cart_source), _slot(enc.pole_source)):
            raise ValueError(f"hoist.source {hoist.source} is the same PoKeys counter as the cart or pole input")
        if mode not in HOIST_OUTPUT_MODES:
            raise ValueError(f"The cable output is not available with output.mode {mode}: set hoist.output_mode to "
                             f"one of {', '.join(HOIST_OUTPUT_MODES)}")
        ch = hoist.output_channel
        limits = {"pwm_linear": len(PWM_PINS), "analog_out": INDUSTRIAL_CHANNELS, "pendl_analog": PENDL_AOUT_COUNT}
        if mode in limits and ch > limits[mode]:
            raise ValueError(f"hoist.output_channel must be 1..{limits[mode]} with the cable output {mode}")
        same_channel = ((mode == "pwm_linear" and out.uses_pwm and ch == out.pwm_channel)
                        or (mode in ("analog_out", "pendl_analog") and out.mode == mode and ch == out.analog_channel))
        if same_channel:
            raise ValueError(f"hoist.output_channel {ch} is the cart's output channel")
        if {mode, out.mode} == {"pendl_analog", "analog_out"}:
            raise ValueError("pendl_analog and analog_out both use command 0x3F with different layouts; the cart and "
                             "the cable cannot mix them")
        if mode == "pendl_analog" and out.industrial_enable_output is not None:
            raise ValueError("output.industrial_enable_output uses the 57Industrial layout of command 0x3F and "
                             "cannot be combined with a pendl_analog cable output")
        if "pendl_analog" in (mode, out.mode) and hoist.source.startswith("ai"):
            raise ValueError("A pendl_analog rig cannot read the cable from an aiN input (use an encoder input)")
        if mode in ("pwm_linear", "analog_out"):
            low, high = sorted(self.hoist_output()._endpoints())
            names = "volts_at_analog_0/max" if mode == "analog_out" else "volts_at_duty_0/1"
            if high - low < 1e-6 or not low < 0.0 < high:
                raise ValueError(f"The cable output {mode} uses output.{names}: they must differ and contain 0 V")
        if self.backend == "pokeys" and mode == "pwm_linear":
            pin = PWM_PINS[ch - 1]
            used = {out.direction_pin, out.enable_pin}
            for source in (enc.cart_source, enc.pole_source, hoist.source):
                used.update(FAST_ENCODER_PINS.get(source, ()))
                if source == "ultrafast":
                    used.update(ULTRAFAST_ENCODER_PINS)
            if pin in used:
                raise ValueError(f"The cable PWM pin {pin} collides with an encoder, direction or enable pin")

    @property
    def voltage_cap(self) -> float:
        """The tightest operator/amplifier limit on |V| for policy runs."""
        return min(self.safety.max_voltage, self.output.amplifier_voltage_limit)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "HardwareConfig":
        if not isinstance(values, dict):
            raise ValueError("Hardware config must be a JSON object")
        sections = {f.name: f.type for f in fields(cls)}
        known = {
            "device": DeviceConfig, "encoders": EncoderConfig, "output": OutputConfig, "hoist": HoistConfig,
            "failsafe": FailsafeConfig, "safety": SafetyConfig, "loop": LoopConfig,
            "simulation": SimulationConfig, "network": NetworkConfig,
        }
        unknown = set(values) - set(sections)
        if unknown:
            raise ValueError(f"Unknown hardware config keys: {', '.join(sorted(unknown))}")
        kwargs: dict[str, Any] = {}
        for name, value in values.items():
            if name in known:
                if not isinstance(value, dict):
                    raise ValueError(f"{name} must be an object")
                section = known[name]
                allowed = {f.name for f in fields(section)}
                extra = set(value) - allowed
                if extra:
                    raise ValueError(f"Unknown {name} keys: {', '.join(sorted(extra))}")
                kwargs[name] = section(**value)
            else:
                kwargs[name] = value
        return cls(**kwargs).validate()

    def with_section(self, name: str, **changes) -> "HardwareConfig":
        return replace(self, **{name: replace(getattr(self, name), **changes)})


def load_hardware_config(path: str | Path) -> HardwareConfig:
    text = Path(path).read_text(encoding="utf-8")
    return HardwareConfig.from_dict(json.loads(text, parse_constant=_reject_constant))


def save_hardware_config(config: HardwareConfig, path: str | Path) -> Path:
    from cartpole_rl.research.atomic_io import write_json_atomic
    config.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, config.to_dict())
    return path


def _reject_constant(value):
    raise ValueError(f"Non-finite number {value} is not allowed in the hardware config")


__all__ = [
    "BACKENDS", "CONNECTIONS", "DeviceConfig", "ENCODER_SLOT_COUNT", "ENCODER_SOURCES", "INDUSTRIAL_CHANNELS",
    "SENSOR_SOURCES", "source_kind", "EncoderConfig", "FAST_ENCODER_PINS", "FailsafeConfig",
    "HOIST_OUTPUT_MODES", "HardwareConfig", "HoistConfig", "LoopConfig", "NetworkConfig", "OUTPUT_MODES", "OutputConfig", "POLE_ZERO_MODES",
    "PWM_CLOCK_HZ", "PWM_PINS", "SafetyConfig", "SimulationConfig", "ULTRAFAST_ENCODER_PINS",
    "load_hardware_config", "save_hardware_config",
]
