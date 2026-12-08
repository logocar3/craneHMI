"""I/O backends for the control process: the real PoKeys57U rig and a simulated rig.

Both expose the same SI-unit interface, so the controller cannot tell them apart:

- ``read()`` returns the current measurement: cart position x [m] and pole
  angle phi [rad, wrapped to [-pi, pi)] in the simulator's sign conventions
  (x = 0 at the rail centre, + in the direction +V drives the cart; phi = 0
  upright, +/-pi hanging, increasing as the tip moves toward +x).
- ``write_voltage(V)`` sends the amplifier command and returns the voltage
  actually realised (after clamping and PWM quantization).

Tick order is the TorchRL environment's: read m_k, compute a_k, write a_k.
``SimulatedBackend.write_voltage`` therefore advances the plant by one
control period, so the next ``read`` is m_{k+1}; the plant's input delay lives
inside the simulator, exactly as in training. No backend imports torch.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any

from .config import HardwareConfig, source_kind
from .pokeys import (
    ENCODER_SLOTS, FAILSAFE_DIGITAL_IO, FAILSAFE_PWM, INDUSTRIAL_CHANNELS, PIN_DIGITAL_INPUT, PIN_DIGITAL_OUTPUT,
    PENDL_AOUT_COUNT, ULTRAFAST_INDEX, PoKeysDevice, PoKeysError, pack_output_states, pendl_counts_to_volts,
    pendl_voltage_to_counts,
)

LOGGER = logging.getLogger(__name__)
TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Wrap radians to [-pi, pi)."""
    return (angle + math.pi) % TWO_PI - math.pi


@dataclass(frozen=True)
class Measurement:
    """One sensor sample in SI units; ``raw`` holds (cart, pole) encoder counts when available. ``hoist`` is the
    cable length [m] and ``hoist_raw`` its raw device counts (None without a configured hoist)."""

    x: float
    phi: float
    t: float
    raw: tuple[int, int] | None = None
    hoist: float | None = None
    hoist_raw: int | None = None


class Backend:
    """Common interface; see the module docstring for the conventions."""

    name = "backend"
    simulated = False

    def open(self) -> None:
        """Prepare the I/O with the output at 0 V and the amplifier disabled."""
        raise NotImplementedError

    def close(self) -> None:
        """Drive 0 V, disable the amplifier and release the I/O (idempotent)."""
        raise NotImplementedError

    def read(self) -> Measurement:
        """Return the current measurement."""
        raise NotImplementedError

    def write_voltage(self, volts: float) -> float:
        """Command ``volts``; return the realised command voltage."""
        raise NotImplementedError

    def write_hoist_voltage(self, volts: float) -> float:
        """Command the cable (hoist) output; return the realised voltage. Only 0 V without a hoist."""
        if abs(float(volts)) > 1e-9:
            raise ValueError("No cable output is configured (hoist.enabled is false)")
        return 0.0

    def set_hoist_reference(self, hoist) -> None:
        """Use the cable-length reference of ``hoist`` (a HoistConfig) from now on."""
        from dataclasses import replace as _replace
        self.config = _replace(self.config, hoist=hoist)

    @property
    def hoist_enabled(self) -> bool:
        hoist = getattr(getattr(self, "config", None), "hoist", None)
        return bool(hoist is not None and hoist.enabled)

    def set_enabled(self, enabled: bool) -> None:
        """Switch the amplifier enable line (no-op without one)."""

    def zero_encoders(self) -> None:
        """Make the current pose x = 0 and phi = the configured zero reference."""

    def info(self) -> dict[str, Any]:
        """JSON-ready description for status and recordings."""
        return {"backend": self.name}

    def latency(self, samples: int) -> dict[str, Any]:
        """Time ``samples`` read + 0 V write cycles; returns millisecond statistics."""
        reads, writes = [], []
        for _ in range(samples):
            start = time.perf_counter()
            self.read()
            middle = time.perf_counter()
            self.write_voltage(0.0)
            end = time.perf_counter()
            reads.append((middle - start) * 1000.0)
            writes.append((end - middle) * 1000.0)
        return {"samples": samples, **_stats("read", reads), **_stats("write", writes),
                **_stats("cycle", [a + b for a, b in zip(reads, writes)])}


def _stats(prefix: str, values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    p99 = ordered[min(len(ordered) - 1, max(0, math.ceil(0.99 * len(ordered)) - 1))]
    return {f"{prefix}_mean_ms": sum(values) / len(values), f"{prefix}_p99_ms": p99,
            f"{prefix}_max_ms": ordered[-1], f"{prefix}_min_ms": ordered[0]}


class SimulatedBackend(Backend):
    """The torch-free scalar PS600 plant model standing in for the rig."""

    name = "sim"
    simulated = True

    def __init__(self, config: HardwareConfig, *, project_root: Path | None = None):
        self.config = config
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.sim = None
        self.plant_name = ""
        self._volts = 0.0
        self._time = 0.0
        self._pending_push = 0.0
        self.hoist_length = float(config.hoist.ref_length_m)
        self._hoist_volts = 0.0

    SIM_HOIST_SPEED_PER_VOLT = 0.02     # m/s per volt of the simulated cable drive

    def write_hoist_voltage(self, volts: float) -> float:
        if not self.hoist_enabled:
            return super().write_hoist_voltage(volts)
        volts = float(volts)
        if not math.isfinite(volts):
            raise ValueError("Command voltage must be finite")
        limit = self.config.output.amplifier_voltage_limit
        self._hoist_volts = max(-limit, min(limit, volts))
        return self._hoist_volts

    def set_hoist_reference(self, hoist) -> None:
        old = self._hoist_fields()
        super().set_hoist_reference(hoist)
        if old:                                     # the simulated cable is as long as the reference says now
            self.hoist_length = hoist.length(old["hoist_raw"])

    def _advance_hoist(self, dt: float) -> None:
        """Move the simulated cable by the commanded speed (called once per control period)."""
        if self.hoist_enabled and self._hoist_volts:
            self.hoist_length += self.SIM_HOIST_SPEED_PER_VOLT * self._hoist_volts * dt

    def _hoist_fields(self) -> dict[str, Any]:
        """``hoist`` / ``hoist_raw`` of a simulated measurement (the raw counts the length corresponds to)."""
        if not self.hoist_enabled:
            return {}
        h = self.config.hoist
        raw = h.ref_counts + int(round((self.hoist_length - h.ref_length_m) / (h.sign * h.meters_per_count)))
        return {"hoist": h.length(raw), "hoist_raw": raw}

    def _plant_path(self) -> Path:
        path = Path(self.config.simulation.plant_model).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def open(self) -> None:
        from cartpole_rl.simulators.model_file import load_plant_model
        from cartpole_rl.simulators.registry import make_scalar, scale_friction

        path = self._plant_path()
        model = load_plant_model(path)
        plant = scale_friction(model.config, self.config.simulation.friction_scale)
        self.sim = make_scalar(plant)
        if abs(self.sim.config.control_dt - self.config.loop.control_dt) > 1e-12:
            raise ValueError(f"The plant model {path.name} runs at control_dt {self.sim.config.control_dt} s but the "
                             f"loop is configured for {self.config.loop.control_dt} s")
        self.plant_name = path.name
        self.reset(self.config.simulation.initial_x)

    def reset(self, x: float = 0.0, *, phi: float = math.pi) -> None:
        """Restart the plant hanging at rest at cart position x."""
        if self.sim is None:
            raise RuntimeError("Open the simulated backend first")
        self.sim.reset(seed=self.config.simulation.seed, initial_state=[float(x), 0.0, float(phi), 0.0])
        self._volts = 0.0
        self._time = 0.0

    def push(self, cart_velocity: float = 0.0, pole_rate: float = 0.0) -> None:
        """Disturb the plant: add velocities to the true state (an impulse)."""
        if self.sim is None:
            raise RuntimeError("Open the simulated backend first")
        self.sim._state[1] += float(cart_velocity)
        self.sim._state[3] += float(pole_rate)

    def close(self) -> None:
        self._volts = 0.0
        self._hoist_volts = 0.0

    def read(self) -> Measurement:
        if self.sim is None:
            raise RuntimeError("The simulated backend is not open")
        x, phi = self.sim.measure()
        return Measurement(float(x), wrap_angle(float(phi)), self._time, **self._hoist_fields())

    def write_voltage(self, volts: float) -> float:
        if self.sim is None:
            raise RuntimeError("The simulated backend is not open")
        volts = float(volts)
        if not math.isfinite(volts):
            raise ValueError("Command voltage must be finite")
        limit = min(self.config.output.amplifier_voltage_limit, self.sim.config.input_voltage_limit)
        volts = max(-limit, min(limit, volts))
        self.sim.step_voltage(volts)
        self._volts = volts
        self._time += self.sim.config.control_dt
        self._advance_hoist(self.sim.config.control_dt)
        return volts

    @property
    def rail_hit(self) -> bool:
        """True after the simulated cart touched an end stop."""
        return bool(self.sim is not None and self.sim.rail_hit)

    @property
    def state(self) -> list[float]:
        """True plant state [x, x_dot, phi, phi_dot] (simulation only)."""
        return [float(v) for v in self.sim._state] if self.sim is not None else []

    def zero_encoders(self) -> None:
        LOGGER.info("Simulated rig: encoders are ideal, zeroing is a no-op")

    def io_snapshot(self) -> dict[str, Any]:
        """Simulated counters for the live I/O view: the configured sources show the plant's motion."""
        enc = self.config.encoders
        encoders = [0] * 26
        if self.sim is not None:
            x, phi = self.sim.measure()
            counts = {enc.cart_source: int(round(enc.cart_sign * x / enc.cart_meters_per_count)),
                      enc.pole_source: int(round(enc.pole_sign * wrap_angle(float(phi) - (math.pi if enc.pole_zero == "hanging" else 0.0))
                                                 * enc.pole_counts_per_rev / TWO_PI))}
            hoist = self._hoist_fields()
            if hoist:
                counts[self.config.hoist.source] = hoist["hoist_raw"]
            for source, value in counts.items():
                if source == "ultrafast":
                    encoders[25] = value
                elif source.startswith(("fast", "encoder")):
                    encoders[int(source.lstrip("fastencoder")) - 1] = value
        sources = [enc.cart_source, enc.pole_source] + ([self.config.hoist.source] if self.hoist_enabled else [])
        return {"device": {"hw_name": "simulation"}, "sources": sources,
                "encoders": encoders, "adc": [0] * 7}

    def info(self) -> dict[str, Any]:
        details: dict[str, Any] = {"backend": self.name, "simulated": True, "plant": self.plant_name,
                                   "friction_scale": self.config.simulation.friction_scale}
        if self.sim is not None:
            details.update(input_delay_samples=self.sim.input_delay_samples,
                           position_limit=self.sim.config.position_limit,
                           voltage_limit=self.sim.config.input_voltage_limit)
        if self.hoist_enabled:
            details["hoist"] = {"source": self.config.hoist.source, "length_m": self.hoist_length,
                                "speed_per_volt": self.SIM_HOIST_SPEED_PER_VOLT}
        return details


class PoKeysBackend(Backend):
    """The PS600 rig through a PoKeys (57U over USB, 57E / 57Industrial over Ethernet).

    Sensors: any counter (fast / ultra-fast encoders configured here, or encoders
    1-25 as set up in the PoKeys configuration application) or analog input
    (PoKeys57Industrial AI1-8, PoKeys57 pins 41-47). Output: PWM (+ direction pin),
    a PoKeys57Industrial analog output, or none (monitoring and mapping only).
    """

    name = "pokeys"

    def __init__(self, config: HardwareConfig, *, device: PoKeysDevice | None = None):
        self.config = config
        self.device = device
        self._owns_device = device is None
        enc = config.encoders
        self._hoist = config.hoist if config.hoist.enabled else None
        self._hoist_out = config.hoist_output() if self._hoist is not None else None
        self._sources = (enc.cart_source, enc.pole_source) + ((self._hoist.source,) if self._hoist else ())
        self._kinds = tuple(source_kind(source) for source in self._sources)
        slots = [_counter_index(source) for source in self._sources]
        self._full_encoders = any(slot is not None and slot >= ENCODER_SLOTS for slot in slots)
        self._ultrafast = any(source == "ultrafast" for source in self._sources)
        self._offset = [0] * len(self._sources)     # software zero (cart, pole) in raw units; the hoist keeps 0
        self._last_raw: list[int] | None = None
        self._unwrapped = [0] * len(self._sources)
        self._direction_negative: bool | None = None
        self._enabled = False
        self._opened = False
        self.industrial = False
        self._ind_ao = [0] * INDUSTRIAL_CHANNELS
        self._ind_do = 0
        self._ind_enable = 0
        self._last_industrial: dict | None = None
        # pendl_analog: the single owner of the four signed AOUT commands (unused channels held at 0).
        self.pendl = "pendl_analog" in (config.output.mode, self._hoist_out.mode if self._hoist_out else None)
        self._pendl_counts = [0] * PENDL_AOUT_COUNT
        self._pendl_last: dict | None = None
        self.device_info: dict[str, Any] = {}
        self.notes: list[str] = []

    # -- setup -----------------------------------------------------------------------
    def _connect(self) -> PoKeysDevice:
        dev = self.config.device
        if dev.connection == "usb":
            return PoKeysDevice.open(dev.serial, timeout_ms=dev.timeout_ms, retries=dev.retries)
        return PoKeysDevice.open_network(dev.address, serial=dev.serial, protocol=dev.connection, port=dev.port,
                                         timeout_ms=dev.timeout_ms, retries=dev.retries)

    def open(self) -> None:
        cfg = self.config
        if self.device is None:
            self.device = self._connect()
        device = self.device
        self.device_info = device.device_info()
        self.industrial = bool(self.device_info.get("is_industrial"))
        out, enc = cfg.output, cfg.encoders
        needs_industrial = [what for what, used in (
            ("analog input sources (aiN)", any(source.startswith("ai") for source in self._sources)),
            ("output.mode analog_out", out.mode == "analog_out"),
            ("the cable output analog_out", self._hoist_out is not None and self._hoist_out.mode == "analog_out"),
            ("output.industrial_enable_output", out.industrial_enable_output is not None)) if used]
        if needs_industrial and not self.industrial:
            raise PoKeysError(f"{', '.join(needs_industrial)} need a PoKeys57Industrial (hardware type 45); this "
                              f"device is {self.device_info.get('hw_name')}")
        # Sensors.
        fast = [source for source in self._sources if source.startswith("fast")]
        if enc.configure_pins_as_inputs:
            from .config import FAST_ENCODER_PINS, ULTRAFAST_ENCODER_PINS
            for source in self._sources:
                pins = FAST_ENCODER_PINS.get(source) or (ULTRAFAST_ENCODER_PINS if source == "ultrafast" else ())
                for pin in pins:
                    device.set_pin_function(pin, PIN_DIGITAL_INPUT)
        if fast:
            device.configure_fast_encoders(enable=True, four_x=enc.fast_encoder_4x)
        if self._ultrafast:
            device.configure_ultrafast_encoder(enable=True, four_x=True)
        if any(source.startswith("encoder") for source in self._sources):
            self.notes.append("encoderN sources use the encoder setup stored on the PoKeys (PoKeys configuration "
                              "application); this tool does not change it")
        # Outputs: everything at 0 V / disabled first.
        for pin in (out.direction_pin, out.enable_pin):
            if pin is not None:
                device.set_pin_function(pin, PIN_DIGITAL_OUTPUT)
        if out.enable_pin is not None:
            device.set_digital_output(out.enable_pin, not out.enable_active_high)
        zero = {stage.pwm_channel: self._duty_counts(stage.zero_duty) for stage in self._stages() if stage.uses_pwm}
        if zero:
            device.configure_pwm(out.pwm_period_counts, set(zero), zero)
            if out.mode == "pwm_sign_magnitude":
                self._write_direction(False)
        if self.pendl:
            # Zero vector first: verifies the device answers 0x3F and holds all four AOUTs at 0 V.
            self._pendl_send([0] * PENDL_AOUT_COUNT)
        elif self.industrial:
            for stage in self._stages():
                if stage.mode == "analog_out":
                    self._ind_ao[stage.analog_channel - 1] = self._analog_counts(stage.duty_for_volts(0.0)[0])
            self._industrial_exchange()
        self._enabled = False
        self._program_failsafe()
        raw = self._read_raw()
        self._last_raw = raw
        self._unwrapped = list(raw)
        self._opened = True

    def _stages(self) -> tuple:
        """The output stages: the cart's and, with a hoist, the cable's (its own mode and channel)."""
        return (self.config.output,) + ((self._hoist_out,) if self._hoist_out is not None else ())

    def _program_failsafe(self) -> None:
        cfg, device = self.config, self.device
        out = cfg.output
        pwm = [stage for stage in self._stages() if stage.uses_pwm]
        if not cfg.failsafe.enabled:
            if pwm or out.enable_pin is not None:
                device.failsafe_set(timeout_100ms=0, peripherals=0)
            return
        if self.pendl:
            self.notes.append("pendl_analog: the firmware watchdog is unknown; a USB loss or a crashed process may "
                              "leave the AOUT at its last value. Keep the amplifier enable and E-stop independent")
        if any(stage.mode == "analog_out" for stage in self._stages()) or out.industrial_enable_output is not None:
            self.notes.append("No documented PoKeys failsafe covers the PoKeys57Industrial outputs: rely on the "
                              "amplifier enable, the E-stop and the controller's own safety stops")
        if not pwm and out.enable_pin is None:
            return
        pwm_percent = bytearray(6)
        peripherals = 0
        if pwm:
            for stage in pwm:
                pwm_percent[stage.pwm_channel - 1] = int(round(100.0 * stage.zero_duty))
            peripherals |= FAILSAFE_PWM
        levels = {}
        if out.enable_pin is not None:
            levels[out.enable_pin] = not out.enable_active_high      # inactive level
            peripherals |= FAILSAFE_DIGITAL_IO
        if out.direction_pin is not None:
            levels[out.direction_pin] = False
            peripherals |= FAILSAFE_DIGITAL_IO
        try:
            device.failsafe_set(timeout_100ms=int(round(cfg.failsafe.timeout_s * 10.0)), peripherals=peripherals,
                                io_states=pack_output_states(levels, inverted=device.digital_output_inverted),
                                pwm_percent=bytes(pwm_percent))
        except PoKeysError as error:
            self.notes.append(f"Failsafe could not be programmed: {error}")

    def close(self) -> None:
        if self.device is None:
            return
        try:
            if self._opened:
                self.write_voltage(0.0)
                if self._hoist is not None:
                    self.write_hoist_voltage(0.0)
                self.set_enabled(False)
        finally:
            self._opened = False
            if self._owns_device:
                self.device.close()
                self.device = None

    # -- industrial I/O ---------------------------------------------------------------
    def _industrial_exchange(self) -> dict:
        """Send the complete PoKeys57Industrial output state and return its inputs (0x3F)."""
        self._last_industrial = self.device.industrial_io(digital_outputs=self._ind_do, output_enable=self._ind_enable,
                                                          analog_outputs=self._ind_ao)
        return self._last_industrial

    def _pendl_send(self, counts: list[int]) -> dict:
        """One Pendl 0x3F exchange with the complete four-channel output vector."""
        response = self.device.pendl_exchange(counts)
        self._pendl_counts = list(counts)
        self._pendl_last = {**response, "counts": list(counts)}
        return response

    def _analog_counts(self, fraction: float) -> int:
        maximum = self.config.output.analog_max_counts
        return max(0, min(maximum, int(round(fraction * maximum))))

    # -- sensors ---------------------------------------------------------------------
    def _read_raw(self) -> list[int]:
        encoders = industrial = adc = None
        raw = []
        for source in self._sources:
            if source.startswith("ai"):
                if industrial is None:
                    industrial = self._industrial_exchange()["analog_inputs"]
                raw.append(industrial[int(source[2:]) - 1])
            elif source.startswith("adc"):
                if adc is None:
                    adc = self.device.read_analog_inputs()
                raw.append(adc[int(source[3:]) - 41])
            else:
                if encoders is None:
                    encoders = (self.device.read_all_encoders() if self._full_encoders else
                                self.device.read_encoders(ultrafast=self._ultrafast))
                index = _counter_index(source)
                if source == "ultrafast":
                    index = len(encoders) - 1
                raw.append(encoders[index])
        return raw

    def read(self) -> Measurement:
        raw = self._read_raw()
        t = time.perf_counter()
        for index in range(len(raw)):
            if self._kinds[index] == "encoder" and self._last_raw is not None:
                delta = ((raw[index] - self._last_raw[index] + 0x8000_0000) % 0x1_0000_0000) - 0x8000_0000
                self._unwrapped[index] += delta
            else:
                self._unwrapped[index] = raw[index]
        self._last_raw = raw
        x, phi = self._to_si(self._unwrapped[0] - self._offset[0], self._unwrapped[1] - self._offset[1])
        hoist = {}
        if self._hoist is not None:            # absolute device counts: the reference pair stays valid
            hoist = {"hoist": self._hoist.length(self._unwrapped[2]), "hoist_raw": int(self._unwrapped[2])}
        return Measurement(x, phi, t, (raw[0], raw[1]), **hoist)

    def _to_si(self, cart_counts: int, pole_counts: int) -> tuple[float, float]:
        enc = self.config.encoders
        x = enc.cart_sign * cart_counts * enc.cart_meters_per_count
        angle = enc.pole_sign * TWO_PI * pole_counts / enc.pole_counts_per_rev
        if enc.pole_zero == "hanging":
            angle += math.pi
        return x, wrap_angle(angle)

    def zero_encoders(self) -> None:
        """Software zero: the current readings become x = 0 and phi = pole_zero (device counters untouched)."""
        self.read()
        self._offset = list(self._unwrapped[:2]) + [0] * (len(self._unwrapped) - 2)

    # -- output ----------------------------------------------------------------------
    def _duty_counts(self, duty: float) -> int:
        period = self.config.output.pwm_period_counts
        return max(0, min(period, int(round(duty * period))))

    def write_voltage(self, volts: float) -> float:
        out = self.config.output
        volts = float(volts)
        if not math.isfinite(volts):
            raise ValueError("Command voltage must be finite")
        limit = out.amplifier_voltage_limit
        volts = max(-limit, min(limit, volts))
        if out.mode == "none":
            if abs(volts) > 1e-9:
                raise PoKeysError("No command output is mapped (output.mode none); map one in the PoKeys I/O tab")
            return 0.0
        if out.mode == "pendl_analog":
            command = -volts if out.invert else volts
            counts = pendl_voltage_to_counts(command, out.pendl_max_power_pct)
            vector = list(self._pendl_counts)
            vector[out.analog_channel - 1] = counts
            try:
                self._pendl_send(vector)
            except Exception:
                self._pendl_counts[out.analog_channel - 1] = 0   # never replay a nonzero command after a failure
                raise
            realised = pendl_counts_to_volts(counts)
            return -realised if out.invert else realised
        duty, negative = out.duty_for_volts(volts)
        if out.mode == "analog_out":
            counts = self._analog_counts(duty)
            self._ind_ao[out.analog_channel - 1] = counts
            self._industrial_exchange()
            return out.volts_for_duty(counts / out.analog_max_counts)
        counts = self._duty_counts(duty)
        if out.mode == "pwm_sign_magnitude" and negative != self._direction_negative:
            if counts:
                self.device.set_pwm_duties({out.pwm_channel: 0})     # never reverse at full duty
            self._write_direction(negative)
        self.device.set_pwm_duties({out.pwm_channel: counts})
        return out.volts_for_duty(counts / out.pwm_period_counts, negative)

    def set_hoist_reference(self, hoist) -> None:
        super().set_hoist_reference(hoist)
        if self._hoist is not None:
            self._hoist = hoist

    def write_hoist_voltage(self, volts: float) -> float:
        """Command the cable output: the cart's output stage on ``hoist.output_channel`` (see HoistConfig)."""
        if self._hoist is None:
            return super().write_hoist_voltage(volts)
        out = self._hoist_out
        volts = float(volts)
        if not math.isfinite(volts):
            raise ValueError("Command voltage must be finite")
        limit = out.amplifier_voltage_limit
        volts = max(-limit, min(limit, volts))
        if out.mode == "none":
            if abs(volts) > 1e-9:
                raise PoKeysError("No cable output is mapped (cable output mode none)")
            return 0.0
        if out.mode == "pendl_analog":
            command = -volts if out.invert else volts
            counts = pendl_voltage_to_counts(command, out.pendl_max_power_pct)
            vector = list(self._pendl_counts)
            vector[out.analog_channel - 1] = counts
            try:
                self._pendl_send(vector)
            except Exception:
                self._pendl_counts[out.analog_channel - 1] = 0
                raise
            realised = pendl_counts_to_volts(counts)
            return -realised if out.invert else realised
        duty, _ = out.duty_for_volts(volts)
        if out.mode == "analog_out":
            counts = self._analog_counts(duty)
            self._ind_ao[out.analog_channel - 1] = counts
            self._industrial_exchange()
            return out.volts_for_duty(counts / out.analog_max_counts)
        counts = self._duty_counts(duty)                  # pwm_linear (validated: no sign-magnitude hoist)
        self.device.set_pwm_duties({out.pwm_channel: counts})
        return out.volts_for_duty(counts / out.pwm_period_counts)

    def _write_direction(self, negative: bool) -> None:
        out = self.config.output
        level = negative == out.direction_pin_high_for_negative
        self.device.set_digital_output(out.direction_pin, level)
        self._direction_negative = negative

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        out = self.config.output
        if out.enable_pin is not None:
            self.device.set_digital_output(out.enable_pin, enabled == out.enable_active_high)
        if out.industrial_enable_output is not None:
            bit = 1 << (out.industrial_enable_output - 1)
            level = enabled == out.enable_active_high
            self._ind_enable |= bit
            self._ind_do = (self._ind_do | bit) if level else (self._ind_do & ~bit)
            self._industrial_exchange()
        self._enabled = enabled

    # -- monitoring ------------------------------------------------------------------
    def io_snapshot(self) -> dict[str, Any]:
        """Every readable input for the live I/O view (several requests; call only while idle)."""
        snapshot: dict[str, Any] = {"device": {key: self.device_info.get(key) for key in
                                               ("serial", "hw_name", "hw_id", "firmware", "name")},
                                    "sources": list(self._sources), "raw": list(self._last_raw or [])}
        try:
            snapshot["encoders"] = self.device.read_all_encoders()
        except PoKeysError as error:
            snapshot["encoders_error"] = str(error)
        if self.pendl:
            # No extra 0x3F here: it would command the outputs. Show the reply of the last control exchange.
            if self._pendl_last is not None:
                last = self._pendl_last
                snapshot["pendl"] = {"analog_inputs_v": last["analog_inputs_v"], "encoders": last["encoders"],
                                     "counts": last["counts"], "tx_outputs_hex": last["tx_outputs_hex"]}
        elif self.industrial:
            try:
                state = self._industrial_exchange()
                snapshot["industrial"] = {**state, "analog_outputs": list(self._ind_ao),
                                          "digital_outputs": [bool(self._ind_do & (1 << i)) for i in range(8)]}
            except PoKeysError as error:
                snapshot["industrial_error"] = str(error)
        else:
            try:
                snapshot["adc"] = self.device.read_analog_inputs()
            except PoKeysError as error:
                snapshot["adc_error"] = str(error)
        return snapshot

    def latency(self, samples: int) -> dict[str, Any]:
        result = super().latency(samples)
        result["round_trip"] = self.device.measure_round_trip(min(samples, 200))
        return result

    def info(self) -> dict[str, Any]:
        out, dev = self.config.output, self.config.device
        return {"backend": self.name, "simulated": False, "connection": dev.connection, "address": dev.address,
                "device": {key: self.device_info.get(key) for key in ("serial", "hw_name", "firmware", "name",
                                                                       "lock_status")},
                "output_mode": out.mode, "pwm_channel": out.pwm_channel if out.uses_pwm else None,
                "analog_channel": out.analog_channel if out.mode in ("analog_out", "pendl_analog") else None,
                "pendl": None if not self.pendl else {
                    "channel": out.analog_channel, "max_power_pct": out.pendl_max_power_pct,
                    "counts": list(self._pendl_counts),
                    "tx_outputs_hex": (self._pendl_last or {}).get("tx_outputs_hex")},
                "cart_source": self.config.encoders.cart_source, "pole_source": self.config.encoders.pole_source,
                "hoist": None if self._hoist is None else {"source": self._hoist.source,
                                                           "mode": self._hoist_out.mode,
                                                           "channel": self._hoist.output_channel},
                "notes": list(self.notes), "stats": dict(self.device.stats) if self.device is not None else {}}


def _counter_index(source: str) -> int | None:
    """Index of an encoder source in read_all_encoders() (ultrafast handled by the caller)."""
    if source.startswith("fast"):
        return int(source[4:]) - 1
    if source.startswith("encoder"):
        return int(source[7:]) - 1
    return None


def make_backend(config: HardwareConfig, *, project_root: Path | None = None) -> Backend:
    """Create the backend selected by ``config.backend`` (not opened yet)."""
    config.validate()
    if config.backend == "sim":
        return SimulatedBackend(config, project_root=project_root)
    return PoKeysBackend(config)


__all__ = ["Backend", "Measurement", "PoKeysBackend", "SimulatedBackend", "make_backend", "wrap_angle"]
