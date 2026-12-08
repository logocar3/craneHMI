"""The contract between the RL code and an exchangeable plant simulator.

The RL side never needs to know how a plant is modelled. It needs:

* a parameter catalogue (:class:`ParameterSpec`), so configurations, stage
  overrides and per-episode randomization can name, validate and draw every
  physical parameter;
* a frozen configuration object with a small set of RL-facing attributes
  (:data:`RL_INTERFACE`): control period, rail, actuator scaling and delay;
* a batched torch simulator (:class:`BatchedSimulator`) for training and
  evaluation, and optionally a scalar one for fitting and the GUIs.

A new simulator implements :class:`SimulatorBackend` and is registered with
:func:`cartpole_rl.simulators.register_backend`, or named in a configuration
as ``simulator: {model: "my_package.my_module:BACKEND"}``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace as dataclass_replace
from typing import Any, Mapping, Protocol, runtime_checkable


# Attributes every backend configuration must expose. The environment, reward
# expressions, history layout and success criteria are defined in these terms.
RL_INTERFACE = (
    "control_dt",           # s, one policy action per control sample
    "position_limit",       # m, physical rail (termination boundary)
    "force_limit",          # N, actuator ceiling
    "force_per_volt",       # N/V, maps the policy's voltage action to force
    "input_voltage_limit",  # V, derived action bound (usually force_limit / force_per_volt)
    "input_delay_samples",  # control samples of actuator delay (fixed value)
    "input_delay_range",    # optional inclusive (min, max) delay drawn per reset, or None
)

# "mapping": a nested settings block (stage-wide, never drawn per episode).
PARAMETER_KINDS = ("real", "integer", "choice", "integer_range", "mapping")


@dataclass(frozen=True)
class ParameterSpec:
    """One configurable plant parameter, as seen by the RL code and GUIs.

    ``randomizable`` parameters may be drawn per episode; the others are
    stage-wide structure (integration settings, model switches, ...).
    ``optional`` parameters accept ``None`` (for example, a derived default).
    ``minimum``/``maximum`` are informative domain limits; the backend's own
    configuration validation remains authoritative.
    """

    name: str
    default: Any
    kind: str = "real"
    unit: str = ""
    group: str = "Other"
    label: str = ""
    description: str = ""
    optional: bool = False
    randomizable: bool = True
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if self.kind not in PARAMETER_KINDS:
            raise ValueError(f"ParameterSpec.kind must be one of {PARAMETER_KINDS}")
        if not self.label:
            object.__setattr__(self, "label", self.name.replace("_", " ").capitalize())
        if self.kind in ("choice", "integer_range", "mapping") and self.randomizable:
            object.__setattr__(self, "randomizable", False)

    @property
    def distribution(self) -> str:
        """The randomization key: ``uniform`` for reals, ``integer`` for integers."""
        return "integer" if self.kind == "integer" else "uniform"

    def to_dict(self) -> dict:
        return {"name": self.name, "default": list(self.default) if isinstance(self.default, tuple) else self.default,
                "kind": self.kind, "unit": self.unit, "group": self.group, "label": self.label,
                "description": self.description, "optional": self.optional,
                "randomizable": self.randomizable, "choices": list(self.choices),
                "minimum": self.minimum, "maximum": self.maximum}


@runtime_checkable
class BatchedSimulator(Protocol):
    """What the TorchRL environment uses from a batched simulator.

    Shapes: ``N = num_envs``. ``state`` is ``(N, 4)`` = (x, v, phi, omega) with
    phi = 0 upright; ``measurement`` is ``(N, 2)`` = measured (x, phi).
    Terminated rows (``termination_contact``) stay frozen until reset.
    See :class:`cartpole_rl.research.batched_physics.BatchedCartPoleSimulator`
    for the reference implementation, including adaptive range updates and
    snapshot/restore used by resumable runs.
    """

    config: Any
    num_envs: int
    state: Any
    measurement: Any
    rail_hit: Any
    clearance_violation: Any
    minimum_clearance: Any
    episode_ids: Any
    last_applied_force: Any
    parameter_randomization: dict
    friction_scale_range: tuple | None
    operating_clearance: float

    def reset(self, mask=None, seeds=None, initial_state=None, *, sensor_noise=None): ...
    def step(self, force_newtons, *, sensor_noise=None, active_mask=None): ...
    def step_voltage(self, command_volts, *, sensor_noise=None, active_mask=None): ...
    def measure(self): ...
    def parameter(self, name: str): ...
    def episode_config(self, row: int, *, effective_friction: bool = False): ...
    def snapshot(self) -> dict: ...
    def restore(self, snapshot: dict) -> None: ...


class SimulatorBackend(ABC):
    """A plant model family that the RL code can train against.

    Subclasses set ``name`` (registry key, stored in configurations and plant
    model files), ``title``, ``version`` (changes whenever dynamics or the
    random streams change, so checkpoints and replays can tell models apart)
    and ``config_type`` (a frozen dataclass exposing :data:`RL_INTERFACE`).
    """

    name: str = ""
    title: str = ""
    version: str = ""
    config_type: type = object
    #: True when ``scale_friction`` is implemented. The friction curriculum and
    #: the correlated ``friction_scale`` randomization require it.
    supports_friction_scale: bool = False

    # -- parameters -------------------------------------------------------
    @abstractmethod
    def parameters(self) -> tuple[ParameterSpec, ...]:
        """Every configurable parameter, in display order."""

    def parameter(self, name: str) -> ParameterSpec:
        for spec in self.parameters():
            if spec.name == name:
                return spec
        raise KeyError(f"{self.name} simulator has no parameter {name!r}")

    def parameter_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.parameters())

    def randomizable_parameters(self) -> tuple[str, ...]:
        names = {spec.name for spec in self.parameters() if spec.randomizable}
        if self.supports_friction_scale:
            names.add("friction_scale")
        return tuple(sorted(names))

    def fixed_parameters(self) -> frozenset[str]:
        """Stage-wide parameters that cannot vary per episode."""
        return frozenset(spec.name for spec in self.parameters() if not spec.randomizable)

    def integer_parameters(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self.parameters() if spec.kind == "integer" and spec.randomizable)

    # -- configuration ----------------------------------------------------
    def default_config(self):
        return self.config_type()

    def config_from_dict(self, values: Mapping[str, Any]):
        self.check_names(values)
        return self.config_type.from_dict(values)

    def check_names(self, values: Mapping[str, Any]) -> None:
        """Reject unknown parameter names with a readable message and suggestions."""
        from difflib import get_close_matches
        names = self.parameter_names()
        unknown = [str(key) for key in values if key not in names]
        if not unknown:
            return
        hints = []
        for key in unknown:
            if key.startswith(("file:", "model:")):
                field = key.split(":", 1)[0]
                hints.append(f"'{key}': write '{field}: {key.split(':', 1)[1]}' with a space after the colon")
            else:
                close = get_close_matches(key, names, n=2)
                if close:
                    hints.append(f"'{key}': did you mean {' or '.join(close)}?")
        raise ValueError(f"Unknown {self.name} simulator parameter(s): {', '.join(unknown)}"
                         + (f" ({'; '.join(hints)})" if hints else ""))

    def config_to_dict(self, config) -> dict:
        return config.to_dict()

    def replace(self, config, **values):
        """A validated copy with some parameters changed."""
        return dataclass_replace(config, **values)

    def check_randomized_bounds(self, config, ranges: Mapping[str, Mapping], bounds) -> None:
        """Reject coupled constraints that some combination of draws could violate.

        ``ranges`` is the canonical randomization; ``bounds(name)`` returns the
        inclusive (low, high) support of any parameter, randomized or fixed.
        Each parameter's own domain has already been checked at its bounds.
        """

    def scale_friction(self, config, fraction: float):
        """The same plant with all friction scaled by ``fraction`` >= 0 (1 = target)."""
        raise NotImplementedError(f"The {self.name} simulator does not support friction scaling")

    def friction_reference_newton(self, config) -> float:
        """Friction force in N that ``friction_scale`` 1 represents (for absolute friction ranges)."""
        raise NotImplementedError(f"The {self.name} simulator does not support absolute friction ranges; "
                                  "use unit: relative")

    # -- simulators -------------------------------------------------------
    @abstractmethod
    def make_batched(self, config, num_envs: int = 1, device="cpu", dtype=None, seed: int = 0,
                     compile_physics: bool | None = None, compile_backend: str = "inductor",
                     **kwargs) -> BatchedSimulator:
        """A batched torch simulator; ``kwargs`` are the reference simulator's keyword options."""

    def make_scalar(self, config):
        """A single-plant simulator for fitting and manual GUIs (optional)."""
        raise NotImplementedError(f"The {self.name} simulator has no scalar implementation")

    # -- checks -----------------------------------------------------------
    def check_config(self, config) -> None:
        if not isinstance(config, self.config_type):
            raise TypeError(f"The {self.name} simulator needs a {self.config_type.__name__}, "
                            f"not {type(config).__name__}")
        missing = [name for name in RL_INTERFACE if not hasattr(config, name)]
        if missing:
            raise TypeError(f"{self.config_type.__name__} lacks RL interface attributes: {missing}")

    def describe(self) -> dict:
        return {"name": self.name, "title": self.title, "version": self.version,
                "supports_friction_scale": self.supports_friction_scale,
                "parameters": [spec.to_dict() for spec in self.parameters()]}
