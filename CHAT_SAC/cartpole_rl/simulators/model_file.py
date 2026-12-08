"""Plant model files: the hand-over from system identification to RL.

A plant model file is a small, self-describing JSON (or YAML) document::

    {
      "format": "cartpole-plant-model", "format_version": 1,
      "model": "ps600", "model_version": "ps600-tensor-1",
      "description": "PS600 identified from test2.mat",
      "created_utc": "2026-11-24T10:00:00+00:00",
      "parameters": { ...every simulator parameter... },
      "identification": { "recordings": [...], "parameters": [...], "cost": 0.012, ... }
    }

A research configuration uses it with ``simulator: {file: path/to/model.json}``
(further keys in that section override single parameters). The run then stores
the complete parameter set plus ``simulator_source`` (file name and SHA-256),
so a saved run never depends on the model file still existing or unchanged.

Older files written by the simulator fit GUI (``{"simulator": {...}}``) and
bare parameter mappings are read as PS600 plants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .registry import DEFAULT_MODEL, MODEL_KEY, backend_for, get_backend

FORMAT = "cartpole-plant-model"
FORMAT_VERSION = 1
FILE_KEY = "file"
_FRICTION_GROUPS = ("Friction", "Friction per direction", "Ageing")


@dataclass(frozen=True)
class SimulatorSource:
    """Provenance of a simulator section loaded from a plant model file."""

    file: str
    sha256: str
    model: str = DEFAULT_MODEL
    description: str = ""

    def __post_init__(self):
        for name in ("file", "sha256", "model", "description"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"simulator_source.{name} must be a string")

    def to_dict(self):
        return {"file": self.file, "sha256": self.sha256, "model": self.model, "description": self.description}

    @classmethod
    def from_dict(cls, values):
        if isinstance(values, cls):
            return values
        if not isinstance(values, Mapping):
            raise ValueError("simulator_source must be a mapping")
        unknown = set(values) - {"file", "sha256", "model", "description"}
        if unknown:
            raise ValueError(f"Unknown simulator_source fields: {sorted(unknown)}")
        return cls(**dict(values))


@dataclass(frozen=True)
class PlantModel:
    config: Any
    description: str = ""
    identification: Mapping = field(default_factory=dict)
    path: Path | None = None
    sha256: str = ""

    @property
    def backend(self):
        return backend_for(self.config)

    @property
    def model(self):
        return self.backend.name

    @property
    def identified_parameters(self) -> tuple[str, ...]:
        return tuple(self.identification.get("parameters", ()))

    def source(self, display_path: str | None = None) -> SimulatorSource:
        return SimulatorSource(display_path or (str(self.path) if self.path else ""), self.sha256,
                               self.model, self.description)

    def suggested_randomization(self, relative: float, names=None) -> dict:
        """Uniform ranges of +/- ``relative`` around identified values, for RL robustness.

        Friction-type parameters are varied together through ``friction_scale``
        (one correlated multiplier per episode), because independent friction
        ranges could draw a static friction below the kinetic friction.
        """
        from ..research.domain_randomization import validate_randomization
        if isinstance(relative, bool) or not isinstance(relative, (int, float)) or not 0 < relative < 1:
            raise ValueError("relative spread must lie in (0, 1)")
        backend = self.backend
        names = self.identified_parameters if names is None else tuple(names)
        result, friction = {}, False
        for name in names:
            try:
                spec = backend.parameter(name)
            except KeyError:
                continue
            value = getattr(self.config, name, None)
            if value is None and spec.optional and name.endswith(("_positive", "_negative")):
                from ..physics import directional_friction
                value = directional_friction(self.config, *name.rsplit("_", 1))
            if not spec.randomizable or value is None or isinstance(value, bool):
                continue
            if backend.supports_friction_scale and spec.group in _FRICTION_GROUPS:
                friction = True
                continue
            if spec.kind == "integer":
                low, high = math.floor(value * (1 - relative)), math.ceil(value * (1 + relative))
                result[name] = {"integer": [int(low), int(high)]}
            else:
                low, high = sorted((value * (1 - relative), value * (1 + relative)))
                result[name] = {"uniform": [float(f"{low:.6g}"), float(f"{high:.6g}")]}
        if friction:
            result["friction_scale"] = {"uniform": [float(f"{1.0 - relative:.6g}"), float(f"{1.0 + relative:.6g}")]}
        return validate_randomization(self.config, result)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_mapping(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        from ..research.config_io import parse_config_text
        values = parse_config_text(text)
    else:
        values = json.loads(text)
    if not isinstance(values, dict):
        raise ValueError(f"{path.name}: a plant model file must contain a JSON/YAML object")
    return values


def plant_model_from_mapping(values: Mapping[str, Any], *, path: Path | None = None, sha256: str = "") -> PlantModel:
    values = dict(values)
    if values.get("format") == FORMAT:
        version = values.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported plant model format_version {version!r} (this program reads {FORMAT_VERSION})")
        backend = get_backend(values.get(MODEL_KEY, DEFAULT_MODEL))
        parameters = values.get("parameters")
        if not isinstance(parameters, Mapping):
            raise ValueError("A plant model file needs a 'parameters' object")
        config = backend.config_from_dict(parameters)
        identification = values.get("identification") or {}
        if not isinstance(identification, Mapping):
            raise ValueError("'identification' must be an object")
        return PlantModel(config, str(values.get("description", "")), dict(identification), path, sha256)
    # Legacy: {"simulator": {...}} from the fit GUI, or a bare parameter mapping.
    section = values.get("simulator", values)
    if not isinstance(section, Mapping):
        raise ValueError("The simulator section must be an object")
    if FILE_KEY in section:  # A configuration that itself refers to a plant model file.
        config, source = resolve_simulator_section(section, base_dir=path.parent if path else None)
        return PlantModel(config, source.description, {}, path, sha256)
    section = dict(section)
    backend = get_backend(section.pop(MODEL_KEY, DEFAULT_MODEL))
    return PlantModel(backend.config_from_dict(section), "", {}, path, sha256)


def load_plant_model(path: str | Path) -> PlantModel:
    """Read a plant model file (or a legacy simulator-section file)."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"Cannot read plant model file {path}: {error}") from error
    try:
        return plant_model_from_mapping(_read_mapping(path), path=path, sha256=hashlib.sha256(data).hexdigest())
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def plant_model_document(config, *, description: str = "", identification: Mapping | None = None) -> dict:
    backend = backend_for(config)
    return {"format": FORMAT, "format_version": FORMAT_VERSION,
            "model": backend.name, "model_version": backend.version,
            "description": description,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "parameters": backend.config_to_dict(config),
            "identification": dict(identification or {})}


def save_plant_model(path: str | Path, config, *, description: str = "",
                     identification: Mapping | None = None) -> Path:
    """Write a plant model file (YAML for .yaml/.yml, JSON otherwise)."""
    from ..research.atomic_io import write_text_atomic
    path = Path(path)
    document = plant_model_document(config, description=description, identification=identification)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        text = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_text_atomic(path, text)
    return path


def resolve_simulator_section(section: Mapping[str, Any], *, base_dir: str | Path | None = None):
    """Turn a configuration's ``simulator`` section into ``(config, source)``.

    Recognized keys besides the backend's parameters: ``model`` (backend name
    or import path) and ``file`` (plant model file; relative paths resolve
    against ``base_dir``, normally the configuration file's directory).
    Remaining keys override single parameters of the file's plant.
    """
    if not isinstance(section, Mapping):
        raise ValueError("simulator settings must be a mapping")
    section = dict(section)
    file = section.pop(FILE_KEY, None)
    model = section.pop(MODEL_KEY, None)
    if file is None:
        return get_backend(model).config_from_dict(section), None
    if not isinstance(file, str) or not file.strip():
        raise ValueError("simulator.file must be a nonempty path string")
    path = Path(file)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    plant = load_plant_model(path)
    if model is not None and get_backend(model) is not plant.backend:
        raise ValueError(f"simulator.model {model!r} does not match the {plant.model!r} model in {path.name}")
    config = plant.config
    if section:
        backend = plant.backend
        config = backend.config_from_dict({**backend.config_to_dict(config), **section})
    return config, plant.source(file)


__all__ = ["FORMAT", "FORMAT_VERSION", "PlantModel", "SimulatorSource", "file_sha256", "load_plant_model",
           "plant_model_document", "plant_model_from_mapping", "resolve_simulator_section", "save_plant_model"]
