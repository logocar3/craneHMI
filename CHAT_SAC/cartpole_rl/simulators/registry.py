"""Find simulator backends by name, by import path or by configuration type."""
from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from .base import SimulatorBackend

DEFAULT_MODEL = "ps600"
MODEL_KEY = "model"
_BACKENDS: dict[str, SimulatorBackend] = {}


def _builtins():
    if DEFAULT_MODEL not in _BACKENDS:
        from .ps600 import BACKEND
        _BACKENDS[BACKEND.name] = BACKEND


def register_backend(backend: SimulatorBackend, *, replace: bool = False) -> SimulatorBackend:
    """Make ``backend`` available under ``backend.name``."""
    _builtins()
    if not isinstance(backend, SimulatorBackend):
        raise TypeError("register_backend needs a SimulatorBackend instance")
    if not isinstance(backend.name, str) or not backend.name.strip() or ":" in backend.name:
        raise ValueError("A simulator backend needs a nonempty name without ':'")
    existing = _BACKENDS.get(backend.name)
    if existing is not None and existing is not backend and not replace:
        raise ValueError(f"A simulator backend named {backend.name!r} is already registered")
    _BACKENDS[backend.name] = backend
    return backend


def get_backend(model: str | SimulatorBackend | None = None) -> SimulatorBackend:
    """A registered backend, or one imported from ``"package.module:ATTRIBUTE"``.

    The attribute may be a backend instance, a backend class, or a zero-argument
    factory. An imported backend is registered under its own ``name`` (which is
    what configurations then store), and also remembered under the import path.
    """
    _builtins()
    if isinstance(model, SimulatorBackend):
        return model
    model = DEFAULT_MODEL if model is None else model
    if not isinstance(model, str) or not model.strip():
        raise ValueError("simulator.model must be a nonempty string")
    model = model.strip()
    if model in _BACKENDS:
        return _BACKENDS[model]
    if ":" not in model:
        raise ValueError(f"Unknown simulator model {model!r}. Registered: {', '.join(sorted(available_backends()))}; "
                         "or give an import path 'package.module:BACKEND'")
    module_name, _, attribute = model.partition(":")
    try:
        target = getattr(import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"Cannot import simulator backend {model!r}: {error}") from error
    if isinstance(target, type) or (callable(target) and not isinstance(target, SimulatorBackend)):
        target = target()
    register_backend(target, replace=_BACKENDS.get(target.name) is target)
    _BACKENDS[model] = target
    return target


def available_backends() -> tuple[str, ...]:
    _builtins()
    return tuple(sorted({backend.name for backend in _BACKENDS.values()}))


def backend_for(config: Any) -> SimulatorBackend:
    """The backend that owns a configuration object (exact type match)."""
    _builtins()
    for backend in _BACKENDS.values():
        if type(config) is backend.config_type:
            return backend
    raise TypeError(f"No registered simulator backend uses configuration type {type(config).__name__}")


def is_simulator_config(config: Any) -> bool:
    try:
        backend_for(config)
    except TypeError:
        return False
    return True


def simulator_to_dict(config) -> dict:
    """Serialized parameters; non-default models also record ``model``.

    PS600 configurations stay a flat parameter mapping, so existing
    configuration files, hashes and checkpoints are unchanged.
    """
    backend = backend_for(config)
    values = backend.config_to_dict(config)
    if backend.name != DEFAULT_MODEL:
        values = {MODEL_KEY: backend.name, **values}
    return values


def simulator_from_dict(values: Mapping[str, Any], *, model: str | None = None):
    """Inverse of :func:`simulator_to_dict`; ``model`` overrides a missing key."""
    if not isinstance(values, Mapping):
        raise ValueError("simulator settings must be a mapping")
    values = dict(values)
    backend = get_backend(values.pop(MODEL_KEY, model))
    return backend.config_from_dict(values)


def simulator_version(config) -> str:
    return backend_for(config).version


def parameter_names(config_or_model=None) -> tuple[str, ...]:
    backend = (get_backend(config_or_model) if config_or_model is None or isinstance(config_or_model, (str, SimulatorBackend))
               else backend_for(config_or_model))
    return backend.parameter_names()


def all_parameter_names() -> frozenset[str]:
    """Union over registered backends (for early typo checks before a model is known)."""
    _builtins()
    names = {MODEL_KEY}
    for backend in _BACKENDS.values():
        names.update(backend.parameter_names())
    return frozenset(names)


def scale_friction(config, fraction: float):
    return backend_for(config).scale_friction(config, fraction)


def make_batched(config, *args, **kwargs):
    backend = backend_for(config)
    backend.check_config(config)
    return backend.make_batched(config, *args, **kwargs)


def make_scalar(config):
    return backend_for(config).make_scalar(config)
