"""Exchangeable plant simulators for the RL code.

See :mod:`cartpole_rl.simulators.base` for the contract and
``docs/SIMULATOR_BACKENDS.md`` for how to add a model or hand an identified
plant to training.
"""
from .base import RL_INTERFACE, BatchedSimulator, ParameterSpec, SimulatorBackend
from .model_file import (PlantModel, SimulatorSource, load_plant_model, plant_model_document,
                         resolve_simulator_section, save_plant_model)
from .registry import (DEFAULT_MODEL, available_backends, backend_for, get_backend, is_simulator_config,
                       make_batched, make_scalar, register_backend, scale_friction, simulator_from_dict,
                       simulator_to_dict, simulator_version)

__all__ = ["RL_INTERFACE", "BatchedSimulator", "ParameterSpec", "SimulatorBackend", "PlantModel",
           "SimulatorSource", "load_plant_model", "plant_model_document", "resolve_simulator_section",
           "save_plant_model", "DEFAULT_MODEL", "available_backends", "backend_for", "get_backend",
           "is_simulator_config", "make_batched", "make_scalar", "register_backend", "scale_friction",
           "simulator_from_dict", "simulator_to_dict", "simulator_version"]
