"""Immutable actor snapshots, atomic pointers, and safe tensor-only checkpoints.

Snapshot writing can run in a separate thread. The learner clones its small
network at a rollout boundary; device-to-host copies and disk I/O are then
performed by the writer, never by a physics-step callback.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

import torch

from .config import ResearchConfig, config_hash
from .batched_physics import RNG_VERSION
from ..simulators.registry import simulator_version
from .atomic_io import (
    temporary_sibling,
    cleanup_temporary, read_json, replace_file, write_json_atomic, write_text_atomic,
)


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def clone_tensor_state(value):
    """Clone on the current device before asynchronous serialization."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_tensor_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_tensor_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_tensor_state(item) for item in value)
    return copy.deepcopy(value)


_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_DISK_FULL_WINERRORS = {39, 112}  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL


def is_disk_full(error):
    """True when ``error`` or an exception it was raised from reports a full disk.

    ``torch.save`` surfaces ENOSPC as a RuntimeError ("unexpected pos ...")
    whose context is the original OSError, so the whole chain is inspected.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and (error.errno in _DISK_FULL_ERRNOS or
                                           getattr(error, "winerror", None) in _DISK_FULL_WINERRORS):
            return True
        error = error.__cause__ or error.__context__
    return False


def _save_torch_atomic(path, payload, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("xb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if immutable:
            # Linking a complete temporary file is an atomic create-if-absent.
            # An existence check followed by os.replace could overwrite an
            # immutable winner if two publishers raced.
            os.link(temporary, path)
        else:
            replace_file(temporary, path)
    finally:
        cleanup_temporary(temporary)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Checkpoint names may contain only letters, digits, '-' and '_'")
    return value


def publish_pointer(run_dir, name, snapshot_meta):
    """Publish a pointer only after both immutable snapshot files exist."""
    directory = Path(run_dir).resolve() / "snapshots"
    name = _safe_name(name)
    checkpoint = Path(snapshot_meta["checkpoint_path"]).resolve()
    if checkpoint.parent != directory:
        raise ValueError("A snapshot pointer must refer to this run's snapshot directory")
    if not checkpoint.is_file() or not checkpoint.with_suffix(".json").is_file():
        raise ValueError("Cannot publish an incomplete snapshot")
    pointer = {key: snapshot_meta[key] for key in
               ("checkpoint_id", "config_hash", "run_id", "stage_index", "friction_scale",
                "transitions", "gradient_updates", "actor_updates", "runtime_revision",
                "reward_revision", "reward_hash", "created_utc", "wall_seconds",
                "simulated_seconds_per_env", "control_dt", "num_envs", "active_dynamics",
                "evaluation_seeds", "algorithm") if key in snapshot_meta}
    pointer.update(schema_version=1, checkpoint=checkpoint.name,
                   metadata=checkpoint.with_suffix(".json").name,
                   published_utc=datetime.now(timezone.utc).isoformat())
    path = directory / f"{name}.json"
    write_json_atomic(path, pointer)
    return path


def publish_actor_snapshot(run_dir, actor_state_dict, actor_spec, config, metadata, *, name=None):
    directory = Path(run_dir).resolve() / "snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    # Preserve exact serialized settings when republishing a previously
    # qualified actor. Hydrating new optional defaults changes the canonical
    # config hash, even though that old actor's behavior has not changed.
    if isinstance(config, ResearchConfig):
        config.validate()
        serialized_config = config.to_dict()
        model_version = simulator_version(config.simulator)
    else:
        model_version = simulator_version(ResearchConfig.from_dict(config).simulator)
        serialized_config = copy.deepcopy(dict(config))
    info = copy.deepcopy(metadata)
    transitions = int(info.get("transitions", info.get("total_transitions", 0)))
    identifier = name or f"actor_{transitions:012d}_{uuid.uuid4().hex[:12]}"
    _safe_name(identifier)
    path = directory / f"{identifier}.pt"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Actor snapshots are immutable: {path}")
    info.update(schema_version=1, kind="actor", checkpoint_id=identifier,
                config_hash=config_hash(serialized_config), transitions=transitions,
                actor_spec=copy.deepcopy(actor_spec),
                simulator_version=model_version, rng_version=RNG_VERSION,
                saved_utc=datetime.now(timezone.utc).isoformat())
    info.setdefault("friction_scale", 1.0)
    info.setdefault("stage_index", 0)
    info.setdefault("gradient_updates", 0)
    # A standalone snapshot gets the same reward identity as learner snapshots.
    # Keep old raw configurations untouched so their checksums remain valid.
    selected_config = ResearchConfig.from_dict(serialized_config)
    if info.get("algorithm", selected_config.algorithm) != selected_config.algorithm:
        raise ValueError("Actor metadata algorithm differs from its configuration")
    info["algorithm"] = selected_config.algorithm
    reward = selected_config.reward
    info.setdefault("reward_revision", reward.revision)
    info.setdefault("reward_hash", reward.digest)
    payload = {"schema_version": 1, "kind": "actor", "actor_spec": actor_spec,
               "actor_state_dict": _cpu_copy(actor_state_dict),
               "config": serialized_config, "metadata": info}
    _save_torch_atomic(path, payload, immutable=True)
    sidecar = {**info, "checkpoint": path.name, "sha256": _sha256(path)}
    write_json_atomic(path.with_suffix(".json"), sidecar)
    result = {**sidecar, "checkpoint_path": str(path)}
    result["manifest_path"] = str(publish_pointer(run_dir, "latest", result))
    return result


class AsyncSnapshotPublisher:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot-writer")
        self._closed = False

    def submit(self, actor_state_dict, actor_spec, config, metadata, *, name=None):
        if self._closed:
            raise RuntimeError("Snapshot publisher is closed")
        # Small on-device clone isolates the snapshot from subsequent updates.
        state = clone_tensor_state(actor_state_dict)
        devices = {tensor.device for tensor in state.values()
                   if isinstance(tensor, torch.Tensor) and tensor.is_cuda}
        events = []
        for device in devices:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            events.append(event)
        def publish():
            # CUDA streams are thread-local. Wait in the writer for the exact
            # caller-side clones, without synchronizing the learner thread.
            for event in events:
                event.synchronize()
            return publish_actor_snapshot(self.run_dir, state, spec, config, info, name=name)
        spec, info = copy.deepcopy(actor_spec), copy.deepcopy(metadata)
        return self._pool.submit(publish)

    def close(self, wait=True):
        self._closed = True
        self._pool.shutdown(wait=wait)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def resolve_snapshot_path(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "snapshots" / "latest.json"
    if path.suffix.lower() == ".json":
        pointer = read_json(path)
        if "checkpoint" not in pointer:
            raise ValueError("This JSON is not a published actor snapshot pointer")
        selected = (path.parent / pointer["checkpoint"]).resolve()
        if selected.parent != path.parent:
            raise ValueError("Snapshot pointer must remain in its own directory")
        path = selected
    return path


def load_actor_payload(path, device="cpu"):
    path = resolve_snapshot_path(path)
    sidecar = read_json(path.with_suffix(".json"))
    if sidecar.get("sha256") != _sha256(path):
        raise ValueError("Actor snapshot checksum differs; retain the previous complete snapshot")
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("schema_version") != 1 or payload.get("kind") != "actor":
        raise ValueError("Choose an actor snapshot from snapshots/, not a learner checkpoint")
    info = payload["metadata"]
    if info.get("config_hash") != config_hash(payload["config"]):
        raise ValueError("Actor configuration checksum is invalid")
    config = ResearchConfig.from_dict(payload["config"])
    if payload.get("actor_spec") != info.get("actor_spec"):
        raise ValueError("Actor construction specification differs from its metadata")
    for key in ("checkpoint_id", "config_hash", "run_id", "stage_index", "friction_scale",
                "transitions", "gradient_updates", "actor_updates", "actor_spec",
                "runtime_revision", "reward_revision", "reward_hash", "active_dynamics",
                "evaluation_seeds", "algorithm", "adaptive_range", "adaptive_plan", "benchmark_fingerprint"):
        # Ranges may be tuples in the tensor payload and lists in JSON. Their
        # canonical JSON identity must still match exactly.
        if json.dumps(sidecar.get(key), sort_keys=True, allow_nan=False) != json.dumps(
                info.get(key), sort_keys=True, allow_nan=False):
            raise ValueError(f"Actor snapshot/metadata mismatch: {key}")
    if "reward_hash" in info and (info["reward_hash"] != config.reward.digest or
                                  info["reward_revision"] != config.reward.revision):
        raise ValueError("Actor reward identity differs from its saved configuration")
    if info.get("algorithm", config.algorithm) != config.algorithm:
        raise ValueError("Actor algorithm differs from its saved configuration")
    deterministic = info["actor_spec"].get("architecture") == "deterministic_tanh_mlp_v1"
    if deterministic != (config.algorithm == "td3"):
        raise ValueError("Actor architecture does not match the selected algorithm")
    if info["actor_spec"]["observation_dim"] != config.observation_dim:
        raise ValueError("Actor observation layout differs from its saved configuration")
    scale = info.get("friction_scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 <= scale <= 1:
        raise ValueError("Invalid actor snapshot friction scale")
    return payload, {**sidecar, "checkpoint_path": str(path)}, config


def load_actor_snapshot(path, device="cpu"):
    from .algorithms import actor_from_spec
    payload, info, config = load_actor_payload(path, device=device)
    actor = actor_from_spec(payload["actor_spec"], device=device)
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor.eval()
    return actor, info, config


def write_training_checkpoint(path, payload, *, immutable=False):
    """Write a full learner checkpoint and checksum sidecar at an explicit path.

    The matching-actor checkpoint store uses immutable files in subdirectories;
    the ordinary periodic ``latest.pt`` writer keeps its replacement semantics.
    Readers must wait for the sidecar before treating either form as complete.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix != ".pt":
        raise ValueError("Learner checkpoint filename must end in .pt")
    if immutable and (path.exists() or path.with_suffix(".json").exists()):
        raise FileExistsError(f"Learner checkpoints are immutable: {path}")
    payload = {**payload, "schema_version": 1, "kind": "training"}
    _save_torch_atomic(path, _cpu_copy(payload), immutable=immutable)
    sidecar = {
        "schema_version": 1, "kind": "training", "checkpoint": path.name,
        "sha256": _sha256(path), "run_id": payload.get("run_id"),
        "checkpoint_id": payload.get("checkpoint_id"),
        "config_hash": payload.get("config_hash"),
        "transitions": payload.get("transitions"),
        "algorithm": payload.get("algorithm", payload.get("config", {}).get("algorithm", "sac")),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    if "evaluation_candidate" in payload:
        sidecar["evaluation_candidate"] = copy.deepcopy(payload["evaluation_candidate"])
    # Only the successful create-if-absent publisher reaches this write, and
    # the checkpoint cannot be consumed until the sidecar is complete.
    write_json_atomic(path.with_suffix(".json"), sidecar)
    return path


def publish_training_checkpoint(run_dir, payload, filename="latest.pt"):
    filename = Path(filename)
    if filename.name != str(filename) or filename.suffix != ".pt":
        raise ValueError("Learner checkpoint filename must be a .pt basename")
    path = Path(run_dir).resolve() / "checkpoints" / filename
    return write_training_checkpoint(path, payload)


def load_training_checkpoint(path, device="cpu"):
    path = Path(path).expanduser().resolve()
    sidecar = read_json(path.with_suffix(".json"))
    if sidecar.get("sha256") != _sha256(path):
        raise ValueError("Learner checkpoint checksum differs from its sidecar")
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("schema_version") != 1 or payload.get("kind") != "training":
        raise ValueError("Choose a full learner checkpoint from checkpoints/ for resume")
    if payload.get("config_hash") != config_hash(payload["config"]):
        raise ValueError("Learner configuration checksum is invalid")
    algorithm = payload["config"].get("algorithm", "sac")
    if payload.get("algorithm", algorithm) != algorithm or sidecar.get("algorithm", algorithm) != algorithm:
        raise ValueError("Learner algorithm differs from its saved configuration")
    # Older checkpoint sidecars did not contain all of these identity fields.
    # Verify every field that is present without changing their load contract.
    for key in ("checkpoint_id", "config_hash", "run_id", "transitions", "evaluation_candidate"):
        if key in sidecar and sidecar[key] != payload.get(key):
            raise ValueError(f"Learner checkpoint/metadata mismatch: {key}")
    return payload

