"""Resolve published best-checkpoint references without importing the learner.

The dashboard reads only small JSON files. The training process subsequently
checks the checkpoint bytes and tensors through its normal resume loader.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _json(path: Path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"A complete best-checkpoint publication is unavailable: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Best-checkpoint metadata must be an object: {path.name}")
    return value


def _inside(root: Path, value, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"The best pair has no {label} path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"The best pair's {label} path must stay inside its run")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"The best pair's {label} path escapes its run")
    return path


def best_checkpoint_reference(source: str | Path) -> dict:
    """Return a frozen best actor/checkpoint selection using JSON alone.

    ``source`` may be a run directory, ``best/latest.json``, another alias, or
    an immutable ``best/<snapshot_id>.json``. Published hashes and identity
    fields are checked against the small sidecars without loading or hashing
    the potentially large replay-containing checkpoint on the GUI thread.
    """
    source = Path(source).expanduser().resolve()
    path = source / "best" / "latest.json" if source.is_dir() else source
    if path.parent.name != "best":
        raise ValueError("Select a run directory or a JSON reference from its best/ directory")
    root = path.parent.parent.resolve()
    if not path.resolve().is_relative_to(root):
        raise ValueError("The best-checkpoint reference escapes its run")
    value = _json(path)
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported best-checkpoint reference version")
    if value.get("kind") == "best_pair_pointer":
        name = value.get("manifest")
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("The best-checkpoint alias must identify a manifest in best/")
        path = _inside(root, "best/" + name, label="manifest")
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise ValueError("The best-checkpoint alias does not have a complete manifest yet") from error
        if hashlib.sha256(raw).hexdigest() != value.get("manifest_sha256"):
            raise ValueError("The best-checkpoint manifest checksum differs from its alias")
        pointer = value
        value = _json(path)
        if pointer.get("snapshot_id") != value.get("snapshot_id"):
            raise ValueError("The best-checkpoint alias identifies a different snapshot")
    if value.get("schema_version") != 1 or value.get("kind") != "best_pair":
        raise ValueError("Select a published best actor and full-checkpoint pair")
    identifier = value.get("snapshot_id")
    if not isinstance(identifier, str) or Path(identifier).name != identifier or identifier in ("", ".", ".."):
        raise ValueError("The best pair has an invalid snapshot identity")
    identity = value.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("The best pair is missing its captured identity")
    paths = {}
    for role in ("actor", "training"):
        reference = value.get(role)
        if not isinstance(reference, dict):
            raise ValueError(f"The best pair is missing its {role} reference")
        selected = _inside(root, reference.get("path"), label=role)
        if selected.suffix != ".pt" or not selected.is_file():
            hint = ""
            if role == "training":
                hint = (" (the run was pruned: flag runs as saved in Run manager to keep them resumable)"
                        if (root / "PRUNED.json").is_file() else
                        " (superseded best pairs keep only their actor; choose a newer or aliased best)")
            raise ValueError(f"The best pair's {role} checkpoint is unavailable{hint}")
        sidecar = _json(selected.with_suffix(".json"))
        expected_hash = reference.get("sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64 or sidecar.get("sha256") != expected_hash:
            raise ValueError(f"The best pair's {role} checksum differs from its publication")
        if role == "actor":
            if selected != root / "snapshots" / f"{identifier}.pt":
                raise ValueError("The best pair identifies a different actor file")
            if sidecar.get("checkpoint_id") != identifier:
                raise ValueError("The best pair's actor identity differs from its publication")
        else:
            if sidecar.get("kind") != "training" or sidecar.get("checkpoint_id") != value.get("learner_checkpoint_id"):
                raise ValueError("The best pair does not identify a matching full learner checkpoint")
            for key in ("run_id", "transitions", "config_hash"):
                if sidecar.get(key) != identity.get(key):
                    raise ValueError(f"The best pair's learner {key} differs from the evaluated actor")
        paths[role] = selected
    if paths["actor"] == paths["training"]:
        raise ValueError("A best pair must contain separate actor and full learner checkpoint files")
    return {"run_dir": root, "manifest_path": path, "snapshot_id": identifier,
            "actor_path": paths["actor"], "training_checkpoint_path": paths["training"],
            "identity": dict(identity),
            "includes_replay": value["training"].get("includes_replay", False)}


__all__ = ["best_checkpoint_reference"]
