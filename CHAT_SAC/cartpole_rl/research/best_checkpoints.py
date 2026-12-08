"""Preserve evaluated actors together with their exact full learner state.

The learner captures and clones a candidate at the *actor snapshot boundary*,
before it continues learning.  A writer calls ``publish_evaluation_candidate``
after that immutable actor has been published.  Evaluation may start only once
both files are complete.  An improving result promotes those existing files;
it never captures the newer, still-running learner and labels it as the winner.

Best manifests and their checkpoint files are immutable history.  Small aliases
are the only replaceable files.  The one exception is disk-space pruning: the
large full learner file of a superseded pair that no alias names may be removed
(``training.keep_best_training_checkpoints``); its manifest and actor remain.  All paths in a manifest are relative to its run
directory, so copying or moving a run does not break a preserved pair.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import uuid

import torch

from .checkpoints import (
    _safe_name, _sha256, load_actor_payload, load_training_checkpoint,
    publish_pointer, read_json, write_json_atomic, write_training_checkpoint,
)
from .config import config_hash


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _json_value(value):
    """Compare JSON identities independently of tuple/list serialization."""
    return json.loads(json.dumps(value, allow_nan=False))


def _write_json_immutable(path, value):
    """Publish a complete JSON file atomically without replacing any history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from .atomic_io import temporary_sibling
    temporary = temporary_sibling(path)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _relative_file(root, value):
    """Resolve a manifest path while rejecting absolute paths and escapes."""
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Best checkpoint manifest paths must remain inside their run")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Best checkpoint manifest path escapes its run")
    return path


def _paths(run_dir, snapshot):
    root = Path(run_dir).expanduser().resolve()
    identifier = _safe_name(snapshot["checkpoint_id"])
    actor = root / "snapshots" / f"{identifier}.pt"
    supplied = Path(snapshot["checkpoint_path"]).resolve()
    if supplied != actor:
        raise ValueError("Evaluation candidate actor must belong to this run")
    return root, identifier, actor, root / "checkpoints" / "candidates" / f"{identifier}.pt"


def _validate_pair(actor_payload, actor_meta, learner):
    """Check the selected learner's actual actor tensors and exact identity."""
    if learner.get("schema_version") != 1 or learner.get("kind") != "training":
        raise ValueError("An evaluation candidate requires a full learner checkpoint")
    if (learner.get("config_hash") != config_hash(learner["config"]) or
            learner["config_hash"] != actor_meta["config_hash"]):
        raise ValueError("Candidate actor and learner configurations differ")
    for key in ("run_id", "transitions"):
        if learner.get(key) != actor_meta.get(key):
            raise ValueError(f"Candidate actor/learner identity mismatch: {key}")
    if learner.get("runtime_revision", 0) != actor_meta.get("runtime_revision", 0):
        raise ValueError("Candidate actor/learner runtime revision differs")
    curriculum = learner.get("curriculum_state", {})
    if curriculum.get("stage_index") != actor_meta.get("stage_index"):
        raise ValueError("Candidate actor/learner curriculum stage differs")
    context = learner.get("evaluation_context", {})
    if not isinstance(context, dict):
        raise ValueError("Candidate evaluation context must be an object")
    for key, value in context.items():
        if key not in actor_payload["metadata"] or _json_value(value) != _json_value(actor_payload["metadata"][key]):
            raise ValueError(f"Candidate actor/learner evaluation context differs: {key}")
    agent = learner.get("agent", {})
    algorithm = learner["config"].get("algorithm", "sac")
    state_tags = {"sac": "TorchRL SAC", "ppo": "PyTorch PPO",
                  "td3": "PyTorch TD3", "tqc": "PyTorch TQC",
                  "sac_lexicographic": "PyTorch SAC_LEXICOGRAPHIC", "d3po": "PyTorch D3PO"}
    if (algorithm not in state_tags or agent.get("algorithm") != state_tags[algorithm] or
            actor_meta.get("algorithm", "sac") != algorithm or
            learner.get("algorithm", algorithm) != algorithm):
        raise ValueError("Candidate actor and learner algorithms differ")
    if agent.get("actor_spec") != actor_payload["actor_spec"]:
        raise ValueError("Candidate actor/learner construction specifications differ")
    for key in ("gradient_updates", "actor_updates"):
        if agent.get(key, agent.get("gradient_updates", 0)) != actor_meta.get(key, 0):
            raise ValueError(f"Candidate actor/learner counter mismatch: {key}")
    if algorithm == "sac":
        prefix = "actor_network_params."
        loss = agent.get("loss", {})
        weights = {name[len(prefix):]: value for name, value in loss.items()
                   if name.startswith(prefix)}
    else:
        weights = agent.get("actor", {})
    actor_weights = actor_payload["actor_state_dict"]
    if not weights or set(weights) != set(actor_weights):
        raise ValueError(f"Candidate learner is missing the evaluated {algorithm.upper()} actor tensors")
    for name, value in actor_weights.items():
        captured = weights[name]
        if (not isinstance(captured, torch.Tensor) or captured.shape != value.shape or
                captured.dtype != value.dtype or
                not torch.equal(captured.detach().cpu(), value.detach().cpu())):
            raise ValueError(f"Candidate learner actor differs from evaluated actor: {name}")
    binding = learner.get("evaluation_candidate")
    if binding is not None:
        if (binding.get("snapshot_id") != actor_meta["checkpoint_id"] or
                binding.get("actor_sha256") != actor_meta["sha256"] or
                binding.get("identity") != _json_value(actor_payload["metadata"])):
            raise ValueError("Candidate learner binding differs from its evaluated actor")
    return True


def publish_evaluation_candidate(run_dir, snapshot_meta, learner_payload):
    """Publish a captured full checkpoint before requesting actor evaluation.

    ``learner_payload`` must already be cloned on the learner thread at exactly
    the same boundary as ``snapshot_meta``'s actor.  CUDA clones must be ready
    before calling this function in a writer thread.  Weight and counter checks
    reject accidentally supplying the learner state from a later update.

    Returns the actor metadata plus ``candidate_checkpoint_path``,
    ``candidate_checkpoint_sha256`` and ``candidate_manifest_path``.  Passing
    this result through the gate request state preserves the pairing.
    """
    root, identifier, actor_path, checkpoint = _paths(run_dir, snapshot_meta)
    manifest_path = root / "checkpoints" / "candidates" / f"{identifier}.candidate.json"
    best_path = root / "best" / f"{identifier}.json"
    if manifest_path.exists() or best_path.exists():
        raise FileExistsError(f"An evaluation candidate already exists: {identifier}")
    actor_payload, actor_meta, _ = load_actor_payload(actor_path)
    for key, value in actor_payload["metadata"].items():
        if key in snapshot_meta and _json_value(snapshot_meta[key]) != _json_value(value):
            raise ValueError(f"Candidate metadata differs from its published actor: {key}")
    _validate_pair(actor_payload, actor_meta, learner_payload)
    captured = {**learner_payload, "evaluation_candidate": {
        "schema_version": 1, "snapshot_id": identifier,
        "actor_sha256": actor_meta["sha256"],
        "identity": _json_value(actor_payload["metadata"]),
    }}
    write_training_checkpoint(checkpoint, captured, immutable=True)
    checkpoint_meta = read_json(checkpoint.with_suffix(".json"))
    manifest = {
        "schema_version": 1, "kind": "evaluation_candidate", "snapshot_id": identifier,
        "learner_checkpoint_id": captured.get("checkpoint_id"),
        "identity": _json_value(actor_payload["metadata"]),
        "actor": {"path": actor_path.relative_to(root).as_posix(), "sha256": actor_meta["sha256"]},
        "training": {"path": checkpoint.relative_to(root).as_posix(),
                     "sha256": checkpoint_meta["sha256"],
                     "includes_replay": "replay" in captured["agent"]},
        "created_utc": _utc(),
    }
    _write_json_immutable(manifest_path, manifest)
    return {**snapshot_meta, **actor_meta,
            "candidate_checkpoint_path": str(checkpoint),
            "candidate_checkpoint_sha256": checkpoint_meta["sha256"],
            "candidate_manifest_path": str(manifest_path)}


def _load_manifest_pair(root, manifest, *, device="cpu"):
    if manifest.get("schema_version") != 1 or manifest.get("kind") not in (
            "evaluation_candidate", "best_pair"):
        raise ValueError("Unsupported matched checkpoint manifest")
    identifier = _safe_name(manifest["snapshot_id"])
    actor_path = _relative_file(root, manifest["actor"]["path"])
    training_path = _relative_file(root, manifest["training"]["path"])
    if actor_path != root / "snapshots" / f"{identifier}.pt":
        raise ValueError("Matched checkpoint manifest identifies a different actor file")
    if actor_path == training_path:
        raise ValueError("Matched actor and learner checkpoint files must differ")
    for name, path in (("actor", actor_path), ("training", training_path)):
        if not path.is_file() or not path.with_suffix(".json").is_file():
            raise ValueError(f"Matched {name} checkpoint is incomplete")
        if manifest[name].get("sha256") != _sha256(path):
            raise ValueError(f"Matched {name} checkpoint checksum differs from its manifest")
    actor_payload, actor_meta, _ = load_actor_payload(actor_path, device=device)
    learner = load_training_checkpoint(training_path, device=device)
    if manifest.get("identity") != _json_value(actor_payload["metadata"]):
        raise ValueError("Matched checkpoint manifest identity differs from its actor")
    if manifest.get("learner_checkpoint_id") != learner.get("checkpoint_id"):
        raise ValueError("Matched checkpoint manifest identifies a different learner")
    if learner.get("evaluation_candidate") is None:
        raise ValueError("Matched learner checkpoint has no captured actor binding")
    _validate_pair(actor_payload, actor_meta, learner)
    if manifest["training"].get("includes_replay") != ("replay" in learner["agent"]):
        raise ValueError("Matched checkpoint replay declaration differs from its learner state")
    return {"actor_payload": actor_payload, "training_payload": learner,
            "actor_metadata": actor_meta, "manifest": manifest,
            "actor_path": str(actor_path), "training_checkpoint_path": str(training_path)}


def load_best_pair(path, *, device="cpu"):
    """Validate and load both members of an immutable best manifest or alias.

    A run directory selects ``best/latest.json``.  The returned
    ``training_checkpoint_path`` is a normal full checkpoint accepted by the
    existing resume command; ``training_payload`` includes its optimizers,
    environment/RNG state and saved replay without reconstructing an actor.
    """
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "best" / "latest.json"
    value = read_json(path)
    if value.get("kind") == "best_pair_pointer":
        name = value.get("manifest")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Best checkpoint alias must point inside its own directory")
        selected = path.parent / name
        if value.get("manifest_sha256") != _sha256(selected):
            raise ValueError("Best checkpoint manifest checksum differs from its alias")
        value = read_json(selected)
        path = selected
    if path.parent.name != "best" or value.get("kind") != "best_pair":
        raise ValueError("Choose an immutable best pair or an alias from best/")
    result = _load_manifest_pair(path.parent.parent, value, device=device)
    result["manifest_path"] = str(path)
    return result


def _copy_immutable(source, target):
    """Promote without duplicating a potentially large replay on one volume."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        # Cross-volume imports and some filesystems do not support hard links.
        # O_EXCL claims this immutable name without overwriting any history.
        # No pair alias is published until every copy and sidecar is complete.
        created = False
        try:
            with source.open("rb") as reader, target.open("xb") as writer:
                created = True
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
        except BaseException:
            if created:
                target.unlink(missing_ok=True)
            raise


def _best_alias_names(root, identifier, aliases):
    names = tuple(dict.fromkeys(_safe_name(name) for name in aliases))
    if any(name in (identifier, "latest") for name in names):
        raise ValueError("Best aliases cannot replace immutable history or the latest alias")
    for name in (*names, "best"):
        alias = root / "best" / f"{name}.json"
        if ((alias.is_file() and read_json(alias).get("kind") == "best_pair") or
                (root / "snapshots" / f"{name}.pt").exists()):
            raise ValueError("Best aliases cannot replace immutable checkpoint history")
    return names


def _publish_best_aliases(root, manifest_path, actor_meta, aliases):
    pointer = {"schema_version": 1, "kind": "best_pair_pointer",
               "snapshot_id": actor_meta["checkpoint_id"], "manifest": manifest_path.name,
               "manifest_sha256": _sha256(manifest_path),
               "transitions": actor_meta["transitions"],
               "gradient_updates": actor_meta["gradient_updates"],
               "actor_updates": actor_meta.get("actor_updates", 0),
               "published_utc": _utc()}
    write_json_atomic(root / "best" / "latest.json", pointer)
    publish_pointer(root, "best", actor_meta)
    for name in aliases:
        write_json_atomic(root / "best" / f"{name}.json", pointer)
        publish_pointer(root, name, actor_meta)


def _best_reference(root, manifest_path, manifest):
    return {"manifest_path": str(manifest_path), "snapshot_id": manifest["snapshot_id"],
            "run_id": manifest["identity"].get("run_id"),
            "learner_checkpoint_id": manifest["learner_checkpoint_id"],
            "actor_path": str(_relative_file(root, manifest["actor"]["path"])),
            "training_checkpoint_path": str(_relative_file(root, manifest["training"]["path"])),
            "training_checkpoint_sha256": manifest["training"]["sha256"],
            "relative_manifest_path": manifest_path.relative_to(root).as_posix(),
            "relative_actor_path": manifest["actor"]["path"],
            "relative_training_checkpoint_path": manifest["training"]["path"],
            "identity": copy.deepcopy(manifest["identity"]), "score": manifest.get("score")}


def prune_best_training_checkpoints(run_dir, keep_recent, *, dry_run=False):
    """Delete the large full learner files of superseded best pairs.

    Every pair named by any pointer in ``best/`` (``latest``, ``best_verified``,
    per-stage, archived reward/feasible aliases, ...) and the ``keep_recent``
    most recently promoted pairs keep their full learner checkpoint.  Older
    pairs keep their manifest (score, evaluation) and small actor snapshot, so
    their policies stay inspectable, but they can no longer be resumed from.
    ``keep_recent <= 0`` keeps everything.  Returns the removed paths (with
    ``dry_run``, the paths that would be removed; nothing is deleted).
    """
    if keep_recent <= 0:
        return []
    root = Path(run_dir).expanduser().resolve()
    directory = root / "best"
    if not directory.is_dir():
        return []
    manifests, named = [], set()
    for path in directory.glob("*.json"):
        try:
            value = read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        if value.get("kind") == "best_pair":
            manifests.append((path, value))
        elif value.get("kind") == "best_pair_pointer" and isinstance(value.get("manifest"), str):
            named.add(value["manifest"])
    manifests.sort(key=lambda item: (str(item[1].get("promoted_utc", "")),
                                     int((item[1].get("identity") or {}).get("transitions", 0) or 0)))
    keep = named | {path.name for path, _ in manifests[-keep_recent:]}
    store = root / "checkpoints" / "best"
    removed = []
    for path, manifest in manifests:
        if path.name in keep:
            continue
        try:
            training = _relative_file(root, manifest["training"]["path"])
        except (KeyError, TypeError, ValueError):
            continue
        # Only promoted copies are pruned; never a file outside the best store.
        if training.parent != store or not training.is_file():
            continue
        if not dry_run:
            training.unlink(missing_ok=True)
            training.with_suffix(".json").unlink(missing_ok=True)
        removed.append(training)
    return removed


def promote_best_pair(run_dir, snapshot_meta, evaluation_summary, *, aliases=(), score=None,
                      fixed_benchmark=False, keep_recent_training=0):
    """Preserve an improving candidate and publish complete pair/actor aliases.

    The caller decides whether the evaluation is a new best in its comparable
    stage/reward context.  This function checks its identity and completeness,
    then stores the evaluation separately from the originally captured learner
    state.  ``aliases`` are safe names such as ``best_stage_00`` or
    ``best_context_<digest>``.  ``best/latest.json`` and ``snapshots/best.json``
    always point to the most recently accepted best, not a cross-stage ranking.
    """
    root, identifier, _, checkpoint = _paths(run_dir, snapshot_meta)
    manifest_path = root / "best" / f"{identifier}.json"
    candidate_manifest = checkpoint.with_suffix(".candidate.json")
    alias_names = _best_alias_names(root, identifier, aliases)
    if manifest_path.exists():
        raise FileExistsError(f"Best checkpoint history is immutable: {manifest_path}")
    if not candidate_manifest.is_file():
        raise ValueError("Cannot promote an incomplete evaluation candidate")
    candidate = read_json(candidate_manifest)
    matched = _load_manifest_pair(root, candidate)
    actor_meta = matched["actor_metadata"]
    summary = copy.deepcopy(evaluation_summary)
    if summary.get("evaluation_complete") is not True or summary.get("deterministic") is not True:
        raise ValueError("Best promotion requires a complete deterministic evaluation of this actor")
    if "state_restart_state" in matched["training_payload"]:
        from .evaluation_origins import normal_start_problem
        problem = normal_start_problem(summary)
        if problem is not None:
            raise ValueError(f"Restart-enabled best promotion requires normal-start evaluation: {problem}")
    if fixed_benchmark:
        if (summary.get("gate_eligible") is not False or summary.get("purpose") != "adr_benchmark" or
                summary.get("source_checkpoint_id") != identifier or
                summary.get("source_config_hash") != actor_meta["config_hash"] or
                summary.get("source_snapshot_sha256") != actor_meta["sha256"] or
                not actor_meta.get("benchmark_fingerprint") or
                summary.get("benchmark_fingerprint") != actor_meta["benchmark_fingerprint"] or
                not summary.get("benchmark_config_hash")):
            raise ValueError("Fixed benchmark provenance does not bind this source actor and task")
    else:
        if summary.get("checkpoint_id") != identifier or summary.get("config_hash") != actor_meta["config_hash"]:
            raise ValueError("Best promotion requires a complete deterministic evaluation of this actor")
        for key in ("friction_scale", "stage_index", "runtime_revision", "reward_revision", "reward_hash"):
            if key in summary and summary[key] != actor_meta.get(key):
                raise ValueError(f"Best evaluation/actor identity mismatch: {key}")
    if "evaluation_seeds" in actor_meta and summary.get("seeds") != actor_meta["evaluation_seeds"]:
        raise ValueError("Best evaluation seeds differ from the captured actor's reserved seeds")
    # Validate the manifest's serializability before publishing any new files.
    json.dumps(summary, allow_nan=False)
    if score is not None:
        score = list(score)
        json.dumps(score, allow_nan=False)
    promoted = root / "checkpoints" / "best" / checkpoint.name
    _copy_immutable(checkpoint, promoted)
    _copy_immutable(checkpoint.with_suffix(".json"), promoted.with_suffix(".json"))
    manifest = {**candidate, "kind": "best_pair",
                "training": {**candidate["training"], "path": promoted.relative_to(root).as_posix()},
                "evaluation_summary": summary, "promoted_utc": _utc(), "score": score}
    _write_json_immutable(manifest_path, manifest)
    _publish_best_aliases(root, manifest_path, actor_meta, alias_names)
    # The promoted checkpoint and sidecar have independent directory entries.
    # Their history remains intact when the transient names are removed.
    checkpoint.unlink()
    checkpoint.with_suffix(".json").unlink()
    candidate_manifest.unlink()
    try:
        # Best effort: a pruning problem must never undo a complete promotion.
        prune_best_training_checkpoints(root, keep_recent_training)
    except OSError as error:
        print(f"[disk warning] Could not prune superseded best checkpoints: {error}", flush=True)
    return _best_reference(root, manifest_path, manifest)


def import_best_pair(source_manifest, run_dir, *, aliases=()):
    """Import one verified best pair when resuming into a fresh run directory.

    Actor, full learner, sidecars and immutable manifest retain their exact
    bytes, original IDs, evaluation score and capture time.  Only destination
    aliases are newly written.  The returned reference uses destination paths;
    importing the same pair again is harmless, but different existing history
    is never replaced.  This does not alter the resumed learner's tensors or
    count the historical evaluation as a new curriculum gate.
    """
    matched = load_best_pair(source_manifest)
    manifest = matched["manifest"]
    root = Path(run_dir).expanduser().resolve()
    identifier = manifest["snapshot_id"]
    names = _best_alias_names(root, identifier, aliases)
    source_path = Path(matched["manifest_path"])
    destination = root / "best" / source_path.name
    copies = []
    for key, source_key in (("actor", "actor_path"), ("training", "training_checkpoint_path")):
        source = Path(matched[source_key])
        target = _relative_file(root, manifest[key]["path"])
        copies.extend(((source, target), (source.with_suffix(".json"), target.with_suffix(".json"))))
    copies.append((source_path, destination))
    # Check every occupied name before adding any destination file.  A retry
    # can reuse identical partial copies after an interrupted import.
    for source, target in copies:
        if target.exists() and (not target.is_file() or _sha256(source) != _sha256(target)):
            raise FileExistsError(f"Cannot replace different best checkpoint history: {target}")
    for source, target in copies:
        if not target.exists():
            _copy_immutable(source, target)
    actor_meta = {**matched["actor_metadata"],
                  "checkpoint_path": str(_relative_file(root, manifest["actor"]["path"]))}
    _publish_best_aliases(root, destination, actor_meta, names)
    return {**_best_reference(root, destination, manifest),
            "source_snapshot_id": identifier, "source_run_id": manifest["identity"].get("run_id"),
            "source_manifest_sha256": _sha256(source_path), "imported_utc": _utc()}


def discard_evaluation_candidate(run_dir, snapshot_meta):
    """Remove only a nonwinning transient full checkpoint; never best history."""
    root, identifier, _, checkpoint = _paths(run_dir, snapshot_meta)
    if (root / "best" / f"{identifier}.json").exists():
        return False
    checkpoint.unlink(missing_ok=True)
    checkpoint.with_suffix(".json").unlink(missing_ok=True)
    checkpoint.with_suffix(".candidate.json").unlink(missing_ok=True)
    return True


__all__ = ["publish_evaluation_candidate", "promote_best_pair", "import_best_pair",
           "discard_evaluation_candidate", "load_best_pair", "prune_best_training_checkpoints"]
