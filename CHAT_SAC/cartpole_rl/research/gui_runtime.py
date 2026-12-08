"""Small isolated jobs for the research GUI.

Torch inference and bulk reward recomputation run in separate Python processes.
Only complete result files are consumed by Qt; jobs never touch learner state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import traceback
import uuid

import numpy as np

from .atomic_io import cleanup_temporary, replace_file, write_json_atomic


def write_json(path, value):
    write_json_atomic(path, value)


def _run_job(spec):
    operation = spec["operation"]
    output = Path(spec["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if operation == "slice":
        # Import inside the subprocess only: model construction/CPU threading
        # cannot change a different GUI task's RNG or Torch settings.
        from .viewer import compute_policy_slice
        result = compute_policy_slice(
            Path(spec["snapshot"]), points=int(spec["points"]),
            fixed_history=None if spec.get("history") is None else np.asarray(spec["history"], dtype=np.float32),
            history_metadata=spec.get("history_metadata"),
            time_fraction=spec.get("time_fraction", 0.0),
        )
        arrays = {key: result.pop(key) for key in ("x", "phi", "action_voltage")}
        target = output / "slice.npz"
        temporary = output / f".slice.{uuid.uuid4().hex}.npz.tmp"
        try:
            with temporary.open("xb") as handle:
                np.savez_compressed(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            replace_file(temporary, target)
        finally:
            cleanup_temporary(temporary)
        return {"status": "complete", "operation": operation, "arrays": str(target), **result}
    if operation == "rescore":
        from .replay import load_episode, recompute_episode_rewards
        from .rewards import RewardConfig
        reward = RewardConfig(**spec["reward"])
        paths, summaries, errors = [], [], []
        for index, source in enumerate(spec["episodes"]):
            try:
                source_path = Path(source)
                target = output / "replays" / f"{index:04d}_{source_path.stem}.npz"
                result = recompute_episode_rewards(source_path, reward, target)
                record = load_episode(result)
                paths.append(str(result))
                summaries.append({"source": str(source_path), "output": str(result),
                                  "return": float(np.sum(record.arrays["reward"], dtype=np.float64)),
                                  "steps": record.sample_count - 1,
                                  "seconds": float(record.arrays["t"][-1] - record.arrays["t"][0])})
            except Exception as error:
                errors.append({"source": str(source), "error": f"{type(error).__name__}: {error}"})
        return {"status": "complete" if paths else "failed", "operation": operation,
                "episodes": paths, "summaries": summaries, "errors": errors,
                "reward": reward.to_dict(), "error": "No episode could be rescored" if not paths else None}
    raise ValueError(f"Unknown GUI operation: {operation}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args(argv)
    spec = json.loads(args.job.read_text(encoding="utf-8"))
    output = Path(spec["output"])
    try:
        result = _run_job(spec)
        result["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "result.json", result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result["status"] == "complete" else 1
    except Exception as error:
        traceback.print_exc()
        write_json(output / "result.json", {"status": "failed", "operation": spec.get("operation"),
                                            "error": f"{type(error).__name__}: {error}",
                                            "completed_utc": datetime.now(timezone.utc).isoformat()})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
