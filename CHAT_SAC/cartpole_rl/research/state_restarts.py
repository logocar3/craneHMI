"""Prioritized restart distribution over an archive of visited simulator states.

Ordinary replay reuses recorded transitions. A restart instead begins a new
training episode from a saved simulator state, producing new transitions
with the current policy (Tavakoli et al., "Exploring Restart Distributions").
This is a small archive-and-return mechanism, not a full Go-Explore system.

Quality, cells, visit penalty and default probabilities are application
design choices, not published optimal settings. Archive tensors live on the
CPU; only selected rows move to the simulator device. ``phi = 0`` is upright.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .restart_config import StateRestartConfig

ARCHIVE_VERSION = 1
LOG_FLOOR = -700.0


def wrap_angle(phi):
    """Wrap to [-pi, pi)."""
    return (phi + math.pi) % (2.0 * math.pi) - math.pi


def quality_scores(settings: StateRestartConfig, state: torch.Tensor) -> torch.Tensor:
    """Physical quality in [0, 1] from rows of [x, v, phi, omega]."""
    x, v, phi, omega = (state[..., index].to(torch.float64) for index in range(4))
    features = torch.stack(((1.0 + torch.cos(phi)) / 2.0,
                            torch.exp(-x.abs() / settings.position_scale),
                            torch.exp(-v.abs() / settings.velocity_scale),
                            torch.exp(-omega.abs() / settings.angular_velocity_scale)), -1)
    weights = torch.tensor(settings.quality_weights, dtype=torch.float64, device=state.device)
    return (features * weights).sum(-1) / weights.sum()


def state_cells(settings: StateRestartConfig, state: torch.Tensor) -> torch.Tensor:
    values = state.to(torch.float64).clone()
    values[..., 2] = wrap_angle(values[..., 2])
    widths = torch.tensor(settings.cell_widths, dtype=torch.float64, device=state.device)
    return torch.floor(values / widths).to(torch.int64)


def entry_log_weight(settings: StateRestartConfig, quality: float, visits: int) -> float:
    return (settings.priority_exponent * math.log(min(1.0, quality + 1e-8))
            - settings.visit_penalty * math.log1p(visits))


def entry_weight(settings: StateRestartConfig, quality: float, visits: int) -> float:
    return math.exp(max(LOG_FLOOR, entry_log_weight(settings, quality, visits)))


class PrioritizedRestartArchive:
    """One representative state per cell, sampled by quality and novelty."""

    def __init__(self, settings: StateRestartConfig, *, training_seed: int, context: str):
        self.settings = settings.validate()
        self.effective_seed = settings.effective_seed(training_seed)
        self.rng = np.random.Generator(np.random.PCG64(self.effective_seed))
        self.context = context
        self.entries: dict[int, dict[str, Any]] = {}
        self.cells: dict[tuple[int, ...], int] = {}
        self.next_id = 0
        self.captures = self.admitted = self.replaced = self.evicted = self.rejected = 0
        self.selections = 0
        self._version = 0
        self._cache_key = None
        self._cache = None

    # -- bookkeeping -----------------------------------------------------
    def __len__(self):
        return len(self.entries)

    def _changed(self):
        self._version += 1
        self._cache_key = self._cache = None

    def clear(self):
        if self.entries:
            self.entries.clear()
            self.cells.clear()
            self._changed()

    def set_context(self, context: str) -> int:
        """Adopt a new task context; incompatible entries are discarded."""
        if context == self.context:
            return 0
        removed = len(self.entries)
        self.context = context
        self.clear()
        self._changed()
        return removed

    def weight(self, entry):
        return entry_weight(self.settings, entry["quality"], entry["visits"])

    # -- capture ---------------------------------------------------------
    def capture(self, env, *, source_transition: int, required_remaining_steps: int) -> dict[str, int]:
        """Archive up to ``max_candidates_per_capture`` eligible rows."""
        settings = self.settings
        self.captures += 1
        eligible = env.restart_eligible(required_remaining_steps=required_remaining_steps,
                                        extra_clearance=settings.extra_clearance)
        state = env.simulator.state
        quality = quality_scores(settings, state)
        eligible = eligible & (quality >= settings.min_quality)
        rows = torch.nonzero(eligible).flatten()
        stats = {"eligible": int(rows.numel()), "copied": 0, "admitted": 0, "replaced": 0, "evicted": 0}
        if not rows.numel():
            return stats
        cells = state_cells(settings, state[rows]).cpu().tolist()
        qualities = quality[rows].cpu().tolist()
        steps = env._steps[rows].cpu().tolist()
        row_list = rows.cpu().tolist()
        best: dict[tuple, tuple] = {}
        for row, cell, q, step in zip(row_list, cells, qualities, steps):
            cell = tuple(cell)
            current = best.get(cell)
            if current is None or (q, -step, -row) > (current[1], -current[2], -current[0]):
                best[cell] = (row, q, step)
        candidates = sorted(((cell, *value) for cell, value in best.items()),
                            key=lambda item: (item[0] in self.cells, -item[2], item[1]))
        for cell, row, q, step in candidates:
            if stats["copied"] >= settings.max_candidates_per_capture:
                break
            existing = self.cells.get(cell)
            if existing is not None:
                entry = self.entries[existing]
                if q > entry["quality"] or (q == entry["quality"] and step < entry["start_step"]):
                    self._install(cell, env, row, q, step, source_transition, replace_id=existing)
                    stats["copied"] += 1; stats["replaced"] += 1; self.replaced += 1
                continue
            if len(self.entries) >= settings.capacity:
                candidate_weight = entry_weight(settings, q, 0)
                weakest = min(self.entries.values(), key=lambda item: (self.weight(item), item["id"]))
                if candidate_weight < self.weight(weakest):
                    self.rejected += 1
                    continue
                self._remove(weakest["id"])
                stats["evicted"] += 1; self.evicted += 1
            self._install(cell, env, row, q, step, source_transition)
            stats["copied"] += 1; stats["admitted"] += 1; self.admitted += 1
        return stats

    def _install(self, cell, env, row, quality, step, source_transition, *, replace_id=None):
        snapshot = env.capture_restart_state(int(row), context=self.context)
        if replace_id is not None:
            self._remove(replace_id)
        entry = {"id": self.next_id, "cell": tuple(int(v) for v in cell), "quality": float(quality),
                 "visits": 0, "source_transition": int(source_transition), "start_step": int(step),
                 "snapshot": snapshot}
        self.next_id += 1
        self.entries[entry["id"]] = entry
        self.cells[entry["cell"]] = entry["id"]
        self._changed()

    def _remove(self, identifier):
        entry = self.entries.pop(identifier)
        del self.cells[entry["cell"]]
        self._changed()

    # -- selection -------------------------------------------------------
    def compatible(self, env):
        """Entries restorable under the environment's current ranges (cached)."""
        key = (self._version, self.context, env.simulator.range_version,
               repr(env.simulator.parameter_randomization))
        if self._cache_key != key:
            self._cache = [identifier for identifier, entry in self.entries.items()
                           if env.restart_state_problem(entry["snapshot"], context=self.context) is None]
            self._cache_key = key
        return self._cache

    def select(self, env):
        """Choose one compatible entry, or None. Increments its visit count."""
        identifiers = self.compatible(env)
        if not identifiers:
            return None
        if self.rng.random() < self.settings.uniform_fraction:
            choice = identifiers[int(self.rng.integers(len(identifiers)))]
        else:
            logs = np.array([entry_log_weight(self.settings, self.entries[i]["quality"], self.entries[i]["visits"])
                             for i in identifiers], dtype=np.float64)
            logs = np.maximum(logs, LOG_FLOOR)
            weights = np.exp(logs - logs.max())
            choice = identifiers[int(self.rng.choice(len(identifiers), p=weights / weights.sum()))]
        entry = self.entries[choice]
        entry["visits"] += 1
        self.selections += 1
        # Visit counts change weights only; compatibility is unchanged.
        return entry

    # -- persistence -----------------------------------------------------
    def state_dict(self):
        return {"version": ARCHIVE_VERSION, "settings": self.settings.to_dict(),
                "effective_seed": self.effective_seed, "context": self.context,
                "rng_state": self.rng.bit_generator.state, "next_id": self.next_id,
                "counters": {name: getattr(self, name) for name in
                             ("captures", "admitted", "replaced", "evicted", "rejected", "selections")},
                "entries": [{**entry, "cell": list(entry["cell"]),
                             "snapshot": _cpu_tree(entry["snapshot"])}
                            for entry in sorted(self.entries.values(), key=lambda item: item["id"])]}

    def load_state_dict(self, state, env):
        """Validate everything, then install. Tensors are normalized to CPU."""
        if not isinstance(state, dict) or state.get("version") != ARCHIVE_VERSION:
            raise ValueError("Unsupported restart archive state")
        if state.get("settings") != self.settings.to_dict():
            raise ValueError("Restart archive settings differ from this run's configuration")
        if state.get("effective_seed") != self.effective_seed:
            raise ValueError("Restart archive seed differs from this run's configuration")
        next_id = state.get("next_id")
        if isinstance(next_id, bool) or not isinstance(next_id, int) or next_id < 0:
            raise ValueError("Invalid restart archive next_id")
        counters = state.get("counters", {})
        for name in ("captures", "admitted", "replaced", "evicted", "rejected", "selections"):
            value = counters.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid restart archive counter {name}")
        entries = state.get("entries")
        if not isinstance(entries, list) or len(entries) > self.settings.capacity:
            raise ValueError("Restart archive entries exceed capacity")
        context = state.get("context")
        same_context = context == self.context
        installed, cells = {}, {}
        for raw in entries:
            entry = dict(raw)
            identifier = entry.get("id")
            if (isinstance(identifier, bool) or not isinstance(identifier, int) or not 0 <= identifier < next_id
                    or identifier in installed):
                raise ValueError("Invalid or duplicate restart archive entry id")
            cell = tuple(entry.get("cell", ()))
            if len(cell) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in cell) or cell in cells:
                raise ValueError("Invalid or duplicate restart archive cell")
            for name in ("visits", "source_transition", "start_step"):
                value = entry.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"Invalid restart archive {name}")
            snapshot = _cpu_tree(entry.get("snapshot"))
            problem = env.restart_state_problem(snapshot, require_current_ranges=False, context=context)
            if problem is not None:
                raise ValueError(f"Invalid archived restart state: {problem}")
            physical = snapshot["simulator"]["state"]
            expected_quality = float(quality_scores(self.settings, physical[None])[0])
            if not math.isclose(expected_quality, entry.get("quality", -1.0), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("Archived restart quality does not match its saved physical state")
            if tuple(state_cells(self.settings, physical[None])[0].tolist()) != cell:
                raise ValueError("Archived restart cell does not match its saved physical state")
            if int(snapshot["environment"]["_steps"]) != entry["start_step"]:
                raise ValueError("Archived restart start step differs from its saved clock")
            entry.update(cell=cell, snapshot=snapshot, quality=expected_quality)
            installed[identifier] = entry
            cells[cell] = identifier
        rng = np.random.Generator(np.random.PCG64(self.effective_seed))
        rng.bit_generator.state = state["rng_state"]
        self.rng = rng
        self.next_id = next_id
        for name in counters:
            setattr(self, name, counters[name])
        self.context = context
        self.entries, self.cells = installed, cells
        self._changed()
        if not same_context:
            # A changed task identity (e.g. reward revision) clears the archive.
            self.set_context(env.restart_context())


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


__all__ = ["PrioritizedRestartArchive", "quality_scores", "state_cells", "entry_weight", "wrap_angle"]
