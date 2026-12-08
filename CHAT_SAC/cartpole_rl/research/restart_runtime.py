"""Learner-only orchestration of prioritized state restarts.

Owns active-row restart provenance, capture scheduling in aggregate
transitions, the normal/archive start mixture and per-origin statistics.
Independent evaluation never creates or consults this object.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .restart_config import StateRestartConfig, required_remaining_steps
from .state_restarts import PrioritizedRestartArchive

RUNTIME_VERSION = 1
# Columns: transitions, completed episodes, return sum, successes, boundary failures.
_STAT_FIELDS = ("transitions", "episodes", "return_sum", "successes", "boundary_failures")


class StateRestartRuntime:
    def __init__(self, settings: StateRestartConfig, env, *, training_seed: int, device,
                 transitions: int = 0, external_context=None):
        self.settings = settings.validate()
        if not settings.enabled:
            raise ValueError("StateRestartRuntime requires state_restarts.enabled")
        self.device = torch.device(device)
        self.external_context = external_context
        self.env = env
        self.archive = PrioritizedRestartArchive(settings, training_seed=training_seed,
                                                 context=env.restart_context(external_context))
        self.next_capture = max(int(transitions), int(settings.warmup_transitions))
        self._allocate(env.num_envs)
        self.cumulative = torch.zeros((2, len(_STAT_FIELDS)), dtype=torch.float64, device=self.device)
        self.interval = torch.zeros_like(self.cumulative)
        self.normal_starts = self.archive_starts = 0
        self.context_resets = self.discarded_partial_episodes = 0
        self.last_restart = None
        self.last_capture = None

    def _allocate(self, rows):
        self.origin = torch.zeros(rows, dtype=torch.bool, device=self.device)
        self.start_step = torch.zeros(rows, dtype=torch.int64, device=self.device)
        self.source_transition = torch.full((rows,), -1, dtype=torch.int64, device=self.device)

    # -- environment lifecycle ------------------------------------------
    def _required_remaining(self, env):
        return required_remaining_steps(self.settings, success_hold_seconds=env.success_hold_seconds,
                                        control_dt=env.sim_config.control_dt)

    def attach(self, env, *, partial_episodes_discarded: bool):
        """Use a new or fully reset environment (stage change, reward edit).

        Every row restarts as an ordinary episode. Compatible archive entries
        survive; a changed task identity clears the archive.
        """
        if partial_episodes_discarded:
            self.context_resets += 1
            self.discarded_partial_episodes += int(self.env.num_envs)
        self.env = env
        if env.num_envs != self.origin.numel():
            self._allocate(env.num_envs)
        self.origin.zero_(); self.start_step.zero_(); self.source_transition.fill_(-1)
        self.archive.set_context(env.restart_context(self.external_context))

    # -- collection hooks (order matters; see runner._collect) -----------
    def label(self, following):
        """Provenance of the episode that produced this real transition."""
        following["restart_origin"] = self.origin[:, None].clone()
        following["restart_start_step"] = self.start_step[:, None].clone()
        following["restart_source_transition"] = self.source_transition[:, None].clone()

    def account(self, following, *, success):
        done = following["done"].reshape(-1)
        archived = self.origin
        boundary = (following["rail_hit"] | following["clearance_violation"]).reshape(-1)
        returns = following["episode_return"].reshape(-1).to(torch.float64)
        success = success.reshape(-1)
        rows = []
        for mask in (~archived, archived):
            ended = done & mask
            rows.append(torch.stack((mask.sum().to(torch.float64), ended.sum().to(torch.float64),
                                     (returns * ended).sum(), (success & ended).sum().to(torch.float64),
                                     (boundary & ended).sum().to(torch.float64))))
        values = torch.stack(rows)
        self.cumulative += values
        self.interval += values

    def capture_if_due(self, env, transitions_after_step: int):
        if transitions_after_step < self.next_capture:
            return None
        every = self.settings.capture_every_transitions
        while self.next_capture <= transitions_after_step:
            self.next_capture += every
        self.last_capture = self.archive.capture(env, source_transition=int(transitions_after_step),
                                                 required_remaining_steps=self._required_remaining(env))
        return self.last_capture

    def after_reset(self, env, done_mask, transitions_after_step: int):
        """Label reset rows normal, then try archived starts. Returns restored rows."""
        self.origin = self.origin & ~done_mask
        self.start_step = torch.where(done_mask, 0, self.start_step)
        self.source_transition = torch.where(done_mask, -1, self.source_transition)
        rows = torch.nonzero(done_mask).flatten().cpu().tolist()
        if not rows:
            return []
        restored = []
        eligible = transitions_after_step >= self.settings.warmup_transitions and len(self.archive)
        for row in rows:
            if not eligible or self.archive.rng.random() >= self.settings.probability:
                self.normal_starts += 1
                continue
            entry = self.archive.select(env)
            if entry is None:
                self.normal_starts += 1
                continue
            env.restore_restart_state(int(row), entry["snapshot"], return_output=False,
                                      context=self.archive.context)
            self.origin[row] = True
            self.start_step[row] = entry["start_step"]
            self.source_transition[row] = entry["source_transition"]
            self.archive_starts += 1
            restored.append(row)
            dt = env.sim_config.control_dt
            self.last_restart = {
                "archive_id": entry["id"], "source_episode_id": entry["snapshot"]["source_episode_id"],
                "episode_id": int(env.simulator.episode_ids[row].item()),
                "source_transition": entry["source_transition"],
                "source_range_version": entry["snapshot"]["range_version"],
                "current_range_version": int(env.simulator.range_version),
                "start_step": entry["start_step"], "start_seconds": entry["start_step"] * dt,
                "remaining_seconds": (env.max_steps - entry["start_step"]) * dt,
                "learner_transition": int(transitions_after_step)}
        return restored

    def normal_ended(self, done):
        """Completed episodes that executed the original task from time zero."""
        return done.reshape(-1) & ~self.origin

    # -- telemetry -------------------------------------------------------
    @staticmethod
    def _summary(values):
        transitions, episodes, total, successes, boundary = values
        result = {"transitions": int(transitions), "episodes": int(episodes),
                  "successes": int(successes), "boundary_failures": int(boundary),
                  "mean_return": total / episodes if episodes else None,
                  "success_rate": successes / episodes if episodes else None,
                  "boundary_rate": boundary / episodes if episodes else None}
        return result

    def status(self):
        cumulative = self.cumulative.cpu().tolist()
        normal, archive = self._summary(cumulative[0]), self._summary(cumulative[1])
        starts = self.normal_starts + self.archive_starts
        transitions = normal["transitions"] + archive["transitions"]
        return {"enabled": True, "method": "prioritized_restart_distribution",
                "probability": self.settings.probability, "archive_size": len(self.archive),
                "capacity": self.settings.capacity, "normal": normal, "archive": archive,
                "normal_starts": self.normal_starts, "archive_starts": self.archive_starts,
                "archive_start_episode_fraction": self.archive_starts / starts if starts else None,
                "archive_transition_fraction": archive["transitions"] / transitions if transitions else None,
                "context_resets": self.context_resets,
                "discarded_partial_episodes": self.discarded_partial_episodes,
                "archive_selections": self.archive.selections, "archive_captures": self.archive.captures,
                "next_capture_transition": self.next_capture,
                "last_restart": self.last_restart,
                "evaluation_start_distribution": "normal_only",
                "archive_return_semantics": "remaining episode suffix only"}

    def interval_metrics(self):
        values = self.interval.cpu().tolist()
        normal, archive = self._summary(values[0]), self._summary(values[1])
        self.interval.zero_()
        metrics = {"training/archive_episode_return": archive["mean_return"],
                   "training/archive_final_success_rate": archive["success_rate"],
                   "training/normal_completed_episodes": normal["episodes"],
                   "training/archive_completed_episodes": archive["episodes"],
                   "state_restarts/archive_size": len(self.archive),
                   "state_restarts/archive_starts": self.archive_starts,
                   "state_restarts/normal_starts": self.normal_starts}
        for origin, summary in (("normal", normal), ("archive", archive)):
            for key, value in summary.items():
                metrics[f"state_restarts/{origin}/{key}"] = value
        return metrics

    # -- persistence -----------------------------------------------------
    def state_dict(self):
        return {"version": RUNTIME_VERSION, "settings": self.settings.to_dict(),
                "external_context": self.external_context, "archive": self.archive.state_dict(),
                "next_capture": self.next_capture,
                "origin": self.origin.cpu().clone(), "start_step": self.start_step.cpu().clone(),
                "source_transition": self.source_transition.cpu().clone(),
                "cumulative": self.cumulative.cpu().clone(),
                "normal_starts": self.normal_starts, "archive_starts": self.archive_starts,
                "context_resets": self.context_resets,
                "discarded_partial_episodes": self.discarded_partial_episodes,
                "last_restart": self.last_restart}

    def load_state_dict(self, state, env, *, environment_restored: bool):
        """Restore after the simulator so entries validate against its live state."""
        if not isinstance(state, dict) or state.get("version") != RUNTIME_VERSION:
            raise ValueError("Unsupported state-restart runtime state")
        if state.get("settings") != self.settings.to_dict():
            raise ValueError("state_restarts settings differ from the checkpoint; start a new experiment")
        if state.get("external_context") != self.external_context:
            raise ValueError("State-restart external context differs from the checkpoint")
        next_capture = state.get("next_capture")
        for name in ("normal_starts", "archive_starts", "context_resets", "discarded_partial_episodes"):
            value = state.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid state-restart counter {name}")
        if isinstance(next_capture, bool) or not isinstance(next_capture, int) or next_capture < 0:
            raise ValueError("Invalid state-restart next capture transition")
        cumulative = state.get("cumulative")
        if (not torch.is_tensor(cumulative) or cumulative.shape != self.cumulative.shape
                or not bool(torch.isfinite(cumulative).all()) or bool((cumulative[:, [0, 1, 3, 4]] < 0).any())):
            raise ValueError("Invalid cumulative state-restart statistics")
        cumulative = cumulative.to("cpu", torch.float64)
        if (cumulative[:, 3] > cumulative[:, 1]).any() or (cumulative[:, 4] > cumulative[:, 1]).any():
            raise ValueError("Inconsistent cumulative state-restart statistics")
        rows = env.num_envs
        origin, start, source = (state.get(name) for name in ("origin", "start_step", "source_transition"))
        if environment_restored:
            if (not all(torch.is_tensor(item) and item.shape == (rows,) for item in (origin, start, source))
                    or origin.dtype != torch.bool or start.dtype != torch.int64 or source.dtype != torch.int64):
                raise ValueError("Invalid active-row restart provenance")
            origin, start, source = origin.cpu(), start.cpu(), source.cpu()
            clocks = env._steps.cpu()
            normal = ~origin
            if (start > clocks).any():
                raise ValueError("Restart start steps are ahead of the restored simulator clock")
            if ((start[normal] != 0).any() or (source[normal] != -1).any()
                    or (start[origin] <= 0).any() or (source[origin] < 0).any()):
                raise ValueError("Inconsistent active-row restart provenance")
        self.archive.load_state_dict(state["archive"], env)
        self.next_capture = next_capture
        self.cumulative.copy_(cumulative.to(self.device))
        self.interval.zero_()  # Per-log-window counters intentionally restart.
        for name in ("normal_starts", "archive_starts", "context_resets", "discarded_partial_episodes"):
            setattr(self, name, state[name])
        self.last_restart = state.get("last_restart")
        self.env = env
        if environment_restored:
            self.origin = origin.to(self.device)
            self.start_step = start.to(self.device)
            self.source_transition = source.to(self.device)
        else:
            self._allocate(rows)


__all__ = ["StateRestartRuntime"]
