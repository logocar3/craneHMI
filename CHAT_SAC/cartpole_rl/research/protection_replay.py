"""Protected replay: a stratified reservoir of transitions from successful episodes.

Ordinary replay is far shorter than a full curriculum. With 1024 environments
and 12 s episodes at 500 Hz it holds well under a second of each episode, and
it is cleared when the stage changes. This reservoir keeps representative
transitions from *whole* successful episodes (swing-up and balance) across
stages, and the learner mixes a configurable fraction into every batch.

How whole episodes are captured without host synchronization in the hot path:

* every ``stride``-th control step the complete transition batch is copied into
  a per-environment staging ring (fixed shapes, one slice assignment), sized to
  cover a whole episode plus the harvest interval;
* a per-environment ring records the serial number of each episode that ends
  successfully (fixed-shape ``scatter``, no data-dependent indexing);
* every ``harvest_every_steps`` control steps, staged transitions of those
  serial numbers move to the reservoir. Only this step synchronizes.

Eviction is stratified by training stage (oldest first within the largest
stratum), and sampling is uniform over strata, so early mastered conditions
keep their share after the curriculum moves on. Stored rewards are relabelled
with the active reward when sampled, as the main replay is after a reward edit.
"""
from __future__ import annotations

import math

import torch
from tensordict import TensorDict


class ProtectedReplay:
    SUCCESS_SLOTS = 8

    def __init__(self, settings, *, num_envs: int, max_steps: int, device, learner_device, staging_device=None):
        self.settings = settings
        self.num_envs = int(num_envs)
        self.device = torch.device(device)            # where the reservoir lives (replay device)
        self.learner_device = torch.device(learner_device)   # where done/success flags arrive (environment)
        # Per-step staging copies stay on the environment's device when the
        # learner is elsewhere; only harvested rows cross to the reservoir.
        self.staging_device = self.device if staging_device is None else torch.device(staging_device)
        coverage = int(max_steps) + int(settings.harvest_every_steps) + 1
        slots = max(1, int(settings.staging_transitions) // self.num_envs)
        self.stride = max(1, math.ceil(coverage / slots))
        self.slots = min(slots, math.ceil(coverage / self.stride))
        self.capacity = int(settings.max_transitions)
        self.step = 0
        self.harvests = self.harvested_episodes = self.harvested_transitions = 0
        self.staging = None
        self.staging_serial = torch.full((self.num_envs, self.slots), -1, dtype=torch.int64,
                                         device=self.staging_device)
        self.staging_stratum = torch.zeros_like(self.staging_serial)
        self.serial = torch.arange(self.num_envs, dtype=torch.int64, device=self.learner_device)
        self.success = torch.full((self.num_envs, self.SUCCESS_SLOTS), -1, dtype=torch.int64,
                                  device=self.learner_device)
        self.success_count = torch.zeros(self.num_envs, dtype=torch.int64, device=self.learner_device)
        self.store = None
        self.store_stratum = torch.zeros(self.capacity, dtype=torch.int64, device=self.device)
        self.store_order = torch.zeros(self.capacity, dtype=torch.int64, device=self.device)
        self.store_valid = torch.zeros(self.capacity, dtype=torch.bool, device=self.device)
        self.weights = None
        self.next_order = 0
        self.dropped_incompatible = 0

    # ------------------------------------------------------------------
    # Hot path (no host synchronization)
    # ------------------------------------------------------------------
    def observe(self, transition: TensorDict, done: torch.Tensor, success: torch.Tensor, stratum: int) -> None:
        """Record one control step of all environments; ``done``/``success`` are [num_envs] booleans."""
        if self.step % self.stride == 0:
            slot = (self.step // self.stride) % self.slots
            data = transition.detach().to(self.staging_device)
            if self.staging is None:
                self.staging = data.unsqueeze(1).expand(self.num_envs, self.slots).clone()
            else:
                data = self._compatible(data, self.staging)
                if data is None:
                    self.staging = transition.detach().to(self.staging_device).unsqueeze(1).expand(
                        self.num_envs, self.slots).clone()
                    self.staging_serial.fill_(-1)
                    data = transition.detach().to(self.staging_device)
            self.staging[:, slot] = data
            self.staging_serial[:, slot] = self.serial.to(self.staging_device)
            self.staging_stratum[:, slot] = int(stratum) if self.settings.stratify_by_stage else 0
        done = done.reshape(-1).to(torch.bool)
        success = success.reshape(-1).to(torch.bool) & done
        index = (self.success_count % self.SUCCESS_SLOTS).unsqueeze(1)
        current = self.success.gather(1, index).squeeze(1)
        self.success.scatter_(1, index, torch.where(success, self.serial, current).unsqueeze(1))
        self.success_count += success.to(torch.int64)
        self.serial = torch.where(done, self.serial + self.num_envs, self.serial)
        self.step += 1

    def harvest_due(self) -> bool:
        return self.step > 0 and self.step % int(self.settings.harvest_every_steps) == 0

    # ------------------------------------------------------------------
    # Harvest (synchronizes once)
    # ------------------------------------------------------------------
    def harvest(self) -> int:
        if self.staging is None:
            return 0
        serials = self.success[self.success >= 0]
        self.success.fill_(-1)
        if serials.numel() == 0:
            return 0
        serials = serials.to(self.staging_device)
        mask = torch.isin(self.staging_serial, serials) & (self.staging_serial >= 0)
        rows = mask.nonzero(as_tuple=False)
        if rows.numel() == 0:
            return 0
        data = self.staging[rows[:, 0], rows[:, 1]].to(self.device)
        strata = self.staging_stratum[rows[:, 0], rows[:, 1]].to(self.device)
        self.staging_serial[mask] = -1
        inserted = self._insert(data, strata)
        self.harvests += 1
        self.harvested_episodes += int(serials.numel())
        self.harvested_transitions += inserted
        return inserted

    def reset_episodes(self):
        """A new environment (stage change, rollback) starts fresh episodes: forget unfinished ones."""
        self.staging_serial.fill_(-1)
        self.success.fill_(-1)
        self.serial = self.serial + self.num_envs

    @staticmethod
    def _compatible(data, reference):
        """``data`` restricted to ``reference``'s keys, or None when a reference key is missing."""
        wanted = set(reference.keys(True, True))
        present = set(data.keys(True, True))
        if not wanted <= present:
            return None
        if wanted == present:
            return data
        return data.select(*wanted)

    def _insert(self, data: TensorDict, strata: torch.Tensor) -> int:
        count = data.batch_size[0]
        if self.store is None:
            self.store = data[:1].expand(self.capacity).clone()
        else:
            data = self._compatible(data, self.store)
            if data is None:
                self.dropped_incompatible += count
                return 0
        if count > self.capacity:
            keep = torch.linspace(0, count - 1, self.capacity, device=strata.device).round().long()
            data, strata, count = data[keep], strata[keep], self.capacity
        free = (~self.store_valid).nonzero(as_tuple=False).squeeze(1)
        evict = count - free.numel()
        if evict > 0:
            victims = self._victims(strata, evict)
            free = torch.cat((free, victims))
            if free.numel() < count:      # incoming rows of an oversized stratum are dropped
                keep = self._incoming_keep(strata, free.numel())
                data, strata, count = data[keep], strata[keep], free.numel()
        slots = free[:count]
        self.store[slots] = data
        self.store_stratum[slots] = strata
        self.store_order[slots] = torch.arange(self.next_order, self.next_order + count, device=self.device)
        self.store_valid[slots] = True
        self.next_order += count
        self._update_weights()
        return count

    def _levels(self, counts: dict, capacity: int) -> dict:
        """Water-filling: the largest strata shrink first until everything fits."""
        if sum(counts.values()) <= capacity:
            return dict(counts)
        low, high = 0, max(counts.values())
        while low < high:
            middle = (low + high + 1) // 2
            if sum(min(value, middle) for value in counts.values()) <= capacity:
                low = middle
            else:
                high = middle - 1
        levels = {key: min(value, low) for key, value in counts.items()}
        spare = capacity - sum(levels.values())
        for key in sorted(counts, key=lambda k: -counts[k]):
            if spare <= 0:
                break
            if counts[key] > levels[key]:
                levels[key] += 1
                spare -= 1
        return levels

    def _victims(self, incoming: torch.Tensor, needed: int) -> torch.Tensor:
        existing_strata = self.store_stratum[self.store_valid]
        counts = {}
        for value, number in zip(*torch.unique(existing_strata, return_counts=True)):
            counts[int(value)] = counts.get(int(value), 0) + int(number)
        for value, number in zip(*torch.unique(incoming, return_counts=True)):
            counts[int(value)] = counts.get(int(value), 0) + int(number)
        levels = self._levels(counts, self.capacity)
        valid_index = self.store_valid.nonzero(as_tuple=False).squeeze(1)
        victims = []
        for stratum, total in counts.items():
            excess = total - levels[stratum]
            if excess <= 0:
                continue
            members = valid_index[self.store_stratum[valid_index] == stratum]
            if members.numel():
                order = torch.argsort(self.store_order[members])
                victims.append(members[order[:min(excess, members.numel())]])
        return torch.cat(victims) if victims else torch.empty(0, dtype=torch.int64, device=self.device)

    def _incoming_keep(self, incoming: torch.Tensor, room: int) -> torch.Tensor:
        """Indices of incoming rows to keep when even after eviction there is less room."""
        index = torch.arange(incoming.numel(), device=incoming.device)
        return index[-room:] if room > 0 else index[:0]

    def _update_weights(self):
        valid = self.store_valid
        if not bool(valid.any()):
            self.weights = None
            return
        strata = self.store_stratum.clone()
        counts = torch.bincount(strata[valid], minlength=int(strata.max()) + 1).to(torch.float32)
        weights = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        weights[valid] = 1.0 / counts[strata[valid]]
        # Update in place: a learner's recorded CUDA graph samples from this tensor.
        if self.weights is not None and self.weights.shape == weights.shape and self.weights.device == weights.device:
            self.weights.copy_(weights)
        else:
            self.weights = weights

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        return int(self.store_valid.sum().item()) if self.store is not None else 0

    def sample(self, count: int) -> TensorDict | None:
        if self.weights is None or count <= 0:
            return None
        index = torch.multinomial(self.weights, count, replacement=True)
        return self.store[index]

    def strata(self) -> dict:
        if self.store is None:
            return {}
        values, numbers = torch.unique(self.store_stratum[self.store_valid], return_counts=True)
        return {int(value): int(number) for value, number in zip(values.tolist(), numbers.tolist())}

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------
    def state_dict(self, include_contents: bool) -> dict:
        state = {"schema_version": 1, "next_order": self.next_order, "harvests": self.harvests,
                 "harvested_episodes": self.harvested_episodes, "harvested_transitions": self.harvested_transitions,
                 "dropped_incompatible": self.dropped_incompatible, "capacity": self.capacity}
        if include_contents and self.store is not None and bool(self.store_valid.any()):
            valid = self.store_valid
            state["contents"] = {"data": self.store[valid].to("cpu").to_dict(),
                                 "stratum": self.store_stratum[valid].cpu(), "order": self.store_order[valid].cpu()}
        return state

    def load_state_dict(self, state: dict) -> None:
        for key in ("next_order", "harvests", "harvested_episodes", "harvested_transitions", "dropped_incompatible"):
            setattr(self, key, int(state.get(key, 0)))
        contents = state.get("contents")
        self.store = None
        self.weights = None
        self.store_valid.zero_()
        if contents:
            data = TensorDict.from_dict(contents["data"], batch_size=[len(contents["stratum"])]).to(self.device)
            count = min(data.batch_size[0], self.capacity)
            data = data[-count:]
            self.store = data[:1].expand(self.capacity).clone()
            self.store[:count] = data
            self.store_stratum[:count] = contents["stratum"][-count:].to(self.device)
            self.store_order[:count] = contents["order"][-count:].to(self.device)
            self.store_valid[:count] = True
            self._update_weights()


def mixed_batch(agent, protected: ProtectedReplay | None, fraction: float, *, relabel=None):
    """An ordinary-replay batch with ``fraction`` of it drawn from the protected reservoir.

    Returns None when nothing is protected yet, so the agent samples normally.
    ``relabel`` scores protected rows with the active reward (they may come from
    an earlier stage with a different reward). Rows keep only keys both sources have.
    """
    if protected is None or protected.weights is None or fraction <= 0:
        return None
    total = int(agent.settings["batch_size"])
    count = min(total - 1, max(1, round(total * fraction)))
    ordinary = agent.replay.sample(batch_size=total - count)
    extra = protected.sample(count)
    target = ordinary.device if ordinary.device is not None else agent.device
    extra = extra.to(target)
    if relabel is not None:
        extra = relabel(extra)
    keys = set(ordinary.keys(True, True)) & set(extra.keys(True, True))
    if keys != set(ordinary.keys(True, True)) or keys != set(extra.keys(True, True)):
        ordinary, extra = ordinary.select(*keys), extra.select(*keys)
    return torch.cat((ordinary.reshape(-1), extra.reshape(-1)), 0)


__all__ = ["ProtectedReplay", "mixed_batch"]
