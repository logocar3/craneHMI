"""Temporally persistent random warmup commands, independent of SAC's policy.

The physics, observation sampling, and transition recording still run every
control tick. This helper holds only the randomly selected warmup command;
it does not decimate the simulator or change the actor's distribution.

Every call draws one full candidate tensor, including rows whose command is
still held. This keeps tensor shapes and random-number consumption predictable
without data-dependent host branching. The runner owns the global Torch RNG
state; this helper's checkpoint owns only its commands and hold counters.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class HeldRandomActions:
    """Uniform normalized commands held independently for each environment.

    ``hold_steps=1`` uses exactly the legacy ``torch.rand(N, A) * 2 - 1``
    random stream. ``reset(mask)`` makes selected rows sample a new command
    on their next call, without changing any unselected row's hold counter.
    ``sample(reset_mask=mask)`` combines these two operations.
    """

    def __init__(self, num_envs, action_dim=1, hold_steps=1, device="cpu", dtype=torch.float32):
        _positive_integer(num_envs, "num_envs")
        _positive_integer(action_dim, "action_dim")
        _positive_integer(hold_steps, "hold_steps")
        if hold_steps > torch.iinfo(torch.int64).max:
            raise ValueError("hold_steps must fit in an int64 counter")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("dtype must be a supported floating-point dtype")
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.hold_steps = hold_steps
        self.device = torch.device(device)
        self.dtype = dtype
        self._actions = torch.zeros((num_envs, action_dim), device=self.device, dtype=dtype)
        self._remaining = torch.zeros(num_envs, device=self.device, dtype=torch.int64)

    def _mask(self, mask):
        value = torch.as_tensor(mask, device=self.device)
        if value.dtype != torch.bool:
            raise ValueError("Reset mask must have boolean dtype")
        if value.shape == (self.num_envs, 1):
            return value[:, 0]
        if value.shape != (self.num_envs,):
            raise ValueError("Reset mask must have shape [num_envs] or [num_envs, 1]")
        return value

    def reset(self, mask=None):
        """Mark all or selected rows eligible for refresh on the next sample."""
        if mask is None:
            self._remaining.zero_()
        else:
            self._remaining = torch.where(self._mask(mask), 0, self._remaining)

    def sample(self, reset_mask=None):
        """Return an independent tensor of normalized commands for one tick."""
        if reset_mask is not None:
            self.reset(reset_mask)
        candidates = torch.rand((self.num_envs, self.action_dim),
                                device=self.device, dtype=self.dtype) * 2 - 1
        refresh = self._remaining == 0
        self._actions = torch.where(refresh[:, None], candidates, self._actions)
        self._remaining = torch.where(refresh, self.hold_steps, self._remaining) - 1
        # A caller may clamp or otherwise modify its action; the held command
        # remains private so those mutations cannot alter future samples.
        return self._actions.clone()

    def state_dict(self):
        """Tensor-only-safe state; restore the runner's Torch RNG separately."""
        return {"schema_version": 1, "num_envs": self.num_envs,
                "action_dim": self.action_dim, "hold_steps": self.hold_steps,
                "dtype": str(self.dtype), "actions": self._actions.clone(),
                "remaining": self._remaining.clone()}

    def load_state_dict(self, state):
        if not isinstance(state, Mapping):
            raise ValueError("Exploration state must be a mapping")
        expected_keys = {"schema_version", "num_envs", "action_dim", "hold_steps", "dtype", "actions", "remaining"}
        if set(state) != expected_keys:
            raise ValueError("Exploration checkpoint fields do not match")
        expected = {"schema_version": 1, "num_envs": self.num_envs,
                    "action_dim": self.action_dim, "hold_steps": self.hold_steps,
                    "dtype": str(self.dtype)}
        for name, value in expected.items():
            if type(state[name]) is not type(value) or state[name] != value:
                raise ValueError(f"Exploration checkpoint setting differs: {name}")
        actions, remaining = state["actions"], state["remaining"]
        if (not isinstance(actions, torch.Tensor) or actions.shape != (self.num_envs, self.action_dim)
                or actions.dtype != self.dtype):
            raise ValueError("Exploration checkpoint actions have an incompatible shape or dtype")
        if (not isinstance(remaining, torch.Tensor) or remaining.shape != (self.num_envs,)
                or remaining.dtype != torch.int64):
            raise ValueError("Exploration checkpoint counters have an incompatible shape or dtype")
        actions = actions.detach().to(self.device).clone()
        remaining = remaining.detach().to(self.device).clone()
        torch._assert_async((torch.isfinite(actions) & (actions >= -1) & (actions <= 1)).all(),
                            "Exploration checkpoint actions must be finite and within [-1, 1]")
        torch._assert_async(((remaining >= 0) & (remaining < self.hold_steps)).all(),
                            "Exploration checkpoint counters are outside the hold range")
        self._actions, self._remaining = actions, remaining


__all__ = ["HeldRandomActions"]
