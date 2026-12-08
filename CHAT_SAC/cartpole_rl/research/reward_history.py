"""Measured, causal history and window statistics for reward expressions.

History's final axes are [past control sample, signal], ordered lag 1 first.
Signals are measured x, measured wrapped phi, issued normalized action, and
issued command voltage. These samples are separate from the actor's history.
"""
from __future__ import annotations

import numpy as np


DEFAULT_REWARD_HISTORY_STEPS = 16
HISTORY_SIGNALS = ("x", "phi", "action", "u")
HISTORY_FUNCTIONS = frozenset(("past", "deriv", "deriv2"))
HISTORY_ALIASES = {
    f"{signal}_{suffix}": (function, signal, 1)
    for signal in HISTORY_SIGNALS
    for suffix, function in (("prev", "past"), ("dot", "deriv"), ("ddot", "deriv2"))
}
WINDOW_FUNCTIONS = frozenset(("rolling_mean", "rolling_std", "rolling_min", "rolling_max",
                              "trimmed_mean", "trimmed_std"))
TRIM_MODES = frozenset(("largest_abs", "largest", "smallest"))


def constant_numpy_history(*, x, phi, action, simulator, history_steps, reward_context=None):
    """Read-only synthetic held-pose/held-command history for a labelled slice.

    Real reset prehistory instead repeats measured pose and has zero commands.
    This helper allocates no dense lag axis.
    """
    if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 0:
        raise ValueError("history_steps must be a nonnegative integer")
    voltage_limit = (simulator.input_voltage_limit if reward_context is None
                     else np.asarray(reward_context)[..., 2])
    x, phi, action, voltage_limit = np.broadcast_arrays(x, phi, action, voltage_limit)
    frame = np.stack((x, phi, action, action * voltage_limit), axis=-1).astype(np.float64)
    return np.broadcast_to(frame[..., None, :], frame.shape[:-1] + (history_steps, 4))


class HistoryValues:
    """One checked reward context, with vectorized historical expression views.

    Window operations add one final sample axis. The interpreter evaluates
    their inner expression once over that axis, instead of looping over lags
    or replay records in Python. Angular increments are cached per evaluation.
    """
    def __init__(self, values, required, history=None, valid=None, *, torch_backend=False):
        self.is_torch = torch_backend
        self.values = values
        self.required = required
        self._sequences = {}
        self._angle_sum = None
        self._offsets = {}
        if torch_backend:
            import torch
            self.lib = torch
            self.reference = values["x"]
        else:
            self.lib = np
        self.shape = values["x"].shape
        self.history = None
        if required:
            if history is None:
                raise ValueError("This temporal reward needs reward_history with past control samples; "
                                 "clear/refill a legacy replay buffer or use a complete recorded episode")
            history = self.tensor(history)
            if history.ndim < 2 or history.shape[-1] != 4:
                raise ValueError("reward_history needs final axes (past samples, 4): x, phi, action, u")
            if history.shape[-2] < required:
                raise ValueError(f"This reward needs {required} past control samples, but reward_history has "
                                 f"{history.shape[-2]}; increase environment.reward_history_steps for a new run")
            self.shape = self.lib.broadcast_shapes(self.shape, history.shape[:-2])
            self.history = self.lib.broadcast_to(history[..., :required, :], self.shape + (required, 4))
            self._assert(self.lib.isfinite(self.history).all(), "Reward history contains nonfinite samples")
            if valid is not None:
                counts = self.lib.broadcast_to(self.tensor(valid), self.shape)
                okay = (self.lib.isfinite(counts) & (counts == self.lib.floor(counts)) & (counts >= required)).all()
                self._assert(okay, f"Temporal reward needs {required} valid past control samples; "
                             "history is incomplete at a legacy checkpoint boundary")
            self.values = {key: self.lib.broadcast_to(self.tensor(value), self.shape)
                           for key, value in values.items()}

    def tensor(self, value):
        if self.is_torch:
            if isinstance(value, (bool, int, float)):
                # Device fill instead of a host-to-device copy (CUDA-graph safe, no sync).
                return self.lib.full((), value, dtype=self.reference.dtype, device=self.reference.device)
            return self.lib.as_tensor(value, dtype=self.reference.dtype, device=self.reference.device)
        return np.asarray(value, dtype=np.float64)

    def _assert(self, condition, message):
        if self.is_torch:
            try:
                self.lib._assert_async(condition, message)
            except RuntimeError as exc:
                raise ValueError(message) from exc
        elif not condition:
            raise ValueError(message)

    def _cat(self, arrays, axis):
        return self.lib.cat(arrays, dim=axis) if self.is_torch else np.concatenate(arrays, axis=axis)

    def _mean(self, values, *, keepdims=False):
        return (values.mean(dim=-1, keepdim=keepdims) if self.is_torch
                else values.mean(axis=-1, keepdims=keepdims))

    def _sequence(self, signal):
        if signal not in self._sequences:
            current = self.lib.broadcast_to(self.tensor(self.values[signal]), self.shape)
            self._sequences[signal] = (current[..., None] if self.history is None else
                self._cat((current[..., None], self.history[..., HISTORY_SIGNALS.index(signal)]), -1))
        return self._sequences[signal]

    def signal(self, signal, lag=0, offset=None):
        if offset is None and lag == 0:
            return self.values[signal]
        index = lag if offset is None else offset + lag
        return self._sequence(signal)[..., index]

    def value(self, name, offset=None):
        if name in HISTORY_ALIASES:
            return self.temporal(*HISTORY_ALIASES[name], offset=offset)
        if name in HISTORY_SIGNALS:
            return self.signal(name, offset=offset)
        value = self.values[name]
        return value if offset is None else self.lib.broadcast_to(self.tensor(value), self.shape)[..., None]

    def _angular_change(self, lag, offset):
        if self._angle_sum is None:
            angles = self._sequence("phi")
            increments = angles[..., :-1] - angles[..., 1:]
            atan2 = self.lib.atan2 if self.is_torch else np.arctan2
            wrapped = atan2(self.lib.sin(increments), self.lib.cos(increments))
            cumulative = (self.lib.cumsum(wrapped, dim=-1) if self.is_torch
                          else np.cumsum(wrapped, axis=-1))
            zero = self.lib.zeros_like(angles[..., :1])
            self._angle_sum = self._cat((zero, cumulative), -1)
        start = 0 if offset is None else offset
        return self._angle_sum[..., start + lag] - self._angle_sum[..., start]

    def temporal(self, function, signal, lag, *, offset=None):
        if function == "past":
            return self.signal(signal, lag, offset)
        duration = lag * self.value("dt", offset)
        if signal == "phi":
            change = self._angular_change(lag, offset)
            if function == "deriv2":
                change = change - self._angular_change(lag, lag if offset is None else offset + lag)
        else:
            change = self.signal(signal, 0, offset) - self.signal(signal, lag, offset)
            if function == "deriv2":
                change = change - (self.signal(signal, lag, offset) - self.signal(signal, 2 * lag, offset))
        return change / (duration if function == "deriv" else duration ** 2)

    def offsets(self, window):
        if window not in self._offsets:
            self._offsets[window] = (self.lib.arange(window, device=self.reference.device)
                                    if self.is_torch else np.arange(window))
        return self._offsets[window]

    def reduce_window(self, function, samples, window, drop=0, mode="largest_abs"):
        samples = self.lib.broadcast_to(self.tensor(samples), self.shape + (window,))
        # Trimming is an outlier rule, not permission to hide undefined inner
        # expressions. Torch must reject these before a sort could remove them,
        # just as NumPy's checked arithmetic does during reward evaluation.
        self._assert(self.lib.isfinite(samples).all(), "Window expression produced nonfinite samples before trimming")
        if function.startswith("trimmed_") and drop:
            keys = self.lib.abs(samples) if mode == "largest_abs" else samples
            if self.is_torch:
                order = self.lib.argsort(keys, dim=-1, descending=mode != "smallest", stable=True)
                samples = self.lib.gather(samples, -1, order[..., drop:])
            else:
                order = np.argsort(keys if mode == "smallest" else -keys, axis=-1, kind="stable")
                samples = np.take_along_axis(samples, order[..., drop:], axis=-1)
        if function in ("rolling_min", "rolling_max"):
            if self.is_torch:
                return samples.amin(dim=-1) if function == "rolling_min" else samples.amax(dim=-1)
            return samples.min(axis=-1) if function == "rolling_min" else samples.max(axis=-1)
        if function in ("rolling_mean", "trimmed_mean"):
            return self._mean(samples)
        # Population standard deviation (ddof=0), centered before squaring.
        # This avoids the cancellation in E[y²]-E[y]² for nearly constant data.
        centered = samples - self._mean(samples, keepdims=True)
        return self.lib.sqrt(self._mean(centered * centered))
