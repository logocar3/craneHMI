"""Replay an off-policy agent's update (SAC, TD3) as a recorded CUDA graph.

With the small networks used here (a few 128-unit layers, batches of ~1k) one
SAC update is a few hundred tiny kernels. The GPU finishes them in well under a
millisecond; the cost is the Python and launch overhead of issuing them through
TorchRL's loss, TensorDict and the optimizers (several milliseconds, the same on
CPU and GPU). A CUDA graph records the kernels of one update once and replays
them with a single launch, removing that overhead.

What is recorded is the agent's ``_optimize``, the same code its eager path
runs (SAC: TorchRL ``SACLoss``, clipping, Adam, temperature bound, ``SoftUpdate``;
TD3: twin-critic step, delayed actor step and Polyak targets), preceded by
sampling done on the GPU. An agent provides ``_due()`` (which optional steps run
next, a tuple), ``_optimize(batch, *due, anchor=None)`` and ``_commit(*due)``:

* ordinary replay: uniform indices ``floor(U * len)`` into the TorchRL storage
  (same distribution as TorchRL's ``RandomSampler``, drawn on the device);
* policy-protection reservoir, when active: the same split as ``mixed_batch``,
  drawn from its stratum weights by inverse-CDF sampling;
* reward relabeling (``relabel_batch_rewards``), which is already free of host
  synchronization.

Values the graph reads from memory at replay (so may change without
re-recording): replay contents and length, reservoir contents and weights,
learning rates, gamma, target entropy, all parameters and optimizer state.
Values recorded as constants (any change re-records): batch size and mixing
split, tau, gradient clip norm, reward expression/simulator constants, which of
the actor/temperature/target steps run, and the storage tensors themselves.

Learning rates stay plain floats in ``param_group["lr"]`` for every other user
(schedulers, rollback, GUI). They are copied into device scalars that Adam
(``capturable=True``) reads while recording and replaying.

The eager path remains the reference and the fallback: CPU learners, a replay
stored on another device, an active actor anchor, explicitly supplied batches,
or a recording failure all use it.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import traceback
import warnings
from typing import Any

import torch
from tensordict import TensorDictBase


def portable_optimizer_state(state: dict[str, Any]) -> dict[str, Any]:
    """An optimizer state dict in the ordinary (non-capturable, CPU step) layout."""
    groups = [dict(group, capturable=False) for group in state["param_groups"]]
    per_parameter = {key: {name: (value.detach().to("cpu") if name == "step" and torch.is_tensor(value) else value)
                           for name, value in values.items()}
                     for key, values in state["state"].items()}
    return {**state, "state": per_parameter, "param_groups": groups}


class _Recorded:
    __slots__ = ("graph", "output", "names")

    def __init__(self, graph, output, names):
        self.graph, self.output, self.names = graph, output, names


class CudaGraphUpdater:
    """Owns the recorded update graphs of one ``SACAgent``."""

    # Eager executions of the graph body before recording one variant. They are
    # real updates (nothing is discarded) and initialize lazy state such as Adam
    # moments, which must not be created inside a recording.
    WARMUP_UPDATES = 3
    # Failed recordings tolerated (each falls back to one eager update) before
    # the learner stays on eager updates for the rest of the process.
    MAX_FAILURES = 3

    def __init__(self, agent):
        self.agent = agent
        device = torch.device(agent.device)
        # Normalize "cuda" to "cuda:<current>" so device comparisons with storages hold.
        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        self.stream = None
        self.size = torch.zeros((), dtype=torch.int64, device=self.device)
        self.size_value = -1
        self.rates = []          # [(param_group, device scalar, last copied float)]
        self.recorded: dict[tuple, _Recorded] = {}
        self.warmups: dict[tuple, int] = {}
        self.data = None         # (signature, strong references) of the sampled sources
        self.disabled = None     # reason string after a failure; eager updates from then on
        self.disabled_traceback = None
        self.failures = 0
        self.last_failure = None
        self.recordings = self.replays = 0
        self._device_action_bounds()
        self.prepare_optimizers()

    def _device_action_bounds(self) -> None:
        """Give TanhNormal its [-1, 1] bounds as device tensors.

        TorchRL converts float bounds with ``torch.as_tensor(..., device=cuda)``
        on every distribution construction: a host-to-device copy, which a
        recording forbids. Device tensors with the same values are used as is.
        """
        actors = [self.agent.actor, getattr(getattr(self.agent, "loss", None), "actor_network", None)]
        for actor in actors:
            if actor is None:
                continue
            for module in actor.modules():
                kwargs = getattr(module, "distribution_kwargs", None)
                if not isinstance(kwargs, dict):
                    continue
                for name in ("low", "high"):
                    value = kwargs.get(name)
                    if value is not None and not torch.is_tensor(value):
                        kwargs[name] = torch.tensor(float(value), device=self.device)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------
    def _optimizers(self):
        agent = self.agent
        return [optimizer for optimizer in (agent.actor_optimizer, agent.critic_optimizer, agent.alpha_optimizer)
                if optimizer is not None]

    def prepare_optimizers(self) -> None:
        """Make the optimizers graph-safe; call after construction and after loading their state."""
        self.rates = []
        for optimizer in self._optimizers():
            for group in optimizer.param_groups:
                group["capturable"] = True
                self.rates.append([group, torch.zeros((), dtype=torch.float32, device=self.device), None])
            for values in optimizer.state.values():
                step = values.get("step")
                if torch.is_tensor(step) and step.device != self.device:
                    values["step"] = step.to(device=self.device, dtype=torch.float32)
        self.invalidate()

    def invalidate(self) -> None:
        """Forget recorded graphs; the next updates warm up and record again."""
        self.recorded.clear()
        self.warmups.clear()
        self.data = None

    def status(self) -> dict[str, Any]:
        return {"enabled": self.disabled is None, "disabled_reason": self.disabled,
                "recordings": self.recordings, "graph_updates": self.replays,
                "failures": self.failures, "last_failure": self.last_failure}

    def _sync_rates(self) -> None:
        for entry in self.rates:
            group, tensor, last = entry
            value = float(group["lr"])
            if value != last:
                tensor.fill_(value)
                entry[2] = value

    @contextmanager
    def _device_rates(self):
        saved = [(group, group["lr"]) for group, _, _ in self.rates]
        for group, tensor, _ in self.rates:
            group["lr"] = tensor
        try:
            yield
        finally:
            for group, value in saved:
                group["lr"] = value

    # ------------------------------------------------------------------
    # Sampling sources
    # ------------------------------------------------------------------
    def _sources(self, protected, fraction):
        """(signature, references) of what one update samples, or None if not graph-eligible."""
        agent = self.agent
        storage = getattr(agent.replay.storage, "_storage", None)
        if not isinstance(storage, TensorDictBase) or storage.device != self.device:
            return None
        total = int(agent.settings["batch_size"])
        extra = None
        if protected is not None and fraction > 0 and protected.weights is not None:
            store, weights = protected.store, protected.weights
            if store is None or store.device != self.device or weights.device != self.device:
                return None
            extra = (store, weights, min(total - 1, max(1, round(total * fraction))))
        simulator = agent._reward_simulator
        constants = (None if simulator is None else
                     (simulator.control_dt, simulator.position_limit, simulator.input_voltage_limit))
        leaf = next(iter(storage.values(True, True)), None)
        signature = (total, None if extra is None else extra[2], constants,
                     None if leaf is None else leaf.data_ptr())
        return signature, (storage, extra, agent._reward_function, simulator)

    def _same_sources(self, sources) -> bool:
        if self.data is None:
            return False
        (signature, references), (old_signature, old_references) = sources, self.data
        old_storage, old_extra, old_reward, old_simulator = old_references
        storage, extra, reward, simulator = references
        same_extra = (extra is None and old_extra is None) or (
            extra is not None and old_extra is not None and extra[0] is old_extra[0] and extra[1] is old_extra[1])
        return (signature == old_signature and storage is old_storage and same_extra
                and reward is old_reward and simulator is old_simulator)

    def _sample(self) -> TensorDictBase:
        storage, extra, _, _ = self.data[1]
        total = int(self.agent.settings["batch_size"])
        ordinary = total - (0 if extra is None else extra[2])
        draw = torch.rand(ordinary, dtype=torch.float64, device=self.device)
        index = torch.minimum((draw * self.size).to(torch.int64), self.size - 1)
        batch = storage[index]
        if extra is None:
            return batch
        store, weights, count = extra
        cdf = torch.cumsum(weights, 0, dtype=torch.float64)
        draw = torch.rand(count, dtype=torch.float64, device=self.device) * cdf[-1]
        rows = store[torch.searchsorted(cdf, draw, right=True).clamp_(max=weights.numel() - 1)]
        keys = set(batch.keys(True, True)) & set(rows.keys(True, True))
        if keys != set(batch.keys(True, True)) or keys != set(rows.keys(True, True)):
            batch, rows = batch.select(*keys), rows.select(*keys)
        return torch.cat((batch.reshape(-1), rows.reshape(-1)), 0)

    def _body(self, due) -> dict[str, torch.Tensor]:
        return self.agent._optimize(self._sample(), *due, anchor=None)

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, protected=None, fraction: float = 0.0) -> dict[str, torch.Tensor] | None:
        """One update through a recorded graph; None means "use the eager path"."""
        agent = self.agent
        if self.disabled is not None or agent.actor_regularizer is not None or not agent.can_update():
            return None
        sources = self._sources(protected, fraction)
        if sources is None:
            return None
        if not self._same_sources(sources):
            self.invalidate()
            self.data = sources
        length = len(agent.replay)
        if length != self.size_value:
            self.size.fill_(length)
            self.size_value = length
        self._sync_rates()
        due = agent._due()
        recorded = self.recorded.get(due)
        try:
            if recorded is None and self.warmups.get(due, 0) < self.WARMUP_UPDATES:
                metrics = self._warmup(due)
                self.warmups[due] = self.warmups.get(due, 0) + 1
            else:
                if recorded is None:
                    recorded = self.recorded[due] = self._record(due)
                recorded.graph.replay()
                self.replays += 1
                metrics = dict(zip(recorded.names, recorded.output.clone().unbind(0)))
        except Exception as error:  # pragma: no cover - depends on the CUDA/TorchRL stack
            self._failed(error)
            return None
        scalars = agent._commit(*due)
        # Host-known values as CPU scalars: no device work, read only by telemetry.
        metrics.update({key: torch.tensor(float(value)) for key, value in scalars.items()})
        return metrics

    def _failed(self, error: BaseException) -> None:
        """Recover from a failed warm-up/recording; give up after repeated failures."""
        where = _origin(error)
        reason = f"{type(error).__name__}: {error}" + (f" (at {where})" if where else "")
        self.failures += 1
        self.last_failure = reason
        self.disabled_traceback = "".join(traceback.format_exception(error))
        self.invalidate()
        _clear_cuda_error(self.device)
        for optimizer in self._optimizers():
            optimizer.zero_grad(set_to_none=True)
        if self.failures >= self.MAX_FAILURES:
            self.disabled = reason
            message = f"CUDA graph SAC updates disabled, using eager updates: {reason}"
        else:
            message = (f"CUDA graph SAC update recording failed ({self.failures}/{self.MAX_FAILURES}); "
                       f"this update runs eagerly and recording is retried: {reason}")
        warnings.warn(message, RuntimeWarning, stacklevel=4)

    def _side_stream(self):
        if self.stream is None:
            self.stream = torch.cuda.Stream(self.device)
        return self.stream

    def _warmup(self, due):
        main, side = torch.cuda.current_stream(self.device), self._side_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side), self._device_rates():
            metrics = self._body(due)
        main.wait_stream(side)
        return metrics

    def _record(self, due) -> _Recorded:
        graph = torch.cuda.CUDAGraph()
        # Destroying an old graph (e.g. one freed by Python's cyclic garbage
        # collector) while recording invalidates the recording. Collect first
        # and keep the collector paused until the recording has ended.
        gc.collect()
        collecting = gc.isenabled()
        gc.disable()
        try:
            with self._device_rates(), _redirect_stale_autograd_streams():
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    metrics = self._body(due)
                    names = tuple(metrics)
                    output = torch.stack([metrics[name].detach().reshape(()).to(torch.float32) for name in names])
        finally:
            if collecting:
                gc.enable()
        self.recordings += 1
        return _Recorded(graph, output, names)


def _clear_cuda_error(device) -> None:
    """Consume a pending error left by an invalidated recording.

    CUDA reports a failed stream capture again on the next kernel launch check;
    without this the eager fallback update would raise it. A few trivial
    launches absorb it (no-ops once the error state is clear).
    """
    for _ in range(3):
        try:
            torch.zeros(1, device=device).add_(1)
            torch.cuda.synchronize(device)
            return
        except Exception:
            continue


def _origin(error: BaseException) -> str:
    """Innermost traceback frame outside PyTorch itself (TorchRL/TensorDict/project code)."""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if "/site-packages/torch/" not in frame.filename.replace("\\", "/"):
            return f"{frame.filename}:{frame.lineno}"
    return ""


@contextmanager
def _redirect_stale_autograd_streams():
    """Let a recording proceed when a parameter's gradient accumulator last ran on another stream.

    Parameters keep their autograd accumulator between updates; one that last
    ran eagerly on the default stream (an eager fallback update, for example)
    would otherwise abort the recording. PyTorch's documented remedy redirects
    it to the recording stream. The flag is process-global, so it is restored.
    """
    setter = getattr(torch._C, "_set_override_stale_capture_stream", None)
    getter = getattr(torch._C, "_override_stale_capture_stream", None)
    if setter is None:
        yield
        return
    previous = bool(getter()) if getter is not None else False
    setter(True)
    try:
        yield
    finally:
        setter(previous)


__all__ = ["CudaGraphUpdater", "portable_optimizer_state"]
