"""Optional global learning-rate adaptation from independent evaluation.

Adam and, for SAC/TQC, temperature adaptation remain independent mechanisms. This
controller uses PyTorch's plateau scheduler only after the runner validates an
immutable, complete evaluation. Comparisons never cross a curriculum stage.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

from torch.optim.lr_scheduler import ReduceLROnPlateau

from .algorithm_configs import SACConfig, PPOConfig, TD3Config, TQCConfig

AlgorithmConfig = SACConfig | PPOConfig | TD3Config | TQCConfig


class StageLearningRateSchedule:
    """Serializable plateau schedules sharing one stage-local return signal.

    The first ``grace_evaluations`` accepted evaluations are ignored by the
    plateau detector. The next sets its baseline. With patience=5, a reduction
    requires six subsequent non-improving evaluations (PyTorch semantics).
    Alpha's learning rate stays constant unless explicitly opted in.
    """

    _FIELDS = (
        "lr_schedule", "lr_plateau_factor", "lr_plateau_patience",
        "lr_plateau_cooldown", "lr_plateau_min_delta", "lr_min_factor",
        "lr_plateau_grace_evaluations", "lr_schedule_alpha",
        "lr_restart_on_stage_change",
    )

    def __init__(self, agent, config: AlgorithmConfig, stage_index: int = 0):
        config.validate()
        self.config = config
        self.policy = {name: getattr(config, name, False) for name in self._FIELDS}
        self.optimizers = {"actor": agent.actor_optimizer,
                           "critic": agent.critic_optimizer,
                           "alpha": agent.alpha_optimizer}
        self.base_rates = {
            name: (getattr(config, name + "_learning_rate") or config.learning_rate)
            if optimizer is not None else None
            for name, optimizer in self.optimizers.items()
        }
        self.stage_index = int(stage_index)
        self.evaluations = self.total_evaluations = 0
        self.reductions = self.stage_reductions = 0
        self.last_snapshot_updates = -1
        self.last_evaluation_id = None
        self.reconfigurations = 0
        self.last_reconfiguration = None
        self.schedulers = self._make_schedulers()

    def _make_schedulers(self):
        if self.config.lr_schedule == "constant":
            return {}
        return {
            name: ReduceLROnPlateau(
                optimizer, mode="max", factor=self.config.lr_plateau_factor,
                patience=self.config.lr_plateau_patience,
                threshold=self.config.lr_plateau_min_delta, threshold_mode="abs",
                cooldown=self.config.lr_plateau_cooldown,
                min_lr=self.base_rates[name] * self.config.lr_min_factor,
                eps=0.0,
            )
            for name, optimizer in self.optimizers.items()
            if optimizer is not None and (name != "alpha" or getattr(self.config, "lr_schedule_alpha", False))
        }

    def current_rates(self) -> dict[str, float | None]:
        return {name: float(optimizer.param_groups[0]["lr"]) if optimizer is not None else None
                for name, optimizer in self.optimizers.items()}

    def reconfigure(self, config: AlgorithmConfig, *, reason: str = "online settings") -> dict[str, Any]:
        """Restart comparison/grace with the current rates as its new baseline.

        A reward edit changes the meaning of return. A manual optimizer edit
        changes the learning experiment. Neither should inherit a plateau best
        value, patience count, or stale evaluation from the previous settings.
        This leaves optimizer objects, momenta, and cumulative audit counters
        intact. The runner additionally rejects evaluations of older revisions.
        """
        config.validate()
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A nonempty reconfiguration reason is required")
        previous = self.status()
        self.config = config
        self.policy = {name: getattr(config, name, False) for name in self._FIELDS}
        self.base_rates = self.current_rates()
        self.evaluations = self.stage_reductions = 0
        self.last_snapshot_updates = -1
        self.last_evaluation_id = None
        self.schedulers = self._make_schedulers()
        self.reconfigurations += 1
        self.last_reconfiguration = {"reason": reason, "base_rates": dict(self.base_rates)}
        return {"reason": reason, "previous": previous, "current": self.status()}

    def observe_evaluation(self, mean_return: float, *, stage_index: int,
                           snapshot_updates: int, evaluation_id: str) -> dict[str, Any]:
        """Consume a fresh, already-validated evaluation, at most once.

        Identity/completeness/seed checks belong to runner.gate_result_matches.
        These additional stage/counter guards protect checkpoint continuation
        and prevent accidental duplicate calls from advancing patience.
        """
        if stage_index != self.stage_index:
            return {"counted": False, "reason": "different curriculum stage"}
        if (isinstance(snapshot_updates, bool) or not isinstance(snapshot_updates, int)
                or snapshot_updates < 0):
            raise ValueError("snapshot_updates must be a nonnegative integer")
        if (snapshot_updates <= self.last_snapshot_updates or
                evaluation_id == self.last_evaluation_id):
            return {"counted": False, "reason": "duplicate or stale evaluation"}
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("An evaluation identifier is required")
        if isinstance(mean_return, bool) or not isinstance(mean_return, (int, float)) or not math.isfinite(mean_return):
            raise ValueError("Learning-rate scheduling requires a finite evaluation mean_return")
        previous = self.current_rates()
        self.evaluations += 1
        self.total_evaluations += 1
        self.last_snapshot_updates = snapshot_updates
        self.last_evaluation_id = evaluation_id
        applied = bool(self.schedulers) and self.evaluations > self.config.lr_plateau_grace_evaluations
        if applied:
            for scheduler in self.schedulers.values():
                scheduler.step(float(mean_return))
        current = self.current_rates()
        reduced = [name for name in self.schedulers if current[name] < previous[name]]
        if reduced:
            self.reductions += 1
            self.stage_reductions += 1
        return {"counted": True, "scheduled": applied, "reduced": reduced,
                "previous_rates": previous, "current_rates": current,
                "mean_return": float(mean_return), "evaluation_id": evaluation_id}

    def start_stage(self, stage_index: int, *, chosen: bool = False) -> dict[str, Any]:
        """Begin a stage; ``chosen`` (an operator's stage choice) may move to any other stage."""
        if (isinstance(stage_index, bool) or not isinstance(stage_index, int) or stage_index < 0 or
                (stage_index <= self.stage_index if not chosen else stage_index == self.stage_index)):
            raise ValueError("A new learning-rate stage must advance the stage index")
        previous = self.current_rates()
        if self.config.lr_restart_on_stage_change:
            for name in self.schedulers:
                for group in self.optimizers[name].param_groups:
                    group["lr"] = self.base_rates[name]
        self.stage_index = stage_index
        self.evaluations = self.stage_reductions = 0
        self.last_snapshot_updates = -1
        self.last_evaluation_id = None
        self.schedulers = self._make_schedulers()
        return {"previous_rates": previous, "current_rates": self.current_rates(),
                "stage_index": self.stage_index,
                "restart_rates": self.config.lr_restart_on_stage_change}

    def status(self) -> dict[str, Any]:
        primary = self.schedulers.get("actor")
        best = None if primary is None or not math.isfinite(primary.best) else float(primary.best)
        return {"mode": self.config.lr_schedule, "stage_index": self.stage_index,
                "metric": "independent_evaluation/mean_return", "best": best,
                "evaluations": self.evaluations, "total_evaluations": self.total_evaluations,
                "grace_remaining": max(0, self.config.lr_plateau_grace_evaluations - self.evaluations)
                    if self.schedulers else 0,
                "num_bad_evals": 0 if primary is None else primary.num_bad_epochs,
                "cooldown_remaining": 0 if primary is None else primary.cooldown_counter,
                "reductions": self.reductions, "stage_reductions": self.stage_reductions,
                "current_rates": self.current_rates(),
                "schedule_alpha": getattr(self.config, "lr_schedule_alpha", False),
                "restart_on_stage_change": self.config.lr_restart_on_stage_change,
                "reconfigurations": self.reconfigurations,
                "last_reconfiguration": deepcopy(self.last_reconfiguration)}

    def state_dict(self) -> dict[str, Any]:
        result = {"schema_version": 2 if self.reconfigurations else 1, "policy": dict(self.policy),
                "base_rates": dict(self.base_rates), "current_rates": self.current_rates(),
                "stage_index": self.stage_index, "evaluations": self.evaluations,
                "total_evaluations": self.total_evaluations, "reductions": self.reductions,
                "stage_reductions": self.stage_reductions,
                "last_snapshot_updates": self.last_snapshot_updates,
                "last_evaluation_id": self.last_evaluation_id,
                "schedulers": {name: deepcopy(scheduler.state_dict())
                               for name, scheduler in self.schedulers.items()}}
        if self.reconfigurations:
            result.update(reconfigurations=self.reconfigurations,
                          last_reconfiguration=deepcopy(self.last_reconfiguration))
        return result

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        schema = state.get("schema_version")
        if (schema not in (1, 2) or state.get("policy") != self.policy or
                (schema == 1 and state.get("base_rates") != self.base_rates)):
            raise ValueError("Learning-rate checkpoint settings differ from this run")
        if state.get("stage_index") != self.stage_index:
            raise ValueError("Learning-rate checkpoint belongs to a different curriculum stage")
        if state.get("current_rates") != self.current_rates():
            raise ValueError("Load the matching optimizer state before its learning-rate schedule")
        if set(state.get("schedulers", {})) != set(self.schedulers):
            raise ValueError("Learning-rate checkpoint optimizer selection differs")
        counters = ("evaluations", "total_evaluations", "reductions", "stage_reductions")
        for name in counters:
            value = state.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid learning-rate checkpoint counter: {name}")
        if schema == 2:
            base = state.get("base_rates")
            if not isinstance(base, Mapping) or set(base) != set(self.base_rates):
                raise ValueError("Invalid learning-rate checkpoint baseline rates")
            for name, optimizer in self.optimizers.items():
                rate = base[name]
                if optimizer is None:
                    if rate is not None:
                        raise ValueError("Fixed-alpha checkpoint cannot contain an entropy learning rate")
                elif isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
                    raise ValueError("Invalid learning-rate checkpoint baseline rate")
            count = state.get("reconfigurations")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("Invalid learning-rate reconfiguration count")
            detail = state.get("last_reconfiguration")
            if not isinstance(detail, Mapping) or not isinstance(detail.get("reason"), str):
                raise ValueError("Invalid learning-rate reconfiguration details")
            self.base_rates = dict(base)
            self.schedulers = self._make_schedulers()
            self.reconfigurations = count
            self.last_reconfiguration = deepcopy(dict(detail))
        else:
            self.reconfigurations = 0
            self.last_reconfiguration = None
        for name in counters:
            setattr(self, name, state[name])
        self.last_snapshot_updates = int(state["last_snapshot_updates"])
        self.last_evaluation_id = state["last_evaluation_id"]
        for name, scheduler in self.schedulers.items():
            scheduler.load_state_dict(deepcopy(state["schedulers"][name]))


__all__ = ["StageLearningRateSchedule"]
