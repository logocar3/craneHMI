"""Read-only training diagnostics with explicit missing data and reward epochs.

This module does not import Torch or Qt. An episode return is an accumulated
environment reward; actor objectives, state-value losses and entropy remain
separate fields. Missing algorithm-specific components stay unavailable.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import numpy as np


METRIC_SOURCES = {
    "critic_loss": ("loss_qvalue", "loss_value", "loss_critic", "critic_loss"),
    "actor_loss": ("loss_actor", "actor_loss"),
    "episode_return": ("training/episode_return",),
    # Mean reward per control step over all environments in the log interval; logged every
    # interval, also when no episode ended (long episodes end in bursts).
    "step_reward": ("training/step_reward",),
    "entropy": ("entropy",),
    "actor_q_loss": ("actor_q_loss",),
    "actor_policy_loss": ("actor_policy_loss",),
    "actor_entropy_loss": ("actor_entropy_loss",),
    "actor_alpha": ("actor_alpha",),
}


def _finite(value):
    if isinstance(value, bool) or value is None or value == "":
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _context(value):
    number = _finite(value)
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class TrainingMetricSample:
    transitions: float
    values: dict[str, float]
    stage_index: float | None = None
    reward_revision: float | None = None

    @property
    def context(self):
        return self.stage_index, self.reward_revision


def training_metric_sample(metrics: Mapping, *, transitions=None,
                           stage_index=None, reward_revision=None):
    """Keep a sample at its own logged step, even if status is newer.

    Missing historical entropy/decomposition values remain NaN. They cannot be
    recovered honestly from the actor loss or the post-optimizer alpha alone.
    """
    step = _finite(metrics.get("metric_transitions", metrics.get("transitions", transitions)))
    if not math.isfinite(step):
        return None
    values = {}
    for name, sources in METRIC_SOURCES.items():
        values[name] = math.nan
        for key in sources:
            value = _finite(metrics.get(key))
            if math.isfinite(value):
                values[name] = value
                break
    return TrainingMetricSample(
        step, values,
        _context(metrics.get("stage_index", stage_index)),
        _context(metrics.get("reward_revision", reward_revision)),
    )


METRIC_HISTORY_CAPACITY = 4000


def read_training_metric_history(path: str | Path, *, limit=METRIC_HISTORY_CAPACITY):
    """Hydrate the whole CSV history, tolerating partial writes.

    At most ``limit`` samples are kept: beyond it, neighbouring samples are
    merged (see ``compact_training_metric_history``), so the history always
    spans the complete run at a coarser resolution instead of dropping its start.
    """
    history = []
    try:
        with Path(path).open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sample = training_metric_sample(row)
                if sample is not None:
                    append_training_metric_sample(history, sample, capacity=limit)
    except (OSError, UnicodeError, csv.Error):
        pass
    return history


def _merge_samples(first, second):
    values = {}
    for key in second.values:
        pair = [value for value in (first.values.get(key, math.nan), second.values[key]) if math.isfinite(value)]
        values[key] = sum(pair) / len(pair) if pair else math.nan
    return TrainingMetricSample(second.transitions, values, second.stage_index, second.reward_revision)


def compact_training_metric_history(history):
    """Halve the resolution: merge neighbouring pairs into their mean (missing values ignored).

    Samples of different stages/reward revisions are never merged, so context
    breaks stay where they were. A merged sample sits at the later step.
    """
    samples = list(history)
    result, index = [], 0
    while index < len(samples):
        if index + 1 < len(samples) and samples[index].context == samples[index + 1].context:
            result.append(_merge_samples(samples[index], samples[index + 1]))
            index += 2
        else:
            result.append(samples[index])
            index += 1
    return result


def append_training_metric_sample(history, sample, *, capacity=None):
    """Append, then merge neighbours while ``history`` holds more than ``capacity`` samples."""
    _append_training_metric_sample(history, sample)
    if capacity is not None and len(history) > capacity:
        compacted = compact_training_metric_history(history)
        if len(compacted) < len(history):
            history.clear()
            history.extend(compacted)


def _append_training_metric_sample(history, sample):
    """Merge repeated log publications without erasing a completed return.

    A forced final log can have the same transition count after its episode
    accumulators were cleared. Missing values in that repeat are not new data.
    A new stage/reward or a new step always remains a separate sample.
    """
    if (history and history[-1].transitions == sample.transitions
            and history[-1].context == sample.context):
        previous = history[-1]
        merged = {key: value if math.isfinite(value) else previous.values.get(key, math.nan)
                  for key, value in sample.values.items()}
        history[-1] = TrainingMetricSample(sample.transitions, merged, sample.stage_index, sample.reward_revision)
    else:
        history.append(sample)


def metric_plot_data(history, key, *, negate=False, skip_missing=False):
    """Do not connect different stages/reward revisions or fill missing values.

    ``skip_missing`` omits samples without a value instead of plotting NaN.
    Episode returns exist only for log intervals in which an episode ended
    (a 20 s episode spans many 2 s logs), so NaN placeholders would break the
    line into isolated dots. Context breaks are still kept as NaN gaps, and no
    value is interpolated or invented.
    """
    steps, values = [], []
    previous = None
    for sample in history:
        value = sample.values.get(key, math.nan)
        if skip_missing and not math.isfinite(value):
            continue
        if previous is not None and (sample.context != previous.context
                                     or sample.transitions < previous.transitions):
            steps.append(sample.transitions)
            values.append(math.nan)
        steps.append(sample.transitions)
        values.append(-value if negate else value)
        previous = sample
    return np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
