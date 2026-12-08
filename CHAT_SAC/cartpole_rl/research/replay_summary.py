"""Read-only score-comparison provenance for recorded episodes.

Matching numbers alone do not establish equivalent test conditions. This
module reports what was actually saved and deliberately leaves absent reward,
sampling and horizon metadata unknown. It has no learner or GUI dependency.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:
    from .replay import EpisodeReplay


def _positive_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _equal_numbers(first: float | None, second: float | None) -> bool | None:
    if first is None or second is None:
        return None
    # Saved reward context may use float32 while JSON timing uses float64.
    return math.isclose(first, second, rel_tol=1e-7, abs_tol=1e-12)


def _reward_identity(episode: EpisodeReplay) -> str | None:
    metadata = episode.metadata
    saved_hash = metadata.get("reward_hash")
    if isinstance(saved_hash, str) and saved_hash.strip():
        return saved_hash.strip()
    reward = metadata.get("reward")
    expression = reward.get("expression") if isinstance(reward, Mapping) else None
    if not isinstance(expression, str) or not expression.strip():
        return None
    from .rewards import REWARD_ENGINE_VERSION, RewardConfig, RewardFunction
    engine = metadata.get("reward_engine_version")
    if engine is not None and (isinstance(engine, bool) or not isinstance(engine, int)
                               or not 1 <= engine <= REWARD_ENGINE_VERSION):
        return None
    try:
        # Revision is a run-local label. It never determines semantic equality.
        function = RewardFunction(RewardConfig(expression=expression))
        if engine is not None and engine < function.engine_version:
            return None
        return function.config.digest
    except (TypeError, ValueError, RecursionError):
        return None


def _sampling_period(episode: EpisodeReplay) -> float | None:
    metadata = episode.metadata
    simulator = metadata.get("simulator")
    candidates = [metadata.get("sample_dt"), metadata.get("control_dt")]
    if isinstance(simulator, Mapping):
        candidates.append(simulator.get("control_dt"))
    context = episode.arrays.get("reward_context")
    if context is not None and context.ndim == 2 and context.shape[1] >= 1:
        periods = context[:, 0]
        if not np.allclose(periods, periods[0], rtol=1e-7, atol=1e-12):
            return None
        candidates.append(periods[0])
    explicit = [candidate for candidate in candidates if candidate is not None]
    if not explicit:
        return None
    numbers = [_positive_number(candidate) for candidate in explicit]
    if any(number is None for number in numbers):
        return None
    first = numbers[0]
    return first if all(_equal_numbers(first, number) for number in numbers[1:]) else None


def _episode_horizon(episode: EpisodeReplay) -> float | None:
    metadata = episode.metadata
    environment = metadata.get("environment")
    candidates = [metadata.get("episode_seconds")]
    if isinstance(environment, Mapping):
        candidates.append(environment.get("episode_seconds"))
    explicit = [candidate for candidate in candidates if candidate is not None]
    if not explicit:
        return None
    numbers = [_positive_number(candidate) for candidate in explicit]
    if any(number is None for number in numbers):
        return None
    first = numbers[0]
    return first if all(_equal_numbers(first, number) for number in numbers[1:]) else None


def _complete_recording(episode: EpisodeReplay) -> bool | None:
    times = episode.arrays["t"]
    if episode.sample_count < 2 or not math.isclose(float(times[0]), 0.0, abs_tol=1e-12):
        return False
    if not bool(episode.arrays["terminated"][-1] or episode.arrays["truncated"][-1]):
        return False
    period = _sampling_period(episode)
    if period is None:
        return None
    return bool(np.allclose(np.diff(times), period, rtol=1e-7, atol=1e-12))


def reward_comparison_conditions(first: EpisodeReplay, second: EpisodeReplay) -> dict[str, bool | None]:
    """Report score provenance without treating unknown values as matches.

    Match fields are True for a known match, False for a known difference,
    and None when either recording lacks sufficient trustworthy metadata.
    Complete fields separately report whether each recording starts at reset,
    contains every saved control interval and ends in termination/truncation.
    A known prefix, missing row or absent final flag is False; absent sampling
    metadata prevents confirming completeness and yields None.

    Hashes identify the saved reward semantics and take precedence over text;
    only explicitly saved expressions can supply a missing hash. Revision
    numbers are deliberately ignored. Missing reward metadata is never
    interpreted as the current default equation. Horizon is the configured
    maximum episode duration, not the observed time before a rail hit.

    Equal rewards, sampling and horizons are not sufficient to establish a
    controlled comparison: the caller must also report the existing seed,
    sensor, dynamics, initial-state and boundary checks from
    replay.comparison_conditions. Earlier termination and shorter duration
    can be genuine policy outcomes and are reported separately.
    """
    identity_a, identity_b = _reward_identity(first), _reward_identity(second)
    return {
        "same_reward_function": None if identity_a is None or identity_b is None else identity_a == identity_b,
        "same_sampling_period": _equal_numbers(_sampling_period(first), _sampling_period(second)),
        "same_episode_horizon": _equal_numbers(_episode_horizon(first), _episode_horizon(second)),
        "same_recorded_duration": _equal_numbers(first.duration, second.duration),
        "complete_primary": _complete_recording(first),
        "complete_comparison": _complete_recording(second),
    }
