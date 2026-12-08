"""Actor/critic architecture resolution and parameter previews, without tensors.

Every construction path (training, targets, actor export, checkpoint
reconstruction, GUI preview) resolves widths here, so a preview can never
disagree with the networks that are actually allocated.

``actor_hidden_sizes`` and ``critic_hidden_sizes`` are optional per-family
overrides. ``None`` inherits the legacy shared ``hidden_sizes``; an empty list
is invalid (it is not a request to fall back). For PPO the critic family is
the state-value network.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

ROLES = ("actor", "critic")
MAX_WIDTH = 65536
MAX_LAYERS = 64


def validate_widths(widths, name="hidden_sizes"):
    """Return a validated tuple of positive integer widths.

    Rejects booleans, strings, fractional or nonpositive widths, empty lists
    and unsupported containers. A GUI may parse text into a list beforehand.
    """
    if isinstance(widths, (str, bytes, Mapping)) or not isinstance(widths, Sequence):
        raise ValueError(f"{name} must be a list of positive integers")
    values = tuple(widths)
    if not values:
        raise ValueError(f"{name} cannot be empty")
    if len(values) > MAX_LAYERS:
        raise ValueError(f"{name} may contain at most {MAX_LAYERS} layers")
    for width in values:
        if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= MAX_WIDTH:
            raise ValueError(f"{name} entries must be integers between 1 and {MAX_WIDTH}")
    return values


def normalize_override(widths, name):
    """Normalize an optional override: ``None`` stays ``None`` (inherit)."""
    return None if widths is None else validate_widths(widths, name)


def _get(settings, name):
    if isinstance(settings, Mapping):
        return settings.get(name)
    return getattr(settings, name, None)


def resolved_hidden_sizes(settings, role):
    """Resolve one network family's widths independently of the other."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    widths = _get(settings, role + "_hidden_sizes")
    if widths is None:
        widths = _get(settings, "hidden_sizes")
        return validate_widths(widths, "hidden_sizes")
    return validate_widths(widths, role + "_hidden_sizes")


def parse_widths_text(text):
    """Parse human input such as ``64, 64``, ``64 64`` or ``[64, 64]``.

    Blank text returns ``None`` (inherit ``hidden_sizes``).
    """
    if text is None:
        return None
    cleaned = str(text).strip().strip("[]()").replace(",", " ")
    if not cleaned.strip():
        return None
    values = []
    for token in cleaned.split():
        try:
            number = float(token)
        except ValueError as error:
            raise ValueError(f"Invalid layer width {token!r}") from error
        if not number.is_integer():
            raise ValueError(f"Layer widths must be whole numbers, got {token!r}")
        values.append(int(number))
    return list(validate_widths(values))


def mlp_parameter_count(input_dim, output_dim, hidden_sizes):
    """Dense layers [d_in, *hidden, d_out] including biases."""
    widths = [int(input_dim), *validate_widths(hidden_sizes), int(output_dim)]
    if widths[0] < 1 or widths[-1] < 1:
        raise ValueError("Network input and output dimensions must be positive")
    return sum((left + 1) * right for left, right in zip(widths, widths[1:]))


def _network(name, input_dim, output_dim, hidden, count=1, *, target=False):
    parameters = mlp_parameter_count(input_dim, output_dim, hidden)
    return {"name": name, "input_dim": int(input_dim), "output_dim": int(output_dim),
            "hidden_sizes": list(hidden), "count": int(count), "parameters_each": parameters,
            "parameters": parameters * int(count), "target": bool(target)}


def architecture_preview(algorithm, settings, observation_dim, action_dim=1, *, cost_signals=5, objectives=2):
    """Describe actual network shapes and trainable parameter counts.

    ``observation_dim`` must come from the real observation schema. Target
    networks are listed separately (training only, not exported). Counts are
    parameters, not inference-time measurements.
    """
    observation_dim, action_dim = int(observation_dim), int(action_dim)
    if observation_dim < 1 or action_dim < 1:
        raise ValueError("observation_dim and action_dim must be positive")
    actor_widths = resolved_hidden_sizes(settings, "actor")
    critic_widths = resolved_hidden_sizes(settings, "critic")
    q_input = observation_dim + action_dim
    networks = []
    extra = 0
    # D3PO conditions both networks on the preference w (one weight per objective).
    preference = int(objectives) if algorithm == "d3po" else 0
    if algorithm in ("sac", "tqc", "sac_lexicographic", "ppo", "d3po"):
        networks.append(_network("actor", observation_dim + preference, 2 * action_dim, actor_widths))
    elif algorithm == "td3":
        networks.append(_network("actor", observation_dim, action_dim, actor_widths))
        networks.append(_network("target actor", observation_dim, action_dim, actor_widths, target=True))
    else:
        raise ValueError(f"Unknown algorithm {algorithm!r}")
    if algorithm in ("sac", "td3"):
        for index in (1, 2):
            networks.append(_network(f"Q{index}", q_input, 1, critic_widths))
        networks.append(_network("target critics", q_input, 1, critic_widths, 2, target=True))
    elif algorithm == "tqc":
        count, quantiles = int(_get(settings, "num_critics")), int(_get(settings, "num_quantiles"))
        networks.append(_network("quantile critics", q_input, quantiles, critic_widths, count))
        networks.append(_network("target critics", q_input, quantiles, critic_widths, count, target=True))
    elif algorithm == "sac_lexicographic":
        signals = 1 + int(cost_signals)
        networks.append(_network("reward/cost critics (2 per signal)", q_input, 1, critic_widths, 2 * signals))
        networks.append(_network("target critics", q_input, 1, critic_widths, 2 * signals, target=True))
    elif algorithm == "d3po":
        networks.append(_network("value (one head per objective)", observation_dim + preference, preference,
                                 critic_widths))
    else:  # ppo
        networks.append(_network("value", observation_dim, 1, critic_widths))
    if algorithm in ("sac", "tqc", "sac_lexicographic") and not _get(settings, "fixed_alpha"):
        extra = 1  # learned temperature log(alpha)
    actor = sum(item["parameters"] for item in networks if item["name"] == "actor")
    trainable = sum(item["parameters"] for item in networks if not item["target"]) + extra
    targets = sum(item["parameters"] for item in networks if item["target"])
    return {"algorithm": algorithm, "observation_dim": observation_dim, "action_dim": action_dim,
            "actor_hidden_sizes": list(actor_widths), "critic_hidden_sizes": list(critic_widths),
            "critic_label": "value" if algorithm in ("ppo", "d3po") else "critic",
            "networks": networks, "actor_parameters": actor, "temperature_parameters": extra,
            "trainable_parameters": trainable, "target_parameters": targets}


def format_preview(preview):
    lines = [f"Observation inputs: {preview['observation_dim']}   actions: {preview['action_dim']}"]
    for item in preview["networks"]:
        dims = " → ".join(str(value) for value in
                          (item["input_dim"], *item["hidden_sizes"], item["output_dim"]))
        count = f" × {item['count']}" if item["count"] > 1 else ""
        tag = " (training-only target)" if item["target"] else ""
        lines.append(f"{item['name']}{count}: {dims} = {item['parameters']:,} parameters{tag}")
    if preview["temperature_parameters"]:
        lines.append("Temperature: 1 trainable scalar")
    lines.append(f"Trainable total: {preview['trainable_parameters']:,}   "
                 f"targets: {preview['target_parameters']:,}")
    return "\n".join(lines)


__all__ = ["validate_widths", "normalize_override", "resolved_hidden_sizes", "parse_widths_text",
           "mlp_parameter_count", "architecture_preview", "format_preview"]
