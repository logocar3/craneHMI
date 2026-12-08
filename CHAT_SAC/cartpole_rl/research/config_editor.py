"""Form-based editor for research configurations (PySide6).

Every setting gets a typed control generated from the configuration dataclasses
and the simulator backend's parameter catalogue:

* dropdowns for enumerated values (algorithm, devices, schedules, modes, ...);
* number boxes that accept scientific notation (``3e-4``) and step adaptively;
* "set" check boxes for optional values, showing what an unset value means;
* autocompleting parameter names in stage overrides and randomization tables,
  and autocompleting variables/functions in reward expressions;
* a "Find setting" box that jumps to any setting by name.

The draft is validated continuously with the same code that loads a
configuration for training. The editor only writes new files; it never changes
a running learner or overwrites a run's saved configuration.

The non-Qt helpers at the top (field specifications, document assembly and
error routing) are importable without PySide6 and are unit-tested.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import math
import os
from pathlib import Path
import typing
from typing import Any, Mapping

from ..simulators.registry import available_backends, backend_for, get_backend
from .algorithm_configs import (ALGORITHM_CONFIG_TYPES, ALGORITHM_NAMES, FIELD_GROUPS, GROUP_HELP, SHARED_FIELDS,
                                algorithm_label, field_group, shared_default_differences)
from .config import EnvironmentConfig, ResearchConfig
from .config_help import tooltip_html
from .config_io import parse_config_text
from .learning_schedule import LearningScheduleConfig, StageGateConfig
from .rewards import FUNCTION_ARITY, VARIABLES, RewardConfig

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    QT_AVAILABLE = True
except ImportError:  # The helpers below stay usable for tests and scripts.
    QT_AVAILABLE = False


# --------------------------------------------------------------------------
# Field specifications (no Qt)
# --------------------------------------------------------------------------

DEVICES = ("auto", "cpu", "cuda", "cuda:0", "cuda:1")
PLANS = (("fixed", "Fixed plant (no curriculum)"),
         ("curriculum", "Friction curriculum (0 → 100 % friction)"),
         ("learning_schedule", "Learning schedule (explicit stages)"),
         ("staged_curriculum", "Staged curriculum (legacy)"))
ALGORITHM_SECTIONS = {name: name for name in ALGORITHM_NAMES}
_GROUP_ORDER = {group: index for index, group in enumerate(FIELD_GROUPS)}


def _comparable(value):
    if isinstance(value, (list, tuple)):
        return tuple(_comparable(item) for item in value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def algorithm_defaults(algorithm: str) -> dict:
    """Default values of ``algorithm``'s settings as a plain mapping."""
    return asdict(ALGORITHM_CONFIG_TYPES[algorithm]())


def carry_shared_settings(current: Mapping, old_algorithm: str, new_algorithm: str,
                          new_values: Mapping | None = None) -> dict:
    """Shared settings for ``new_algorithm`` after switching from ``old_algorithm``.

    Per shared setting: a value the new algorithm's section already sets away from
    its default (e.g. loaded from the file) is kept; otherwise a value the user
    changed from the old algorithm's default carries over; otherwise the new
    algorithm's own default applies (e.g. PPO's smaller gradient clip).
    """
    old_defaults, new_defaults = algorithm_defaults(old_algorithm), algorithm_defaults(new_algorithm)
    new_values = dict(new_values or {})
    result = {}
    for name in SHARED_FIELDS:
        own = new_values.get(name, new_defaults[name])
        if _comparable(own) != _comparable(new_defaults[name]):
            result[name] = own
        elif name in current and _comparable(current[name]) != _comparable(old_defaults[name]):
            result[name] = current[name]
        else:
            result[name] = new_defaults[name]
    return result


def algorithm_specs(algorithm: str, *, shared: bool) -> list:
    """Field specifications of ``algorithm``'s shared or specific settings, grouped and ordered."""
    specs = [spec for spec in dataclass_specs(ALGORITHM_SECTIONS[algorithm], ALGORITHM_CONFIG_TYPES[algorithm])
             if (spec.name in SHARED_FIELDS) == shared]
    for spec in specs:
        spec.group = field_group(spec.name)
    order = {name: index for group in FIELD_GROUPS.values() for index, name in enumerate(group)}
    return sorted(specs, key=lambda spec: (_GROUP_ORDER[spec.group], order[spec.name]))


def shared_defaults_note(algorithm: str) -> str:
    """One line naming the shared defaults that differ for ``algorithm`` ('' if none)."""
    differences = shared_default_differences(algorithm)
    if not differences:
        return ""
    parts = [f"{humanize(name).lower()} {_format_default(own)} (usually {_format_default(usual)})"
             for name, (usual, own) in differences.items()]
    return f"{algorithm_label(algorithm)} defaults differ: " + "; ".join(parts) + "."


def _format_default(value):
    if value is None:
        return "unset"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return f"{value:g}" if isinstance(value, float) else str(value)


@dataclass
class FieldSpec:
    """How one setting is shown and edited."""

    name: str
    kind: str                 # bool, int, float, str, choice, int_list, float_list, str_list,
                              # yaml, expression, entropy, int_pair
    default: Any = None
    optional: bool = False
    choices: tuple = ()
    editable: bool = False    # choice: free text allowed besides the listed values
    label: str = ""
    unit: str = ""
    tooltip: str = ""
    none_label: str = "not set"
    minimum: float | None = None
    maximum: float | None = None
    group: str = ""
    help: str = ""            # rich-text tooltip: meaning and effect of increasing/decreasing

    def __post_init__(self):
        if not self.label:
            self.label = humanize(self.name)


def humanize(name: str) -> str:
    text = name.replace("_", " ")
    for old, new in (("lr ", "LR "), (" lr", " LR"), ("kl", "KL"), ("mlflow", "MLflow"), ("uri", "URI"),
                     ("dt", "Δt"), (" deg", " (deg)"), ("20y", "at 20 years"), ("std", "std. dev.")):
        text = text.replace(old, new)
    return text[:1].upper() + text[1:]


# (section or "*", field) -> overrides of the derived specification.
HINTS: dict[tuple[str, str], dict] = {
    ("training", "device"): dict(kind="choice", choices=DEVICES, editable=True,
                                 tooltip="Simulator device (and learner device unless Learner device is set). "
                                         "cuda never falls back silently to cpu."),
    ("training", "learner_device"): dict(kind="choice", choices=("cuda", "cpu", "cuda:0", "cuda:1"), editable=True,
                                         none_label="same as Device",
                                         tooltip="SAC learner device; cuda with Device = cpu is the fast split."),
    ("training", "cuda_graph_updates"): dict(label="CUDA graph updates"),
    ("evaluation", "device"): dict(kind="choice", choices=DEVICES, editable=True,
                                   tooltip="Device of the independent evaluation worker."),
    ("training", "dtype"): dict(kind="choice", choices=("float32", "float64")),
    ("*", "replay_device"): dict(kind="choice", choices=("same", "cpu", "cuda", "cuda:0"), editable=True,
                                 tooltip="same: the learner's device"),
    ("*", "lr_schedule"): dict(kind="choice", choices=("constant", "plateau"),
                               tooltip="plateau lowers the learning rate when evaluation stops improving"),
    ("*", "actor_scale_mode"): dict(kind="choice", choices=("softplus", "bounded_log_std")),
    ("d3po", "advantage_scale"): dict(kind="choice", choices=("advantage", "return")),
    ("*", "target_entropy"): dict(kind="entropy", tooltip="auto = -action dimension, or a number"),
    ("*", "hidden_sizes"): dict(kind="int_list", tooltip="Hidden layer widths, e.g. 256, 256"),
    ("*", "actor_hidden_sizes"): dict(kind="int_list", none_label="same as hidden sizes"),
    ("*", "critic_hidden_sizes"): dict(kind="int_list", none_label="same as hidden sizes"),
    ("*", "actor_learning_rate"): dict(none_label="= learning rate"),
    ("*", "critic_learning_rate"): dict(none_label="= learning rate"),
    ("*", "alpha_learning_rate"): dict(none_label="= learning rate"),
    ("*", "min_alpha"): dict(none_label="no lower limit"),
    ("*", "max_alpha"): dict(none_label="no upper limit"),
    ("*", "max_grad_norm"): dict(none_label="no clipping"),
    **{(section, "critic_hidden_sizes"): dict(label="Value network hidden sizes", none_label="same as hidden sizes")
       for section in ("ppo", "d3po")},
    **{(section, "critic_learning_rate"): dict(label="Value network learning rate", none_label="= learning rate")
       for section in ("ppo", "d3po")},
    ("d3po", "evaluation_preference"): dict(none_label="equal weights",
                                            tooltip="One weight per reward objective, e.g. 0.7, 0.3"),
    ("*", "value_clip"): dict(none_label="off"),
    ("*", "target_kl"): dict(none_label="off"),
    ("*", "gamma"): dict(tooltip="Discount per control step (0.9995 ≈ 4 s horizon at 500 Hz)"),
    ("environment", "episode_seconds"): dict(unit="s", tooltip="Must be a multiple of the control period"),
    ("environment", "success_angle_deg"): dict(unit="°"),
    ("environment", "success_cart_position"): dict(unit="m", none_label="derived from the rail"),
    ("environment", "success_hold_seconds"): dict(unit="s"),
    ("environment", "operating_clearance"): dict(unit="m", tooltip="Inner termination boundary inside the rail"),
    ("environment", "history_stride"): dict(unit="samples"),
    ("environment", "history_length"): dict(tooltip="Measured frames given to the policy"),
    ("environment", "task"): dict(kind="choice", choices=("swingup", "tracking"),
                                  tooltip="swingup: balance upright; tracking: move the hanging pole to random references"),
    ("environment", "reference_range"): dict(unit="m", none_label="0.6 × operating limit"),
    ("environment", "reference_start_range"): dict(unit="m", none_label="±5 cm around the centre"),
    ("environment", "reward_inputs"): dict(none_label="none"),
    ("environment", "start_sway_input"): dict(none_label="±0.05 rad (±2.9°) start"),
    ("environment", "reference_min_step"): dict(unit="m"),
    ("environment", "reference_position_tolerance"): dict(unit="m"),
    ("environment", "reference_velocity_tolerance"): dict(unit="m/s"),
    ("environment", "reference_angle_tolerance_deg"): dict(unit="°"),
    ("environment", "reference_angular_velocity_tolerance"): dict(unit="rad/s"),
    ("environment", "reference_hold_seconds"): dict(unit="s"),
    ("training", "log_every_seconds"): dict(unit="s"),
    ("evaluation", "poll_seconds"): dict(unit="s"),
    ("evaluation", "final_wait_seconds"): dict(unit="s"),
    ("logging", "mlflow_uri"): dict(none_label="local ./mlruns"),
    ("multiobjective", "signal_source"): dict(kind="choice", choices=("state", "measurement")),
    ("multiobjective", "objective_order"): dict(kind="str_list", choices=("x", "phi", "u"),
                                                tooltip="Lexicographic order, e.g. x, phi, u"),
    ("multiobjective", "objective_tolerances"): dict(kind="yaml", tooltip="Mapping, e.g. {x: 0.02, phi: 0.02, u: 0.01}"),
    ("staged_curriculum", "delay_ranges"): dict(kind="yaml", tooltip="List of [min, max] delays per stage, e.g. [[0, 0], [1, 3]]"),
    ("reward", "expression"): dict(kind="expression"),
    ("reward", "objectives"): dict(
        kind="yaml", label="Objectives (vector)",
        tooltip="Vector reward: a list of {name, expression}, e.g. [{name: balance, expression: cos(phi)}, "
                "{name: effort, expression: -0.01*action**2}]. Drawn as regions on the canvas below "
                "(▭ Objective / ◌ Lasso). D3PO needs at least 2; other algorithms use only the expression."),
    ("policy_protection", "eval_every_transitions"): dict(tooltip="Aggregate environment transitions between candidate evaluations"),
    ("policy_protection.evaluation", "scenarios"): dict(
        kind="yaml", tooltip="Empty [] = one group per training stage. Otherwise a list such as "
                             "[{name: nominal}, {name: aged, stage: 3, simulator: {age_years: 20}}]"),
    ("policy_protection.evaluation", "protected_groups"): dict(none_label="groups the verified best has mastered"),
    ("policy_protection.evaluation", "baseline_groups"): dict(none_label="the first group"),
    ("policy_protection.evaluation", "target_groups"): dict(none_label="all groups"),
    ("policy_protection.evaluation", "critical_groups"): dict(none_label="all groups"),
    ("policy_protection.promotion", "min_target_improvement"): dict(tooltip="Absolute success-rate points"),
    ("policy_protection.promotion", "metric"): dict(kind="choice", choices=("success", "return")),
    ("policy_protection.promotion", "improvement_confidence"): dict(tooltip="Paired-bootstrap probability; 0 disables"),
    ("policy_protection.protected_replay", "sample_fraction"): dict(tooltip="Share of every batch from the reservoir"),
    ("reward", "revision"): dict(tooltip="Bumped by live reward edits; normally leave unchanged"),
    ("simulator.spatial_friction", "interpolation"): dict(kind="choice", choices=("smoothstep", "pchip", "linear")),
    ("simulator.spatial_friction", "max_peak_to_peak_N"): dict(unit="N", label="Max peak-to-peak", maximum=1.0,
                                                               minimum=0.0),
    ("simulator.spatial_friction", "typical_bump_width_m"): dict(unit="m", label="Typical bump width range"),
    ("simulator.spatial_friction", "bump_width_limits_m"): dict(unit="m", label="Bump width limits"),
    ("simulator.spatial_friction", "transition_width_m"): dict(unit="m", label="Transition width range"),
    ("simulator.spatial_friction", "log_width_std_range"): dict(label="Log-width std. dev. range"),
}
# Fields the editor controls elsewhere (plan selector, schedule page).
HIDDEN = {("curriculum", "enabled"), ("staged_curriculum", "enabled"), ("learning_schedule", "enabled")}


def _kind_for(annotation) -> tuple[str, bool]:
    """(kind, optional) from a resolved type annotation."""
    args = typing.get_args(annotation)
    optional = type(None) in args
    if optional:
        others = [arg for arg in args if arg is not type(None)]
        annotation = others[0] if len(others) == 1 else typing.Union[tuple(others)]
        args = typing.get_args(annotation)
    origin = typing.get_origin(annotation)
    if annotation is bool:
        return "bool", optional
    if annotation is int:
        return "int", optional
    if annotation is float:
        return "float", optional
    if annotation is str:
        return "str", optional
    if origin is tuple:
        if args == (int, int):
            return "int_pair", optional
        if args[:1] == (int,):
            return "int_list", optional
        if args[:1] == (float,):
            return "float_list", optional
        if args[:1] == (str,):
            return "str_list", optional
    return "yaml", optional


def dataclass_specs(section: str, cls) -> list[FieldSpec]:
    hints = typing.get_type_hints(cls)
    defaults = cls()
    result = []
    for item in fields(cls):
        if (section, item.name) in HIDDEN:
            continue
        kind, optional = _kind_for(hints[item.name])
        spec = FieldSpec(item.name, kind, getattr(defaults, item.name), optional)
        for key in (("*", item.name), (section, item.name)):
            for attribute, value in HINTS.get(key, {}).items():
                setattr(spec, attribute, value)
        spec.help = tooltip_html(section, spec.name, label=spec.label, unit=spec.unit, default=spec.default,
                                 short=spec.tooltip, none_label=spec.none_label, kind=spec.kind)
        result.append(spec)
    return result


def simulator_specs(backend, *, nested: bool = True) -> list[FieldSpec]:
    """Plant controls. ``nested``: a settings block (``spatial_friction``) becomes one control per
    setting named ``block.setting`` (see :func:`fold_dotted`); otherwise one YAML control."""
    result = []
    hints = typing.get_type_hints(backend.config_type)
    for spec in backend.parameters():
        block = hints.get(spec.name)
        if spec.kind == "mapping" and nested and is_dataclass(block):
            for item in dataclass_specs(f"simulator.{spec.name}", block):
                item.name = f"{spec.name}.{item.name}"
                item.group = spec.group
                result.append(item)
            continue
        kind = {"real": "float", "integer": "int", "choice": "choice", "integer_range": "int_pair",
                "mapping": "yaml"}[spec.kind]
        none_label = ("derived" if spec.name == "pole_inertia" else
                      "fixed delay" if spec.kind == "integer_range" else
                      "shared value" if spec.group == "Friction per direction" else "not set")
        tooltip = spec.description + ("" if spec.randomizable else "  (fixed for a whole stage)")
        result.append(FieldSpec(spec.name, kind, spec.default, spec.optional, tuple(spec.choices), False,
                                spec.label, spec.unit, f"{spec.name}: {tooltip}".rstrip(": "), none_label,
                                spec.minimum, spec.maximum, spec.group,
                                simulator_help(spec.name, spec, none_label)))
    return result


def simulator_help(name: str, spec=None, none_label: str = "") -> str:
    """Rich-text tooltip of a simulator parameter (``spec``: the backend's ParameterSpec)."""
    if spec is None:
        return tooltip_html("simulator", name)
    short = spec.description + ("" if spec.randomizable else " (fixed for a whole stage)")
    return tooltip_html("simulator", name, label=spec.label, unit=spec.unit, default=spec.default,
                        short=short.strip(), none_label=none_label)


def fold_dotted(values: Mapping[str, Any]) -> dict:
    """``{"block.setting": v}`` → ``{"block": {"setting": v}}``; other names unchanged."""
    result: dict[str, Any] = {}
    for name, value in values.items():
        if "." in name:
            block, setting = name.split(".", 1)
            result.setdefault(block, {})[setting] = value
        else:
            result[name] = value
    return result


def dotted_value(values: Mapping[str, Any], name: str, default):
    """The value of ``name`` (possibly ``block.setting``) in a folded mapping."""
    if "." in name:
        block, setting = name.split(".", 1)
        inner = values.get(block)
        return inner.get(setting, default) if isinstance(inner, Mapping) else default
    return values.get(name, default)


def _plant_default(name: str, model=None):
    """Value a plant-file mapping implies for an omitted parameter (its default)."""
    try:
        spec = get_backend(model).parameter(name)
    except (KeyError, ValueError):
        return None
    return spec.default


def section_values(obj) -> dict:
    """A configuration section object as a plain dictionary."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return asdict(obj)


def unbound_schedule(raw: Mapping | None, config: ResearchConfig) -> dict:
    """The learning schedule as authored, without the global reward frozen into its defaults.

    ``ResearchConfig`` binds the global reward into ``learning_schedule.defaults``
    so live edits cannot change a running schedule. An editor must not bake it
    in, or a later change of the global reward would silently not apply.
    """
    if isinstance(raw, Mapping) and isinstance(raw.get("learning_schedule"), Mapping):
        return LearningScheduleConfig.from_dict(raw["learning_schedule"]).to_dict()
    values = config.learning_schedule.to_dict()
    defaults = dict(values.get("defaults", {}))
    if defaults.get("reward") == config.reward.to_dict():
        defaults.pop("reward")
    values["defaults"] = defaults
    return values


def training_plan(config: ResearchConfig) -> str:
    for key in ("learning_schedule", "staged_curriculum", "curriculum"):
        if getattr(config, key).enabled:
            return key
    return "fixed"


def assemble_document(sections: Mapping[str, Any], *, plan: str, plant_file: str | None = None,
                      plant_values: Mapping | None = None) -> dict:
    """Combine edited sections into a configuration mapping.

    ``plant_file`` keeps a plant-model-file reference: only parameters that
    differ from the file's plant (``plant_values``) are written as overrides.
    """
    document = {name: (dict(value) if isinstance(value, Mapping) else value) for name, value in sections.items()}
    for key in ("curriculum", "staged_curriculum", "learning_schedule"):
        document.setdefault(key, {})
        document[key] = {**document[key], "enabled": plan == key}
    if plant_file:
        simulator = dict(document["simulator"])
        model = simulator.pop("model", None)
        overrides = {name: value for name, value in simulator.items()
                     if plant_values is None or plant_values.get(name, _plant_default(name, model)) != value}
        document["simulator"] = {"file": plant_file, **({"model": model} if model else {}), **overrides}
    return document


def relative_plant_path(plant_file: str, target: Path) -> str:
    """Plant path relative to the configuration's folder when possible (portable runs)."""
    path = Path(plant_file)
    try:
        return Path(os.path.relpath(path.resolve(), Path(target).resolve().parent)).as_posix()
    except ValueError:  # Another drive on Windows.
        return path.resolve().as_posix()


# Error text -> editor page.
_PAGE_WORDS = (
    ("protection", ("policy_protection",)),
    ("schedule", ("learning_schedule", "stages[", "stage ", "randomization", "adaptive", "gate")),
    ("reward", ("reward", "expression")),
    ("multiobjective", ("multiobjective", "lexicographic")),
    ("restarts", ("state_restarts",)),
    ("curriculum", ("curriculum", "friction scale")),
    ("evaluation", ("evaluation",)),
)


def pages_for_error(message: str, simulator_names=(), environment_names=(), training_names=(),
                    algorithm_names=()) -> list[str]:
    """Editor pages an error may concern, most specific first (a stage error also names its field's page)."""
    text = message.lower()
    pages = [page for page, words in _PAGE_WORDS if any(word in text for word in words)]
    for page, names in (("plant", simulator_names), ("episode", environment_names),
                        ("training", training_names), ("algorithm", algorithm_names)):
        if any(name.lower() in text for name in names) and page not in pages:
            pages.append(page)
    if not pages and "seed" in text:
        pages.append("training")
    return pages or ["overview"]


def page_for_error(message: str, *names, **named) -> str:
    return pages_for_error(message, *names, **named)[0]


EXPRESSION_WORDS = tuple(sorted(VARIABLES)) + tuple(f"{name}(" for name in sorted(FUNCTION_ARITY))
EXPRESSION_HELP = {
    "x": "measured cart position [m]", "phi": "measured pole angle [rad], 0 = upright", "action": "policy action in [-1, 1]",
    "u": "applied voltage [V]", "dt": "control period [s]", "position_limit": "rail half-length [m]",
    "voltage_limit": "maximum voltage [V]", "terminated": "1 on rail contact", "truncated": "1 at the time limit",
    "step": "control step in the episode", "t": "time in the episode [s]", "pi": "π",
    **{f"input{index}": f"reward input {index} (environment.reward_inputs; 0 if not configured)" for index in range(1, 9)},
}


def _format_number(value) -> str:
    """Readable text for notes and summaries (may round)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ") if abs(value) >= 10000 else str(value)
    return f"{value:.6g}"


def exact_number(value) -> str:
    """Shortest text that reads back as exactly the same float (0.0003, 0.9994988714245354)."""
    return repr(float(value))


# --------------------------------------------------------------------------
# Qt editor
# --------------------------------------------------------------------------

if QT_AVAILABLE:
    import yaml

    def _guard_wheel(base):
        """Scrolling the page must not change a value under the pointer."""
        class Guarded(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

            def wheelEvent(self, event):
                if self.hasFocus():
                    super().wheelEvent(event)
                else:
                    event.ignore()
        Guarded.__name__ = base.__name__
        return Guarded

    ComboBox = _guard_wheel(QtWidgets.QComboBox)
    SpinBox = _guard_wheel(QtWidgets.QSpinBox)

    class NumberBox(_guard_wheel(QtWidgets.QDoubleSpinBox)):
        """A real number with scientific notation (3e-4) and adaptive arrow steps."""

        def __init__(self, minimum=-1e15, maximum=1e15, parent=None):
            self.integer = False  # read by textFromValue during construction
            super().__init__(parent)
            self.setDecimals(20)  # no rounding of stored values; display is exact_number
            self.setRange(minimum, maximum)
            self.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            self.setKeyboardTracking(False)
            self.setMinimumWidth(130)
            self.integer = False

        def set_integer(self, integer):
            self.integer = bool(integer)
            self.setSingleStep(1.0)
            self.setStepType(QtWidgets.QAbstractSpinBox.StepType.DefaultStepType if integer
                             else QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            self.setValue(round(self.value()) if integer else self.value())
            self.lineEdit().setText(self.textFromValue(self.value()))

        def textFromValue(self, value):
            return str(int(round(value))) if self.integer else exact_number(value)

        def valueFromText(self, text):
            try:
                return float(text.replace(",", ".").replace(" ", ""))
            except ValueError:
                return self.value()

        def validate(self, text, position):
            cleaned = text.replace(",", ".").replace(" ", "")
            try:
                value = float(cleaned)
            except ValueError:
                partial = cleaned in ("", "-", "+", ".", "-.", "+.") or cleaned.lower().endswith(("e", "e-", "e+"))
                state = QtGui.QValidator.State.Intermediate if partial else QtGui.QValidator.State.Invalid
                return state, text, position
            if not math.isfinite(value) or not self.minimum() <= value <= self.maximum():
                return QtGui.QValidator.State.Intermediate, text, position
            return QtGui.QValidator.State.Acceptable, text, position

        def fixup(self, text):
            return self.textFromValue(self.value())

    class FieldEditor(QtWidgets.QWidget):
        """One typed control with get()/set() and a changed signal."""
        changed = QtCore.Signal()

        def __init__(self, spec: FieldSpec, parent=None):
            super().__init__(parent)
            self.spec = spec
            layout = QtWidgets.QHBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.enable = None
            if spec.optional:
                self.enable = QtWidgets.QCheckBox()
                self.enable.setToolTip(f"Unchecked: {spec.none_label}")
                self.enable.toggled.connect(self._toggled)
                layout.addWidget(self.enable)
            self.widget = self._make(spec)
            layout.addWidget(self.widget, 1)
            self.none_hint = None
            if spec.optional:
                self.none_hint = QtWidgets.QLabel(spec.none_label)
                self.none_hint.setStyleSheet("color:#8a99ad; font-style:italic;")
                layout.addWidget(self.none_hint)
            if spec.help or spec.tooltip:
                self.setToolTip(spec.help or spec.tooltip)
            self.set(spec.default)

        # -- construction --------------------------------------------------
        def _make(self, spec):
            kind = spec.kind
            if kind == "bool":
                widget = QtWidgets.QCheckBox()
                widget.toggled.connect(self.changed)
            elif kind == "int":
                widget = SpinBox()
                low = 0 if spec.minimum is None else int(spec.minimum)
                widget.setRange(min(low, 0) if spec.minimum is None else low, 2_147_483_647)
                widget.setGroupSeparatorShown(True)
                widget.setKeyboardTracking(False)
                widget.setMinimumWidth(130)
                widget.valueChanged.connect(self.changed)
            elif kind == "float":
                widget = NumberBox(-1e15 if spec.minimum is None else spec.minimum,
                                   1e15 if spec.maximum is None else spec.maximum)
                widget.valueChanged.connect(self.changed)
            elif kind in ("choice", "entropy"):
                widget = ComboBox()
                choices = spec.choices if kind == "choice" else ("auto",)
                widget.addItems([str(choice) for choice in choices])
                widget.setEditable(spec.editable or kind == "entropy")
                if widget.isEditable():
                    widget.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
                    widget.lineEdit().editingFinished.connect(self.changed)
                    completer = widget.completer()
                    if completer is not None:
                        completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
                        completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
                widget.currentIndexChanged.connect(self.changed)
                widget.setMinimumWidth(160)
            elif kind == "int_pair":
                widget = QtWidgets.QWidget()
                row = QtWidgets.QHBoxLayout(widget); row.setContentsMargins(0, 0, 0, 0)
                self._low, self._high = SpinBox(), SpinBox()
                for box, label in ((self._low, "from"), (self._high, "to")):
                    box.setRange(0, 1000); box.valueChanged.connect(self.changed)
                    row.addWidget(QtWidgets.QLabel(label)); row.addWidget(box)
                row.addStretch()
            elif kind == "expression":
                widget = ExpressionEdit()
                widget.textChanged.connect(self.changed)
            else:  # str, lists, yaml
                widget = QtWidgets.QLineEdit()
                widget.setMinimumWidth(220)
                if kind == "int_list":
                    widget.setValidator(QtGui.QRegularExpressionValidator(
                        QtCore.QRegularExpression(r"^\s*\d+(\s*,\s*\d+)*\s*,?\s*$")))
                    widget.setPlaceholderText("e.g. 256, 256")
                elif kind == "float_list":
                    widget.setPlaceholderText("comma-separated numbers")
                elif kind == "str_list" and spec.choices:
                    widget.setPlaceholderText(", ".join(spec.choices))
                    completer = QtWidgets.QCompleter(list(spec.choices), widget)
                    widget.setCompleter(completer)
                elif kind == "yaml":
                    widget.setPlaceholderText("YAML value")
                widget.editingFinished.connect(self.changed)
            return widget

        def _toggled(self, checked):
            self.widget.setEnabled(checked)
            if self.none_hint is not None:
                self.none_hint.setVisible(not checked)
            self.changed.emit()

        # -- value access ----------------------------------------------------
        def set(self, value):
            blocker = QtCore.QSignalBlocker(self)
            spec, widget = self.spec, self.widget
            if self.enable is not None:
                self.enable.setChecked(value is not None)
                self._toggled(value is not None)
                if value is None:
                    value = spec.default
            if value is None:
                value = {"int": 0, "float": 0.0, "bool": False, "int_pair": (0, 0)}.get(spec.kind, "")
            inner = [widget] + widget.findChildren(QtWidgets.QWidget)
            blockers = [QtCore.QSignalBlocker(item) for item in inner]
            kind = spec.kind
            if kind == "bool":
                widget.setChecked(bool(value))
            elif kind == "int":
                widget.setValue(int(value))
            elif kind == "float":
                widget.setValue(float(value))
            elif kind in ("choice", "entropy"):
                text = str(value)
                index = widget.findText(text)
                if index < 0 and widget.isEditable():
                    widget.setEditText(text)
                elif index < 0:
                    widget.addItem(text); widget.setCurrentIndex(widget.count() - 1)
                else:
                    widget.setCurrentIndex(index)
            elif kind == "int_pair":
                low, high = value if value else (0, 0)
                self._low.setValue(int(low)); self._high.setValue(int(high))
            elif kind == "expression":
                widget.setPlainText(str(value))
            elif kind in ("int_list", "float_list", "str_list"):
                widget.setText(", ".join(exact_number(item) if kind == "float_list" else str(item)
                                         for item in (value or ())))
            elif kind == "yaml":
                widget.setText(yaml.safe_dump(_plain(value), default_flow_style=True, sort_keys=False).strip()
                               .removesuffix("...").strip())
            else:
                widget.setText(str(value))
            del blockers, blocker

        def get(self):
            if self.enable is not None and not self.enable.isChecked():
                return None
            kind, widget = self.spec.kind, self.widget
            if kind == "bool":
                return widget.isChecked()
            if kind == "int":
                return widget.value()
            if kind == "float":
                widget.interpretText()
                return widget.value()
            if kind == "choice":
                return widget.currentText().strip()
            if kind == "entropy":
                text = widget.currentText().strip()
                try:
                    return float(text)
                except ValueError:
                    return text
            if kind == "int_pair":
                return [self._low.value(), self._high.value()]
            if kind == "expression":
                return widget.toPlainText().strip()
            text = widget.text().strip()
            if kind == "int_list":
                return [int(part) for part in text.replace(" ", "").split(",") if part]
            if kind == "float_list":
                return [float(part) for part in text.replace(" ", "").split(",") if part]
            if kind == "str_list":
                return [part.strip() for part in text.split(",") if part.strip()]
            if kind == "yaml":
                return yaml.safe_load(text) if text else None
            return text

        def focus(self):
            target = self.widget
            if self.enable is not None and not self.enable.isChecked():
                target = self.enable
            target.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def _plain(value):
        if isinstance(value, Mapping):
            return {key: _plain(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [_plain(item) for item in value]
        return value

    class ExpressionEdit(QtWidgets.QPlainTextEdit):
        """Reward expression with completion of variables and functions (Ctrl+Space or while typing)."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setTabChangesFocus(True)
            self.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.setMaximumHeight(90)
            self.setPlaceholderText("e.g. cos(phi) - 0.01 * action**2 - 10 * terminated")
            model = QtGui.QStandardItemModel(self)
            for word in EXPRESSION_WORDS:
                item = QtGui.QStandardItem(word)
                item.setToolTip(EXPRESSION_HELP.get(word, f"function, {FUNCTION_ARITY.get(word.rstrip('('), '')} argument(s)"))
                model.appendRow(item)
            self.completer = QtWidgets.QCompleter(model, self)
            self.completer.setWidget(self)
            self.completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
            self.completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
            self.completer.activated.connect(self._insert)

        def _prefix(self):
            cursor = self.textCursor()
            cursor.select(QtGui.QTextCursor.SelectionType.WordUnderCursor)
            word = cursor.selectedText()
            end = self.textCursor().position() - cursor.selectionStart()
            return word[:end] if word and word[0].isalpha() or word[:1] == "_" else ""

        def _insert(self, completion):
            cursor = self.textCursor()
            prefix = self._prefix()
            cursor.movePosition(QtGui.QTextCursor.MoveOperation.Left, QtGui.QTextCursor.MoveMode.KeepAnchor, len(prefix))
            cursor.insertText(completion)
            self.setTextCursor(cursor)

        def keyPressEvent(self, event):
            popup = self.completer.popup()
            if popup.isVisible() and event.key() in (QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_Return,
                                                     QtCore.Qt.Key.Key_Tab, QtCore.Qt.Key.Key_Escape):
                event.ignore()
                return
            if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                return  # one logical line
            forced = event.key() == QtCore.Qt.Key.Key_Space and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
            if not forced:
                super().keyPressEvent(event)
            prefix = self._prefix()
            if not forced and len(prefix) < 1:
                popup.hide()
                return
            self.completer.setCompletionPrefix(prefix)
            if self.completer.completionCount() == 0:
                popup.hide()
                return
            rect = self.cursorRect()
            rect.setWidth(popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width() + 24)
            self.completer.complete(rect)

    class SectionForm(QtWidgets.QWidget):
        """A grid of FieldEditors: label | control | unit, optionally grouped."""
        changed = QtCore.Signal()

        def __init__(self, specs, parent=None, *, columns_hint=None, group_help=None):
            super().__init__(parent)
            self.editors: dict[str, FieldEditor] = {}
            self.labels: dict[str, QtWidgets.QLabel] = {}
            outer = QtWidgets.QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            groups: dict[str, list] = {}
            for spec in specs:
                groups.setdefault(spec.group, []).append(spec)
            for group, members in groups.items():
                container = QtWidgets.QGroupBox(group) if group else QtWidgets.QWidget()
                if group and group_help and group in group_help:
                    container.setToolTip(group_help[group])
                grid = QtWidgets.QGridLayout(container)
                grid.setColumnStretch(3, 1)
                grid.setHorizontalSpacing(10)
                for row, spec in enumerate(members):
                    label = QtWidgets.QLabel(spec.label)
                    label.setToolTip(spec.help or f"{spec.name}" + (f" — {spec.tooltip}" if spec.tooltip else ""))
                    editor = FieldEditor(spec)
                    editor.setMaximumWidth(720 if spec.kind in ("expression", "yaml", "str", "float_list") else 380)
                    editor.changed.connect(self.changed)
                    self.editors[spec.name] = editor
                    self.labels[spec.name] = label
                    grid.addWidget(label, row, 0)
                    grid.addWidget(editor, row, 1)
                    if spec.unit:
                        grid.addWidget(QtWidgets.QLabel(spec.unit), row, 2)
                outer.addWidget(container)
            outer.addStretch()

        def values(self) -> dict:
            return fold_dotted({name: editor.get() for name, editor in self.editors.items()})

        def set_values(self, values: Mapping):
            for name, editor in self.editors.items():
                editor.set(dotted_value(values, name, editor.spec.default))

    class AlgorithmSectionForm(QtCore.QObject):
        """One algorithm section edited through the page's shared box plus its own box.

        The shared box (settings every algorithm has) shows the selected algorithm's
        values; other sections keep their own shared values in ``stored`` so saving
        never rewrites them. Offers the SectionForm interface (editors, values,
        set_values, changed) used by validation, find and live tuning.
        """
        changed = QtCore.Signal()

        def __init__(self, algorithm, shared, specific, parent=None):
            super().__init__(parent)
            self.algorithm, self.shared, self.specific = algorithm, shared, specific
            self.active = False
            defaults = algorithm_defaults(algorithm)
            self.stored = {name: defaults[name] for name in SHARED_FIELDS}
            specific.changed.connect(self.changed)

        @property
        def editors(self):
            return {**self.shared.editors, **self.specific.editors}

        def shared_values(self) -> dict:
            return self.shared.values() if self.active else dict(self.stored)

        def values(self) -> dict:
            return {**self.shared_values(), **self.specific.values()}

        def set_values(self, values: Mapping):
            defaults = algorithm_defaults(self.algorithm)
            self.stored = {name: values.get(name, defaults[name]) for name in SHARED_FIELDS}
            if self.active:
                self.shared.set_values(self.stored)
            self.specific.set_values(values)

        def activate(self, shared_values=None):
            if shared_values is not None:
                self.stored = dict(shared_values)
            self.active = True
            self.shared.set_values(self.stored)

        def deactivate(self):
            if self.active:
                self.stored = self.shared.values()
            self.active = False

    class NestedSectionForm(QtWidgets.QWidget):
        """A section whose fields include nested dataclasses (one group box per sub-section)."""
        changed = QtCore.Signal()

        def __init__(self, section, cls, parent=None):
            super().__init__(parent)
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            hints = typing.get_type_hints(cls)
            defaults = cls()
            simple = [item for item in fields(cls) if not is_dataclass(hints[item.name])]
            nested = [item for item in fields(cls) if is_dataclass(hints[item.name])]
            self.top = SectionForm([spec for spec in dataclass_specs(section, cls)
                                    if spec.name in {item.name for item in simple}])
            self.top.changed.connect(self.changed)
            layout.addWidget(self.top)
            self.children_forms = {}
            for item in nested:
                box = QtWidgets.QGroupBox(humanize(item.name))
                inner = QtWidgets.QVBoxLayout(box)
                form = SectionForm(dataclass_specs(f"{section}.{item.name}", type(getattr(defaults, item.name))))
                form.changed.connect(self.changed)
                inner.addWidget(form)
                layout.addWidget(box)
                self.children_forms[item.name] = form
            layout.addStretch()

        @property
        def editors(self):
            result = dict(self.top.editors)
            for name, form in self.children_forms.items():
                result.update({f"{name}.{key}": editor for key, editor in form.editors.items()})
            return result

        def values(self) -> dict:
            result = self.top.values()
            for name, form in self.children_forms.items():
                result[name] = form.values()
            return result

        def set_values(self, values: Mapping):
            self.top.set_values(values)
            for name, form in self.children_forms.items():
                form.set_values(values.get(name, {}))

    # -- key/value override tables -----------------------------------------
    class KeyCombo(ComboBox):
        """Editable dropdown of setting names with substring autocompletion."""

        def __init__(self, names, labels, parent=None):
            super().__init__(parent)
            self.setEditable(True)
            self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
            for name in names:
                self.addItem(name)
                self.setItemData(self.count() - 1, labels.get(name, ""), QtCore.Qt.ItemDataRole.ToolTipRole)
            completer = self.completer()
            completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
            completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
            self.setMinimumWidth(220)

    class OverrideTable(QtWidgets.QWidget):
        """Rows of (setting, value). Value controls follow the selected setting's type."""
        changed = QtCore.Signal()

        def __init__(self, specs: list[FieldSpec], base_values: Mapping, *, title="", add_label="Add setting",
                     parent=None):
            super().__init__(parent)
            self.specs = {spec.name: spec for spec in specs}
            self.base_values = dict(base_values)
            self.rows: list[tuple[KeyCombo, QtWidgets.QWidget, FieldEditor | None, QtWidgets.QLabel]] = []
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            if title:
                caption = QtWidgets.QLabel(title); caption.setWordWrap(True)
                caption.setStyleSheet("color:#8a99ad;")
                layout.addWidget(caption)
            self.grid_host = QtWidgets.QWidget()
            self.grid = QtWidgets.QGridLayout(self.grid_host)
            self.grid.setContentsMargins(0, 0, 0, 0)
            self.grid.setColumnStretch(1, 1)
            layout.addWidget(self.grid_host)
            add = QtWidgets.QPushButton(f"+ {add_label}")
            add.clicked.connect(lambda: self.add_row())
            row = QtWidgets.QHBoxLayout(); row.addWidget(add); row.addStretch()
            layout.addLayout(row)
            layout.addStretch()

        def set_specs(self, specs):
            specs = {spec.name: spec for spec in specs}
            if specs.keys() == self.specs.keys():
                self.specs = specs
                return
            values = self.values()
            self.specs = specs
            if values:
                blocker = QtCore.QSignalBlocker(self)
                self.set_values(values)
                del blocker

        def set_base(self, base_values):
            self.base_values = dict(base_values)
            for combo, _, _, note in self.rows:
                self._note(combo.currentText(), note)

        def _note(self, name, note):
            spec = self.specs.get(name)
            if spec is None:
                note.setText("unknown setting" if name else "")
                note.setStyleSheet("color:#f1bf6a;" if name else "")
                return
            base = self.base_values.get(name, spec.default)
            note.setText(f"{spec.unit}   (base {_format_number(base) if base is not None else spec.none_label})".strip())
            note.setStyleSheet("color:#8a99ad;")

        def add_row(self, name=None, value=None):
            names = list(self.specs)
            used = {combo.currentText() for combo, *_ in self.rows}
            if name is None:
                name = next((candidate for candidate in names if candidate not in used), names[0] if names else "")
            combo = KeyCombo(names, {key: spec.label for key, spec in self.specs.items()})
            combo.setCurrentText(name)
            holder = QtWidgets.QWidget(); holder_layout = QtWidgets.QHBoxLayout(holder)
            holder_layout.setContentsMargins(0, 0, 0, 0)
            note = QtWidgets.QLabel()
            remove = QtWidgets.QToolButton(); remove.setText("✕"); remove.setToolTip("Remove this row")
            entry = [combo, holder, None, note]
            self.rows.append(entry)
            index = len(self.rows) - 1
            self.grid.addWidget(combo, index, 0)
            self.grid.addWidget(holder, index, 1)
            self.grid.addWidget(note, index, 2)
            self.grid.addWidget(remove, index, 3)
            remove.clicked.connect(lambda: self._remove(entry, remove))
            combo.currentTextChanged.connect(lambda text: self._key_changed(entry, text, keep=False))
            self._key_changed(entry, name, keep=True, value=value)
            self.changed.emit()
            return entry

        def _key_changed(self, entry, name, *, keep, value=None):
            combo, holder, old, note = entry
            if old is not None:
                old.setParent(None); old.deleteLater()
            spec = self.specs.get(name)
            editor = None
            if spec is not None:
                single = FieldSpec(**{**spec.__dict__, "optional": spec.optional, "group": ""})
                editor = FieldEditor(single)
                start = value if keep and value is not None else self.base_values.get(name, spec.default)
                editor.set(start)
                editor.changed.connect(self.changed)
                holder.layout().addWidget(editor)
            entry[2] = editor
            combo.setToolTip(spec.help if spec is not None else "")
            self._note(name, note)
            if not keep:
                self.changed.emit()

        def _remove(self, entry, button):
            for widget in (entry[0], entry[1], entry[3], button):
                widget.setParent(None); widget.deleteLater()
            self.rows.remove(entry)
            self.changed.emit()

        def clear(self):
            for combo, holder, _, note in list(self.rows):
                for widget in (combo, holder, note):
                    widget.setParent(None); widget.deleteLater()
            for button in self.grid_host.findChildren(QtWidgets.QToolButton):
                button.setParent(None); button.deleteLater()
            self.rows.clear()

        def set_values(self, values: Mapping):
            self.clear()
            for name, value in (values or {}).items():
                self.add_row(name, value)

        def values(self) -> dict:
            result = {}
            for combo, _, editor, _ in self.rows:
                name = combo.currentText().strip()
                if not name:
                    continue
                result[name] = editor.get() if editor is not None else None
            return result

    class RandomizationTable(QtWidgets.QWidget):
        """Per-episode ranges: parameter (autocompleted), distribution, minimum, maximum."""
        changed = QtCore.Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self.backend = get_backend()
            self.base = {}
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            caption = QtWidgets.QLabel("Each episode draws these parameters independently from [minimum, maximum]. "
                                       "friction_scale changes all friction at once (keeps static ≥ kinetic): relative is a "
                                       "multiple of the plant's friction (1 = as configured), absolute N sets the "
                                       "average cart sliding (Coulomb) friction force.")
            caption.setWordWrap(True); caption.setStyleSheet("color:#8a99ad;")
            layout.addWidget(caption)
            self.table = QtWidgets.QTableWidget(0, 6)
            self.table.setHorizontalHeaderLabels(["Parameter", "Distribution", "Minimum", "Maximum", "Unit",
                                                  "Base value"])
            header = self.table.horizontalHeader()
            header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            for column in range(1, 6):
                header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            self.table.verticalHeader().setVisible(False)
            self.table.setMinimumHeight(150)
            layout.addWidget(self.table)
            buttons = QtWidgets.QHBoxLayout()
            add = QtWidgets.QPushButton("+ Randomize a parameter"); add.clicked.connect(lambda: self.add_row())
            remove = QtWidgets.QPushButton("Remove selected"); remove.clicked.connect(self._remove_selected)
            buttons.addWidget(add); buttons.addWidget(remove); buttons.addStretch()
            layout.addLayout(buttons)

        def set_backend(self, backend, base_values):
            self.backend, self.base = backend, dict(base_values)
            for row in range(self.table.rowCount()):
                self._update_base(row)

        def _names(self):
            return list(self.backend.randomizable_parameters())

        def add_row(self, name=None, specification=None):
            used = set(self.values())
            row = self.table.rowCount()
            self.table.insertRow(row)
            names = self._names()
            labels = {spec.name: f"{spec.label} [{spec.unit}]" if spec.unit else spec.label
                      for spec in self.backend.parameters()}
            labels["friction_scale"] = "One multiplier of every friction term"
            combo = KeyCombo(names, labels)
            combo.setCurrentText(name or next((n for n in names if n not in used), names[0]))
            kind = ComboBox(); kind.addItems(["uniform", "integer"])
            low, high = NumberBox(), NumberBox()
            unit = ComboBox()
            for key, text in self.UNITS:
                unit.addItem(text, key)
            unit.setToolTip(self.UNIT_HELP)
            for column, widget in enumerate((combo, kind, low, high, unit)):
                self.table.setCellWidget(row, column, widget)
            self.table.setItem(row, 5, QtWidgets.QTableWidgetItem(""))
            self.table.item(row, 5).setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            kind.currentTextChanged.connect(lambda text: [box.set_integer(text == "integer") for box in (low, high)])
            if specification:
                specification = dict(specification)
                unit.setCurrentIndex(max(0, unit.findData(specification.pop("unit", "relative"))))
                distribution, (a, b) = next(iter(specification.items()))
                kind.setCurrentText(distribution); low.setValue(float(a)); high.setValue(float(b))
                for box in (low, high):
                    box.set_integer(distribution == "integer")
            else:
                self._suggest(row)
            combo.currentTextChanged.connect(lambda _: (self._suggest(self._row_of(combo)), self.changed.emit()))
            for widget in (kind,):
                widget.currentIndexChanged.connect(self.changed)
            unit.currentIndexChanged.connect(lambda _: (self._update_base(self._row_of(combo)), self.changed.emit()))
            for widget in (low, high):
                widget.valueChanged.connect(self.changed)
            self._update_base(row)
            self.changed.emit()

        UNITS = (("relative", "relative ×"), ("newton", "absolute N"))
        UNIT_HELP = ("<b>relative ×</b>: a multiple of the plant's friction (1 = as configured, 0.5 = half).<br>"
                     "<b>absolute N</b>: the average cart sliding (Coulomb) friction force over both directions, "
                     "in newtons. Static, viscous and pivot friction scale by the same factor.")

        def _friction_reference(self):
            """Average cart Coulomb friction of the base plant in N, or None."""
            try:
                from dataclasses import fields as _fields
                from ..physics import SimulatorConfig
                from .domain_randomization import friction_reference_newton
                known = {item.name for item in _fields(SimulatorConfig)}
                return friction_reference_newton(SimulatorConfig(**{key: value for key, value in self.base.items()
                                                                    if key in known}))
            except Exception:
                return None

        def _row_of(self, widget):
            for row in range(self.table.rowCount()):
                if self.table.cellWidget(row, 0) is widget:
                    return row
            return -1

        def _base_of(self, name):
            if name == "friction_scale":
                return 1.0
            value = self.base.get(name)
            if value is None and name.endswith(("_positive", "_negative")):
                try:
                    from ..physics import directional_friction
                    value = directional_friction(_Namespace(self.base), *name.rsplit("_", 1))
                except Exception:
                    value = None
            return value

        def _suggest(self, row):
            if row < 0:
                return
            name = self.table.cellWidget(row, 0).currentText()
            kind, low, high = (self.table.cellWidget(row, column) for column in (1, 2, 3))
            integer = name in self.backend.integer_parameters()
            kind.setCurrentText("integer" if integer else "uniform")
            base = self._base_of(name)
            if isinstance(base, (int, float)) and not isinstance(base, bool):
                if integer:
                    low.setValue(max(0, int(base) - 1)); high.setValue(int(base) + 1)
                else:
                    low.setValue(float(f"{base * 0.9:.6g}")); high.setValue(float(f"{base * 1.1:.6g}"))
            self._update_base(row)

        def _update_base(self, row):
            if row < 0:
                return
            name = self.table.cellWidget(row, 0).currentText()
            base = self._base_of(name)
            unit = next((spec.unit for spec in self.backend.parameters() if spec.name == name), "")
            text = "" if base is None else f"{_format_number(base)} {unit}".strip()
            unit_box = self.table.cellWidget(row, 4)
            friction = name == "friction_scale"
            unit_box.setEnabled(friction)
            if not friction:
                unit_box.setCurrentIndex(0)
            if friction:
                reference = self._friction_reference()
                if reference is not None:
                    text = f"1 × = {_format_number(round(reference, 4))} N sliding"
            if name and name not in self._names():
                text = "not randomizable"
            self.table.item(row, 5).setText(text)
            spec = next((item for item in self.backend.parameters() if item.name == name), None)
            self.table.cellWidget(row, 0).setToolTip(simulator_help(name, spec) if name else "")

        def _remove_selected(self):
            rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
            if not rows and self.table.rowCount():
                rows = [self.table.currentRow()] if self.table.currentRow() >= 0 else []
            for row in rows:
                self.table.removeRow(row)
            self.changed.emit()

        def set_values(self, values):
            self.table.setRowCount(0)
            for name, specification in (values or {}).items():
                self.add_row(name, specification)

        def values(self) -> dict:
            result = {}
            for row in range(self.table.rowCount()):
                name = self.table.cellWidget(row, 0).currentText().strip()
                kind = self.table.cellWidget(row, 1).currentText()
                low = self.table.cellWidget(row, 2).value()
                high = self.table.cellWidget(row, 3).value()
                if not name:
                    continue
                if kind == "integer":
                    low, high = int(round(low)), int(round(high))
                result[name] = {kind: [low, high]}
                if name == "friction_scale" and self.table.cellWidget(row, 4).currentData() == "newton":
                    result[name]["unit"] = "newton"
            return result

    class _Namespace:
        def __init__(self, values):
            self.__dict__.update(values)

        def __getattr__(self, name):
            return None

    class StageEditor(QtWidgets.QWidget):
        """Overrides of one stage, or of the schedule's defaults (``named=False``)."""
        changed = QtCore.Signal()

        def __init__(self, *, named=True, parent=None):
            super().__init__(parent)
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.name_edit = None
            if named:
                row = QtWidgets.QHBoxLayout()
                row.addWidget(QtWidgets.QLabel("Stage name"))
                self.name_edit = QtWidgets.QLineEdit(); self.name_edit.textChanged.connect(self.changed)
                row.addWidget(self.name_edit, 1)
                layout.addLayout(row)
            self.tabs = QtWidgets.QTabWidget()
            layout.addWidget(self.tabs, 1)
            self.simulator = OverrideTable([], {}, title="Plant parameters that differ from the base plant in this stage.",
                                           add_label="Change a plant parameter")
            self.randomization = RandomizationTable()
            self.environment = OverrideTable(dataclass_specs("environment", EnvironmentConfig), {},
                                             title="Episode settings for this stage (length, success criterion, clearance).",
                                             add_label="Change an episode setting")
            self.gate = OverrideTable(dataclass_specs("gate", StageGateConfig), asdict(StageGateConfig()),
                                      title="When the stage counts as learned and training advances.",
                                      add_label="Change an advancement rule")
            reward_page = QtWidgets.QWidget(); reward_layout = QtWidgets.QVBoxLayout(reward_page)
            self.reward_enable = QtWidgets.QCheckBox("Use a different reward in this stage")
            self.reward_edit = ExpressionEdit()
            self.reward_check = QtWidgets.QLabel()
            self.reward_enable.toggled.connect(self._reward_toggled)
            self.reward_edit.textChanged.connect(self._reward_changed)
            self.reward_visual = QtWidgets.QPushButton("Reward canvas…")
            self.reward_visual.setToolTip("Edit this stage's reward on the block canvas")
            self.reward_visual.clicked.connect(self._edit_reward_visually)
            reward_layout.addWidget(self.reward_enable); reward_layout.addWidget(self.reward_edit)
            reward_layout.addWidget(self.reward_visual, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            reward_layout.addWidget(self.reward_check); reward_layout.addStretch()
            for widget, title in ((self.simulator, "Plant"), (self.randomization, "Randomization"),
                                  (self.environment, "Episode"), (self.gate, "Advance when"),
                                  (reward_page, "Reward")):
                scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(widget)
                self.tabs.addTab(scroll, title)
            for table in (self.simulator, self.randomization, self.environment, self.gate):
                table.changed.connect(self.changed)
            self._reward_toggled(False)

        def _reward_toggled(self, checked):
            self.reward_edit.setEnabled(checked)
            self._reward_changed()

        def _edit_reward_visually(self):
            from .reward_builder import RewardBuilderDialog
            from .rewards import DEFAULT_REWARD_EXPRESSION
            current = self.reward_edit.toPlainText().strip() or DEFAULT_REWARD_EXPRESSION
            extra = dict(getattr(self, "_extra_reward", {}))
            result = RewardBuilderDialog.edit_reward(self, current, extra.get("objectives") or (),
                                                     title="Stage reward — reward canvas")
            if result is not None:
                text, objectives = result
                extra.pop("objectives", None)
                if objectives:     # the stage's own vector reward (D3PO)
                    extra["objectives"] = objectives
                self._extra_reward = extra
                self.reward_enable.setChecked(True)
                self.reward_edit.setPlainText(text)

        def _reward_changed(self):
            if not self.reward_enable.isChecked():
                self.reward_check.setText("Inherits the reward from the schedule defaults / global reward.")
                self.reward_check.setStyleSheet("color:#8a99ad;")
            else:
                _show_expression_check(self.reward_check, self.reward_edit.toPlainText())
            self.changed.emit()

        def set_backend(self, backend, base_values, environment_values):
            self.simulator.set_specs(simulator_specs(backend, nested=False))
            self.simulator.set_base(base_values)
            self.randomization.set_backend(backend, base_values)
            self.environment.set_base(environment_values)

        def set_values(self, values: Mapping):
            blockers = [QtCore.QSignalBlocker(self)]
            if self.name_edit is not None:
                self.name_edit.setText(values.get("name", ""))
            self.simulator.set_values(values.get("simulator", {}))
            self.randomization.set_values(values.get("randomization", {}))
            self.environment.set_values(values.get("environment", {}))
            self.gate.set_values(values.get("gate", {}))
            reward = values.get("reward") or {}
            if isinstance(reward, str):
                reward = {"expression": reward}
            self.reward_enable.setChecked("expression" in reward)
            self.reward_edit.setPlainText(reward.get("expression", ""))
            self._extra_reward = {key: value for key, value in reward.items() if key != "expression"}
            del blockers

        def values(self) -> dict:
            result = {}
            if self.name_edit is not None:
                result["name"] = self.name_edit.text().strip()
            for key, table in (("simulator", self.simulator), ("environment", self.environment),
                               ("gate", self.gate), ("randomization", self.randomization)):
                value = table.values()
                if value:
                    result[key] = value
            reward = dict(getattr(self, "_extra_reward", {}))
            if self.reward_enable.isChecked():
                reward["expression"] = self.reward_edit.toPlainText().strip()
            if reward:
                result["reward"] = reward
            return result

    def _show_expression_check(label, text):
        try:
            RewardConfig(expression=text).validate()
            label.setText("✓ Valid expression")
            label.setStyleSheet("color:#73ddca;")
        except Exception as error:  # noqa: BLE001 - shown to the user
            label.setText(f"⚠ {error}")
            label.setStyleSheet("color:#f1bf6a;")

    class SchedulePage(QtWidgets.QWidget):
        changed = QtCore.Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            layout = QtWidgets.QVBoxLayout(self)
            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("Mode"))
            self.mode = ComboBox()
            self.mode.addItem("Fixed stages, advance after passing validation", "stages")
            self.mode.addItem("Adaptive ranges (advanced, YAML)", "adaptive")
            self.mode.currentIndexChanged.connect(self._mode_changed)
            top.addWidget(self.mode)
            self.continue_after = QtWidgets.QCheckBox("Keep training after the last stage passes")
            self.continue_after.toggled.connect(self.changed)
            top.addWidget(self.continue_after); top.addStretch()
            layout.addLayout(top)
            self.stack = QtWidgets.QStackedWidget()
            layout.addWidget(self.stack, 1)

            stages_page = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            left = QtWidgets.QWidget(); left_layout = QtWidgets.QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 0, 0)
            self.stage_list = QtWidgets.QListWidget()
            self.stage_list.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
            self.stage_list.model().rowsMoved.connect(lambda *_: self._list_reordered())
            self.stage_list.currentRowChanged.connect(self._select)
            left_layout.addWidget(QtWidgets.QLabel("Stages (drag to reorder)"))
            left_layout.addWidget(self.stage_list, 1)
            grid = QtWidgets.QGridLayout()
            for index, (text, slot) in enumerate((("+ Add", self.add_stage), ("Duplicate", self.duplicate_stage),
                                                  ("Remove", self.remove_stage), ("Defaults…", self.show_defaults))):
                button = QtWidgets.QPushButton(text); button.clicked.connect(slot)
                grid.addWidget(button, index // 2, index % 2)
            left_layout.addLayout(grid)
            stages_page.addWidget(left)
            self.editor_stack = QtWidgets.QStackedWidget()
            self.stage_editor = StageEditor(named=True)
            self.defaults_editor = StageEditor(named=False)
            defaults_box = QtWidgets.QWidget(); defaults_layout = QtWidgets.QVBoxLayout(defaults_box)
            note = QtWidgets.QLabel("<b>Defaults for every stage.</b> A stage's own settings override these; "
                                    "nothing is inherited from the previous stage.")
            note.setWordWrap(True)
            defaults_layout.addWidget(note); defaults_layout.addWidget(self.defaults_editor, 1)
            self.editor_stack.addWidget(self.stage_editor)
            self.editor_stack.addWidget(defaults_box)
            stages_page.addWidget(self.editor_stack)
            stages_page.setSizes([260, 900])
            self.stack.addWidget(stages_page)

            adaptive_page = QtWidgets.QWidget(); adaptive_layout = QtWidgets.QVBoxLayout(adaptive_page)
            info = QtWidgets.QLabel("Adaptive schedules widen randomization ranges from evaluation results. "
                                    "Edit the <code>adaptive</code> section as YAML (see docs/ADAPTIVE_RANDOMIZATION.md); "
                                    "it is validated with the rest of the draft.")
            info.setWordWrap(True)
            self.adaptive_edit = QtWidgets.QPlainTextEdit()
            self.adaptive_edit.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.adaptive_edit.textChanged.connect(self.changed)
            adaptive_layout.addWidget(info); adaptive_layout.addWidget(self.adaptive_edit, 1)
            self.stack.addWidget(adaptive_page)

            self.stages: list[dict] = []
            self._current = -1
            self.stage_editor.changed.connect(self._stage_edited)
            self.defaults_editor.changed.connect(self.changed)

        def _mode_changed(self):
            self.stack.setCurrentIndex(self.mode.currentIndex())
            self.changed.emit()

        def set_backend(self, backend, base_values, environment_values):
            for editor in (self.stage_editor, self.defaults_editor):
                editor.set_backend(backend, base_values, environment_values)

        def set_values(self, values: Mapping):
            blocker = QtCore.QSignalBlocker(self)
            self.mode.setCurrentIndex(1 if values.get("mode") == "adaptive" else 0)
            self.stack.setCurrentIndex(self.mode.currentIndex())
            self.continue_after.setChecked(values.get("continue_after_complete", True))
            self.defaults_editor.set_values(values.get("defaults", {}))
            self.adaptive_edit.setPlainText(yaml.safe_dump(_plain(values["adaptive"]), sort_keys=False)
                                            if values.get("adaptive") else "")
            self.stages = [dict(stage) for stage in values.get("stages", ())]
            self._current = -1
            self._refresh_list(0 if self.stages else -1)
            del blocker

        def values(self) -> dict:
            self._store()
            result = {"continue_after_complete": self.continue_after.isChecked(),
                      "defaults": self.defaults_editor.values()}
            if self.mode.currentData() == "adaptive":
                result["mode"] = "adaptive"
                text = self.adaptive_edit.toPlainText().strip()
                result["adaptive"] = yaml.safe_load(text) if text else None
            else:
                result["stages"] = [stage for stage in self.stages]
            return result

        def _store(self):
            if 0 <= self._current < len(self.stages) and self.editor_stack.currentIndex() == 0:
                self.stages[self._current] = self.stage_editor.values()

        def _refresh_list(self, select):
            blocker = QtCore.QSignalBlocker(self.stage_list)
            self.stage_list.clear()
            for index, stage in enumerate(self.stages):
                self.stage_list.addItem(self._stage_title(index, stage))
            del blocker
            self._current = -1
            if 0 <= select < len(self.stages):
                self.stage_list.setCurrentRow(select)
                self._select(select)
            else:
                self.editor_stack.setCurrentIndex(1)

        @staticmethod
        def _stage_title(index, stage):
            parts = [key for key in ("simulator", "randomization", "environment", "gate", "reward") if stage.get(key)]
            suffix = f"  · {', '.join(parts)}" if parts else ""
            return f"{index + 1}. {stage.get('name') or '(unnamed)'}{suffix}"

        def _select(self, row):
            self._store()
            if not 0 <= row < len(self.stages):
                return
            self._current = row
            self.editor_stack.setCurrentIndex(0)
            self.stage_editor.set_values(self.stages[row])

        def _stage_edited(self):
            if 0 <= self._current < len(self.stages):
                self.stages[self._current] = self.stage_editor.values()
                item = self.stage_list.item(self._current)
                if item is not None:
                    item.setText(self._stage_title(self._current, self.stages[self._current]))
            self.changed.emit()

        def _list_reordered(self):
            # Item texts begin with their old 1-based index.
            order = [int(self.stage_list.item(row).text().split(".", 1)[0]) - 1 for row in range(self.stage_list.count())]
            self._store()
            self.stages = [self.stages[index] for index in order]
            self._refresh_list(self.stage_list.currentRow())
            self.changed.emit()

        def add_stage(self):
            self._store()
            names = {stage.get("name") for stage in self.stages}
            number = len(self.stages) + 1
            while f"Stage {number}" in names:
                number += 1
            self.stages.append({"name": f"Stage {number}"})
            self._refresh_list(len(self.stages) - 1)
            self.changed.emit()

        def duplicate_stage(self):
            self._store()
            if not 0 <= self._current < len(self.stages):
                return
            copy = yaml.safe_load(yaml.safe_dump(_plain(self.stages[self._current])))
            copy["name"] = f"{copy.get('name', 'Stage')} (copy)"
            self.stages.insert(self._current + 1, copy)
            self._refresh_list(self._current + 1)
            self.changed.emit()

        def remove_stage(self):
            if not 0 <= self._current < len(self.stages):
                return
            del self.stages[self._current]
            self._current = -1
            self._refresh_list(min(len(self.stages) - 1, self.stage_list.currentRow()))
            self.changed.emit()

        def show_defaults(self):
            self._store()
            self.stage_list.clearSelection()
            self._current = -1
            self.editor_stack.setCurrentIndex(1)

        def focus_stage(self, index):
            if 0 <= index < len(self.stages):
                self.stage_list.setCurrentRow(index)

    class ConfigurationEditor(QtWidgets.QDialog):
        """Edit a research configuration with typed controls; save it as a new file."""
        configuration_selected = QtCore.Signal(str)

        PAGES = (("overview", "Overview"), ("plant", "Plant (simulator)"), ("episode", "Episode & observation"),
                 ("reward", "Reward"), ("algorithm", "Algorithm"), ("training", "Training"),
                 ("evaluation", "Evaluation"), ("schedule", "Learning schedule"),
                 ("curriculum", "Friction curriculum"), ("staged", "Staged curriculum"),
                 ("multiobjective", "Lexicographic SAC"), ("restarts", "State restarts"),
                 ("protection", "Policy protection"), ("logging", "Logging"), ("yaml", "YAML preview"))

        def __init__(self, config_path=None, *, project_root=None, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Configuration editor")
            self.setModal(False)
            self.resize(1380, 920)
            self.project_root = Path(project_root) if project_root else Path.cwd()
            self.source_path = Path(config_path).expanduser() if config_path else None
            self.saved_path = None
            self.config = None
            self.plant_file = None       # absolute path, or None
            self.plant_values = None     # serialized plant of that file
            self.backend = get_backend()
            self._loading = False
            self._dirty = False
            self._timer = QtCore.QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(350)
            self._timer.timeout.connect(self.validate)
            self._build()
            if self.source_path is not None:
                self.load(self.source_path)
            else:
                self._populate(ResearchConfig(), None)

        # ------------------------------------------------------------------
        # Layout
        # ------------------------------------------------------------------
        def _build(self):
            outer = QtWidgets.QVBoxLayout(self)
            header = QtWidgets.QHBoxLayout()
            self.source_label = QtWidgets.QLabel()
            self.source_label.setWordWrap(True)
            header.addWidget(self.source_label, 1)
            self.find = QtWidgets.QLineEdit()
            self.find.setPlaceholderText("Find setting…  (e.g. learning rate, cart mass, episode)")
            self.find.setClearButtonEnabled(True)
            self.find.setMinimumWidth(340)
            header.addWidget(self.find)
            self.header_buttons = {}
            for text, slot in (("New", self.new_document), ("Open…", self._choose_open), ("Revert", self.revert)):
                button = QtWidgets.QPushButton(text); button.clicked.connect(slot); header.addWidget(button)
                self.header_buttons[text] = button
            outer.addLayout(header)

            body = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            self.nav = QtWidgets.QListWidget()
            self.nav.setMaximumWidth(250)
            self.pages = QtWidgets.QStackedWidget()
            self.page_index = {}
            for key, title in self.PAGES:
                item = QtWidgets.QListWidgetItem(title)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
                self.nav.addItem(item)
                self.page_index[key] = self.nav.count() - 1
            self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
            body.addWidget(self.nav); body.addWidget(self.pages)
            body.setSizes([220, 1160])
            outer.addWidget(body, 1)

            self.status = QtWidgets.QLabel("Ready")
            self.status.setWordWrap(True)
            self.status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            outer.addWidget(self.status)
            buttons = QtWidgets.QHBoxLayout()
            self.save_button = QtWidgets.QPushButton("Save as…"); self.save_button.clicked.connect(self._choose_save)
            self.use_button = QtWidgets.QPushButton("Save && use for new experiment")
            self.use_button.setObjectName("primary")
            self.use_button.setToolTip("Save a new configuration file and select it for the next learner start. "
                                       "Running learners are unaffected.")
            self.use_button.clicked.connect(self._save_and_use)
            buttons.addWidget(self.save_button); buttons.addWidget(self.use_button); buttons.addStretch()
            close = QtWidgets.QPushButton("Close"); close.clicked.connect(self.close)
            buttons.addWidget(close)
            self.close_button, self.button_row = close, buttons
            outer.addLayout(buttons)

            self.forms: dict[str, SectionForm] = {}
            self._build_overview()
            self._build_plant()
            self._build_section_page("episode", "environment", EnvironmentConfig,
                                     "What the policy observes and when an episode counts as a success.")
            self._build_reward()
            self._build_algorithm()
            self._build_simple("training", "Training budget, parallel environments, device and checkpoints.")
            self._build_simple("evaluation", "Independent evaluation worker and its held-out seeds.")
            self.schedule_page = SchedulePage()
            self.schedule_page.changed.connect(self._changed)
            self._add_page("schedule", "Explicit stages. Each stage sets its own plant changes, randomization, "
                                       "episode settings, reward and advancement rule.", self.schedule_page, scroll=False)
            self._build_simple("curriculum", "Train at 0, 10, …, 100 % of the plant's friction; advance after passing validation.")
            self._build_simple("staged_curriculum", "Older staged friction/delay curriculum, kept for existing experiments.",
                               page="staged")
            self._build_simple("multiobjective", "Constraints and objective order for SAC · lexicographic. (D3PO's vector reward is on the Reward page: one region per objective.)")
            self._build_simple("state_restarts", "Restart some episodes from archived difficult states.", page="restarts")
            form = NestedSectionForm("policy_protection", type(ResearchConfig().policy_protection))
            form.changed.connect(self._changed)
            self.forms["policy_protection"] = form
            self._add_page("protection", "Keep a best verified policy that only a promotion gate can replace, "
                                         "a protected replay reservoir and confirmed-regression rollback "
                                         "(docs/POLICY_PROTECTION.md).", form)
            self._build_simple("logging", "TensorBoard / MLflow logging.")
            self._build_yaml()
            self._build_find()
            self.nav.setCurrentRow(0)

        def _add_page(self, key, description, widget, *, scroll=True):
            page = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(page)
            title = QtWidgets.QLabel(dict(self.PAGES)[key])
            title.setStyleSheet("font-size:18px; font-weight:700;")
            layout.addWidget(title)
            if description:
                text = QtWidgets.QLabel(description); text.setWordWrap(True)
                text.setStyleSheet("color:#8a99ad;")
                layout.addWidget(text)
            if scroll:
                area = QtWidgets.QScrollArea(); area.setWidgetResizable(True); area.setWidget(widget)
                area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
                layout.addWidget(area, 1)
            else:
                layout.addWidget(widget, 1)
            self.pages.addWidget(page)

        def _build_simple(self, section, description, page=None):
            cls = type(getattr(ResearchConfig(), section))
            self._build_section_page(page or section, section, cls, description)

        def _build_section_page(self, page, section, cls, description):
            form = SectionForm(dataclass_specs(section, cls))
            form.changed.connect(self._changed)
            self.forms[section] = form
            self._add_page(page, description, form)

        def _build_overview(self):
            widget = QtWidgets.QWidget(); layout = QtWidgets.QFormLayout(widget)
            self.algorithm_combo = ComboBox()
            for name in ALGORITHM_NAMES:
                self.algorithm_combo.addItem(algorithm_label(name), name)
            self.algorithm_combo.currentIndexChanged.connect(self._algorithm_changed)
            self.plan_combo = ComboBox()
            for key, title in PLANS:
                self.plan_combo.addItem(title, key)
            self.plan_combo.currentIndexChanged.connect(self._plan_changed)
            self.overview_steps = SpinBox(); self.overview_steps.setRange(1, 2_147_483_647)
            self.overview_steps.setGroupSeparatorShown(True); self.overview_steps.setSingleStep(1_000_000)
            self.overview_envs = SpinBox(); self.overview_envs.setRange(1, 1_000_000)
            self.overview_device = ComboBox(); self.overview_device.addItems(DEVICES); self.overview_device.setEditable(True)
            self.overview_seed = SpinBox(); self.overview_seed.setRange(0, 2_147_483_647)
            for widget_, signal in ((self.overview_steps, "valueChanged"), (self.overview_envs, "valueChanged"),
                                    (self.overview_seed, "valueChanged"), (self.overview_device, "currentTextChanged")):
                getattr(widget_, signal).connect(self._overview_edited)
            for control in (self.algorithm_combo, self.plan_combo, self.overview_steps, self.overview_envs,
                            self.overview_device, self.overview_seed):
                control.setMaximumWidth(420)
            training = {spec.name: spec for spec in dataclass_specs("training", type(ResearchConfig().training))}
            for control, tip in ((self.algorithm_combo, tooltip_html("overview", "algorithm", label="Algorithm")),
                                 (self.plan_combo, tooltip_html("overview", "plan", label="Training plan")),
                                 (self.overview_steps, training["total_transitions"].help),
                                 (self.overview_envs, training["num_envs"].help),
                                 (self.overview_device, training["device"].help),
                                 (self.overview_seed, training["seed"].help)):
                control.setToolTip(tip)
            layout.addRow("Algorithm", self.algorithm_combo)
            layout.addRow("Training plan", self.plan_combo)
            layout.addRow("Total transitions", self.overview_steps)
            layout.addRow("Parallel environments", self.overview_envs)
            layout.addRow("Device", self.overview_device)
            layout.addRow("Seed", self.overview_seed)
            self.summary = QtWidgets.QLabel(); self.summary.setWordWrap(True)
            self.summary.setTextFormat(QtCore.Qt.TextFormat.RichText)
            layout.addRow(self.summary)
            self._add_page("overview", "The main choices. Every other page holds the detailed settings.", widget)

        def _build_plant(self):
            widget = QtWidgets.QWidget(); self.plant_layout = QtWidgets.QVBoxLayout(widget)
            source = QtWidgets.QGroupBox("Plant source")
            grid = QtWidgets.QGridLayout(source)
            self.model_combo = ComboBox()
            self.model_combo.setEditable(True)
            self.model_combo.addItems(list(available_backends()))
            self.model_combo.setToolTip("Simulator backend: a registered name or 'package.module:BACKEND'")
            self.model_combo.lineEdit().editingFinished.connect(self._model_edited)
            self.model_combo.activated.connect(lambda _: self._model_edited())
            grid.addWidget(QtWidgets.QLabel("Simulator model"), 0, 0)
            grid.addWidget(self.model_combo, 0, 1)
            self.plant_edit = QtWidgets.QLineEdit(); self.plant_edit.setReadOnly(True)
            self.plant_edit.setPlaceholderText("none — the parameters below are the plant")
            browse = QtWidgets.QPushButton("Use plant model file…"); browse.clicked.connect(self._choose_plant)
            clear = QtWidgets.QPushButton("Detach file"); clear.clicked.connect(self._clear_plant)
            clear.setToolTip("Keep the current values but stop referring to the file")
            grid.addWidget(QtWidgets.QLabel("Plant model file"), 1, 0)
            grid.addWidget(self.plant_edit, 1, 1)
            grid.addWidget(browse, 1, 2); grid.addWidget(clear, 1, 3)
            self.plant_note = QtWidgets.QLabel(); self.plant_note.setWordWrap(True)
            self.plant_note.setStyleSheet("color:#8a99ad;")
            grid.addWidget(self.plant_note, 2, 0, 1, 4)
            grid.setColumnStretch(1, 1)
            self.plant_layout.addWidget(source)
            self.plant_form_host = QtWidgets.QVBoxLayout()
            self.plant_layout.addLayout(self.plant_form_host)
            self._make_plant_form(self.backend)
            self._add_page("plant", "Physical parameters of the simulated plant. Hover a name for its meaning; "
                                    "stages and randomization can change them further.", widget)

        def _make_plant_form(self, backend):
            old = self.forms.pop("simulator", None)
            if old is not None:
                old.setParent(None); old.deleteLater()
            form = SectionForm(simulator_specs(backend))
            form.changed.connect(self._changed)
            self.forms["simulator"] = form
            self.plant_form_host.addWidget(form)
            self.backend = backend

        def _build_reward(self):
            widget = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(widget)
            self.reward_form = SectionForm(dataclass_specs("reward", RewardConfig))
            self.reward_form.changed.connect(self._changed)
            self.forms["reward"] = self.reward_form
            layout.addWidget(self.reward_form)
            self.reward_check = QtWidgets.QLabel(); layout.addWidget(self.reward_check)
            # Reward canvas: blocks <-> the expression field above, kept in sync both ways.
            from .reward_builder import RewardBuilder
            self._reward_syncing = False
            self._reward_context = None
            self.reward_builder = RewardBuilder("", show_text=False)
            self.reward_builder.setMinimumHeight(760)
            self.reward_builder.set_embedded()
            self.reward_builder.expressionChanged.connect(self._reward_from_builder)
            self.reward_builder.objectivesChanged.connect(self._reward_objectives_from_builder)
            layout.addWidget(self.reward_builder, 1)
            vocabulary = QtWidgets.QToolButton()
            vocabulary.setText("Vocabulary (variables and functions) ▸")
            vocabulary.setCheckable(True)
            vocabulary.setAutoRaise(True)
            help_box = QtWidgets.QGroupBox("Vocabulary (type to autocomplete, Ctrl+Space to list)")
            grid = QtWidgets.QGridLayout(help_box)
            words = [(name, EXPRESSION_HELP.get(name, "history alias")) for name in sorted(VARIABLES)]
            words += [(f"{name}(…)", f"{arity} argument(s)") for name, arity in sorted(FUNCTION_ARITY.items())]
            for index, (name, meaning) in enumerate(words):
                label = QtWidgets.QLabel(f"<code>{name}</code> — {meaning}")
                grid.addWidget(label, index // 2, index % 2)
            help_box.setVisible(False)
            vocabulary.toggled.connect(help_box.setVisible)
            layout.addWidget(vocabulary); layout.addWidget(help_box)
            self.reward_form.editors["expression"].changed.connect(self._reward_check)
            self.reward_form.editors["objectives"].changed.connect(self._reward_check)
            self._add_page("reward", "Reward per control step, as an expression of measured signals. Edit the text, "
                           "or build it on the canvas below: blocks wired to Σ are added; drag one onto another to combine them. "
                           "Draw ▭ Objective / ◌ Lasso regions to split it into a vector reward (reward.objectives, for D3PO).",
                           widget)

        @staticmethod
        def _objective_pairs(objectives):
            return [(str(item.get("name", "")), str(item.get("expression", "")).strip())
                    for item in objectives or () if isinstance(item, Mapping)]

        def _form_objectives(self):
            """The objectives field as a list of mappings, or None while it is not valid YAML/a list."""
            editor = self.reward_form.editors["objectives"]
            try:
                value = editor.get()
            except Exception:  # noqa: BLE001 - yaml errors: validation reports the field
                return None
            if value is None:          # a cleared field means no objectives
                editor.set([])
                return []
            return value if isinstance(value, list) and all(isinstance(item, Mapping) for item in value) else None

        def _reward_check(self):
            text = self.reward_form.editors["expression"].get() or ""
            _show_expression_check(self.reward_check, text)
            if self._reward_syncing or not text.strip():
                return
            objectives = self._form_objectives()
            if objectives is None:
                return
            if (text.strip() != self.reward_builder.expression()
                    or self._objective_pairs(objectives) != self._objective_pairs(self.reward_builder.objectives())):
                self.reward_builder.set_reward(text, objectives, emit=False)

        def _reward_from_builder(self, text):
            self._reward_syncing = True
            try:
                self.reward_form.editors["expression"].set(text)
            finally:
                self._reward_syncing = False
            _show_expression_check(self.reward_check, text)
            self._changed()

        def _reward_objectives_from_builder(self, objectives):
            self._reward_syncing = True
            try:
                self.reward_form.editors["objectives"].set(
                    [{"name": item["name"], "expression": item["expression"]} for item in objectives])
            finally:
                self._reward_syncing = False
            self._changed()

        def _update_reward_context(self, config):
            environment = config.environment
            context = (config.simulator.control_dt, config.simulator.position_limit,
                       config.simulator.input_voltage_limit, environment.reward_history_steps,
                       environment.reward_inputs, environment.episode_seconds)
            if context != self._reward_context:
                self._reward_context = context
                self.reward_builder.set_context(config.simulator, history_steps=environment.reward_history_steps,
                                                input_ranges=environment.reward_inputs,
                                                episode_seconds=environment.episode_seconds)

        def _build_algorithm(self):
            widget = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(widget)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("<b>Algorithm</b>"))
            self.algorithm_page_combo = ComboBox()
            for name in ALGORITHM_NAMES:
                self.algorithm_page_combo.addItem(algorithm_label(name), name)
            self.algorithm_page_combo.setToolTip(tooltip_html("overview", "algorithm", label="Algorithm"))
            self.algorithm_page_combo.setMaximumWidth(320)
            self.algorithm_page_combo.currentIndexChanged.connect(
                lambda index: self.algorithm_combo.setCurrentIndex(index))
            row.addWidget(self.algorithm_page_combo)
            self.algorithm_note = QtWidgets.QLabel(); self.algorithm_note.setWordWrap(True)
            row.addWidget(self.algorithm_note, 1)
            layout.addLayout(row)
            self.algorithm_specific_box = QtWidgets.QGroupBox()
            specific_layout = QtWidgets.QVBoxLayout(self.algorithm_specific_box)
            self.algorithm_stack = QtWidgets.QStackedWidget()
            shared_box = QtWidgets.QGroupBox("Shared by all algorithms")
            shared_box.setToolTip("Every algorithm has these settings with the same meaning. When you switch "
                                  "algorithms, values you changed carry over; untouched ones take the new "
                                  "algorithm's defaults.")
            shared_layout = QtWidgets.QVBoxLayout(shared_box)
            self.shared_algorithm_form = SectionForm(algorithm_specs("sac", shared=True), group_help=GROUP_HELP)
            self.shared_algorithm_form.changed.connect(self._changed)
            self.algorithm_defaults_note = QtWidgets.QLabel()
            self.algorithm_defaults_note.setWordWrap(True)
            self.algorithm_defaults_note.setStyleSheet("color:#f1bf6a;")
            shared_layout.addWidget(self.algorithm_defaults_note)
            shared_layout.addWidget(self.shared_algorithm_form)
            for name in ALGORITHM_NAMES:
                section = ALGORITHM_SECTIONS[name]
                specific = SectionForm(algorithm_specs(name, shared=False), group_help=GROUP_HELP)
                form = AlgorithmSectionForm(name, self.shared_algorithm_form, specific, self)
                form.changed.connect(self._changed)
                self.forms[section] = form
                self.algorithm_stack.addWidget(specific)
            specific_layout.addWidget(self.algorithm_stack)
            layout.addWidget(self.algorithm_specific_box)
            layout.addWidget(shared_box)
            layout.addStretch()
            self._active_algorithm = None
            self._switch_algorithm_section(self.algorithm_combo.currentData(), carry=False)
            self._add_page("algorithm", "Hyperparameters of the selected learning algorithm: first what only this "
                                        "algorithm has, then the settings every algorithm shares. "
                                        "Network sizes are fixed for the lifetime of a run.", widget)

        def _switch_algorithm_section(self, name, *, carry):
            """Show ``name``'s settings; the shared box moves to its section (see carry_shared_settings)."""
            section = ALGORITHM_SECTIONS[name]
            previous = self._active_algorithm
            if previous != name:
                current = self.shared_algorithm_form.values() if previous is not None else {}
                if previous is not None:
                    self.forms[ALGORITHM_SECTIONS[previous]].deactivate()
                form = self.forms[section]
                values = (carry_shared_settings(current, previous, name, form.stored)
                          if carry and previous is not None else None)
                blocker = QtCore.QSignalBlocker(self.shared_algorithm_form)
                for spec in algorithm_specs(name, shared=True):
                    editor = self.shared_algorithm_form.editors[spec.name]
                    editor.spec = spec
                    editor.setToolTip(spec.help or spec.tooltip)
                    label = self.shared_algorithm_form.labels[spec.name]
                    label.setText(spec.label)
                    label.setToolTip(spec.help or spec.tooltip)
                form.activate(values)
                del blocker
                self._active_algorithm = name
            self.algorithm_stack.setCurrentIndex(ALGORITHM_NAMES.index(name))
            self.algorithm_specific_box.setTitle(f"{algorithm_label(name)} only")
            self.algorithm_note.setText(f"<span style='color:#8a99ad'>section <code>{section}</code> "
                                        "· also selectable on the Overview page</span>")
            note = shared_defaults_note(name)
            self.algorithm_defaults_note.setText(note)
            self.algorithm_defaults_note.setVisible(bool(note))
            blocker = QtCore.QSignalBlocker(self.algorithm_page_combo)
            self.algorithm_page_combo.setCurrentIndex(ALGORITHM_NAMES.index(name))
            del blocker

        def _build_yaml(self):
            widget = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(widget)
            self.yaml_view = QtWidgets.QPlainTextEdit()
            self.yaml_view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.yaml_view.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            layout.addWidget(self.yaml_view, 1)
            row = QtWidgets.QHBoxLayout()
            apply = QtWidgets.QPushButton("Apply YAML to the form")
            apply.setToolTip("Edit the YAML directly, then load it back into the form")
            apply.clicked.connect(self.apply_yaml)
            row.addWidget(apply); row.addStretch()
            layout.addLayout(row)
            self._add_page("yaml", "The configuration that will be saved. You may edit it here and apply it.",
                           widget, scroll=False)

        def _build_find(self):
            self._find_targets = {}
            algorithm_sections = set(ALGORITHM_SECTIONS.values())
            for section, form in self.forms.items():
                page = self._page_of_section(section)
                for name, editor in form.editors.items():
                    if section in algorithm_sections and name in SHARED_FIELDS:
                        continue
                    text = f"{editor.spec.label}  ·  {dict(self.PAGES)[page]}  ({section}.{name})"
                    self._find_targets[text] = (page, section, name)
            for name, editor in self.shared_algorithm_form.editors.items():
                text = f"{editor.spec.label}  ·  {dict(self.PAGES)['algorithm']}  (shared: {name})"
                self._find_targets[text] = ("algorithm", None, name)    # the selected algorithm's section
            model = QtCore.QStringListModel(sorted(self._find_targets, key=str.lower), self)
            completer = QtWidgets.QCompleter(model, self.find)
            completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
            completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
            completer.setMaxVisibleItems(14)
            completer.activated.connect(self._jump)
            self.find.setCompleter(completer)
            self.find.returnPressed.connect(lambda: self._jump(self.find.text()))

        def _page_of_section(self, section):
            return {"simulator": "plant", "environment": "episode", "staged_curriculum": "staged",
                    "policy_protection": "protection",
                    "state_restarts": "restarts", **{name: "algorithm" for name in ALGORITHM_SECTIONS.values()}
                    }.get(section, section)

        def _jump(self, text):
            target = self._find_targets.get(text)
            if target is None:
                matches = [key for key in self._find_targets if text.lower() in key.lower()]
                if not matches:
                    return
                target = self._find_targets[matches[0]]
            page, section, name = target
            if section is None:
                section = self._current_algorithm_section()
            if section in ALGORITHM_SECTIONS.values() and self._current_algorithm_section() != section:
                self.algorithm_combo.setCurrentIndex(ALGORITHM_NAMES.index(
                    next(key for key, value in ALGORITHM_SECTIONS.items() if value == section)))
            self.nav.item(self.page_index[page]).setHidden(False)
            self.nav.setCurrentRow(self.page_index[page])
            editor = self.forms[section].editors[name]
            editor.focus()
            QtCore.QTimer.singleShot(0, lambda: self._scroll_to(editor))
            QtCore.QTimer.singleShot(0, self.find.clear)

        def _scroll_to(self, widget):
            parent = widget.parent()
            while parent is not None and not isinstance(parent, QtWidgets.QScrollArea):
                parent = parent.parent()
            if parent is not None:
                parent.ensureWidgetVisible(widget, 50, 80)

        # ------------------------------------------------------------------
        # Loading and populating
        # ------------------------------------------------------------------
        def load(self, path):
            path = Path(path)
            try:
                text = path.read_text(encoding="utf-8")
                raw = parse_config_text(text, "json" if path.suffix.lower() == ".json" else "yaml")
                config = ResearchConfig.from_dict(raw, base_dir=path.parent)
            except Exception as error:  # noqa: BLE001 - reported in the dialog
                self._populate(ResearchConfig(), None)
                self.yaml_view.setPlainText(text if "text" in locals() else "")
                self._message(f"Could not load {path.name}: {error}. Showing defaults; the file is unchanged. "
                              "Fix it on the YAML page and press Apply.", error=True)
                self.nav.setCurrentRow(self.page_index["yaml"])
                return False
            self.source_path = path
            plant_file = None
            section = raw.get("simulator") if isinstance(raw, Mapping) else None
            if isinstance(section, Mapping) and section.get("file"):
                plant_file = Path(section["file"])
                if not plant_file.is_absolute():
                    plant_file = path.parent / plant_file
            self._populate(config, raw, plant_file=plant_file)
            if self.config is not None:
                self._message(f"Loaded {path}. ✓ Valid.")
            return True

        def _populate(self, config: ResearchConfig, raw, *, plant_file=None):
            self._loading = True
            try:
                self.config = config
                backend = backend_for(config.simulator)
                if backend is not self.backend:
                    self._make_plant_form(backend)
                self.model_combo.setCurrentText(backend.name)
                values = backend.config_to_dict(config.simulator)
                self.forms["simulator"].set_values(values)
                self.plant_file, self.plant_values = None, None
                if plant_file is not None:
                    self._attach_plant(plant_file, apply_values=False)
                self._update_plant_note()
                for section, form in self.forms.items():
                    if section == "simulator":
                        continue
                    form.set_values(section_values(getattr(config, section)))
                self.algorithm_combo.setCurrentIndex(ALGORITHM_NAMES.index(config.algorithm))
                self.plan_combo.setCurrentIndex([key for key, _ in PLANS].index(training_plan(config)))
                self._update_schedule_context()  # stage tables need the parameter catalogue first
                self.schedule_page.set_values(unbound_schedule(raw, config))
                self._sync_overview_from_training()
                self._update_visibility()
                self._reward_check()
                self._update_source_label()
            finally:
                self._loading = False
            self._dirty = False
            self.validate()

        def _update_source_label(self):
            source = str(self.source_path) if self.source_path else "new configuration (defaults)"
            saved = f"  ·  saved as {self.saved_path}" if self.saved_path else ""
            self.source_label.setText(f"<b>Editing:</b> {source}{saved}<br><span style='color:#8a99ad'>"
                                      "Changes stay in this draft until you save a new file. Running learners are unaffected.</span>")

        # ------------------------------------------------------------------
        # Interaction
        # ------------------------------------------------------------------
        def _changed(self, *_):
            if self._loading:
                return
            self._dirty = True
            self._timer.start()

        def _overview_edited(self, *_):
            if self._loading:
                return
            form = self.forms["training"]
            form.editors["total_transitions"].set(self.overview_steps.value())
            form.editors["num_envs"].set(self.overview_envs.value())
            form.editors["seed"].set(self.overview_seed.value())
            form.editors["device"].set(self.overview_device.currentText())
            self._changed()

        def _sync_overview_from_training(self):
            values = self.forms["training"].values()
            for widget, value in ((self.overview_steps, values["total_transitions"]),
                                  (self.overview_envs, values["num_envs"]), (self.overview_seed, values["seed"])):
                blocker = QtCore.QSignalBlocker(widget); widget.setValue(int(value)); del blocker
            blocker = QtCore.QSignalBlocker(self.overview_device)
            self.overview_device.setCurrentText(str(values["device"])); del blocker

        def _current_algorithm_section(self):
            return ALGORITHM_SECTIONS[self.algorithm_combo.currentData()]

        def _algorithm_changed(self, *_):
            name = self.algorithm_combo.currentData()
            self._switch_algorithm_section(name, carry=not self._loading)
            if name == "sac_lexicographic" and not self._loading:
                self.forms["environment"].editors["include_time"].set(True)
            self._update_visibility()
            self._changed()

        def _plan_changed(self, *_):
            self._update_visibility()
            self._changed()

        def _update_visibility(self):
            plan = self.plan_combo.currentData()
            hidden = {"schedule": plan != "learning_schedule", "curriculum": plan != "curriculum",
                      "staged": plan != "staged_curriculum",
                      "multiobjective": self.algorithm_combo.currentData() != "sac_lexicographic"}
            for key, hide in hidden.items():
                self.nav.item(self.page_index[key]).setHidden(hide)

        def _model_edited(self):
            name = self.model_combo.currentText().strip()
            if self._loading or not name or name == self.backend.name:
                return
            try:
                backend = get_backend(name)
            except ValueError as error:
                self._message(str(error), error=True)
                return
            if backend is self.backend:
                return
            self._loading = True
            try:
                self._make_plant_form(backend)
                self.forms["simulator"].set_values(backend.config_to_dict(backend.default_config()))
                self._clear_plant(silent=True)
                self._update_schedule_context()
            finally:
                self._loading = False
            self._message(f"Switched to the {backend.name} simulator with its default parameters.")
            self._changed()

        def _choose_plant(self):
            start = str(self.plant_file.parent) if self.plant_file else str(self.project_root)
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Use plant model file", start,
                                                            "Plant model (*.json *.yaml *.yml)")
            if path:
                self._attach_plant(Path(path), apply_values=True)
                self._changed()

        def _attach_plant(self, path: Path, *, apply_values: bool):
            from ..simulators.model_file import load_plant_model
            try:
                plant = load_plant_model(path)
            except ValueError as error:
                self._message(str(error), error=True)
                return False
            backend = plant.backend
            was_loading, self._loading = self._loading, True
            try:
                if backend is not self.backend:
                    self._make_plant_form(backend)
                    self.model_combo.setCurrentText(backend.name)
                self.plant_file = Path(path).resolve()
                self.plant_values = backend.config_to_dict(plant.config)
                self.plant_description = plant.description
                if apply_values:
                    self.forms["simulator"].set_values(self.plant_values)
                self._update_plant_note()
                self._update_schedule_context()
            finally:
                self._loading = was_loading
            if apply_values:
                self._message(f"Using plant model {path.name}. Values that you change here are saved as overrides of the file.")
            return True

        def _clear_plant(self, silent=False):
            self.plant_file = self.plant_values = None
            self._update_plant_note()
            if not silent:
                self._message("The configuration no longer refers to a plant model file; the current values are kept.")
                self._changed()

        def _update_plant_note(self):
            if self.plant_file is None:
                self.plant_edit.clear()
                self.plant_note.setText("The parameters below are saved in the configuration itself.")
                return
            self.plant_edit.setText(str(self.plant_file))
            overrides = self._plant_overrides()
            description = getattr(self, "plant_description", "") or ""
            self.plant_note.setText(f"{description}  The configuration refers to this file; "
                                    + (f"{len(overrides)} value(s) changed here override it: {', '.join(overrides)}."
                                       if overrides else "no values are overridden."))

        def _plant_overrides(self):
            if self.plant_values is None:
                return []
            values = self.forms["simulator"].values()
            model = None if self.backend.name == "ps600" else self.backend.name
            return [name for name, value in values.items()
                    if self.plant_values.get(name, _plant_default(name, model)) != value]

        def _show_derived_plant_values(self):
            """Unset optional plant values display what the simulator will actually use."""
            form = self.forms.get("simulator")
            if form is None or self.backend.name != "ps600":
                return
            values = form.values()
            try:
                from ..physics import directional_friction
                plant = self.backend.config_from_dict({name: value for name, value in values.items()
                                                       if value is not None or name == "pole_inertia"
                                                       or name == "input_delay_range"})
            except Exception:  # noqa: BLE001 - an invalid draft shows no derived values
                return
            for name, editor in form.editors.items():
                if editor.enable is None or editor.enable.isChecked():
                    continue
                if name == "pole_inertia":
                    derived = plant.effective_pole_inertia
                elif editor.spec.group == "Friction per direction":
                    derived = directional_friction(plant, *name.rsplit("_", 1))
                else:
                    continue
                blocker = QtCore.QSignalBlocker(editor.widget)
                editor.widget.setValue(derived)
                del blocker

        def _update_schedule_context(self):
            base = self.forms["simulator"].values()
            self.schedule_page.set_backend(self.backend, base, self.forms["environment"].values())

        # ------------------------------------------------------------------
        # Document and validation
        # ------------------------------------------------------------------
        def sections(self) -> dict:
            sections = {}
            for section, form in self.forms.items():
                values = form.values()
                if section == "simulator":
                    values = {name: value for name, value in values.items() if value is not None or
                              not name.endswith(("_positive", "_negative"))}
                    if self.backend.name != "ps600":
                        values = {"model": self.backend.name, **values}
                sections[section] = values
            sections["learning_schedule"] = self.schedule_page.values()
            sections["algorithm"] = self.algorithm_combo.currentData()
            return sections

        def document(self, *, target: Path | None = None) -> dict:
            plant = None
            if self.plant_file is not None:
                plant = relative_plant_path(str(self.plant_file), target) if target else str(self.plant_file)
            return assemble_document(self.sections(), plan=self.plan_combo.currentData(),
                                     plant_file=plant, plant_values=self.plant_values)

        def _validated(self, document, base_dir=None):
            return ResearchConfig.from_dict(document, base_dir=base_dir)

        def validate(self):
            if self._loading:
                return None
            self._update_plant_note()
            self._show_derived_plant_values()
            self._update_schedule_context()
            for index in range(self.nav.count()):
                item = self.nav.item(index)
                item.setForeground(QtGui.QBrush())
                item.setText(dict(self.PAGES)[item.data(QtCore.Qt.ItemDataRole.UserRole)])
            base = self.saved_path or self.source_path
            try:
                document = self.document(target=base)
                config = self._validated(document, base.parent if base else None)
            except Exception as error:  # noqa: BLE001 - every validation error is shown
                self.config = None
                message = str(error)
                pages = pages_for_error(message, self.forms["simulator"].editors, self.forms["environment"].editors,
                                        self.forms["training"].editors,
                                        self.forms[self._current_algorithm_section()].editors)
                for page in pages:
                    item = self.nav.item(self.page_index[page])
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#f1bf6a")))
                    item.setText("⚠ " + item.text())
                where = " / ".join(dict(self.PAGES)[page] for page in pages)
                self._message(f"Not valid yet ({where}): {message}", error=True)
                self._set_actions(False)
                try:
                    self.yaml_view.setPlainText(self._dump(self.document()))
                except Exception:  # noqa: BLE001
                    pass
                return None
            self.config = config
            self._set_actions(True)
            self._update_summary(config)
            self._update_reward_context(config)
            if not self.yaml_view.hasFocus():
                self.yaml_view.setPlainText(self._dump(self._output_document(config, document, base)))
            self._message("✓ Valid. " + ("Unsaved changes." if self._dirty else "No changes since loading."))
            return config

        def _output_document(self, config, document, target=None):
            """Canonical full configuration, keeping a plant-file reference."""
            values = config.to_dict()
            if self.plant_file is not None:
                values.pop("simulator_source", None)
                values["simulator"] = self.document(target=target)["simulator"]
            return values

        @staticmethod
        def _dump(values):
            return yaml.safe_dump(_plain(values), sort_keys=False, allow_unicode=True, width=110)

        def _update_summary(self, config):
            env = config.environment
            stages = len(config.resolved_stages) if config.learning_schedule.enabled else None
            lines = [f"<b>{algorithm_label(config.algorithm)}</b> · {dict(PLANS)[training_plan(config)]}"
                     + (f" · {stages} stage(s)" if stages is not None else ""),
                     f"Plant: {backend_for(config.simulator).title}"
                     + (f" from <code>{self.plant_file.name}</code>" if self.plant_file else ""),
                     f"Control {1 / config.simulator.control_dt:g} Hz · episode {env.episode_seconds:g} s · "
                     f"observation {config.observation_dim} values",
                     f"{config.training.total_transitions:,} transitions on {config.training.num_envs:,} environments "
                     f"({config.training.device})"]
            self.summary.setText("<br>".join(lines))

        def _set_actions(self, valid):
            self.save_button.setEnabled(valid)
            self.use_button.setEnabled(valid)

        def _message(self, text, *, error=False):
            self.status.setText(text)
            self.status.setStyleSheet("color:#f1bf6a;" if error else "color:#73ddca;")

        # ------------------------------------------------------------------
        # Commands
        # ------------------------------------------------------------------
        def apply_yaml(self):
            text = self.yaml_view.toPlainText()
            base = self.source_path.parent if self.source_path else self.project_root
            try:
                raw = parse_config_text(text)
                config = ResearchConfig.from_dict(raw, base_dir=base)
            except Exception as error:  # noqa: BLE001
                self._message(f"YAML not applied: {error}", error=True)
                return False
            section = raw.get("simulator") if isinstance(raw, Mapping) else None
            plant = None
            if isinstance(section, Mapping) and section.get("file"):
                plant = Path(section["file"]) if Path(section["file"]).is_absolute() else base / section["file"]
            self._populate(config, raw, plant_file=plant)
            self._dirty = True
            self._message("Applied the YAML to the form.")
            return True

        def new_document(self):
            if not self._confirm_discard():
                return
            self.source_path = self.saved_path = None
            self._populate(ResearchConfig(), None)

        def revert(self):
            if self.source_path is None:
                self.new_document()
            elif self._confirm_discard():
                self.load(self.source_path)

        def _confirm_discard(self):
            if not self._dirty:
                return True
            answer = QtWidgets.QMessageBox.question(self, "Discard changes?", "Discard the unsaved changes in this draft?")
            return answer == QtWidgets.QMessageBox.StandardButton.Yes

        def _choose_open(self):
            if not self._confirm_discard():
                return
            start = str(self.source_path.parent) if self.source_path else str(self.project_root / "configs")
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open configuration", start,
                                                            "Configuration (*.yaml *.yml *.json)")
            if path:
                self.load(path)

        def save_to(self, path) -> Path | None:
            from .atomic_io import write_text_atomic
            path = Path(path)
            if self.source_path is not None and path.resolve() == self.source_path.resolve() and self._is_run_config(path):
                self._message("This is a run's saved configuration; save a new file instead.", error=True)
                return None
            config = self.validate()
            if config is None:
                return None
            values = self._output_document(config, self.document(target=path), target=path)
            try:
                ResearchConfig.from_dict(values, base_dir=path.parent)  # exactly what will be loaded
                if path.suffix.lower() == ".json":
                    import json
                    write_text_atomic(path, json.dumps(_plain(values), indent=2, allow_nan=False) + "\n")
                else:
                    write_text_atomic(path, self._dump(values))
            except Exception as error:  # noqa: BLE001
                self._message(f"Not saved: {error}", error=True)
                return None
            self.saved_path = path
            self._dirty = False
            self._update_source_label()
            self._message(f"Saved {path}.")
            return path

        @staticmethod
        def _is_run_config(path):
            return any((path.parent / name).exists() for name in ("status.json", "checkpoints", "metadata.json"))

        def _choose_save(self):
            suggestion = (self.saved_path or (self.project_root / "configs" /
                          f"{(self.source_path.stem if self.source_path else 'research')}_edited.yaml"))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save configuration", str(suggestion),
                                                            "YAML (*.yaml);;JSON (*.json)")
            return self.save_to(path) if path else None

        def _save_and_use(self):
            path = self._choose_save()
            if path is not None:
                self.configuration_selected.emit(str(path))
                self._message(f"Saved {path} and selected it for the next experiment.")

        def closeEvent(self, event):
            if self._confirm_discard():
                event.accept()
            else:
                event.ignore()

    class LiveConfigurationEditor(ConfigurationEditor):
        """The configuration editor for a running learner (Live tuning tab).

        It shows the learner's current configuration (the run's config.yaml). Settings a running
        learner can change (live_config) are editable; the others are locked, with the reason in
        their tooltip. Apply sends only the changed values; the learner validates them again.
        """
        apply_requested = QtCore.Signal(dict)
        reload_requested = QtCore.Signal()

        def __init__(self, parent=None, *, project_root=None):
            self.algorithm = None
            self.baseline = None
            self.run = None
            super().__init__(None, project_root=project_root, parent=parent)
            self.setWindowFlags(QtCore.Qt.WindowType.Widget)
            for name in ("New", "Open…"):
                self.header_buttons[name].hide()
            self.header_buttons["Revert"].setText("Discard edits")
            self.header_buttons["Revert"].setToolTip("Show the learner's current settings again")
            self.use_button.hide(); self.close_button.hide()
            self.save_button.setToolTip("Save the edited configuration as a file for a new run. "
                                        "The running learner is not changed.")
            self.reload_button = QtWidgets.QPushButton("Load current settings")
            self.reload_button.setToolTip("Read the learner's current configuration from the run")
            self.reload_button.clicked.connect(self.reload_requested)
            self.apply_button = QtWidgets.QPushButton("Apply to running learner")
            self.apply_button.setObjectName("primary")
            self.apply_button.setToolTip("Send the changed live settings to the learner. It checks them again and "
                                         "applies them at its next update boundary.")
            self.apply_button.clicked.connect(self.apply_live)
            self.button_row.insertWidget(0, self.apply_button)
            self.button_row.insertWidget(1, self.reload_button)
            self.apply_button.setEnabled(False)
            self._locked_pages = {}

        # -- loading -------------------------------------------------------
        def load_run(self, run, algorithm):
            """Show ``run``'s current configuration; lock what a running learner cannot change."""
            from .config import load_config
            path = Path(run) / "config.yaml"
            self.run, self.algorithm = Path(run), algorithm
            if not self.load(path):
                self.baseline = None
                self.apply_button.setEnabled(False)
                return False
            self.baseline = load_config(path).to_dict()
            self._lock_fields()
            self._update_source_label()
            self.validate()
            return True

        def _lock_fields(self):
            from .live_config import LOCKED_SECTIONS, live_field_status
            own = ALGORITHM_SECTIONS.get(self.algorithm)
            for section, form in self.forms.items():
                for name, editor in form.editors.items():
                    if isinstance(form, AlgorithmSectionForm) and section != own and name in SHARED_FIELDS:
                        continue    # the shared box belongs to the run's own algorithm
                    reason = live_field_status(f"{section}.{name}", self.algorithm)
                    editor.setEnabled(reason is None)
                    editor.setToolTip(("🔒 " + reason) if reason else "Live: can change while training")
            fixed = ("Fixed for a running learner. The algorithm, training plan, environment count, device and "
                     "seed cannot change; total transitions can.")
            for control in (self.algorithm_combo, self.algorithm_page_combo, self.plan_combo, self.overview_envs,
                            self.overview_device, self.overview_seed, self.model_combo):
                control.setEnabled(False); control.setToolTip(fixed)
            self.overview_steps.setEnabled(True)
            self._locked_pages = {"plant": LOCKED_SECTIONS["simulator"], "evaluation": LOCKED_SECTIONS["evaluation"],
                                  "curriculum": LOCKED_SECTIONS["curriculum"],
                                  "staged": LOCKED_SECTIONS["staged_curriculum"],
                                  "multiobjective": LOCKED_SECTIONS["multiobjective"],
                                  "restarts": LOCKED_SECTIONS["state_restarts"],
                                  "protection": LOCKED_SECTIONS["policy_protection"],
                                  "logging": LOCKED_SECTIONS["logging"]}
            self._decorate_nav()

        def _decorate_nav(self):
            locked = getattr(self, "_locked_pages", {})
            for index in range(self.nav.count()):
                item = self.nav.item(index)
                key = item.data(QtCore.Qt.ItemDataRole.UserRole)
                if key in locked and not item.text().startswith("🔒"):
                    item.setText("🔒 " + item.text())
                    item.setToolTip(locked[key])

        def _update_source_label(self):
            if getattr(self, "run", None) is None:
                self.source_label.setText("<b>Live configuration</b><br><span style='color:#8a99ad'>"
                                          "Attach a running learner and press Load current settings.</span>")
                return
            self.source_label.setText(
                f"<b>Running learner:</b> {self.run}<br><span style='color:#8a99ad'>Editable fields change the "
                "learner when you press Apply; 🔒 fields and pages are fixed for this run (hover for the reason). "
                "Network and observation layout never change.</span>")

        def revert(self):
            if self.run is not None and self._confirm_discard():
                self.load_run(self.run, self.algorithm)

        def validate(self):
            config = super().validate()
            self._decorate_nav()
            return config

        def _set_actions(self, valid):
            super()._set_actions(valid)
            if hasattr(self, "apply_button"):
                self.apply_button.setEnabled(valid and self.baseline is not None)

        # -- applying ------------------------------------------------------
        def pending_changes(self):
            """(changes, locked) between the learner's settings and this draft; None if the draft is invalid."""
            from .live_config import config_changes, locked_changes
            config = self.validate()
            if config is None or self.baseline is None:
                return None
            changes = config_changes(self.baseline, config.to_dict())
            return changes, locked_changes(changes, self.algorithm)

        def apply_live(self):
            from .live_config import describe_change
            result = self.pending_changes()
            if result is None:
                return None          # the validator's message (with the invalid setting) stays shown
            changes, locked = result
            if not changes:
                self._message("No settings were changed.")
                return None
            if locked:
                self._message("Not applied — fixed for a running learner: " + "; ".join(
                    f"{path} ({reason})" for path, reason in sorted(locked.items())), error=True)
                return None
            self._message("Sending: " + "; ".join(describe_change(path, value) for path, value in sorted(changes.items())))
            self.apply_requested.emit(changes)
            return changes

        def closeEvent(self, event):
            event.accept()


def main(argv=None):
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="Edit a research configuration with a form")
    parser.add_argument("config", nargs="?", type=Path, help="YAML/JSON configuration to start from (default: defaults)")
    args = parser.parse_args(argv)
    if not QT_AVAILABLE:
        print("PySide6 is required: pip install -r requirements-research.txt", file=sys.stderr)
        return 2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    editor = ConfigurationEditor(args.config, project_root=Path(__file__).resolve().parents[2])
    editor.show()
    return app.exec()


__all__ = ["ConfigurationEditor", "LiveConfigurationEditor", "FieldSpec", "assemble_document", "dataclass_specs", "main", "page_for_error",
           "pages_for_error",
           "relative_plant_path", "simulator_specs", "training_plan", "unbound_schedule"]
