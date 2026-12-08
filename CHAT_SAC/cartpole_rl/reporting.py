"""Plots and animation reconstructed exclusively from exported measurements.

The drawing uses the quantized cart/angle readings and the recorded command.
It does not access a simulator instance, reconstruct velocities, interpolate
hidden states, or smooth the recorded measurements.  GIF playback samples
existing sensor rows, with a maximum of 180 frames and the recorded duration.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics import DIRECTIONAL_FIELDS, SimulatorConfig


_INK = "#172C40"
_MUTED = "#586B7D"
_TEAL = "#087F8C"
_BLUE = "#5262B7"
_AMBER = "#BA741D"
_RED = "#BE4B49"
_GREEN = "#2F916C"
_BACKGROUND = "#F5F8FB"

_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "text.color": _INK, "axes.labelcolor": _INK, "axes.titlecolor": _INK,
    "xtick.color": _MUTED, "ytick.color": _MUTED,
    "figure.facecolor": _BACKGROUND, "axes.facecolor": "white",
    "axes.edgecolor": "#C2CDD7", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left",
    "grid.color": "#E0E7EE", "grid.linewidth": 0.7,
    "legend.frameon": False, "savefig.facecolor": _BACKGROUND,
}


@dataclass(frozen=True)
class MeasuredEpisode:
    """Only exported sensor channels, known commands, and episode bookkeeping."""

    episode: int
    seed: int
    time: np.ndarray
    cart_position: np.ndarray
    angle: np.ndarray
    force: np.ndarray
    commanded_force: np.ndarray
    hold_time: np.ndarray
    rail_hit: np.ndarray
    truncated: np.ndarray


def _boolean_column(values) -> np.ndarray:
    return np.array([str(value).strip().lower() in {"true", "1"}
                     for value in values], dtype=bool)


def load_episode(directory: str | Path, episode: int = 0) -> MeasuredEpisode:
    """Load a single measured trajectory from NPZ, or CSV when NPZ is absent.

    Force plots retain their existing numerical columns. New command-voltage
    diagnostic columns are optional and do not alter older trajectory files.
    """
    directory = Path(directory)
    required = ("episode", "seed", "time_s", "x_quantized_m",
                "phi_quantized_rad", "applied_force_N")
    optional = ("hold_time_s", "rail_hit", "truncated", "commanded_force_N")
    npz_path = directory / "trajectories.npz"
    csv_path = directory / "trajectories.csv"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as saved:
            missing = set(required) - set(saved.files)
            if missing:
                raise ValueError(f"Missing trajectory columns: {sorted(missing)}")
            columns = {key: np.asarray(saved[key]) for key in required + optional
                       if key in saved.files}
    elif csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = set(required) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Missing trajectory columns: {sorted(missing)}")
            rows = list(reader)
        columns = {key: np.asarray([row[key] for row in rows])
                   for key in required + optional if key in (reader.fieldnames or ())}
    else:
        raise FileNotFoundError(
            f"No trajectories.npz or trajectories.csv in {directory}; "
            "evaluate the policy with trajectory export enabled."
        )
    lengths = {len(value) for value in columns.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("Trajectory columns must have the same nonzero length")
    if any(np.asarray(value).ndim != 1 for value in columns.values()):
        raise ValueError("Trajectory columns must be one-dimensional")
    episode_values = np.asarray(columns["episode"], dtype=np.int64)
    selection = episode_values == episode
    if not np.any(selection):
        available = ", ".join(map(str, np.unique(episode_values)))
        raise ValueError(f"Episode {episode} is absent; available episodes: {available}")

    def numbers(name, default=0.0):
        source = columns.get(name, np.full(len(episode_values), default))
        values = np.asarray(source, dtype=np.float64)[selection]
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite values in {name}")
        return values

    times = numbers("time_s")
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("An episode needs at least two strictly increasing sample times")
    seeds = numbers("seed")
    if not np.all(seeds == seeds[0]):
        raise ValueError("A single episode must use a single seed")
    zero_flags = np.zeros(len(episode_values), dtype=bool)
    return MeasuredEpisode(
        episode=int(episode), seed=int(seeds[0]), time=times,
        cart_position=numbers("x_quantized_m"), angle=numbers("phi_quantized_rad"),
        force=numbers("applied_force_N"), hold_time=numbers("hold_time_s"),
        commanded_force=(numbers("commanded_force_N") if "commanded_force_N" in columns
                         else numbers("applied_force_N")),
        rail_hit=_boolean_column(columns.get("rail_hit", zero_flags))[selection],
        truncated=_boolean_column(columns.get("truncated", zero_flags))[selection],
    )


def load_simulator_config(
    training_directory: str | Path | None,
    evaluation_directory: str | Path | None = None,
) -> SimulatorConfig:
    """Read drawing/sensor scales from the training run or evaluation metadata.

    Older exports without embedded simulator parameters need ``--training``;
    guessing the defaults could mislabel custom rails or sensor resolution.
    """
    if training_directory is not None:
        path = Path(training_directory) / "config.json"
    else:
        path = (Path(evaluation_directory) / "metrics.json"
                if evaluation_directory is not None else None)
        if path is None or not path.is_file():
            raise ValueError(
                "Evaluation simulator parameters are unavailable. Pass --training "
                "with the original run directory, or re-export the evaluation "
                "with simulator parameters in metrics.json."
            )
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or not isinstance(values.get("simulator"), dict):
        if training_directory is None:
            raise ValueError(
                f"{path} does not contain simulator parameters. Pass --training "
                "with the original run directory for this older evaluation export."
            )
        raise ValueError(f"{path} must contain a simulator configuration object")
    legacy = values.get("schema_version") == 1 or (
        "schema_version" not in values and "input_delay_samples" not in values["simulator"]
    )
    if training_directory is None and not legacy:
        missing = {field.name for field in fields(SimulatorConfig)} - set(values["simulator"])
        # Earlier schema-2 exports already record their exact force scale.
        # The subsequently added voltage conversion does not change those
        # force values or the physical configuration used to draw the report.
        missing.discard("force_per_volt")
        # Optional per-direction friction values default to the shared ones.
        missing.difference_update(DIRECTIONAL_FIELDS)
        # Spatial friction is omitted while unused.
        missing.difference_update(("spatial_friction", "spatial_friction_difficulty"))
        if missing:
            raise ValueError(
                f"{path} contains incomplete simulator parameters ({', '.join(sorted(missing))}). "
                "Pass --training with the original run directory."
            )
    return SimulatorConfig.from_dict(values["simulator"], legacy=legacy)


def plot_rollout(episode: MeasuredEpisode, config: SimulatorConfig, output: Path) -> None:
    """Draw measured positions with sample-and-hold steps and known force."""
    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(3, 1, sharex=True, figsize=(11.5, 8.0),
                                    layout="constrained")
        figure.suptitle(f"Measured rollout  ·  episode {episode.episode}",
                       fontsize=19, fontweight="bold", x=0.075, ha="left")
        angle_step = 360.0 / config.angle_bins
        axes[0].set_title(
            f"Seed {episode.seed}  ·  {episode.time[-1] - episode.time[0]:.2f} s  ·  "
            f"cart bins {config.x_quantum * 1000:g} mm  ·  angle bins {angle_step:g}°",
            fontsize=10.5, color=_MUTED, pad=36,
        )
        time = episode.time
        axes[0].step(time, episode.cart_position, where="post", color=_TEAL,
                     linewidth=1.9, label="Quantized cart position")
        axes[0].axhline(config.position_limit, color=_RED, linestyle="--",
                       linewidth=1.0, label="Travel limits")
        axes[0].axhline(-config.position_limit, color=_RED, linestyle="--", linewidth=1.0)
        axes[0].set_ylim(-1.13 * config.position_limit, 1.13 * config.position_limit)
        axes[0].set_ylabel("Cart position [m]")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01),
                       borderaxespad=0, ncols=2, fontsize=9)

        axes[1].step(time, np.rad2deg(episode.angle), where="post", color=_BLUE,
                     linewidth=1.9, label="Quantized pole angle")
        axes[1].axhline(0.0, color=_GREEN, linestyle="--", linewidth=1.1,
                       label="Upright target")
        axes[1].set_ylim(-193, 193)
        axes[1].set_yticks([-180, -90, 0, 90, 180])
        axes[1].set_ylabel("Pole angle [degrees]")
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.01),
                       borderaxespad=0, ncols=2, fontsize=9)

        # Row t records the action applied over the preceding interval.
        axes[2].step(time, episode.commanded_force, where="pre", color=_BLUE,
                     linewidth=1.2, alpha=0.7, linestyle=":", label="Issued force command")
        axes[2].step(time, episode.force, where="pre", color=_AMBER,
                     linewidth=1.8, label="Delayed applied force")
        axes[2].axhline(config.force_limit, color=_RED, linestyle="--",
                       linewidth=1.0, label="Actuator limits")
        axes[2].axhline(-config.force_limit, color=_RED, linestyle="--", linewidth=1.0)
        axes[2].set_ylim(-1.15 * config.force_limit, 1.15 * config.force_limit)
        axes[2].set_ylabel("Cart force [N]")
        axes[2].set_xlabel("Time [s]", labelpad=9)
        axes[2].legend(loc="lower left", bbox_to_anchor=(0, 1.01),
                       borderaxespad=0, ncols=3, fontsize=9)
        axes[2].set_xlim(time[0], time[-1])
        for axis in axes:
            axis.grid(axis="both", alpha=0.7)
            axis.set_axisbelow(True)
            axis.margins(x=0)
        figure.savefig(output, dpi=170)
        plt.close(figure)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size=size)


def animate_episode(episode: MeasuredEpisode, config: SimulatorConfig, output: Path) -> None:
    """Draw a GIF from quantized rows, with exact total centisecond duration.

    The pole has the configured geometric ``pole_length``. At phi=0 its measured
    endpoint is above the cart: (x + length*sin(phi), length*cos(phi)). No
    interpolation is applied between the selected measured rows.
    """
    duration = float(episode.time[-1] - episode.time[0])
    total_centiseconds = max(1, int(round(duration * 100)))
    frame_count = min(180, len(episode.time), total_centiseconds,
                      max(2, int(round(duration * 15))))
    display_times = np.linspace(episode.time[0], episode.time[-1], frame_count)
    indices = np.searchsorted(episode.time, display_times, side="right") - 1
    indices = np.clip(indices, 0, len(episode.time) - 1)
    indices[-1] = len(episode.time) - 1
    # GIF delays are stored in 10 ms units. Alternate 60/70 ms delays for 15 fps
    # rather than rounding every delay down and speeding up a 12-second run.
    edges = np.rint(np.linspace(0, total_centiseconds, frame_count + 1)).astype(int)
    delays_ms = (10 * np.diff(edges)).tolist()

    width, height = 1000, 620
    length = config.pole_length
    x_extent = config.position_limit + length + 0.2
    scale = 860.0 / (2.0 * x_extent)
    # Very long custom poles still fit between the header and sensor cards.
    scale = min(scale, 150.0 / length)
    pivot_y = 285.0

    def screen_x(value):
        return width / 2 + value * scale

    fonts = {"title": _font(27, True), "body": _font(15), "small": _font(12),
             "value": _font(27, True), "label": _font(12, True)}
    frames = []
    for index in indices:
        frame = Image.new("RGB", (width, height), _BACKGROUND)
        draw = ImageDraw.Draw(frame)
        time = float(episode.time[index])
        x = float(episode.cart_position[index])
        phi = float(episode.angle[index])
        force = float(episode.force[index])
        draw.text((40, 24), "Measured motion (quantized)", font=fonts["title"], fill=_INK)
        draw.text((40, 66),
                  f"Episode {episode.episode}  ·  seed {episode.seed}  ·  "
                  f"{config.x_quantum * 1000:g} mm / {360 / config.angle_bins:g}° sensors",
                  font=fonts["body"], fill=_MUTED)
        draw.text((950, 64), f"t = {time:.2f} s", font=fonts["body"], fill=_INK, anchor="ra")
        draw.rounded_rectangle((25, 105, 975, 455), radius=18, fill="white",
                               outline="#DFE7EF", width=1)

        # Physical scale is equal in x and y. The cart body is schematic.
        rail_y = pivot_y + 42
        left, right = screen_x(-config.position_limit), screen_x(config.position_limit)
        draw.line((left, rail_y, right, rail_y), fill="#A9B7C4", width=5)
        for rail_x, label in ((left, f"−{config.position_limit:g} m"),
                              (right, f"+{config.position_limit:g} m")):
            draw.line((rail_x, rail_y - 12, rail_x, rail_y + 12), fill=_RED, width=4)
            draw.text((rail_x, rail_y + 20), label, font=fonts["small"],
                      fill=_MUTED, anchor="ma")
        draw.line((screen_x(0), rail_y - 5, screen_x(0), rail_y + 6),
                  fill="#7C8E9E", width=2)
        cart_x = screen_x(x)
        # A dashed reference indicates the measured upright orientation.
        for y in np.arange(pivot_y - length * scale, pivot_y - 12, 12):
            draw.line((cart_x, y, cart_x, min(y + 6, pivot_y - 12)),
                      fill="#CCD8E3", width=2)
        draw.rounded_rectangle((cart_x - 32, pivot_y - 4, cart_x + 32, pivot_y + 29),
                               radius=7, fill="#D7F0F1", outline=_TEAL, width=3)
        for wheel_x in (cart_x - 19, cart_x + 19):
            draw.ellipse((wheel_x - 7, pivot_y + 28, wheel_x + 7, pivot_y + 42),
                         fill=_INK)
        end_x = screen_x(x + length * math.sin(phi))
        end_y = pivot_y - length * math.cos(phi) * scale
        draw.line((cart_x, pivot_y, end_x, end_y), fill=_BLUE, width=9)
        draw.ellipse((end_x - 9, end_y - 9, end_x + 9, end_y + 9),
                     fill=_BLUE, outline="white", width=2)
        draw.ellipse((cart_x - 6, pivot_y - 6, cart_x + 6, pivot_y + 6),
                     fill=_INK, outline="white", width=2)

        status = f"Measured upright hold: {episode.hold_time[index]:.2f} s"
        status_color = _MUTED
        if episode.rail_hit[index]:
            status, status_color = "Rail contact — episode terminated", _RED
        elif episode.truncated[index]:
            status = "Time limit — episode truncated"
        draw.text((48, 123), status, font=fonts["small"], fill=status_color)
        draw.text((950, 428), "Positions held at selected sensor readings",
                  font=fonts["small"], fill=_MUTED, anchor="ra")

        cards = [
            (40, "CART POSITION", f"{x:+.2f} m", "quantized measurement", _TEAL),
            (360, "POLE ANGLE", f"{math.degrees(phi):+.1f}°", "0° is upright", _BLUE),
            (680, "APPLIED FORCE", f"{force:+.2f} N", "preceding control interval", _AMBER),
        ]
        for left_card, label, value, detail, color in cards:
            draw.rounded_rectangle((left_card, 474, left_card + 280, 558),
                                   radius=12, fill="white", outline="#DFE7EF")
            draw.text((left_card + 16, 484), label, font=fonts["label"], fill=_MUTED)
            draw.text((left_card + 16, 502), value, font=fonts["value"], fill=color)
            draw.text((left_card + 16, 536), detail, font=fonts["small"], fill=_MUTED)
        fraction = float((time - episode.time[0]) / duration)
        draw.rounded_rectangle((40, 580, 960, 586), radius=3, fill="#DCE5ED")
        if fraction > 0:
            draw.rounded_rectangle((40, 580, 40 + 920 * fraction, 586), radius=3, fill=_TEAL)
        draw.text((40, 594), f"{episode.time[0]:g} s", font=fonts["small"], fill=_MUTED)
        draw.text((960, 594), f"{episode.time[-1]:g} s", font=fonts["small"],
                  fill=_MUTED, anchor="ra")
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    frames[0].save(output, save_all=True, append_images=frames[1:],
                   duration=delays_ms, loop=0, disposal=2, optimize=False)


def plot_training_curve(training_directory: str | Path, output: Path) -> bool:
    """Plot recorded checkpoint evaluations; return false if the log is absent."""
    path = Path(training_directory) / "evaluations.csv"
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"timesteps", "mean_return", "success_rate", "rail_hit_rate"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        return False
    rows.sort(key=lambda row: int(row["timesteps"]))

    def column(name):
        values = np.array([float(row[name]) for row in rows], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite validation values in {name}")
        return values

    transitions = column("timesteps")
    returns = column("mean_return")
    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(11.5, 7.3),
                                    layout="constrained")
        figure.suptitle("SAC validation during training", fontsize=19,
                       fontweight="bold", x=0.075, ha="left")
        axes[0].set_title("Recorded checkpoint evaluations on the fixed validation seeds",
                          fontsize=10.5, color=_MUTED, pad=36)
        if "std_return" in rows[0]:
            spread = column("std_return")
            axes[0].fill_between(transitions, returns - spread, returns + spread,
                                 color=_TEAL, alpha=0.13, label="Episode mean ± 1 std. dev.")
        axes[0].plot(transitions, returns, color=_TEAL, linewidth=2.0,
                     marker="o", markersize=4, label="Mean episode return")
        axes[0].set_ylabel("Episode return")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01),
                       borderaxespad=0, ncols=2, fontsize=9)
        rate_series = [
            ("success_rate", "Reached 2 s measured hold", _GREEN),
            ("final_success_rate", "Held at episode end", _BLUE),
            ("rail_hit_rate", "Rail contact", _RED),
        ]
        for field, label, color in rate_series:
            if field in rows[0]:
                axes[1].plot(transitions, column(field), color=color, linewidth=1.8,
                             marker="o", markersize=3.5, label=label)
        axes[1].set_ylabel("Fraction of episodes")
        axes[1].set_ylim(-0.04, 1.09)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.01),
                       borderaxespad=0, ncols=3, fontsize=8.8)
        axes[1].set_xlabel("Environment transitions", labelpad=9)
        axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        for axis in axes:
            axis.grid(alpha=0.7)
            axis.set_axisbelow(True)
            axis.margins(x=0.025)
        figure.savefig(output, dpi=170)
        plt.close(figure)
    return True


def generate_reports(evaluation: str | Path, training: str | Path | None = None,
                     episode: int = 0) -> dict[str, Path]:
    """Save the measured rollout/GIF and optional validation figure together."""
    if episode < 0:
        raise ValueError("episode must be nonnegative")
    directory = Path(evaluation).expanduser().resolve()
    config = load_simulator_config(training, directory)
    measured = load_episode(directory, episode)
    result = {"rollout": directory / "rollout.png", "animation": directory / "cartpole_sac.gif"}
    plot_rollout(measured, config, result["rollout"])
    animate_episode(measured, config, result["animation"])
    if training is not None:
        curve = directory / "training_curve.png"
        if plot_training_curve(training, curve):
            result["training_curve"] = curve
    return result


def plotting_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot exported quantized sensor measurements and known cart commands.")
    parser.add_argument("--evaluation", type=Path, required=True,
                        help="Directory containing trajectories.npz or trajectories.csv")
    parser.add_argument("--training", type=Path,
                        help="Training run with config.json and optional evaluations.csv; "
                             "otherwise simulator parameters come from evaluation/metrics.json")
    parser.add_argument("--episode", type=int, default=0,
                        help="Zero-based episode number to visualize (default: 0)")
    args = parser.parse_args(argv)
    if args.episode < 0:
        parser.error("--episode must be nonnegative")
    try:
        paths = generate_reports(args.evaluation, args.training, args.episode)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"plot_results.py: {error}\n")
    for kind, path in paths.items():
        print(f"Saved {kind}: {path}")


if __name__ == "__main__":
    plotting_main()
