"""Tk desktop controls for the measured cart-pole and separate SAC jobs.

All Tk calls and live-session mutations stay on the main thread. Policy loading
runs in a worker; training, evaluation and plotting use owned subprocesses.
The display is deliberately not a physics clock: every executed step retains
the configuration's exact control_dt, even if the computer runs behind.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import uuid

from .gui_jobs import JobManager
from .gui_session import SessionConfig, SimulatorSession, load_policy_bundle
from .curriculum import CurriculumConfig
from .physics import SimulatorConfig


# Tk is optional on some Linux Python distributions. CLI --help remains usable.
try:
    import tkinter as tk
    from tkinter import filedialog, font as tkfont, ttk
except ImportError:
    tk = ttk = filedialog = tkfont = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BG = "#101827"
PANEL = "#172235"
SURFACE = "#1d2b40"
LINE = "#304159"
TEXT = "#edf3fa"
MUTED = "#9aadc4"
ACCENT = "#61d5c4"
BLUE = "#79b7ff"
AMBER = "#f1bc73"
RED = "#ff9292"
FONT = "Segoe UI"
MONO = "Consolas"

PRESETS = {
    "Nominal PS600 + friction curriculum": "friction_curriculum.json",
    "Nominal PS600": "default.json",
    "20-year friction": "aged_20_years.json",
    "Random delay: 1-3 samples": "random_delay.json",
    "20-year friction + random delay": "aged_20_years_random_delay.json",
    "Coarse sensors": "coarse_sensors.json",
    "Noisy sensors": "noisy_sensors.json",
    "Legacy model · 50 Hz": "legacy.json",
}
MODE_NAMES = {"Manual slider": "manual", "Sine input": "sine", "SAC policy": "policy"}


def checkpoint_configuration(model_path: Path) -> Path:
    """Locate only the selected checkpoint's companion configuration."""
    for path in (model_path.parent / "config.json", model_path.parent.parent / "config.json"):
        if path.is_file():
            return path
    raise ValueError("No config.json beside this checkpoint or in its run directory.")


class CartPoleApp:
    """Desktop UI. Pass a Tk root explicitly to support UI integration checks."""

    def __init__(self, root, config_path: str | Path | None = None,
                 *, project_root: str | Path = PROJECT_ROOT):
        self.root = root
        self.project_root = Path(project_root).resolve()
        selected_config = Path(config_path) if config_path else self.project_root / "configs/friction_curriculum.json"
        self.session = SimulatorSession(selected_config, seed=7)
        self.jobs = JobManager(self.project_root)
        self._worker_events = queue.Queue()
        self._loading_policy = False
        self._closing = False
        self._closed = False
        self._close_started = 0.0
        self._close_window = None
        self._last_tick = time.perf_counter()
        self._last_draw = 0.0
        self._accumulator = 0.0
        self._speed_sample_wall = self._last_tick
        self._speed_sample_sim = 0.0
        self._actual_speed = 0.0
        self._last_terminal_step = None
        self._config_label = next((name for name, filename in PRESETS.items() if filename == selected_config.name), selected_config.name)
        self._active_job_output: Path | None = None
        self._last_evaluation: Path | None = None
        self._last_training: Path | None = None
        self._temporary_job_files: list[Path] = []
        self._active_job_id: str | None = None
        self._last_curriculum_poll = 0.0
        self._job_started_wall = 0.0
        self._history = deque(maxlen=15001)
        self._make_variables()
        self._style()
        self._build()
        self._sync_config(load_training=True)
        self._clear_trace()
        self._log("PS600 simulator ready. Choose an input and press Start.", "info")
        self._log("The slider is drive-command voltage: ±10 V -> ±22.5 N in the nominal model.")
        self._log("SAC jobs run separately; console output appears here. No training starts automatically.")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.report_callback_exception = self._callback_error
        self.root.bind("<Escape>", lambda event: self._zero_and_pause())
        self._after_id = self.root.after(15, self._tick)

    def _make_variables(self):
        self.preset_var = tk.StringVar(value=self._config_label)
        self.mode_var = tk.StringVar(value="Manual slider")
        self.voltage_var = tk.DoubleVar(value=0.0)
        self.voltage_entry_var = tk.StringVar(value="0.00")
        self.input_readout_var = tk.StringVar(value="+0.00 V")
        self.force_readout_var = tk.StringVar(value="0.000 N · 0.0% of full scale")
        self.amp_var = tk.StringVar(value="1.5")
        self.freq_var = tk.StringVar(value="1.0")
        self.age_var = tk.StringVar(value="0")
        self.delay_var = tk.StringVar(value="2 samples")
        self.pose_var = tk.StringVar(value="Downward, at rest")
        self.speed_var = tk.StringVar(value="1×")
        self.sim_seed_var = tk.StringVar(value="7")
        self.header_var = tk.StringVar()
        self.config_info_var = tk.StringVar()
        self.sim_state_var = tk.StringVar(value="PAUSED")
        self.time_var = tk.StringVar(value="0.000 s")
        self.pace_var = tk.StringVar(value="Fixed 2 ms samples")
        self.sensor_vars = {name: tk.StringVar() for name in ("x", "phi", "command", "applied")}
        self.job_state_var = tk.StringVar(value="IDLE")
        self.job_detail_var = tk.StringVar(value="No background job running")
        self.console_follow_var = tk.BooleanVar(value=True)
        self.steps_var = tk.StringVar(value="3000000")
        self.seed_var = tk.StringVar(value="7")
        self.envs_var = tk.StringVar(value="8")
        self.lr_var = tk.StringVar(value="0.0003")
        self.batch_var = tk.StringVar(value="256")
        self.warmup_var = tk.StringVar(value="50000")
        self.eval_every_var = tk.StringVar(value="100000")
        self.train_eval_episodes_var = tk.StringVar(value="8")
        self.checkpoint_every_var = tk.StringVar(value="500000")
        self.episode_var = tk.StringVar(value="12")
        self.device_var = tk.StringVar(value="cpu")
        self.save_replay_var = tk.BooleanVar(value=False)
        self.output_var = tk.StringVar(value=self._new_run_name())
        self.model_var = tk.StringVar()
        self.replay_var = tk.StringVar()
        self.eval_episodes_var = tk.StringVar(value="20")
        self.eval_seed_var = tk.StringVar(value="2000000")
        self.eval_output_var = tk.StringVar()
        self.policy_info_var = tk.StringVar(value="No policy loaded. Select a SAC .zip checkpoint for playback or evaluation.")
        self.rl_config_var = tk.StringVar()
        self.curriculum_enabled_var = tk.BooleanVar(value=True)
        self.friction_increment_var = tk.StringVar(value="10")
        self.curriculum_threshold_var = tk.StringVar(value="90")
        self.curriculum_passes_var = tk.StringVar(value="3")
        self.curriculum_min_steps_var = tk.StringVar(value="50000")
        self.curriculum_warmup_var = tk.StringVar(value="10000")
        self.curriculum_status_var = tk.StringVar(value="Start without friction; increase only after validated success.")

    @staticmethod
    def _new_run_name():
        return "runs/gui_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    def _style(self):
        global FONT, MONO
        families = set(tkfont.families(self.root))
        FONT = next((name for name in ("Segoe UI", "Helvetica Neue", "DejaVu Sans", "Arial") if name in families),
                    tkfont.nametofont("TkDefaultFont").actual("family"))
        MONO = next((name for name in ("Consolas", "Menlo", "DejaVu Sans Mono", "Courier") if name in families),
                    tkfont.nametofont("TkFixedFont").actual("family"))
        self.root.title("PS600 · Cart-pole simulator & SAC")
        width = min(1440, self.root.winfo_screenwidth() - 50)
        height = min(960, self.root.winfo_screenheight() - 65)
        self.root.geometry(f"{max(1050, width)}x{max(720, height)}")
        self.root.minsize(1050, 720)
        self.root.configure(bg=BG)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=BG, foreground=TEXT,
                        troughcolor=SURFACE, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Card.TLabel", background=PANEL)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=(FONT, 9))
        style.configure("Heading.TLabel", background=PANEL, font=(FONT, 12, "bold"))
        style.configure("Value.TLabel", background=PANEL, foreground=ACCENT, font=(FONT, 20, "bold"))
        style.configure("TButton", background=SURFACE, foreground=TEXT, padding=(10, 6), relief="flat")
        style.map("TButton", background=[("active", LINE), ("disabled", PANEL)],
                  foreground=[("disabled", "#5d718c")])
        style.configure("Accent.TButton", background=ACCENT, foreground=BG, font=(FONT, 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#8ce3d7"), ("disabled", LINE)],
                  foreground=[("disabled", MUTED)])
        style.configure("Danger.TButton", foreground=RED)
        style.configure("TEntry", fieldbackground=BG, foreground=TEXT, insertcolor=TEXT, padding=5)
        style.configure("TCombobox", fieldbackground=BG, foreground=TEXT, arrowcolor=TEXT, padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", BG)], foreground=[("readonly", TEXT)])
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("Horizontal.TScale", background=PANEL, troughcolor=BG, sliderlength=24)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, padding=(20, 8), foreground=MUTED)
        style.map("TNotebook.Tab", background=[("selected", SURFACE)], foreground=[("selected", TEXT)])
        style.configure("Horizontal.TProgressbar", troughcolor=BG, background=ACCENT, borderwidth=0)
        self.root.option_add("*TCombobox*Listbox.background", SURFACE)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", LINE)
        def select_all(event):
            event.widget.selection_range(0, "end")
            event.widget.icursor("end")
            return "break"
        self.root.bind_class("TEntry", "<Control-a>", select_all)

    def _build(self):
        header = ttk.Frame(self.root, padding=(22, 14))
        header.pack(fill="x")
        title = ttk.Frame(header)
        title.pack(side="left")
        ttk.Label(title, text="PS600  /  CONTROL LAB", font=(FONT, 20, "bold")).pack(anchor="w")
        ttk.Label(title, textvariable=self.header_var, foreground=MUTED, font=(FONT, 10)).pack(anchor="w", pady=(3, 0))
        ttk.Label(header, text="MEASURED  x + phi", foreground=ACCENT, font=(FONT, 11, "bold")).pack(side="right")
        self.panes = tk.PanedWindow(self.root, orient="vertical", bg=BG,
                                    sashwidth=7, sashpad=2, borderwidth=0)
        self.panes.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        upper = ttk.Frame(self.panes)
        self.notebook = ttk.Notebook(upper)
        self.notebook.pack(fill="both", expand=True)
        self.sim_tab = ttk.Frame(self.notebook, padding=(0, 10, 0, 0))
        self.rl_tab = ttk.Frame(self.notebook, padding=(0, 10, 0, 0))
        self.notebook.add(self.sim_tab, text="Simulator")
        self.notebook.add(self.rl_tab, text="SAC training & evaluation")
        self._build_simulator()
        self._build_rl()
        self.panes.add(upper, minsize=445, stretch="always")
        console = ttk.Frame(self.panes, style="Card.TFrame", padding=(12, 10))
        self._build_console(console)
        self.panes.add(console, minsize=130, height=205, stretch="never")

    def _card(self, parent, title, *, padding=12):
        card = ttk.Frame(parent, style="Card.TFrame", padding=padding)
        if title:
            ttk.Label(card, text=title, style="Heading.TLabel").pack(anchor="w", pady=(0, 9))
        return card

    @staticmethod
    def _field(parent, label, variable, row, col=0, width=12):
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(row=row, column=col, sticky="w", padx=(0, 10), pady=4)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=col + 1, sticky="ew", pady=4)
        return entry

    def _build_simulator(self):
        self.sim_tab.columnconfigure(1, weight=1)
        self.sim_tab.rowconfigure(0, weight=1)
        # Scrolling keeps every control reachable on smaller laptop screens.
        sidebar = ttk.Frame(self.sim_tab, width=318)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        sidebar.grid_propagate(False)
        scroller = tk.Canvas(sidebar, width=296, bg=PANEL, highlightthickness=0)
        scroll = ttk.Scrollbar(sidebar, orient="vertical", command=scroller.yview)
        scroll.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        scroller.configure(yscrollcommand=scroll.set)
        controls = ttk.Frame(scroller, style="Card.TFrame", padding=12)
        window_id = scroller.create_window(0, 0, window=controls, anchor="nw")
        controls.bind("<Configure>", lambda event: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda event: scroller.itemconfigure(window_id, width=event.width))
        ttk.Label(controls, text="Input control", style="Heading.TLabel").pack(anchor="w")
        mode = ttk.Combobox(controls, textvariable=self.mode_var, values=list(MODE_NAMES), state="readonly")
        mode.pack(fill="x", pady=(8, 6))
        mode.bind("<<ComboboxSelected>>", self._change_mode)
        ttk.Label(controls, textvariable=self.input_readout_var, style="Value.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(controls, textvariable=self.force_readout_var, style="Muted.TLabel").pack(anchor="w")
        self.voltage_slider = ttk.Scale(controls, from_=-10, to=10, variable=self.voltage_var, command=self._slider_changed)
        self.voltage_slider.pack(fill="x", pady=(10, 0))
        ends = ttk.Frame(controls, style="Card.TFrame")
        ends.pack(fill="x")
        self.negative_limit_label = ttk.Label(ends, text="-10 V", style="Muted.TLabel")
        self.negative_limit_label.pack(side="left")
        ttk.Label(ends, text="0", style="Muted.TLabel").pack(side="left", expand=True)
        self.positive_limit_label = ttk.Label(ends, text="+10 V", style="Muted.TLabel")
        self.positive_limit_label.pack(side="right")
        exact = ttk.Frame(controls, style="Card.TFrame")
        exact.pack(fill="x", pady=(8, 10))
        self.voltage_entry = ttk.Entry(exact, textvariable=self.voltage_entry_var, width=8)
        self.voltage_entry.pack(side="left", fill="x", expand=True)
        self.voltage_entry.bind("<Return>", lambda event: self._set_exact_voltage())
        self.voltage_set_button = ttk.Button(exact, text="Set V", width=6, command=self._set_exact_voltage)
        self.voltage_set_button.pack(side="left", padx=5)
        self.zero_button = ttk.Button(exact, text="Zero", width=5, command=self._zero_input)
        self.zero_button.pack(side="left")
        sine = ttk.Frame(controls, style="Card.TFrame")
        sine.pack(fill="x")
        sine.columnconfigure(1, weight=1)
        self._field(sine, "Sine amplitude · V", self.amp_var, 0, width=8)
        self._field(sine, "Frequency · Hz", self.freq_var, 1, width=8)
        ttk.Button(controls, text="Apply sine", command=self._apply_sine).pack(fill="x", pady=(6, 10))
        run = ttk.Frame(controls, style="Card.TFrame")
        run.pack(fill="x")
        run.columnconfigure((0, 1), weight=1)
        self.start_button = ttk.Button(run, text="Start", style="Accent.TButton", command=self._start_pause)
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ttk.Button(run, text="Reset", command=self._reset).grid(row=0, column=1, sticky="ew")
        ttk.Button(run, text="Single step", command=self._single_step).grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=(6, 0))
        ttk.Combobox(run, textvariable=self.speed_var, values=["0.25×", "0.5×", "1×", "2×", "4×"],
                     state="readonly", width=8).grid(row=1, column=1, sticky="ew", pady=(6, 0))
        ttk.Label(controls, text="Reset pose", style="Muted.TLabel").pack(anchor="w", pady=(12, 3))
        ttk.Combobox(controls, textvariable=self.pose_var, values=["Downward, at rest", "Random near downward", "Near upright"],
                     state="readonly").pack(fill="x")
        ttk.Separator(controls).pack(fill="x", pady=14)
        ttk.Label(controls, text="Model settings", style="Heading.TLabel").pack(anchor="w")
        preset = ttk.Combobox(controls, textvariable=self.preset_var, values=list(PRESETS), state="readonly")
        preset.pack(fill="x", pady=(8, 6))
        preset.bind("<<ComboboxSelected>>", lambda event: self._load_preset())
        ttk.Button(controls, text="Open configuration JSON...", command=self._open_config).pack(fill="x")
        model_fields = ttk.Frame(controls, style="Card.TFrame")
        model_fields.pack(fill="x", pady=(8, 0))
        model_fields.columnconfigure(1, weight=1)
        self._field(model_fields, "Equipment age · yr", self.age_var, 0, width=8)
        ttk.Label(model_fields, text="Input delay", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        self.delay_combo = ttk.Combobox(model_fields, textvariable=self.delay_var,
                                        values=["1 sample", "2 samples", "3 samples", "Random 1-3"], state="readonly", width=11)
        self.delay_combo.grid(row=1, column=1, sticky="ew", pady=4)
        self._field(model_fields, "Reset seed", self.sim_seed_var, 2, width=8)
        ttk.Button(controls, text="Apply model & reset", command=self._apply_model).pack(fill="x", pady=(8, 6))
        ttk.Label(controls, textvariable=self.config_info_var, style="Muted.TLabel", wraplength=255, justify="left").pack(anchor="w")
        ttk.Label(controls, text="Esc pauses the simulator and zeros the manual target.",
                  style="Muted.TLabel", wraplength=255).pack(anchor="w", pady=(12, 0))
        view = ttk.Frame(self.sim_tab)
        view.grid(row=0, column=1, sticky="nsew")
        view.columnconfigure(0, weight=1)
        view.rowconfigure(1, weight=3, minsize=150)
        view.rowconfigure(2, weight=2, minsize=130)
        metrics = ttk.Frame(view, style="Card.TFrame", padding=(12, 10))
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for i, (key, title) in enumerate((("x", "CART POSITION"), ("phi", "POLE ANGLE"),
                                         ("command", "COMMAND INPUT"), ("applied", "APPLIED FORCE"))):
            metrics.columnconfigure(i, weight=1)
            tile = ttk.Frame(metrics, style="Card.TFrame")
            tile.grid(row=0, column=i, sticky="w", padx=(0, 14))
            ttk.Label(tile, text=title, style="Muted.TLabel").pack(anchor="w")
            ttk.Label(tile, textvariable=self.sensor_vars[key], style="Card.TLabel",
                      font=(FONT, 17, "bold")).pack(anchor="w", pady=(4, 0))
        scene_card = ttk.Frame(view, style="Card.TFrame", padding=10)
        scene_card.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        scene_card.columnconfigure(0, weight=1)
        scene_card.rowconfigure(1, weight=1)
        scene_top = ttk.Frame(scene_card, style="Card.TFrame")
        scene_top.grid(row=0, column=0, sticky="ew")
        ttk.Label(scene_top, textvariable=self.sim_state_var, foreground=ACCENT, style="Card.TLabel", font=(FONT, 10, "bold")).pack(side="left")
        ttk.Label(scene_top, textvariable=self.time_var, style="Card.TLabel", font=(MONO, 11)).pack(side="right")
        self.scene = tk.Canvas(scene_card, height=160, bg=PANEL, highlightthickness=0)
        self.scene.grid(row=1, column=0, sticky="nsew")
        scene_bottom = ttk.Frame(scene_card, style="Card.TFrame")
        scene_bottom.grid(row=2, column=0, sticky="ew")
        ttk.Label(scene_bottom, text="Animation uses sampled x and phi  ·  phi = 0° upright", style="Muted.TLabel").pack(side="left")
        ttk.Label(scene_bottom, textvariable=self.pace_var, style="Muted.TLabel").pack(side="right")
        plot_card = ttk.Frame(view, style="Card.TFrame", padding=(10, 8))
        plot_card.grid(row=2, column=0, sticky="nsew")
        plot_top = ttk.Frame(plot_card, style="Card.TFrame")
        plot_top.pack(fill="x")
        ttk.Label(plot_top, text="Live traces  /  last 10 seconds", style="Card.TLabel", font=(FONT, 10, "bold")).pack(side="left")
        ttk.Button(plot_top, text="Export CSV...", command=self._export_trace).pack(side="right")
        self.plot = tk.Canvas(plot_card, height=180, bg=PANEL, highlightthickness=0)
        self.plot.pack(fill="both", expand=True)
        self.scene.bind("<Configure>", lambda event: self._draw())
        self.plot.bind("<Configure>", lambda event: self._draw())

    def _build_rl(self):
        canvas = tk.Canvas(self.rl_tab, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.rl_tab, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        layout = ttk.Frame(canvas)
        item = canvas.create_window(0, 0, window=layout, anchor="nw")
        layout.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
        layout.columnconfigure((0, 1), weight=1, uniform="rl")
        layout.rowconfigure(0, weight=1)
        train = self._card(layout, "Train a SAC policy")
        train.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        ttk.Label(train, textvariable=self.rl_config_var, style="Muted.TLabel", wraplength=590, justify="left").pack(anchor="w", pady=(0, 8))
        fields = ttk.Frame(train, style="Card.TFrame")
        fields.pack(fill="x")
        fields.columnconfigure((1, 3), weight=1)
        for row, left, right in [
            (0, ("Transitions", self.steps_var), ("Seed", self.seed_var)),
            (1, ("Environments", self.envs_var), ("Learning rate", self.lr_var)),
            (2, ("Batch size", self.batch_var), ("Warm-up steps", self.warmup_var)),
            (3, ("Validate every", self.eval_every_var), ("Validation episodes", self.train_eval_episodes_var)),
            (4, ("Checkpoint every", self.checkpoint_every_var), ("Episode seconds", self.episode_var)),
        ]:
            self._field(fields, *left, row, col=0, width=8)
            self._field(fields, *right, row, col=2, width=8)
        ttk.Label(fields, text="Device", style="Muted.TLabel").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Combobox(fields, textvariable=self.device_var, values=["cpu", "auto", "cuda"], state="readonly", width=10).grid(row=5, column=1, sticky="ew", pady=4)
        ttk.Checkbutton(fields, text="Save replay buffer", variable=self.save_replay_var).grid(row=5, column=2, columnspan=2, sticky="w", padx=(8, 0))
        ttk.Separator(train).pack(fill="x", pady=(10, 8))
        ttk.Checkbutton(train, text="Learn with a friction curriculum", variable=self.curriculum_enabled_var,
                        command=self._curriculum_toggled).pack(anchor="w")
        curriculum_fields = ttk.Frame(train, style="Card.TFrame")
        curriculum_fields.pack(fill="x", pady=(4, 3))
        curriculum_fields.columnconfigure((1, 3), weight=1)
        self._curriculum_widgets = []
        for row, left, right in [
            (0, ("Friction step · %", self.friction_increment_var), ("Required success · %", self.curriculum_threshold_var)),
            (1, ("Checks to pass", self.curriculum_passes_var), ("Minimum stage steps", self.curriculum_min_steps_var)),
            (2, ("Stage warm-up", self.curriculum_warmup_var), None),
        ]:
            self._curriculum_widgets.append(self._field(curriculum_fields, *left, row, col=0, width=7))
            if right:
                self._curriculum_widgets.append(self._field(curriculum_fields, *right, row, col=2, width=7))
        ttk.Label(train, text="Starts at 0% friction. Uses the validation interval and episode count above. Each increase needs consecutive checks meeting the success and rail limits. Failed checks keep the same friction.",
                  style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w", pady=(2, 5))
        ttk.Label(train, textvariable=self.curriculum_status_var, style="Card.TLabel", foreground=ACCENT,
                  wraplength=565, justify="left").pack(anchor="w", pady=(2, 5))
        ttk.Label(train, text="Run output directory", style="Muted.TLabel").pack(anchor="w", pady=(10, 3))
        out = ttk.Frame(train, style="Card.TFrame")
        out.pack(fill="x")
        ttk.Entry(out, textvariable=self.output_var).pack(side="left", fill="x", expand=True)
        ttk.Button(out, text="Browse...", command=self._browse_output).pack(side="left", padx=(6, 0))
        ttk.Button(out, text="New run", command=lambda: self.output_var.set(self._new_run_name())).pack(side="left", padx=(6, 0))
        buttons = ttk.Frame(train, style="Card.TFrame")
        buttons.pack(fill="x", pady=(12, 8))
        self.train_button = ttk.Button(buttons, text="Start training", style="Accent.TButton", command=self._start_training)
        self.train_button.pack(side="left", fill="x", expand=True)
        self.resume_button = ttk.Button(buttons, text="Resume checkpoint", command=lambda: self._start_training(resume=True))
        self.resume_button.pack(side="left", fill="x", expand=True, padx=(8, 0))
        ttk.Label(train, text="Fresh training uses the selected target. Resume restores the checkpoint's model, history and curriculum stage. The transition budget covers all stages and environments.",
                  style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w")
        progress = ttk.Frame(train, style="Card.TFrame")
        progress.pack(fill="x", pady=(15, 0))
        ttk.Label(progress, textvariable=self.job_state_var, style="Card.TLabel", foreground=ACCENT,
                  font=(FONT, 11, "bold")).pack(anchor="w")
        ttk.Label(progress, textvariable=self.job_detail_var, style="Muted.TLabel", wraplength=565).pack(anchor="w", pady=(4, 8))
        self.job_progress = ttk.Progressbar(progress, mode="indeterminate")
        self.job_progress.pack(fill="x")
        right = self._card(layout, "Checkpoint & evaluation")
        right.grid(row=0, column=1, sticky="nsew")
        ttk.Label(right, text="SAC checkpoint · .zip", style="Muted.TLabel").pack(anchor="w")
        model_row = ttk.Frame(right, style="Card.TFrame")
        model_row.pack(fill="x", pady=(3, 8))
        ttk.Entry(model_row, textvariable=self.model_var).pack(side="left", fill="x", expand=True)
        ttk.Button(model_row, text="Browse...", command=self._browse_model).pack(side="left", padx=(6, 0))
        self.load_policy_button = ttk.Button(right, text="Load policy into simulator", command=self._load_policy)
        self.load_policy_button.pack(fill="x")
        ttk.Label(right, textvariable=self.policy_info_var, style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w", pady=(7, 10))
        ttk.Separator(right).pack(fill="x", pady=(0, 9))
        efields = ttk.Frame(right, style="Card.TFrame")
        efields.pack(fill="x")
        efields.columnconfigure((1, 3), weight=1)
        self._field(efields, "Test episodes", self.eval_episodes_var, 0, col=0, width=10)
        self._field(efields, "First test seed", self.eval_seed_var, 0, col=2, width=10)
        ttk.Label(right, text="Evaluation output · blank creates a new folder beside the model", style="Muted.TLabel").pack(anchor="w", pady=(6, 3))
        ttk.Entry(right, textvariable=self.eval_output_var).pack(fill="x")
        eval_buttons = ttk.Frame(right, style="Card.TFrame")
        eval_buttons.pack(fill="x", pady=(9, 8))
        self.evaluate_button = ttk.Button(eval_buttons, text="Evaluate checkpoint", command=self._evaluate)
        self.evaluate_button.pack(side="left", fill="x", expand=True)
        self.plot_button = ttk.Button(eval_buttons, text="Plot results", command=self._plot_results)
        self.plot_button.pack(side="left", fill="x", expand=True, padx=(8, 0))
        ttk.Label(right, text="Evaluation is deterministic and uses the selected checkpoint's saved model. Plots include measured rollouts and learning curves.",
                  style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w")
        ttk.Separator(right).pack(fill="x", pady=12)
        ttk.Label(right, text="Replay buffer for resume · optional .pkl", style="Muted.TLabel").pack(anchor="w")
        replay = ttk.Frame(right, style="Card.TFrame")
        replay.pack(fill="x", pady=(3, 7))
        ttk.Entry(replay, textvariable=self.replay_var).pack(side="left", fill="x", expand=True)
        ttk.Button(replay, text="Browse...", command=self._browse_replay).pack(side="left", padx=(6, 0))
        ttk.Label(right, text="Without a saved replay buffer, resume starts a new replay buffer and repeats warm-up. Load checkpoints and buffers you trust.",
                  style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w")
        ttk.Label(right, text="Bundled seed7 / seed42 policies use the legacy 50 Hz model. The hardware smoke checkpoint is a software check, not a trained swing-up policy.",
                  style="Muted.TLabel", wraplength=565, justify="left").pack(anchor="w", pady=(12, 0))
        def reflow(event):
            wrap = max(230, int((event.width - 12) / 2) - 26)
            for card in (train, right):
                for child in card.winfo_children():
                    if isinstance(child, ttk.Label) and int(child.cget("wraplength") or 0) > 0:
                        child.configure(wraplength=wrap)
        layout.bind("<Configure>", reflow, add="+")

    def _build_console(self, parent):
        top = ttk.Frame(parent, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 7))
        ttk.Label(top, text="CONSOLE", style="Card.TLabel", font=(FONT, 10, "bold")).pack(side="left")
        ttk.Checkbutton(top, text="Follow output", variable=self.console_follow_var).pack(side="left", padx=15)
        ttk.Button(top, text="Clear", command=self._clear_console).pack(side="right")
        ttk.Button(top, text="Save log...", command=self._save_console).pack(side="right", padx=6)
        self.force_stop_button = ttk.Button(top, text="Force stop", style="Danger.TButton", command=self._force_stop)
        self.force_stop_button.pack(side="right", padx=(6, 12))
        self.stop_job_button = ttk.Button(top, text="Stop job", command=self._stop_job)
        self.stop_job_button.pack(side="right")
        body = ttk.Frame(parent, style="Card.TFrame")
        body.pack(fill="both", expand=True)
        self.console = tk.Text(body, bg="#0b1220", fg="#c2d0e2", insertbackground=TEXT,
                               font=(MONO, 9), relief="flat", wrap="word", height=8,
                               padx=10, pady=7, state="disabled")
        scrollbar = ttk.Scrollbar(body, command=self.console.yview)
        scrollbar.pack(side="right", fill="y")
        self.console.configure(yscrollcommand=scrollbar.set)
        self.console.pack(fill="both", expand=True)
        self.console.tag_configure("info", foreground=ACCENT)
        self.console.tag_configure("error", foreground=RED)
        self.console.tag_configure("status", foreground=AMBER)
        self._update_job_controls()

    def _log(self, text, tag="output"):
        if self._closed:
            return
        self.console.configure(state="normal")
        self.console.insert("end", str(text).rstrip("\n") + "\n", tag)
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > 6000:
            self.console.delete("1.0", f"{lines - 5000}.0")
        self.console.configure(state="disabled")
        if self.console_follow_var.get():
            self.console.see("end")

    def _clear_console(self):
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")

    def _error(self, error):
        self._log(f"ERROR: {error}", "error")

    def _callback_error(self, kind, value, tb):
        self._log("".join(traceback.format_exception(kind, value, tb)), "error")

    @staticmethod
    def _integer(variable, name, minimum=1):
        try:
            value = int(variable.get())
        except (ValueError, TypeError):
            raise ValueError(f"{name} must be an integer.") from None
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
        return value

    @staticmethod
    def _number(variable, name, minimum=None, positive=False):
        try:
            value = float(variable.get())
        except (ValueError, TypeError):
            raise ValueError(f"{name} must be a finite number.") from None
        if not math.isfinite(value) or (minimum is not None and value < minimum) or (positive and value <= 0):
            raise ValueError(f"Invalid {name.lower()}: {variable.get()}")
        return value

    def _path(self, value):
        path = Path(value).expanduser()
        return (self.project_root / path).resolve() if not path.is_absolute() else path.resolve()

    def _model_path(self):
        if not self.model_var.get().strip():
            raise ValueError("Select a SAC checkpoint first.")
        model = self._path(self.model_var.get().strip())
        if not model.is_file() and model.suffix != ".zip":
            model = model.with_suffix(".zip")
        if not model.is_file():
            raise ValueError(f"Checkpoint does not exist: {model}")
        return model

    def _sync_config(self, *, load_training=False):
        cfg = self.session.sim_config
        document = self.session.config.to_dict()
        delay = f"random {cfg.input_delay_range[0]}-{cfg.input_delay_range[1]}" if cfg.input_delay_range else str(cfg.input_delay_samples)
        self.header_var.set(f"{cfg.sample_rate_hz:g} Hz sampling   ·   {cfg.control_dt * 1000:g} ms   ·   {cfg.force_per_volt:g} N/V   ·   delay {delay} samples")
        self.age_var.set(f"{cfg.age_years:g}")
        self.delay_var.set("Random 1-3" if cfg.input_delay_range == (1, 3) else
                           f"{cfg.input_delay_samples} sample" + ("" if cfg.input_delay_samples == 1 else "s"))
        self.voltage_slider.configure(from_=-cfg.input_voltage_limit, to=cfg.input_voltage_limit)
        self.negative_limit_label.configure(text=f"-{cfg.input_voltage_limit:g} V")
        self.positive_limit_label.configure(text=f"+{cfg.input_voltage_limit:g} V")
        self.voltage_var.set(0.0)
        self._slider_changed(0.0)
        self.mode_var.set(next(name for name, mode in MODE_NAMES.items() if mode == self.session.mode))
        self._update_mode_controls()
        self.config_info_var.set(f"{self._config_label}\nCart {cfg.cart_mass:g} kg · pole {cfg.pole_mass:g} kg\n"
                                 f"Position quantum {cfg.x_quantum * 1000:.4f} mm\n"
                                 f"Angle quantum {360 / cfg.angle_bins:.5f}°\n"
                                 f"Force limit ±{cfg.force_limit:g} N")
        self.rl_config_var.set(f"Active model: {self._config_label} · {cfg.sample_rate_hz:g} Hz · age {cfg.age_years:g} yr\n"
                               f"SAC receives {self.session.config.observation_dimension} history values built only from measured x, phi and issued commands.")
        stage = document.get("curriculum_stage")
        if isinstance(stage, dict) and "friction_scale" in stage:
            detail = f"Checkpoint friction: {100 * float(stage['friction_scale']):g}% of its saved target"
            self.config_info_var.set(self.config_info_var.get() + "\n" + detail)
            self.rl_config_var.set(self.rl_config_var.get() + "\n" + detail)
        self._history = deque(maxlen=max(2, int(math.ceil(30.0 / cfg.control_dt)) + 1))
        if load_training:
            values = document.get("training", {})
            for key, variable in (("total_timesteps", self.steps_var), ("seed", self.seed_var),
                                  ("num_envs", self.envs_var), ("learning_rate", self.lr_var),
                                  ("batch_size", self.batch_var), ("learning_starts", self.warmup_var),
                                  ("eval_every", self.eval_every_var), ("eval_episodes", self.train_eval_episodes_var),
                                  ("checkpoint_every", self.checkpoint_every_var), ("device", self.device_var),
                                  ("test_seed", self.eval_seed_var)):
                if key in values:
                    variable.set(str(values[key]))
            self.episode_var.set(f"{self.session.config.episode_seconds:g}")
            curriculum = CurriculumConfig.from_dict(document.get("curriculum", {}))
            self.curriculum_enabled_var.set(curriculum.enabled)
            self.friction_increment_var.set(f"{100 * curriculum.increment:g}")
            self.curriculum_threshold_var.set(f"{100 * curriculum.final_success_threshold:g}")
            self.curriculum_passes_var.set(str(curriculum.consecutive_passes))
            self.curriculum_min_steps_var.set(str(curriculum.min_stage_steps))
            self.curriculum_warmup_var.set(str(curriculum.transition_warmup))
            if curriculum.enabled:
                self.eval_every_var.set(str(curriculum.eval_every))
                self.train_eval_episodes_var.set(str(curriculum.validation_episodes))
            self._update_curriculum_controls()
        self.pace_var.set(f"Fixed {cfg.control_dt * 1000:g} ms samples")

    def _update_curriculum_controls(self):
        enabled = self.curriculum_enabled_var.get()
        for widget in self._curriculum_widgets:
            widget.state(["!disabled"] if enabled else ["disabled"])

    def _curriculum_toggled(self):
        if self.curriculum_enabled_var.get():
            defaults = CurriculumConfig.from_dict(self.session.config.to_dict().get("curriculum", {}))
            self.eval_every_var.set(str(defaults.eval_every))
            self.train_eval_episodes_var.set(str(defaults.validation_episodes))
        self._update_curriculum_controls()

    def _training_curriculum(self, document, *, resume, duration):
        """Keep resume gates intact; fresh jobs use the visible curriculum controls."""
        saved = CurriculumConfig.from_dict(document.get("curriculum", {}))
        checkbox = getattr(self, "curriculum_enabled_var", None)
        if resume or checkbox is None:
            curriculum = saved
        elif not checkbox.get():
            raw = saved.to_dict()
            raw["enabled"] = False
            curriculum = CurriculumConfig.from_dict(raw)
        else:
            raw = saved.to_dict()
            raw.update(
                enabled=True,
                increment=self._number(self.friction_increment_var, "friction step", positive=True) / 100,
                final_success_threshold=self._number(self.curriculum_threshold_var, "required success", positive=True) / 100,
                consecutive_passes=self._integer(self.curriculum_passes_var, "checks to pass"),
                eval_every=self._integer(self.eval_every_var, "validation interval"),
                validation_episodes=self._integer(self.train_eval_episodes_var, "validation episodes"),
                min_stage_steps=self._integer(self.curriculum_min_steps_var, "minimum stage steps", 0),
                transition_warmup=self._integer(self.curriculum_warmup_var, "stage warm-up", 0),
            )
            curriculum = CurriculumConfig.from_dict(raw)
        curriculum.validate_episode(duration)
        document["curriculum"] = curriculum.to_dict()
        if curriculum.enabled:
            target = document.get("curriculum_target_simulator") or document["simulator"]
            document["curriculum_target_simulator"] = SimulatorConfig.from_dict(target).to_dict()
            document["training"]["eval_every"] = curriculum.eval_every
            document["training"]["eval_episodes"] = curriculum.validation_episodes
        elif not resume:
            document.pop("curriculum_target_simulator", None)
            document.pop("curriculum_stage", None)
        return curriculum

    def _poll_curriculum_status(self):
        """Read the worker's atomic status file without loading the RL libraries."""
        if not hasattr(self, "curriculum_status_var") or self.jobs.kind != "train" or not self._active_job_output:
            return
        path = self._active_job_output / "curriculum_status.json"
        try:
            if path.stat().st_mtime + 0.01 < self._job_started_wall:
                return
            status = json.loads(path.read_text(encoding="utf-8"))
            scale = float(status["friction_scale"])
            index, count = int(status["stage_index"]) + 1, int(status["stage_count"])
            passed, required = int(status["passed_checks"]), int(status["required_passes"])
            label = str(status["status"]).replace("_", " ")
            text = f"Friction {100 * scale:g}% · stage {index}/{count} · checks {passed}/{required}\n{label.capitalize()}"
            success = status.get("final_success_rate")
            rails = status.get("rail_hit_rate")
            if success is not None and rails is not None:
                text += f" · last success {100 * float(success):g}% · rail hits {100 * float(rails):g}%"
            if status.get("complete"):
                text += "\nFull target friction passed all required checks."
            self.curriculum_status_var.set(text)
        except (OSError, ValueError, KeyError, TypeError):
            # A missing status at subprocess startup or an interrupted write
            # must never block the desktop or invent completed progress.
            return

    def _clear_trace(self):
        self._history.clear()
        self._history.append(self.session.snapshot())
        self._accumulator = 0.0
        self._last_tick = time.perf_counter()
        self._speed_sample_wall = self._last_tick
        self._speed_sample_sim = self.session.time_s
        self._actual_speed = 0.0
        self._last_terminal_step = None
        self._draw()

    def _slider_changed(self, value):
        volts = self.session.set_voltage(float(value))
        self.voltage_entry_var.set(f"{volts:.3f}")
        self._update_input_readout()

    def _update_input_readout(self):
        cfg = self.session.sim_config
        if self.session.mode == "sine":
            self.input_readout_var.set(f"±{self.session.sine_amplitude:.2f} V")
            self.force_readout_var.set(f"Sine · {self.session.sine_frequency:g} Hz · {self.session.sine_amplitude * cfg.force_per_volt:g} N peak")
        elif self.session.mode == "policy":
            volts = self.session.snapshot().command_voltage
            self.input_readout_var.set(f"{volts:+.2f} V")
            self.force_readout_var.set("SAC policy controls the command")
        else:
            volts = self.session.manual_voltage
            self.input_readout_var.set(f"{volts:+.2f} V")
            self.force_readout_var.set(f"{volts * cfg.force_per_volt:+.3f} N · {100 * abs(volts) / cfg.input_voltage_limit:.1f}% of full scale")

    def _set_exact_voltage(self):
        try:
            volts = self._number(self.voltage_entry_var, "command voltage")
            if abs(volts) > self.session.input_voltage_limit:
                raise ValueError(f"Voltage must be within ±{self.session.input_voltage_limit:g} V.")
            self.voltage_var.set(volts)
            self._slider_changed(volts)
        except (ValueError, RuntimeError) as error:
            self._error(error)

    def _zero_input(self):
        self.voltage_var.set(0.0)
        self._slider_changed(0.0)

    def _zero_and_pause(self):
        self.session.pause()
        self._zero_input()
        self._draw()

    def _update_mode_controls(self):
        manual = self.session.mode == "manual"
        for widget in (self.voltage_slider, self.voltage_entry, self.voltage_set_button, self.zero_button):
            widget.state(["!disabled"] if manual else ["disabled"])
        self._update_input_readout()

    def _change_mode(self, event=None):
        old = self.session.mode
        try:
            mode = MODE_NAMES[self.mode_var.get()]
            if mode == "sine":
                self._set_sine_values()
            self.session.set_mode(mode)
            if old != mode and "policy" in (old, mode):
                self._zero_input()
                self._clear_trace()
                self._log("Changed policy/manual control: reset the trajectory and observation history.", "status")
            self._update_mode_controls()
            self._draw()
        except (ValueError, RuntimeError) as error:
            self.mode_var.set(next(name for name, value in MODE_NAMES.items() if value == old))
            self._error(error)

    def _set_sine_values(self):
        amplitude = self._number(self.amp_var, "sine amplitude", minimum=0)
        frequency = self._number(self.freq_var, "sine frequency", positive=True)
        if amplitude > self.session.input_voltage_limit:
            raise ValueError(f"Sine amplitude must be at most {self.session.input_voltage_limit:g} V.")
        self.session.set_sine(amplitude, frequency)

    def _apply_sine(self):
        try:
            self._set_sine_values()
            self.mode_var.set("Sine input")
            self._change_mode()
            self.input_readout_var.set(f"±{self.session.sine_amplitude:.2f} V")
            self.force_readout_var.set(f"Sine · {self.session.sine_frequency:g} Hz · {self.session.sine_amplitude * self.session.sim_config.force_per_volt:g} N peak")
            self._log(f"Sine set: {self.session.sine_amplitude:g} V amplitude, {self.session.sine_frequency:g} Hz.", "info")
        except ValueError as error:
            self._error(error)

    def _start_pause(self):
        try:
            if self.session.running:
                self.session.pause()
            else:
                if self.session.mode == "sine":
                    self._set_sine_values()
                self.session.start()
                self._last_tick = time.perf_counter()
            self._accumulator = 0.0
            self._draw()
        except (ValueError, RuntimeError) as error:
            self._error(error)

    def _reset(self):
        try:
            seed = self._integer(self.sim_seed_var, "reset seed", 0)
            pose = self.pose_var.get()
            initial = ([0.0, 0.0, math.pi, 0.0] if pose == "Downward, at rest" else
                       [0.0, 0.0, math.radians(5.0), 0.0] if pose == "Near upright" else None)
            self.session.reset(seed=seed, initial_state=initial)
            self._zero_input()
            self._clear_trace()
            self._log(f"Simulator reset: {pose.lower()}, seed {seed}. Input queue cleared; manual target 0 V.", "info")
        except (ValueError, RuntimeError) as error:
            self._error(error)

    def _single_step(self):
        try:
            self.session.pause()
            if self.session.mode == "sine":
                self._set_sine_values()
            self._record(self.session.step())
            self._draw()
        except (ValueError, RuntimeError) as error:
            self._error(error)

    def _load_preset(self):
        name = self.preset_var.get()
        if name in PRESETS:
            self._configure_from_path(self.project_root / "configs" / PRESETS[name], name)

    def _open_config(self):
        path = filedialog.askopenfilename(parent=self.root, title="Open experiment configuration",
                                           initialdir=self.project_root / "configs", filetypes=[("Configuration", "*.json")])
        if path:
            self._configure_from_path(Path(path), Path(path).name)

    def _configure_from_path(self, path, name):
        if self._loading_policy:
            self._error("Wait for the policy load to finish before changing the model.")
            return
        try:
            config = SessionConfig.load(path)
            self.session.configure(config, seed=self._integer(self.sim_seed_var, "reset seed", 0))
            self._config_label = name
            self.preset_var.set(name)
            self._sync_config(load_training=True)
            self._clear_trace()
            self.policy_info_var.set("No policy loaded. Model configuration changed.")
            self._log(f"Loaded model configuration: {path}", "info")
        except (ValueError, OSError, TypeError) as error:
            self._error(error)

    def _apply_model(self):
        if self._loading_policy:
            self._error("Wait for the policy load to finish before changing the model.")
            return
        try:
            age = self._number(self.age_var, "equipment age", minimum=0)
            delay_text = self.delay_var.get()
            if delay_text == "Random 1-3":
                delay, delay_range = 2, (1, 3)
            else:
                delay, delay_range = int(delay_text.split()[0]), None
            config = self.session.config.with_simulator(age_years=age, input_delay_samples=delay, input_delay_range=delay_range)
            document = config.to_dict()
            if document.get("curriculum_target_simulator"):
                target = SimulatorConfig.from_dict(document["curriculum_target_simulator"]).to_dict()
                target.update(age_years=age, input_delay_samples=delay, input_delay_range=delay_range)
                document["curriculum_target_simulator"] = SimulatorConfig.from_dict(target).to_dict()
                config = SessionConfig.from_dict(document)
            self.session.configure(config, seed=self._integer(self.sim_seed_var, "reset seed", 0))
            self._config_label = "Custom model"
            self.preset_var.set("Custom model")
            self._sync_config()
            self._clear_trace()
            self.policy_info_var.set("No policy loaded. Model settings changed; load a checkpoint to restore its saved settings.")
            self._log(f"Applied age {age:g} yr and {delay_text.lower()} delay; simulator reset.", "info")
        except (ValueError, TypeError) as error:
            self._error(error)

    def _record(self, snapshot):
        self._history.append(snapshot)
        if snapshot.episode_ended and snapshot.step_count != self._last_terminal_step:
            self._last_terminal_step = snapshot.step_count
            reason = "Rail limit reached" if snapshot.rail_hit else "Policy episode complete"
            self._log(f"{reason} at {snapshot.time_s:.3f} s. Reset to run again.", "status")

    def _tick(self):
        if self._closed:
            return
        now = time.perf_counter()
        elapsed = min(0.25, max(0.0, now - self._last_tick))
        self._last_tick = now
        if not self._closing and self.session.running:
            try:
                speed = float(self.speed_var.get().replace("×", ""))
                self._accumulator = min(0.25, self._accumulator + elapsed * speed)
                dt = self.session.sim_config.control_dt
                # Short batches leave time for slider events and the console.
                deadline = time.perf_counter() + 0.010
                while self._accumulator + 1e-12 >= dt and self.session.running:
                    count = min(5, int((self._accumulator + 1e-12) / dt))
                    snapshots = self.session.advance_steps(count)
                    for snapshot in snapshots:
                        self._record(snapshot)
                    self._accumulator -= len(snapshots) * dt
                    if not snapshots or time.perf_counter() >= deadline:
                        break
            except Exception as error:
                self.session.pause()
                self._error(f"Simulation paused: {error}")
        else:
            self._accumulator = 0.0
        self._drain_job_events()
        self._drain_worker_events()
        if now - self._last_curriculum_poll >= 0.5:
            self._poll_curriculum_status()
            self._last_curriculum_poll = now
        if now - self._speed_sample_wall >= 0.8:
            self._actual_speed = max(0.0, (self.session.time_s - self._speed_sample_sim) / (now - self._speed_sample_wall))
            self._speed_sample_sim = self.session.time_s
            self._speed_sample_wall = now
        if now - self._last_draw >= 1 / 30:
            self._draw()
            self._last_draw = now
        if self._closing:
            self._finish_close_when_ready()
        if not self._closed:
            self._after_id = self.root.after(8, self._tick)

    def _draw(self):
        if self._closed or not hasattr(self, "scene"):
            return
        snap = self.session.snapshot()
        self._update_input_readout()
        self.sensor_vars["x"].set(f"{1000 * snap.x:+.3f} mm")
        self.sensor_vars["phi"].set(f"{math.degrees(snap.phi):+.2f}°")
        self.sensor_vars["command"].set(f"{snap.command_voltage:+.3f} V")
        self.sensor_vars["applied"].set(f"{snap.applied_voltage * self.session.sim_config.force_per_volt:+.3f} N")
        self.time_var.set(f"t = {snap.time_s:8.3f} s")
        status = "RAIL LIMIT · RESET REQUIRED" if snap.rail_hit else "EPISODE COMPLETE" if snap.episode_ended else "RUNNING" if snap.running else "PAUSED"
        self.sim_state_var.set(status + "  /  " + snap.mode.upper())
        self.start_button.configure(text="Pause" if snap.running else "Start")
        self.pace_var.set(f"{self.session.sim_config.sample_rate_hz:g} Hz model · {self._actual_speed:.2f}× actual pace" if snap.running else
                          f"Fixed {self.session.sim_config.control_dt * 1000:g} ms samples")
        self._draw_scene(snap)
        self._draw_traces()

    def _draw_scene(self, snap):
        canvas = self.scene
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 20 or h < 20:
            return
        canvas.delete("all")
        cfg = self.session.sim_config
        rail_left, rail_right = 62, w - 62
        rail_y = h * 0.49
        rail_half = (rail_right - rail_left) / 2
        scale = rail_half / cfg.position_limit
        cart_x = w / 2 + snap.x * scale
        for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
            x = w / 2 + fraction * rail_half
            canvas.create_line(x, 20, x, h - 25, fill="#223147", dash=(2, 6))
            canvas.create_text(x, h - 12, text=f"{fraction * cfg.position_limit:+g} m", fill=MUTED, font=(FONT, 9))
        canvas.create_line(rail_left, rail_y + 20, rail_right, rail_y + 20, fill=LINE, width=8)
        canvas.create_line(rail_left, rail_y + 20, rail_right, rail_y + 20, fill=MUTED, width=1)
        for x in (rail_left, rail_right):
            canvas.create_rectangle(x - 5, rail_y - 9, x + 5, rail_y + 29, fill=RED if snap.rail_hit else LINE, outline="")
        rod_length = min(cfg.pole_length * scale, max(36, h * 0.36))
        pivot_y = rail_y - 15
        tip_x = cart_x + rod_length * math.sin(snap.phi)
        tip_y = pivot_y - rod_length * math.cos(snap.phi)
        canvas.create_line(cart_x, pivot_y, tip_x, tip_y, fill=BLUE, width=5, capstyle="round")
        canvas.create_oval(tip_x - 9, tip_y - 9, tip_x + 9, tip_y + 9, fill=BLUE, outline="#b1d7ff", width=2)
        canvas.create_rectangle(cart_x - 28, rail_y - 16, cart_x + 28, rail_y + 10, fill=ACCENT, outline="#a0f5e8", width=1)
        for x in (cart_x - 17, cart_x + 17):
            canvas.create_oval(x - 6, rail_y + 6, x + 6, rail_y + 18, fill=BG, outline=MUTED, width=2)
        canvas.create_oval(cart_x - 4, pivot_y - 4, cart_x + 4, pivot_y + 4, fill=TEXT, outline=PANEL)
        force_fraction = snap.applied_voltage / cfg.input_voltage_limit
        if abs(force_fraction) > 0.005:
            y = rail_y + 46
            canvas.create_line(cart_x, y, cart_x + force_fraction * 100, y,
                               fill=AMBER, width=3, arrow="last", arrowshape=(9, 10, 4))
        canvas.create_text(8, 12, anchor="w", text="MEASURED POSE", fill=MUTED, font=(FONT, 9))
        canvas.create_text(w - 8, 12, anchor="e", text="Pole scaled to fit the view", fill=MUTED, font=(FONT, 9))

    def _draw_traces(self):
        canvas = self.plot
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 40 or h < 40:
            return
        canvas.delete("all")
        end = self.session.time_s
        start = max(0.0, end - 10.0)
        visible = [s for s in self._history if s.time_s >= start]
        if not visible:
            return
        # Traces are a display of a full-rate bounded buffer; CSV keeps every sample.
        stride = max(1, len(visible) // max(1, int(w - 120)))
        samples = visible[::stride]
        if samples[-1] is not visible[-1]:
            samples.append(visible[-1])
        left, right = 100, w - 12
        span = max(2.0, end - start)
        row_h = max(16, (h - 22) / 3)
        values = [s.x * 1000 for s in visible]
        xlow, xhigh = min(values), max(values)
        padding = max(0.12, (xhigh - xlow) * 0.12)
        ranges = [(xlow - padding, xhigh + padding), (-180.0, 180.0),
                  (-self.session.input_voltage_limit, self.session.input_voltage_limit)]
        for index, (label, attr, factor, color) in enumerate((("x · mm", "x", 1000, ACCENT),
                                                           ("phi · deg", "phi", 180 / math.pi, BLUE),
                                                           ("u · V", "command_voltage", 1, ACCENT))):
            y0, y1 = index * row_h + 7, (index + 1) * row_h - 7
            low, high = ranges[index]
            canvas.create_text(7, (y0 + y1) / 2 - 4, anchor="w", text=label, fill=color, font=(FONT, 9, "bold"))
            canvas.create_text(left - 8, y0, anchor="e", text=f"{high:.2f}" if index == 0 else f"{high:g}", fill=MUTED, font=(FONT, 8))
            canvas.create_text(left - 8, y1, anchor="e", text=f"{low:.2f}" if index == 0 else f"{low:g}", fill=MUTED, font=(FONT, 8))
            for frac in (0.0, 0.5, 1.0):
                canvas.create_line(left, y0 + frac * (y1 - y0), right, y0 + frac * (y1 - y0), fill="#29394f")
            def line_for(attribute, line_color, dash=None):
                points = []
                previous = None
                for sample in samples:
                    value = getattr(sample, attribute) * factor
                    if index == 1 and previous is not None and abs(value - previous) > 180:
                        if len(points) >= 4:
                            canvas.create_line(*points, fill=line_color, width=1.6)
                        points = []
                    points.extend((left + (sample.time_s - start) / span * (right - left),
                                   y1 - (value - low) / (high - low) * (y1 - y0)))
                    previous = value
                if len(points) >= 4:
                    options = {"fill": line_color, "width": 1.6}
                    if dash:
                        options["dash"] = dash
                    canvas.create_line(*points, **options)
            line_for(attr, color)
            if index == 2:
                line_for("applied_voltage", AMBER, (3, 2))
        canvas.create_text(left, h - 5, anchor="w", text=f"{start:.1f} s", fill=MUTED, font=(FONT, 8))
        canvas.create_text(right, h - 5, anchor="e", text=f"{start + span:.1f} s", fill=MUTED, font=(FONT, 8))
        canvas.create_text((left + right) / 2, h - 5, text="input: command / delayed", fill=MUTED, font=(FONT, 8))

    def _browse_output(self):
        path = filedialog.askdirectory(parent=self.root, title="Select parent folder for a new run", initialdir=self.project_root)
        if path:
            self.output_var.set(str(Path(path) / ("gui_" + datetime.now().strftime("%Y%m%d_%H%M%S"))))

    def _browse_model(self):
        path = filedialog.askopenfilename(parent=self.root, title="Select SAC checkpoint", initialdir=self.project_root / "runs",
                                           filetypes=[("SAC checkpoint", "*.zip")])
        if path:
            self.model_var.set(path)

    def _browse_replay(self):
        path = filedialog.askopenfilename(parent=self.root, title="Select saved replay buffer", initialdir=self.project_root / "runs",
                                           filetypes=[("Replay buffer", "*.pkl")])
        if path:
            self.replay_var.set(path)

    def _start_training(self, resume=False):
        if self.jobs.is_running or self._active_job_id is not None or self._closing:
            self._error("A background job is already running. Stop it or wait for completion.")
            return
        try:
            model = self._model_path() if resume else None
            base = SessionConfig.load(checkpoint_configuration(model)) if resume else self.session.config
            document = base.to_dict()
            training = document.setdefault("training", {})
            steps = self._integer(self.steps_var, "transitions")
            seed = self._integer(self.seed_var, "training seed", 0)
            envs = self._integer(self.envs_var, "environment count")
            batch = self._integer(self.batch_var, "batch size")
            warmup = self._integer(self.warmup_var, "warm-up steps", 0)
            duration = base.episode_seconds if resume else self._number(self.episode_var, "episode duration", positive=True)
            if not self.output_var.get().strip():
                raise ValueError("Choose a run output directory.")
            output = self._path(self.output_var.get().strip())
            if (output / "config.json").exists() and not resume:
                raise ValueError("This run directory already has a configuration. Choose New run or Resume checkpoint.")
            if resume and (output / "config.json").exists() and output != checkpoint_configuration(model).parent.resolve():
                raise ValueError("Resume into this checkpoint's own run directory or a new output folder; this folder belongs to another run.")
            training.update(total_timesteps=steps, seed=seed, num_envs=envs, batch_size=batch,
                            learning_starts=warmup, learning_rate=self._number(self.lr_var, "learning rate", positive=True),
                            eval_every=self._integer(self.eval_every_var, "validation interval"),
                            eval_episodes=self._integer(self.train_eval_episodes_var, "validation episodes"),
                            checkpoint_every=self._integer(self.checkpoint_every_var, "checkpoint interval"),
                            device=self.device_var.get(), output=str(output), save_replay=self.save_replay_var.get(),
                            verbose=1, resume=str(model) if model else None, replay_buffer=None)
            document["environment"]["episode_seconds"] = duration
            curriculum = self._training_curriculum(document, resume=resume, duration=duration)
            # The pure configuration parser validates sampling/history without importing torch.
            SessionConfig.from_dict(document)
            replay = None
            if resume and self.replay_var.get().strip():
                replay = self._path(self.replay_var.get().strip())
                if not replay.is_file():
                    raise ValueError(f"Replay buffer does not exist: {replay}")
                training["replay_buffer"] = str(replay)
            job_dir = self.project_root / ".gui_jobs" / uuid.uuid4().hex
            job_dir.mkdir(parents=True, exist_ok=False)
            request = job_dir / "request.json"
            request.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
            stop_file = job_dir / "stop.request"
            args = ["train.py", "--config", str(request), "--output", str(output), "--stop-file", str(stop_file)]
            if model:
                args.extend(["--resume", str(model)])
            if replay:
                args.extend(["--replay-buffer", str(replay)])
            self._temporary_job_files.extend([request, stop_file])
            self._job_started_wall = time.time()
            self._active_job_id = self.jobs.start("train", args, stop_file=stop_file)
            self._active_job_output = output
            self._last_training = output
            self._log(f"{'Resuming' if resume else 'Training'} SAC: {steps:,} transitions · {base.simulator.sample_rate_hz:g} Hz model · {output}", "info")
            if resume:
                self._log(f"Resume uses saved configuration: {checkpoint_configuration(model)}", "status")
            if curriculum.enabled:
                if hasattr(self, "curriculum_status_var"):
                    self.curriculum_status_var.set("Waiting for the curriculum worker's stage report...")
                self._log(f"Friction curriculum: {100 * curriculum.increment:g}% increments; require {100 * curriculum.final_success_threshold:g}% final success, at most {100 * curriculum.rail_hit_threshold:g}% rail hits, {curriculum.consecutive_passes} consecutive checks, {curriculum.validation_episodes} episodes per check.", "info")
                if resume:
                    self._log("Restoring the selected checkpoint's saved friction stage and gate settings.", "status")
                else:
                    self._log("First stage has zero friction and no sticking. Later stages wait for validated success.", "info")
            elif hasattr(self, "curriculum_status_var"):
                self.curriculum_status_var.set("Curriculum disabled: training at fixed friction.")
            if steps <= warmup:
                self._log("This budget is within warm-up; increase transitions beyond warm-up to perform learning updates.", "status")
            self._update_job_controls()
        except (ValueError, OSError, RuntimeError, TypeError) as error:
            if self._active_job_id is None:
                self._cleanup_job_requests()
            self._error(error)

    def _evaluate(self):
        if self.jobs.is_running or self._active_job_id is not None or self._closing:
            self._error("Wait for the active job to finish before evaluating.")
            return
        try:
            model = self._model_path()
            checkpoint_configuration(model)
            episodes = self._integer(self.eval_episodes_var, "test episodes")
            seed = self._integer(self.eval_seed_var, "test seed", 0)
            output = (self._path(self.eval_output_var.get().strip()) if self.eval_output_var.get().strip() else
                      model.parent / ("gui_evaluation_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
            if (output / "metrics.json").exists():
                raise ValueError("This evaluation folder already contains results. Choose a new output folder.")
            args = ["evaluate.py", "--model", str(model), "--episodes", str(episodes), "--seed", str(seed),
                    "--output", str(output), "--device", self.device_var.get()]
            self._active_job_id = self.jobs.start("evaluate", args)
            self.eval_output_var.set(str(output))
            self._active_job_output = output
            self._last_evaluation = output
            self._last_training = checkpoint_configuration(model).parent
            self._log(f"Evaluating {model.name} on {episodes} episodes, seeds {seed}-{seed + episodes - 1}.", "info")
            self._update_job_controls()
        except (ValueError, OSError, RuntimeError) as error:
            self._error(error)

    def _plot_results(self):
        if self.jobs.is_running or self._active_job_id is not None or self._closing:
            self._error("Wait for the active job to finish before plotting.")
            return
        try:
            directory = self._path(self.eval_output_var.get().strip()) if self.eval_output_var.get().strip() else self._last_evaluation
            if not directory or not (directory / "metrics.json").is_file():
                selected = filedialog.askdirectory(parent=self.root, title="Select a completed evaluation folder", initialdir=self.project_root)
                if not selected:
                    return
                directory = Path(selected)
            if not (directory / "metrics.json").is_file():
                raise ValueError("Select an evaluation directory containing metrics.json.")
            args = ["plot_results.py", "--evaluation", str(directory)]
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            # Never pair a previous GUI run with an unrelated evaluation.
            if metrics.get("model"):
                try:
                    training_dir = checkpoint_configuration(self._path(metrics["model"])).parent
                    if (training_dir / "progress.csv").is_file():
                        args.extend(["--training", str(training_dir)])
                except (ValueError, OSError):
                    pass
            self._active_job_id = self.jobs.start("plot", args)
            self._active_job_output = directory
            self._log(f"Rendering evaluation figures in {directory}", "info")
            self._update_job_controls()
        except (ValueError, OSError, RuntimeError) as error:
            self._error(error)

    def _load_policy(self):
        if self._loading_policy or self._closing:
            return
        try:
            model = self._model_path()
            checkpoint_configuration(model)
            device = self.device_var.get()
        except (ValueError, OSError) as error:
            self._error(error)
            return
        self.session.pause()
        self._loading_policy = True
        self.load_policy_button.state(["disabled"])
        self.policy_info_var.set(f"Loading {model.name} and its saved model settings...")
        self._log(f"Loading policy: {model}", "info")
        def worker():
            try:
                bundle = load_policy_bundle(model, device=device)
                self._worker_events.put(("policy", bundle))
            except Exception:
                self._worker_events.put(("error", traceback.format_exc()))
        threading.Thread(target=worker, name="sac-policy-loader", daemon=True).start()

    def _drain_worker_events(self):
        try:
            kind, value = self._worker_events.get_nowait()
        except queue.Empty:
            return
        self._loading_policy = False
        self.load_policy_button.state(["!disabled"])
        if self._closing:
            return
        if kind == "error":
            self.policy_info_var.set("Policy load failed. Details are in the console.")
            self._log(value, "error")
            return
        try:
            self.session.attach_policy(value)
            self._config_label = f"Checkpoint: {Path(value.checkpoint_path).parent.name}"
            self.preset_var.set(self._config_label)
            self.pose_var.set("Random near downward")
            self._sync_config()
            self._clear_trace()
            self.policy_info_var.set(f"Loaded {Path(value.checkpoint_path).name} · {value.config.simulator.sample_rate_hz:g} Hz · {value.config.observation_dimension} observation values. Press Start on the Simulator tab.")
            self._log(f"Policy ready. Adopted its saved {value.config.simulator.sample_rate_hz:g} Hz model and history; playback is paused.", "info")
            self.notebook.select(self.sim_tab)
        except Exception as error:
            self.policy_info_var.set("Could not attach this policy. See the console.")
            self._error(error)

    def _stop_job(self):
        if self.jobs.is_running:
            try:
                self.jobs.stop()
            except OSError as error:
                self._error(f"Could not request a graceful stop: {error}. Force stop is still available.")
                return
            self._log("Stop requested. Training will save its final checkpoint before exiting." if self.jobs.kind == "train" else
                      "Stop requested for the active job.", "status")
            self._update_job_controls()

    def _force_stop(self):
        if self.jobs.is_running:
            self.jobs.force_stop()
            self._log("Forced stop requested; work since the latest saved checkpoint may be lost.", "status")
            self._update_job_controls()

    def _drain_job_events(self):
        for event in self.jobs.drain_events(max_events=150):
            if event.kind == "output":
                self._log(event.text)
            elif event.kind == "finished":
                self._log(event.text, "info" if event.returncode == 0 else "status")
                if event.job_id != self._active_job_id:
                    continue
                self._poll_curriculum_status()
                if event.returncode == 0 and self.jobs.kind == "train" and self._active_job_output:
                    model = self._active_job_output / "final_model.zip"
                    if model.is_file():
                        self.model_var.set(str(model))
                        self._log(f"Selected saved checkpoint: {model}", "info")
                if self._active_job_output:
                    self._log(f"Job output directory: {self._active_job_output}")
                self._cleanup_job_requests()
                self._active_job_id = None
            else:
                self._log(event.text, "status")
            self._update_job_controls()

    def _update_job_controls(self):
        running = self.jobs.is_running or self._active_job_id is not None
        if hasattr(self, "train_button"):
            for button in (self.train_button, self.resume_button, self.evaluate_button, self.plot_button):
                button.state(["disabled"] if running or self._closing else ["!disabled"])
        if hasattr(self, "stop_job_button"):
            self.stop_job_button.state(["!disabled"] if running else ["disabled"])
            self.force_stop_button.state(["!disabled"] if running else ["disabled"])
        self.job_state_var.set((self.jobs.kind or "job").upper() + " · " + self.jobs.status.upper() if running else self.jobs.status.upper())
        if running:
            self.job_detail_var.set(str(self._active_job_output or "Starting subprocess..."))
            if hasattr(self, "job_progress"):
                self.job_progress.start(12)
        else:
            self.job_detail_var.set("No background job running" if self.jobs.returncode is None else
                                    f"Last job exited with code {self.jobs.returncode}. See console and saved outputs.")
            if hasattr(self, "job_progress"):
                self.job_progress.stop()

    def _cleanup_job_requests(self):
        for path in self._temporary_job_files:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for parent in {path.parent for path in self._temporary_job_files}:
            try:
                parent.rmdir()
            except OSError:
                pass
        self._temporary_job_files.clear()

    def _export_trace(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="Export sampled live trace · up to 30 seconds",
                                            initialfile="simulator_trace.csv", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            cfg = self.session.sim_config
            with open(path, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time_s", "x_measured_m", "phi_measured_rad", "command_voltage_V",
                                 "delayed_command_voltage_V", "applied_force_N", "mode", "rail_hit"])
                for sample in self._history:
                    writer.writerow([sample.time_s, sample.x, sample.phi, sample.command_voltage, sample.applied_voltage,
                                     sample.applied_voltage * cfg.force_per_volt, sample.mode, sample.rail_hit])
            self._log(f"Exported {len(self._history)} sampled rows: {path}", "info")
        except OSError as error:
            self._error(error)

    def _save_console(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="Save visible console log", initialfile="gui_console.log",
                                            defaultextension=".log", filetypes=[("Log", "*.log"), ("Text", "*.txt")])
        if path:
            try:
                Path(path).write_text(self.console.get("1.0", "end-1c"), encoding="utf-8")
                self._log(f"Saved console log: {path}", "info")
            except OSError as error:
                self._error(error)

    def _on_close(self):
        if self._closing or self._closed:
            return
        self.session.pause()
        self._closing = True
        self._close_started = time.perf_counter()
        if self.jobs.is_running:
            self._stop_job()
            self._close_window = tk.Toplevel(self.root)
            self._close_window.title("Stopping background job")
            self._close_window.configure(bg=PANEL)
            self._close_window.transient(self.root)
            self._close_window.protocol("WM_DELETE_WINDOW", lambda: None)
            ttk.Label(self._close_window, text="Waiting for the job to stop and save...", style="Card.TLabel",
                      padding=18).pack()
            ttk.Label(self._close_window, text="The window closes when the child process exits.\nForce stop may discard unsaved progress.",
                      style="Muted.TLabel", padding=(18, 0, 18, 12)).pack()
            ttk.Button(self._close_window, text="Force stop & close", style="Danger.TButton",
                       command=self._force_stop).pack(pady=(0, 15))
            self._log("Closing: waiting for the owned job to finish safely.", "status")
        self._finish_close_when_ready()

    def _finish_close_when_ready(self):
        if self.jobs.is_running:
            # Keep a visible cooperative-save window; only force-stop on user request.
            return
        self.jobs.shutdown()
        self._cleanup_job_requests()
        self.session.close()
        self._closed = True
        try:
            self.root.after_cancel(self._after_id)
        except (tk.TclError, AttributeError):
            pass
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="PS600 desktop simulator with voltage slider, SAC controls and console.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/friction_curriculum.json", help="Experiment JSON to load at startup")
    args = parser.parse_args(argv)
    if tk is None:
        print("Tkinter is unavailable. Install your Python distribution's Tk support (on Debian/Ubuntu: python3-tk).", file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"Cannot open a desktop window: {error}\nRun gui.py in a graphical desktop session; command-line train.py and evaluate.py remain available.", file=sys.stderr)
        return 1
    try:
        CartPoleApp(root, args.config)
    except Exception as error:
        print(f"Cannot initialize the GUI: {error}", file=sys.stderr)
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
