# igor_ident: laboratory validation of the PI-TS unknown-damping crane model

Experiments, acquisition and identification for the manuscript *Physically-Informed Takagi-Sugeno
Neuro-Fuzzy Gantry-Crane Models with Unknown Damping* (`docs/PI_TS_unknown_damping_manuscript.pdf`).
The review notes in `docs/GANTRY_CRANE.docx` (text extract: `docs/GANTRY_CRANE_text.md`) ask for an
experimental section, and this folder produces it. The rig is the PS600 cart-pole used by
`../CHAT_SAC`. Hardware access, encoder conventions and the output stage are reused from
`CHAT_SAC/cartpole_rl/hardware` and configured by its JSON file
(`../CHAT_SAC/configs/hardware_pokeys57industrial.json`).
A copy made by `deploy_gui.py` carries `cartpole_rl` and `configs` in `igor_ident/CHAT_SAC` and
uses that instead; rerunning it keeps the destination's `data/`, `results/` and the machine fields of
`settings/rig_settings.json` (`hardware_config`, `backend`, `theta_sign`).

Hardware tab: the CHAT_SAC hardware configuration (every section, as in the PS600 hardware GUI), saved to the
JSON file the rig connects with. Cable length: a hoist in that configuration (`hoist` section: sensor, scale,
sign, output channel 2, limits; see `CHAT_SAC/docs/HARDWARE_CONTROL.md`) is moved by hand in the *Cable* box of
the Rail & pendulum tab (Send / Hold longer or shorter, Set cable length) and measured with every sample
(`cable` column of each recording, `cable` summary in its metadata, `cable_length_m` of the records). Set the
cable before the sequence; the experiments never move it.

Use the `SAC` virtual environment. Dependencies are in `requirements.txt` (no Torch). The SAC venv
lacks only `hidapi`, which is needed to talk to the real PoKeys
(`& $py -m pip install -r requirements.txt`):

```powershell
$py = "D:\Projects\RL\SAC\Scripts\python.exe"
& $py igor_gui.py                                    # main window: data, identification, results, documents, tools
& $py crane_gui.py                                   # operator GUI (rig or simulation)
& $py results_gui.py [data\runs\<session>\results\lab]   # interactive plots of identified models (no rig needed)
& $py rehearse.py                                    # whole protocol on the simulator, no GUI
& $py fix_dataset.py                                 # <session>_fix copies: angle zero per experiment, hand influence cut
& $py deploy_gui.py [dest]                           # self-contained copy for the rig PC (default: OneDrive)
& $py analyze.py synthetic                           # manuscript benchmark: checks the identification code
& $py analyze.py lab --runs data\runs\<session> --backend pokeys --pdf   # friction + identification + paper section
& $py analyze.py lab --runs data\runs\<session> --backend pokeys --reuse --pdf   # rebuild figures/text only
& $py analyze.py joint --runs data\runs\<session> [...] --pdf   # cart + swing equations together, closed loop
& $py analyze.py lab --runs data\runs\<s1> data\runs\<s2> --group per-folder   # one analysis per session (default: together)
& $py -m pytest tests -q
```

**How to analyse the recordings, and whether to identify the swing only (φ, `lab`) or the cart and
swing together (x + φ, `joint`): `docs/USER_MANUAL.md`.** Everything below can also be done from the main
window, `igor_gui.py`.

## Workflow

1. **Experiment design.** `docs/EXPERIMENTS.md` covers the cart friction experiments (direction-
   and position-dependent) and the swing protocol (manuscript Table II + review notes).
   The protocol itself is in `protocols/default_protocol.yaml`.
2. **Acquisition.** In `crane_gui.py`:
   - Rail calibration. There are no limit switches and no absolute encoder. The cart creeps to the
     −x end stop until it stalls, which defines s = 0, then to the +x stop, which gives L. L is saved
     in `data/rig_calibration.json` and used as the default next time (*Home left end only*).
   - Pendulum zero.
   - The campaign. The GUI moves the cart to each start position and tells the operator what to do:
     stop the pole, set it to the angle shown live, release it. It detects the release and suggests
     the release instant, which the operator can correct by dragging a line. It detects the end of
     the experiment, saves the record and loads the next experiment. *Finish experiment now* ends a
     record by hand.
3. **Analysis.** `analyze.py lab` (or the *Analysis* tab) runs the friction maps, the identification
   with every comparison model of the manuscript plus the conventional parametric friction model
   asked for in the review notes and a neural-network damping law in the slot of the TS interpolant, the selection rule, the figures and the LaTeX tables.
   **Outputs go next to the data, a new folder for every run:** `<data folder>/results/<name>_<YYYYMMDD_HHMMSS>`
   (the time of the run), where the data folder is the `--runs` folder (one session, e.g.
   `data/runs/20261129_175518_pokeys/results/lab_20261203_153012`) or the common parent of several `--runs` folders
   (`data/runs/results/lab_...`); `--out` overrides, `--reuse` rebuilds the newest earlier run. Every run folder
   has `run_settings.json`: the command, all options, the derivative filters, the recordings, the code version and
   the outcome. Several folders give one
analysis of all their recordings; `--group per-folder` runs a separate analysis for each folder, into its own
`results/`. `<name>` is `lab`
   for rig recordings (backend `pokeys`), `lab_sim` for simulated ones and `lab_mixed` for a mix, so a
   rehearsal never overwrites lab results; `friction` and `joint` for those commands. Only the
   synthetic benchmark (no recordings) writes to the top-level `results/synthetic_<time>`. So every session folder
   holds its recordings plus a `results/` subfolder with everything derived from them (`lab`, `joint`,
   `friction`, and `fix` for a `<session>_fix` copy). The run writes
   `paper/experimental_section.tex` as a new manuscript section and `report/` with the model report
   and a copy of the pendulum document (`report/pendulum_identification.tex`, reading its numbers from
   that folder). With `--pdf` it compiles all of them, plus the manuscript with the section appended.
4. **Inspection.** The *Results* tab of `crane_gui.py` (loaded automatically when an analysis
   finishes) or `results_gui.py` shows the saved results interactively. Tick models in the table to
   compare their predictions on any record, their damping laws, memberships and per-record errors.
   Right-click a plot to export it, or to open it (or all plots of its panel) in a new maximised window to zoom in over the whole display (every plot of every tab).
   Every analysis saves each model as `models/<name>.json` in its run folder (law, parameters, physical constants,
   preparation of the records), so a model can be loaded again on its own. With `--l-finetune selected` (or
   `all`) the identification also refits the pendulum length together with the damping law of those models
   and adds them as `<name>_lfit` with their fitted length. With `--inertia selected` (or `all`) the cable
   length L and load mass m of every record are inputs and the inertia comes from `J = k·m·L² + n` (k, n fitted
   with the damping law), so each record gets its own length `l_eq = J/(m·L)`; the models are added as
   `<name>_J`, and the Transfer tab computes a new session's length from its L and m.
4b. **Transfer to other data.** The *Transfer* tab of `igor_gui.py` runs saved models on other sessions with
   changed physical constants (pendulum length as identified, one value, from the cable length, from the
   session's free decays or as set in the Data tab; load mass, given or per session; how the damping law and
   the cart friction follow them) and compares them with the measurements, adjusted and as identified (`docs/USER_MANUAL.md`, section 6). *Save comparison* writes
   `<data folder>/results/transfer_<time>/`.
5. **Joint cart + swing model (optional).** `analyze.py joint` identifies the cart equation (mass,
   friction with direction and rail-ripple terms, pendulum reaction) together with the swing
   equation from the commanded voltage. The servo is replayed exactly, so every record is simulated in
   closed loop from its measured initial state and compared on position, angle and voltage. The
   friction and damping laws come in four matched families: Coulomb+viscous/constant, Stribeck/
   parametric, PI-TS with K rules and neural nets with H units. Each run first checks the angle sign
   of every session (`--theta-sign auto` negates a session recorded with the wrong `theta_sign`).
   Output goes to a new `<data folder>/results/joint_<time>/`: `joint_results.json`, `joint_predictions.npz`,
   `figures/`, `SUMMARY.md` and `report/` with a copy of the system document
   (`report/system_identification.tex`, compiled with `--pdf`).
6. **Method documents.** Two LaTeX documents describe the identification and you edit them freely:
   `docs/pendulum_identification.tex` (the swing-damping models, `analyze.py lab`) and
   `docs/system_identification.tex` (the complete crane model, `analyze.py joint`). What they share,
   the rig and data, the length calibration, the swing equation and damping laws, the output-error
   principle, the optimiser, the selection rule and the preamble, is in `docs/shared/*.tex`, which
   both `\input`, so it is written once. Numbers and tables come from the run's `report/` folder
   (`\resultsdir` at the top of each document); the copies in `report/` read the run they sit in.

## Layout

| Path | Content |
|---|---|
| `crane_ident/model.py` | Swing equation, damping laws (constant, parametric, PI-TS with triangular or Gaussian memberships — Gaussian widths from the input range or fitted, `--membership` —, rule consequents linear (first-order TS, default) or constant, `--consequent`, neural network, oracle), batched RK4 output-error simulation, Levenberg-Marquardt fit (exact or finite-difference Jacobian, clipped steps, stopping rule of the PI-TS fits `--ts-stop` objective / step / gradient / iterations with `--ts-stop-tol`, `--ts-stop-patience`, `--ts-max-iter`), explicit 4K-rule blend |
| `crane_ident/autodiff.py` | Forward-mode automatic differentiation (NumPy dual numbers): exact Jacobian of the RK4 output-error residuals with respect to any damping law's parameters (`--jacobian ad`, the default) |
| `crane_ident/backprop.py` | Backpropagation through the RK4 simulation (discrete adjoint + reverse-mode tape for the damping laws) and the Adam trainer of the networks: shuffled mini-batches of windows, cosine learning-rate decay, the epoch of the lowest validation loss kept (`--nn-optimizer adam`, `--nn-epochs`, `--nn-batch`, `--nn-lr`, `--nn-patience`) |
| `crane_ident/identify.py` | All candidate models, three-start knot learning, neural-network damping (`--nn 2-layer` by default: two hidden tanh layers of H = 2, 3, 5 units; `1-layer`; or `none`; three random starts), selection rule for K and H, metrics with 95 % CIs |
| `crane_ident/synthetic.py` | The manuscript benchmark (Tables I-II) |
| `crane_ident/hw.py` | CHAT_SAC backends; simulator with end stops, unknown encoder offset, spatial friction, emulated operator |
| `crane_ident/rig.py` | Real-time controller: stick-slip-robust homing, servo moves and trajectories, breakaway ramps, voltage steps, safety; runs in its own process |
| `crane_ident/safety.py` | Speed-dependent edge barrier (braking distance + clearance) |
| `crane_ident/experiments.py`, `detection.py` | Protocol, program builders, operator-guidance state machine, release/end detection, saving |
| `crane_ident/trajectories.py` | Rail-feasible multisine/pulse references, moves; open-loop resonant pump planning (swing from rest to an approximate angle, as an experiment or as the `startup` of any swing experiment) |
| `crane_ident/pump.py` | Closed-loop energy pump: swings the pendulum from rest to a target angle, as an experiment or as the `startup` of any swing experiment |
| `crane_ident/dataset.py` | Recordings → identification records (measured acceleration, release cut; records that start in motion after a fix; angle sign checked per session and negated when recorded with the wrong rig `theta_sign`, `--theta-sign auto|keep`) |
| `fix_dataset.py`, `crane_ident/fix.py` | Cleaned session copies `<session>_fix`: angle zero per experiment (starting angle, checked against the swing's own zero; software encoder misses pulses), missing or not-near-0 starting angle: previous experiment's offset; start of hand-released experiments (and of those) moved to the first zero crossing; `results/fix/` with table and figures |
| `crane_ident/friction.py` | Friction maps and suggested servo feed-forward |
| `crane_ident/joint.py` | Joint cart + swing identification: exact servo replica (closed-loop simulation), friction laws (Coulomb+viscous, Stribeck, PI-TS, neural) with rail ripple, pendulum reaction, per-session angle offsets, equation-error starts and actuator delay, joint output-error fit, selection, figures |
| `crane_ident/plots.py`, `report.py` | Figures, LaTeX tables, the manuscript section |
| `docs/pendulum_identification.tex`, `docs/system_identification.tex`, `docs/shared/*.tex`, `crane_ident/method_report.py` | The identification methods: pendulum (swing damping) and complete system (cart + swing), documents you edit (never written by the code), with their common sections in `docs/shared/`. Their numbers and tables come from `<data folder>/results/<name>/report/`: `method_values.tex` and `method_tab_*.tex` (`analyze.py lab`), `system_values.tex` and `system_tab_*.tex` (`analyze.py joint`), rewritten by every run. Every run also copies its document and `shared/` into that `report/` folder with `\resultsdir` pointing there (a file edited there is kept). The masters in `docs/` read `data/runs/results/lab/report` and `data/runs/results/joint/report`; compile in `docs/`: `latexmk -pdf pendulum_identification.tex` |
| `crane_ident/model_report.py` | `<data folder>/results/<name>_<time>/report/model_report.tex`: identification and evaluation of every model (structure, parameters, fit, RMSE per split and record, plots) and plots of every recorded experiment; compiled with `--pdf`, skipped with `--no-report` |
| `igor_gui.py`, `crane_ident/hub.py` | Main window: sessions, every analysis as a form (built from the scripts' own parsers), both results viewers, documents (compile/open), operator GUI, rehearsal, deployment, tests, manuals |
| `crane_ident/script_form.py` | Form fields from an `argparse` parser, process panel with live log and output folder |
| `crane_ident/filters.py`, `crane_ident/filter_tab.py` | Derivative filters of the measured signals (Savitzky-Golay, zero-phase Butterworth, robust local polynomial (IRLS), smoothing spline, Whittaker-Henderson, Kalman/RTS smoother, or none: raw samples with central differences) and the Filter tab that tunes them on any experiment and saves the analyses' filter (`settings/filter_settings.json`, `--filter-file`) |
| `crane_ident/data_viewer.py` | Data tab, experiment browser: every recording of a session with the signals the identification derives (angle and its Savitzky-Golay derivatives, cart position, speed and acceleration, voltage), release, start used and analysis window |
| `crane_ident/fix_viewer.py` | Fix tab: the fix report of every `<session>_fix` (offsets, checks, drift, time cut) and each record before/after the fix |
| `crane_ident/joint_viewer.py` | Results x + φ tab: closed-loop simulation vs. measurement (θ, s, u), friction and damping laws, J per model, per-record errors |
| `crane_ident/results_viewer.py` | Results tab / `results_gui.py`: model table, predicted vs. measured angle, damping laws, memberships, RMSE vs. K, per-record RMSE |
| `crane_ident/model_store.py` | Model files: every model of a run as `<run>/models/<name>.json` (written by `analyze.py lab/synthetic/joint`), loading them (or the models of older runs from their results), rebuilding the law / joint model |
| `crane_ident/transfer.py`, `crane_ident/transfer_viewer.py` | Transfer: saved models on other sessions with changed length, load mass, damping and friction rules (per record), simulated adjusted and as identified, errors per record/split/session, saved comparison; the Transfer tab |
| `crane_ident/settings_form.py`, `settings_help.py` | Settings tab (one field per setting, tooltips) |
| `settings/rig_settings.json` | Servo gains, limits, homing, simulator settings (edited in the GUI; applied live) |

## Verification so far

* `analyze.py synthetic` reproduces the manuscript benchmark. Validation selects K = 5.
  Noise-free test RMSE of the fitted local model is 1.12399° (manuscript 1.12399°). The learned
  K = 5 model gives 0.1142° measured / 0.0116° noise-free (manuscript 0.1146° / 0.0109°), with a
  law RMSE of 0.0084 s⁻¹ (manuscript 0.0083). The remaining differences come from the noise
  realisation.
* The full protocol (51 runs) runs end to end on the simulated rig (`rehearse.py`) and through
  the GUI with the rig in its own real-time process.
* **Not yet tested on the hardware.** Before the first campaign, check the output stage
  (`output.mode` in the CHAT_SAC config is still `none`), signs, servo gains and the homing
  voltage cap, following `CHAT_SAC/docs/HARDWARE_CONTROL.md` (bring-up checklist).
