# User manual: analysing the crane recordings

This manual is for whoever analyses the recordings from the PS600 rig. It explains which
identification to run and how to run it. To record the experiments, see `EXPERIMENTS.md`. For the
mathematics, see the two method documents, `pendulum_identification.tex` and `system_identification.tex`.

## 0. The main window: `igor_gui.py`

```powershell
& "D:\Projects\RL\SAC\Scripts\python.exe" igor_gui.py
```

Everything in this manual can be done from one window. It runs the same commands as the
terminal, in separate processes, and shows each command line, so you can copy it.

| Tab | What it does |
|---|---|
| Start | the steps in order, one button each |
| Data | the recording sessions: backend, cable length, pendulum length and load set by hand, experiments per split, analyses already made. **Select the sessions to analyse.** With none selected, the analyses use all of `data/runs`. *Set session parameters…* writes physical parameters into every recording of the selected sessions (and, if ticked, of their `_fix` copies): cable length, equivalent pendulum length `l`, load mass and a load description. Only the ticked parameters change (editing a value ticks it), and only the metadata changes. The sensor's measured cable length is kept (`cable.measured`); setting the cable length to its lowest value (*measured*) restores it, and the lowest value or an empty text clears the other parameters. The values are stored in each recording's JSON (`cable`, `parameters`) with the time and the note. The identification still calibrates `l` from the free decays unless `--no-l-detect` is given, which starts from the set length (and can fine-tune it with `--l-finetune`); the set values go into the model files and the Transfer tab. *Fix selected sessions…* writes the cleaned copies `<session>_fix` of the selected sessions (section 1b; it runs in Tools → Fix recordings, with its log, asks before replacing an existing copy, and selects the new copies when it is done). |
| Identify | swing only (φ), cart + swing (x + φ), friction maps, synthetic benchmark. Every command-line option is a field, with its help underneath. *Run*, *Stop*, the log, *Open output folder*, *Show results*, *Open report PDF*. |
| Results φ | the swing results viewer, the same as `results_gui.py` |
| Results x + φ | the joint results viewer: closed-loop simulation against the measurement (θ, s, u) for each record, the friction and damping laws, J per model, errors per record, the summary and the angle-sign check |
| Transfer | a saved model with changed physical constants (pendulum length, load mass) simulated on other sessions and compared with them (section 6) |
| Documents | the method documents and the reports of every run: *Compile* (latexmk), *Open PDF*, *Edit .tex* |
| Tools | the operator GUI for the rig (opens in its own window), rehearsal on the simulator, deployment to the lab PC, the tests |
| Help | this manual, the README, the experiment guide, the manuscript |

The operator GUI (`crane_gui.py`) stays a separate window because it drives the rig in real
time. Its *Settings* and *Apply friction feed-forward* are there.

## 1. Which identification? Swing only (φ) or cart + swing (x + φ)

There are two identifications. They answer different questions.

| | **Swing only (φ)**: `analyze.py lab` | **Cart + swing (x + φ)**: `analyze.py joint` |
|---|---|---|
| Question it answers | What is the swing damping law d(ω)? | How does the whole crane respond to the voltage it is commanded? |
| Model input | measured trolley acceleration a(t), from the encoder | the voltage, recomputed by a replica of the rig's servo (closed loop) |
| Equations identified | swing equation only | cart equation (mass, friction, rail ripple, pendulum reaction) **and** swing equation, solved together |
| Compared with the measurement | angle φ | cart position x, angle φ and voltage u |
| Model families | constant, parametric, PI-TS with K rules, neural with H units, plus the conventional parametric baseline of the review notes | same four families, each pairing a friction law with a damping law of the same kind |
| Recordings used | swing experiments (id/val/test); friction experiments give the friction maps | swing experiments **and** friction experiments, cut into windows |
| Run from | GUI (*Analysis* tab) or command line | command line only |
| Time for a full campaign | shorter | about 20–30 min (61 records, defaults) |
| Writes | manuscript section, model report, pendulum document | system document, figures, `SUMMARY.md` |
| Viewable in `results_gui.py` | yes | no; see `figures/` and `report/` |

### Choose swing only (φ) when

- **you are producing the manuscript's experimental section.** The manuscript's model is the
  swing equation driven by the measured acceleration, which is what `lab` identifies.
  It also writes `paper/experimental_section.tex`.
- you want to compare the damping models (PI-TS against the baselines) and check the K/H
  selection rule.
- the recordings are only swing experiments, or the servo settings were not logged.

### Choose cart + swing (x + φ) when

- **you need a simulator of the complete crane** that starts from the voltage: controller design,
  RL training (`CHAT_SAC`) or sim-to-real checks. The swing-only model cannot move the cart by
  itself, because it needs a(t) as an input.
- you need the cart friction law (Coulomb, viscous, Stribeck, direction and position dependence)
  as part of a model, not only as the friction maps.
- you want to answer the review notes' concern that servo errors are absorbed into the
  identified damping. The joint model explains the cart motion separately, so a damping law that
  agrees in both identifications is not an artefact of the measured acceleration.
- the measured acceleration is too noisy, for example from stick-slip spikes at speed
  reversals. The joint fit compares positions, never a numerically differentiated acceleration.

### Run both when

you can, on the same data. Use the φ-only result for the paper and the x + φ result as the
physical cross-check and as the simulator. If both select similar damping laws, that strengthens
the paper's claim.

### Requirements of the joint identification

- Recordings made by `crane_gui.py`. Every recording logs what the servo replica needs: the
  voltage, the references, the segment and tick numbers, the velocity estimate and the servo
  settings. Recordings without those columns are skipped, with a `skip ...` line in the log.
- Friction experiments are recommended. Without them the friction law is fitted only from the
  cart moves inside the swing experiments.
- At least a few small free decays, under 6°, for the length calibration (the free part of a
  pumped free decay, `PUMP_*`, counts from where its swing is below 6°). Otherwise give the
  length with `--l`, or set it for the sessions in the Data tab (*Set session parameters…*); without
  small free decays (or with `--no-l-detect`) the analysis uses the set length, else the cable length.

## 1b. Clean the recordings first: `fix_dataset.py`

The pendulum encoder is read in software and sometimes misses pulses. The hanging pendulum then
reads a few tenths of a degree instead of 0, and the error changes between experiments. In some
experiments released by hand, the hand still holds or pushes the pendulum after the detected release.
`fix_dataset.py` (GUI: *Tools → Fix recordings*) writes a cleaned copy of each rig session next to it,
named `<session>_fix`. The original recordings are not changed.

1. **Zero.** Every experiment is shifted so that its starting angle reads 0:
   - experiments that start hanging still (multisines from rest, friction runs): the still
     samples at the start;
   - experiments released by hand: the rest angle measured just before the pendulum was lifted.

   The starting angle is checked against the zero of the swing itself. That is the centre of the
   free oscillation for free decays, or the offset of the fitted swing equation where the cart moves.
   - **Starting angle missing, or more than 2° from 0.** The pendulum wasn't hanging still when the
     angle was taken; for example, the rest angle was measured while the pendulum was held. The
     offset of the previous experiment (in recording order) is used. The record also starts at its
     first zero crossing (step 2).
   - **Starting angle near 0, but more than `--tol` from the swing's zero** (0.05°, twice that
     against the swing equation). Pulses were lost while the pendulum was lifted, so the swing's own
     zero is used.
   - **First experiment of a session without a usable starting angle.** The swing's own zero is
     used.
2. **Start at the first zero crossing.** In experiments released by hand, the start moves to the
   first zero crossing, so the first pass from the release angle to 0 is removed (hand influence).
   The same applies to swing records whose starting angle is missing or not near 0. The
   identification then starts from the measured angle and rate at that point.

`<session>_fix/results/fix/FIX_REPORT.md` lists every experiment: the offset and where it came
from, the checks, the time removed, and any drift of the zero within a record (pulses lost during
the record, which is not corrected). Two figures show the result:
- `fix_starts.png`: the start of every hand-released experiment, with the removed part shaded;
- `fix_offsets.png`: the offsets with their checks.

In the main window the *Fixes* tab shows the report. It has one row per experiment, and highlights
rows where the starting angle was not used or the zero drifted. Clicking a row plots the angle
before and after the fix, with the removed start shown.

Then select the fixed sessions (Data tab: *Select fixed sessions*) and analyse them as usual.
Several fixed sessions analysed together write to `data/runs/results/lab_fix` and `joint_fix`,
so the results of the original recordings are kept. Those results are **not** inside the
`<session>_fix` folders. The Data tab lists them in the *Analyses* column as
`lab_fix (runs/results)`. *Browse…* in the Results tab also finds them when you pick a session
folder.

```powershell
& $py fix_dataset.py                                   # every rig session in data\runs
& $py fix_dataset.py --runs data\runs\<session> --overwrite
& $py analyze.py lab --runs data\runs\20261129_175518_pokeys_fix data\runs\20261201_081707_pokeys_fix --pdf
```

## 1c. Choose the derivative filter: Filter tab

Both identifications need derivatives of measured signals:
- the cart acceleration, which is the input of the swing models;
- the angular speed, which sets the speed range Ω of the damping laws;
- the angle and rate at the start of records that begin in motion;
- every derivative in the equation-error starts of the cart + swing model.

They come from two filters, both applied to the whole recording on the 10 ms grid. One filter is for the **angle φ** (the angular speed and acceleration). The other is for the **cart position x** (the cart speed and acceleration). Each can be any of six types; all are zero-phase, so there is no delay:

| Filter | Parameters | Character |
|---|---|---|
| Savitzky–Golay (default) | window, polynomial order | local least-squares polynomial; the derivatives are those of the polynomial |
| Butterworth, zero phase | cutoff [Hz], order | low-pass filter run forward and backward, then central differences |
| Robust local polynomial (IRLS) | window, order, iterations, bisquare constant | like Savitzky–Golay with a tricube kernel, iteratively reweighted so that outliers (encoder glitches) are ignored |
| Smoothing spline | cutoff [Hz] | curvature-penalised cubic spline; the derivatives are those of the spline |
| Whittaker–Henderson (Tikhonov) | cutoff [Hz], penalty order | least squares with a penalty on the higher differences |
| Kalman / RTS smoother | bandwidth [Hz] | constant-acceleration state model driven by white jerk; the signal and both derivatives are its states |

The four frequency-based filters are set so that their cutoffs are comparable. For the robust local polynomial, keep the window short compared with the swing period (about 1.4 s, 140 samples); otherwise its polynomial cannot follow the swing. In the Filter tab:
- **Angle φ** and **Cart position x** each have their own type and parameters. *Same filter for x as for φ* copies one to the other.
- **Update plots** recomputes for the chosen experiment, or tick *update automatically*. The filtering runs in the background, with a progress bar.
- The plots compare the raw samples (finite differences), the filters being tuned, and the filters the analyses use now.
- The bottom plot shows the angle residual θ − θ̂. A good angle filter leaves white noise there of about one encoder step (0.006° RMS); one that is too strong leaves the swing itself in it.
- *Save for the analyses* writes both filters to `settings/filter_settings.json`.
- **Settings as text** shows both filters as one line, e.g. `phi=loess(window=31,order=3,iterations=3,c=4.685) x=kalman(cutoff_hz=3)`. A single filter without `phi=`/`x=` applies to both. Use it in three ways:
  - *Copy* it, or *Use in Identify* to put it into the *filter* field of both Identify forms. A run with that field uses these filters instead of the saved ones, without saving them.
  - On the command line: `--filter "..."`.
  - *Apply text* loads a line, e.g. one copied earlier, back into the editors.

From then on, `analyze.py lab` and `joint` use the saved filters, or a file given with `--filter-file`. Every run records them in its results, and the documents name them. The Data tab's filtered signals use them too. Without the file, both are Savitzky–Golay with window 21 and order 3, as before. A file saved before the split (one filter) applies to both signals.

## 2. Swing only: `analyze.py lab`

**GUI:** open the *3 Analysis* tab and pick the session folders with *Folders…* (several are
allowed). Choose the backend (`pokeys` for the rig), then press *Identification + figures +
paper section (PDF)*. *Quick identification* runs with reduced iteration limits, which is enough
to check that the data load. When the analysis finishes, the results open in the *Results* tab.

**Command line** (in `igor_ident`, with the SAC venv):

```powershell
$py = "D:\Projects\RL\SAC\Scripts\python.exe"
& $py analyze.py lab --runs data\runs\20261129_175518_pokeys --backend pokeys --pdf
& $py analyze.py lab --runs data\runs\20261129_175518_pokeys data\runs\20261201_081707_pokeys --backend pokeys --pdf
& $py analyze.py lab --runs data\runs\<session> --backend pokeys --reuse --pdf   # figures/text only, no refit
```

| Option | Meaning |
|---|---|
| `--runs` | session folders, or individual recording files |
| `--backend pokeys` / `sim` | use only rig recordings, or only simulated ones |
| `--K 2 3 5 7 9` | PI-TS rule counts to try |
| `--H 2 3 5` | neural damping law: units per hidden layer to try (H is chosen like K) |
| `--nn 2-layer` | which neural damping law is fitted: `2-layer` (default; two hidden tanh layers, H² + 4H + 1 parameters: 13, 22, 46), `1-layer` (3H + 1: 7, 10, 16, as in runs before 3 Dec 2026) or `none` (no neural model: faster; the documents leave the network out). Two layers make the H = 5 fits about 3–4 times slower. *nn* in the form |
| `--l` | equivalent pendulum length [m]; the default comes from the small free decays |
| `--no-l-detect` | do not detect the starting length from the small free decays: use `--l`, else the pendulum length set for the sessions in the Data tab (*Set session parameters…*), else their cable length (pivot to load; a load with size has a longer equivalent length, so prefer setting `l`). The same fallback is used when detection is on but no small free decay is found. The source is logged and saved (`calibration.l_source`). Combine with `--l-finetune` to start from the set length and fit it. Also for `joint`. *no l detect* in the form |
| `--l-finetune none` | after the identification, fit the pendulum length together with the damping law: `selected` (the selected PI-TS and network) or `all` (every fitted model). Each model is refitted from its fitted law and the calibrated `l`, with `l` as one more parameter, and saved as a new model `<name>_lfit` with its own length (dotted in the Results tab, `+ l fit (<l> m)` in its label). The log, `results.json` (`l_finetune`) and the model report give the fitted length, its change and the validation error before and after. The selection of K and H is not changed. Use it when the free decays give a doubtful length (few or large decays, a length far from the cable). A length at the bound (logged) means the calibration is off by more than `--l-span`: check the data, or raise it. *l finetune* in the form |
| `--l-span 0.5` / `--l-iter 60` | length fine-tune: `l` stays between `l/(1+span)` and `l·(1+span)`; Gauss-Newton iterations per model |
| `--inertia none` | after the identification, make the cable length `L` and the load mass `m` of every record inputs of the model (the session parameters of the Data tab; the cable length is the hoist sensor's unless set by hand) and compute the inertia from them: the swing equation is divided by `J = k·m·L² + n`, so each record has its own equivalent length `l_eq = J/(m·L)` (gravity `m·g·L/J`, coupling `m·a·L/J`). `k` (1 for a point mass on a massless cable) and `n` [kg·m²] (hook, sensor, cable: inertia that does not grow with the load) are fitted together with the damping law, from `k = l/L` and `n = 0`. `selected` = the parametric law and the selected PI-TS and network, `all` = every fitted model; each gives a new model `<name>_J` (dash-dotted in the Results tab, `+ J(L, m) (k = …, n = …)` in its label), whose model file keeps `k`, `n` and the default mass. The log, `results.json` (`inertia`) and the model report give `k`, `n` and `l_eq` for every measured (L, m). **Needs at least two different (L, m) in the id records** to separate `k` from `n`; with one, `n = 0` and only `k` is fitted (the same as the length fine-tune). Records without a cable length keep the calibrated `l`; records without a mass use the median of the others, or 1 kg when no record has one (then `n` is per kg of load). The damping law is not divided by `J`: it stays an angular deceleration [rad/s²], the same at every length and mass. In the Transfer tab, *as identified* gives each target record the length of its own L and m. Lab only. *inertia* in the form |
| `--inertia-span 0.5` / `--inertia-iter 60` | inertia function: `k` stays between `k₀/(1+span)` and `k₀·(1+span)` (`k₀ = l/L`), `n` within ±`k₀·m·L²` of the median record; Gauss-Newton iterations per model |
| `--omega` | upper end Ω of the damping law's speed axis [rad/s]; the default is 1.1 × the peak swing speed |
| `--max-seconds 60` | use at most this many seconds after the release |
| `--filter` / `--filter-file` | derivative filters as text (copied from the Filter tab) / from a file; the default is the filters saved in the Filter tab (section 1c) |
| `--quick` | reduced iteration limits, for smoke tests only |
| `--reuse` | rebuild the figures and text from the saved results, without refitting |
| `--pdf` / `--no-report` | compile the LaTeX outputs / skip the report |
| `--out` | output folder instead of the default |

## 3. Cart + swing: `analyze.py joint`

```powershell
& $py analyze.py joint --runs data\runs\20261129_175518_pokeys --backend pokeys --pdf
& $py analyze.py joint --runs data\runs --backend pokeys --pdf                 # all sessions together
& $py analyze.py joint --runs data\runs\<session> --quick --K 2 --H 2          # check the data load (minutes)
```

Start with a `--quick` run. It shows within minutes whether the recordings load, what the
angle-sign check says and how many records go into each split. Then run the full fit.

| Option | Default | Meaning |
|---|---|---|
| `--runs`, `--backend`, `--out`, `--l`, `--no-l-detect` | | as for `lab` |
| `--K` | `2 3 5` | PI-TS rules, the same K in the friction and damping laws |
| `--nn` | `1-layer` | neural friction and damping laws (one hidden layer), or `none` to leave the neural family out |
| `--H` | `2 3 5` | hidden units of the neural laws, the same H in both |
| `--max-seconds` | `30` | swing records: seconds after the release |
| `--filter` / `--filter-file` | Filter tab | derivative filters, as for `lab` (section 1c) |
| `--window` | `20` | friction experiments are cut into windows of this length [s]; one window in three validates |
| `--every` | `5` | compare the outputs every n-th sample. Smaller is slower and slightly more accurate |
| `--harmonics` | `1` | rail-ripple harmonics in the friction (period 10.4 cm); `0` means no position dependence |
| `--delay` | from the data | actuator delay in samples (10 ms); the default is chosen by the equation-error scan |
| `--theta-sign` | `auto` | `auto` negates a session recorded with the wrong `theta_sign`; `keep` never changes it |
| `--include-breakaway` | off | also fit the FR_BREAK voltage ramps. A static friction law cannot follow stiction, so leave it off |
| `--max-iter` | `60` | iteration limit of the output-error fits |
| `--quick` | | reduced iterations, for smoke tests only |
| `--pdf` / `--no-report` | | compile `report/system_identification.tex` / skip the report |

### What to check in the log and in `SUMMARY.md`

- **Angle-sign check.** For every session, the log prints a line like
  `session ...: angle-sign check k*l = -1.0 (expected about -1)`. A positive value means the angle
  was recorded with the wrong sign. `auto` negates such a session and says so. If many sessions
  are flagged, fix `theta_sign` in `settings/rig_settings.json` on the rig PC.
- **Selected models.** `SUMMARY.md` lists every model with its objective J on the identification,
  validation and test records, its test errors in angle [°], position [mm] and voltage [V], and
  the identified mass and friction smoothing speed. The last line names the selected PI-TS and
  neural models.
- **Iteration limit.** `(!)` after a model name in `SUMMARY.md`, or an asterisk at its iteration
  count in the report's model table, means the fit stopped at `--max-iter`. Rerun with a larger
  `--max-iter` if that model matters.
- **A validation objective far above the others** (for example 200 000 where the others are about
  1 000) means that the model diverges on at least one validation record. Look at that record's
  figure in `figures/` before using the model.

## 4. Where the results go

Every run writes a **new folder** next to the data, named with the time of the run:
`<data folder>/results/<name>_<YYYYMMDD_HHMMSS>`, e.g. `results/lab_fix_20261203_153012`. Earlier runs are never
overwritten.

| Command | `<name>` | Main files |
|---|---|---|
| `lab` on rig recordings | `lab` (`lab_sim` for simulated, `lab_mixed` for a mix) | `paper/experimental_section.tex`, `report/model_report.tex`, `report/pendulum_identification.tex`, results JSON |
| `joint` | `joint` | `joint_results.json`, `joint_predictions.npz`, `figures/fig_joint_*.pdf`, `SUMMARY.md`, `report/system_identification.tex` |
| `friction` | `friction` | friction maps, `friction_results.json` (used by *Apply friction feed-forward*) |

The data folder is the `--runs` folder for one session
(`data/runs/20261129_175518_pokeys/results/joint_<time>`), or the common parent folder when several
are given (`data/runs/results/joint_<time>`). `--out` writes to a folder of your choice instead.
`--reuse` (swing only) rebuilds the figures and documents of the newest earlier run without
refitting.

Every run folder also has **`run_settings.json`**:
- the exact command (`python analyze.py ...`) and every option;
- the derivative filters, as settings and as the text of the Filter tab;
- the recordings used, the identification configuration and the data preparation;
- the git commit of the code and whether it had uncommitted changes, plus the Python, numpy and scipy versions;
- the start and end time, the duration and the outcome (`ok`, or `failed` with the reason).

It is written when the run starts, so a run that stops early still leaves a record.

Every `lab`, `synthetic` and `joint` run also saves **each of its models as a file**,
`models/<name>.json` (e.g. `models/tsnf_learned_K7.json`). One file holds everything needed to
simulate that model again without the run folder: the damping (and friction) law and its fitted
parameters, the pendulum length `l`, cable length and load mass (session parameters) of the
identification, the moving mass and
pendulum reaction of a joint model, how the records were prepared (filters, record length), the
sessions used and the model's errors. The Transfer tab loads these files; runs made before the
model files are read from their `results.json` / `joint_results.json` instead, and *Save ticked
models…* writes their model files.

**Several data folders: together or one at a time.** The option `--group` (*group* in the form)
decides what happens when several folders are given:

| `--group` | What runs | Where the results go |
|---|---|---|
| `together` (default) | One analysis. Every candidate model is fitted to the recordings of all the folders together, and K and H are chosen on all the validation records together. | The common parent: `data/runs/results/<name>_<time>` (`<name>_fix_<time>` for fixed sessions). |
| `per-folder` | One full analysis for each folder that holds recordings. This includes folders found below a `--runs` folder such as `data/runs`, and `--backend` decides which of them are used. | Each folder's own `<folder>/results/<name>_<time>`, all with the same time. With `--out`, `<out>/<folder name>`. |

`per-folder` shows whether one model fits every session, for example whether the damping changed
between two days. `together` gives more identification data for the paper's model. The
`per-folder` runs one after the other; if one fails, the others still run, and a summary at the
end lists them.

```powershell
& $py analyze.py lab --runs data\runs\20261129_175518_pokeys_fix data\runs\20261201_081707_pokeys_fix --group per-folder --pdf
& $py analyze.py lab --runs data\runs --backend pokeys --group per-folder    # every rig session separately
```

The `report/` folder has a copy of the method document that reads the numbers of that run.
Compile it there (`latexmk -pdf system_identification.tex`), or use `--pdf`. A file you edit
inside `report/` is kept if you rebuild that run with `--reuse`. The masters in `docs/` read the folder set
by `\resultsdir` at their top. Point it at a run's `report/` folder to see that run's numbers; without results they
compile with "?" and a note.

## 5. Recommended sequence after a rig session

1. `analyze.py friction` (or the *Friction analysis* button). Check the friction maps and, if
   they changed, apply the feed-forward before the next session.
2. `analyze.py lab --quick` on the new session, to check that the recordings load and the
   release cuts are sensible.
3. `analyze.py lab --pdf` on all rig sessions, for the paper.
4. `analyze.py joint --quick --K 2 --H 2` on the new session, to check the angle sign and the
   record counts.
5. `analyze.py joint --pdf` on all rig sessions, for the complete model and the cross-check of the
   damping law.

## 6. Test a model on other data: Transfer tab

The Transfer tab runs a model identified on one set of recordings on **other sessions**, for
example recordings with another cable length or load, with the physical constants changed to
those of the new recordings, and compares the result with the measurements.

1. **Model.** Choose a run folder (newest first) or *Open model file…*, then tick the models to test.
   *Selected* ticks the models chosen by the selection rule plus the parametric baselines. The
   header shows the length `l`, cable length and load mass the models were identified with.
2. **Data.** Tick the sessions to simulate on, or press *Use Data tab selection*. The list shows
   the experiments per split and the cable length, pendulum length and load mass when they were
   recorded or set (Data tab, *Set session parameters…*). Use fixed sessions
   (`<session>_fix`) where you have them: the angle offsets of the identification are not carried
   over to other sessions.
3. **Physical constants** of the target recordings:

   | Setting | Choices |
   |---|---|
   | Length l | *as identified*; *one value* for all records; *from the cable length*: `l = l_id + (c − c_id)`, with `c` the cable length recorded with each record and `c_id` that of the identification (from the model file, or typed in); *from the free decays of each session*: `g/ω_n²` of the session's free decays, the same calibration as the identification. Only decays whose damped-sine fit is good are used; small ones (≤ 6°) are preferred, larger ones (with the amplitude correction) are used when no small decay fits; *set in the Data tab*: the pendulum length of each record's session parameters (as identified where none is set). |
   | Load mass | the load mass `m` of the identification and `m′` of the target recordings (kg). Only `m′/m` is used, and it is 1 when either mass is unknown. With *Unknown: from the session parameters* (default), a mass left empty is taken from the session parameters: `m` from the model file, `m′` per record from its session, so sessions with different loads can be simulated together. |
   | Swing damping | the identified law `ρ_d(|ω|)` is a moment per unit of inertia (1/s), so it changes with the pendulum. *Unchanged*; *torque at the pivot* (bearing friction): `× m l² / (m′ l′²)`; *force at the load* (drag proportional to the load's speed): `× m / m′`; or `× factor`. |
   | Cart friction (x + φ) | *unchanged*, *∝ moving mass* (Coulomb friction ∝ normal force), or `× factor` |

   For x + φ models the moving mass and the pendulum reaction follow the load and the length:
   `κ = m_p l / k_f`, so `m_eq′ = m_eq + (κ/l)(m′/m − 1)` and `r′ = r m_eq (m′/m) / m_eq′`, and
   `κ = r l m_eq` uses each record's length.
4. **Simulate.** Every ticked model runs on every record of the sessions: φ models are driven by
   the measured cart acceleration, x + φ models by the servo in closed loop, each from the
   record's own initial state. With *Also simulate as identified* ticked, every model also runs
   unchanged (dotted lines), so you see what the adjustment does.

The plots on the right work as in the Results tab:

| Tab | Shows |
|---|---|
| Predictions | one record: measured vs. simulated angle (solid: adjusted, dotted: as identified), residual, angular speed, cart position, acceleration, voltage. The record list shows the length used for each record. |
| Per record | the error of every record (angle RMSE or fit, position and voltage RMSE for x + φ), against the record (grouped by session) or against the length `l` used |
| Summary | mean ± std error per split and per session for every model and variant, and the constants used: cable, `l` and how it was set, the damping factor, the free-decay lengths; for x + φ models `m_eq`, `r` and the friction factor |
| Damping laws | `ρ_d(|ω|)` as identified and as adjusted (one curve per damping factor), with `Ω` and the largest `|ω|` of the target records. Records that reach above `Ω` use the law's constant extrapolation, and the status line warns about them. |

*Save comparison* writes `<data folder>/results/transfer_<time>/`: `transfer_results.json` (the
settings, the constants and the errors of every record), `per_record.csv`,
`transfer_predictions.npz` (measured and simulated signals) and a copy of the model files used.
