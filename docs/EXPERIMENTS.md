# Experiments on the laboratory crane (PS600 cart-pole rig)

This document is for whoever runs the rig. It explains which experiments to run, why, and how the
GUI guides each one. Part A covers the cart friction, which depends on the direction of motion and
on the position along the rail. Part B covers the swing-damping experiments that the manuscript
and the review notes (`GANTRY_CRANE.docx`) ask for.

## Why the cart friction matters, and why it does not enter the swing model

The swing model of the manuscript takes the *actual* trolley acceleration `a(t)` as its input.
The cart friction therefore never appears in the identified model. It still matters for two
reasons:

1. **Servo quality.** The cart follows the reference trajectories with a position servo. Its
   feed-forward uses the friction values, so it tracks the multisines with less error and fewer
   stick-slip jerks. Friction that is not compensated shows up as acceleration spikes at speed
   reversals. Those spikes are measured, but they are poorly resolved by a numerical second
   derivative.
2. **Interpretation.** The review notes warn that inner-servo errors can be absorbed into the
   identified damping. Measuring the friction map shows where along the rail and in which
   direction that risk is largest.

All friction values are given in **equivalent command volts**, the voltage the amplifier needs to
overcome the friction. Converting them to newtons needs the actuator gain `k_f` [N/V], which is
identifiable only together with the moving mass. FR_STEP gives the ratio `m_eq = M_total / k_f`.

## Part A: cart friction experiments

Hang the pendulum and keep it at rest; the GUI waits until it is still. The cart moves on its
own. Every experiment runs between the soft limits (`limits.rail_margin` from each end stop).

| ID | What runs | What it gives | Analysis output |
|---|---|---|---|
| **FR_BREAK** Breakaway map | At 9 positions  along the rail and in both directions: settle 1 s under the servo, then 0 V, then an open-loop ramp at 0.4 V/s until the cart moves 0.5 mm (or 4 V is reached). Then coast, brake and continue. | Static (breakaway) friction vs. position and direction | `fig_breakaway_map`, mean/min/max per direction |
| **FR_SWEEP** Constant-velocity sweeps | The servo drives the whole usable rail at 0.04, 0.1, 0.2, 0.3, 0.4 and 0.5 m/s, in both directions (about 2 min). Only the constant-velocity plateaus are used. | Kinetic friction u(s) for every speed and direction. Coulomb + viscous (+ Stribeck) fit per direction. Position profile per direction. | `fig_friction_profile`, `fig_friction_velocity`, suggested servo feed-forward |
| **FR_STEP** Voltage steps | Open-loop steps of ±1.5, ±2.5 and ±3.5 V from rest, started at the far end. The step is cut when the remaining room equals the braking distance, then the cart brakes. | a = (u − c_dir − b_dir v)/m_eq per direction, with c_dir and b_dir taken from FR_SWEEP: the actuator gain/mass ratio. A step holds a single voltage, so fitting the friction from the steps as well is ill-conditioned. | `steps` in `friction_results.json` |
| **FR_REVERSAL** Small reversals | ±2 mm position sines at 0.5 Hz at 3 positions | Pre-sliding hysteresis and reversal friction. These are the conditions at multisine reversals. | `fig_reversal_loops` |

Other experiments you can add to `protocols/default_protocol.yaml` if the maps show strong effects:

* **Repeat FR_BREAK at a finer spacing**, e.g. 25 positions, near a suspicious region such as a
  rail joint, a belt splice or a cable-chain bend.
* **Dwell-time dependence of stiction.** Repeat a breakaway ramp after holding still for 1, 5
  and 20 s.
* **Temperature / warm-up drift.** Run FR_SWEEP at 0.1 m/s at the start and at the end of the
  session.
* **Load dependence.** Run FR_SWEEP with the pendulum swinging (±10°) and compare it with the
  run where the pendulum is at rest. The pendulum reaction modulates the normal force only
  slightly, but the comparison checks this.

Analysis: `python analyze.py friction --runs data/runs/<session>`, or the *Analysis* tab of the
GUI. *Apply friction feed-forward* copies the fitted Coulomb/viscous values per direction, the
mass ratio and the position profile into `settings/rig_settings.json` (section `servo`).

## First rig session (29 Nov 2026) and what it changed

Session `data/runs/20261129_175518_pokeys` ran the four friction experiments and 12 of the swing
runs, one repetition each.

* **The friction was twice what the feed-forward assumed.** FR_SWEEP gives Coulomb levels of
  1.32 V (+) and 1.75 V (−) and viscous slopes of 1.80 and 1.83 V·s/m. The feed-forward still had
  0.85/0.70 V. FR_BREAK gives breakaway voltages of 1.31 ± 0.10 V (+) and 1.59 ± 0.13 V (−).
  The servo voltages in the multisine runs confirm it: regressing them on the measured motion
  gives 1.24/1.70 V.
* **Stick-slip at every reversal.** At each multisine velocity reversal the integrator had to make
  up the missing ~1.5 V swing. The cart stuck, fell 7–9 mm behind and then lurched (±0.4 m/s²
  against a reference of about 0.2 m/s² rms). These lurches are most of the "noise" in the
  measured acceleration. They are real motion: encoder quantization contributes only about
  0.002 m/s².
* **A ripple that repeats every ~10 cm of travel.** While sliding there is a 0.05–0.07 m/s² rms
  ripple whose frequency is proportional to speed (1.6 Hz at 0.16 m/s, 3.9 Hz at 0.39 m/s). It is
  a drive-train effect (pulley, belt or motor) of about 0.2 mm in position, not the encoder (18 cm
  per revolution). Check the pulley run-out and belt tension; the servo can only partly cancel it.
* **Do not smooth it away.** The pendulum feels the real motion. In a simulation driven by the
  measured motion, a twice longer Savitzky-Golay window (41 instead of 21 samples) changed the
  predicted angle by 0.03–0.4° (2° on the 19° multisine), more than the model differences being
  compared. The window stays at 21 samples.
* **Mass ratio.** The free three-term step regression gave m_eq = 2.4 V/(m/s²) with a negative
  Coulomb term. With the friction fixed from the sweeps it gives 0.74 (+) and 0.87 (−) V/(m/s²),
  in line with the 2.5 V step (about 1.4 m/s² at the start).
* **0.02 and 0.05 m/s gave the same friction level** (1.38 V). The Stribeck speed is about
  0.012 m/s, below both. The two slowest full-rail passes took 65 s and 26 s each way and are
  replaced by 0.04 m/s. 0.5 m/s is added for the viscous slope.

Changes in `settings/rig_settings.json`:

| Setting | Before | Now | Why |
|---|---|---|---|
| `servo.ff_coulomb_pos` / `_neg` | 0.85 / 0.70 V | 1.19 / 1.57 V | 90 % of the measured Coulomb levels; the integrator supplies the rest without over-compensating |
| `servo.ff_viscous_pos` / `_neg` | 1.74 / 1.63 V·s/m | 1.80 / 1.83 V·s/m | FR_SWEEP |
| `servo.ff_mass` | 1.02 V/(m/s²) | 0.81 V/(m/s²) | FR_STEP with the sweep friction |
| `servo.ff_profile_*` | empty | measured, 20 mm bins | FR_SWEEP position profile (±0.2 V) |
| `move.speed` / `move.accel` | 0.15 m/s / 0.4 m/s² | 0.3 m/s / 0.6 m/s² | moves to the start positions took too long |
| `homing.speed` | 0.01 m/s | 0.03 m/s | 1.4 m of rail took 140 s per end |

`servo.ki` (250) is unchanged. If the cart still lurches at reversals with the new feed-forward,
lower it in steps (e.g. 150, then 100) and compare the tracking error in the *Last record* plot.
Re-run FR_SWEEP and FR_STEP after mechanical changes and click *Apply friction feed-forward*;
note that it copies 100 % of the Coulomb levels.

## Part B: swing-damping experiments

The splits follow the manuscript. Identification records are fitted; validation records choose
K; test records are held out. As the review notes require, the identification set adds free
decays at 5, 10 and 20°, and every experiment is repeated (default 3 times) so that confidence
intervals can be given.

| Split | Experiments (θ0) | Source |
|---|---|---|
| ID | free decays +5, −10, +20, +28, +3°; multisine a1 from +12°, a2 from −12°; a1 high amplitude from rest; pumped from rest to about 10° and 25° | manuscript Table II + review notes |
| Validation | transport pulse from +15°; free decay −23°; a2 low amplitude from rest; pumped from rest to about 18° | manuscript + review notes |
| Test | multisine a3 from −8°; free decays +30°, −15°; a3 high amplitude from rest | manuscript + review notes |

How the manuscript excitations fit on a ~1 m rail: integrated from rest, the multisines need more
than a metre of travel. They are therefore run as windowed **position** references whose second
derivative is the multisine, keeping the original frequencies, phases and amplitude ratios. The
amplitude is scaled to the travel, speed and acceleration limits and to a predicted swing ≤ 30°
(`level` scales below that maximum). The pulse keeps its sinusoidal acceleration over a 0.5 m
transfer starting at centre − 0.25 m. The identification never uses the reference; it uses the
acceleration measured with the encoder.

**Pumped free decays (`type: pump`).** A free decay without the hand: the pendulum starts hanging
still, the cart swings it up to `target_deg`, then the cart is held and the free decay is recorded.
The pump is a feedback on the swing energy (`crane_ident/pump.py`), closed in the rig process at the
control rate:

- **Direction.** The cart adds energy when it accelerates against the swing rate. It therefore
  oscillates in phase with the measured swing rate, which keeps it at resonance even when the period
  grows with the angle, and never drifts along the rail.
- **Amplitude.** The cart amplitude (a few centimetres) makes the swing follow a ramp that reaches the
  target after about `cycles` periods (5 by default): sooner for small targets, later with high friction.
- **Stop.** The free swing after a smooth stop of the cart is predicted at every tick; the stop starts
  when its largest angle reaches the target.
- **Length, pivot friction and hanging angle** are identified while pumping from the measured angle and
  cart position, so none has to be known and cart friction does not enter as an error.
  `pole.l_eff_nominal` (or `l`) only sets the frequency of the first cycle.
- **Angle sign.** During the first cycle the pump finds out whether θ is reversed, and then pumps
  correctly either way. A reversed angle is logged as a warning: change *Invert θ sign* and redo the
  pendulum zero, because the recording itself has the wrong sign (the analysis corrects it per session).
- **Friction.** If cart or pole stick at the start, the first oscillation grows from 2 to 4.5 cm. Cart
  friction also disturbs the stop, which costs some swing: this loss is measured after every stop and
  added to the aim of the next one. If the swing is still too small, the pump continues (at most twice).

`max_speed`, `max_accel` and `max_pump_s` (default four times the planned duration) limit the pump. A
pump that misses its target by more than 30 %, runs out of time or sees no swing logs a warning. The
result is saved as `pump` in the recording's JSON. The record starts at rest (θ0 = 0, ω0 = 0, no release
to detect, no push from the hand); the identification fits it whole, driven by the measured
acceleration, and its free part counts as a free decay for the length calibration and the log-decrement
fit (from where the swing is below 6°).

`method: resonant` selects the earlier open-loop pump: a precomputed oscillation at the nominal
frequency (with `ramp_cycles`, `damping: {viscous, coulomb, eps}` and `adapt`), whose angle is
approximate and is corrected from one pump to the next. It does not use the angle while pumping.

**Pump startup (`startup: {type: pump, …}`).** The same pump in front of any swing excitation — a
hold, a multisine or a pulse — in place of the hand release: the pendulum starts hanging still, is
pumped up to `target_deg` (the same keys as `type: pump`), and the excitation follows at once from the swinging state. The excitation is planned
for a start at `target_deg` (the multisine's swing limit), and its end conditions count from the end
of the pump. Leave `initial_angle` at `rest`; a startup before a friction program or a `pump` is
refused when the protocol loads. The record starts exactly at rest and includes the pump, so the identification also
fits the pump part; `startup_end_s` in the record's meta gives where the excitation starts. A hold
after a startup is analysed as a pump record. The default protocol has hands-free versions of
manuscript experiments, off by default: `MS_A1_PUMP12` (id), `PULSE_PUMP15` (val),
`MS_A3_PUMP08` (test). Example:

```yaml
  - id: MS_A1_PUMP12
    split: id
    startup: {type: pump, target_deg: 12, cycles: 5}
    excitation: {type: multisine, signal: a1, duration: 40.0, ramp: 3.0, level: 0.7}
```

**Hands-free campaign (`protocols/pump_protocol.yaml`).** Every experiment starts with a pump, so nobody
has to release or stop the pole: free decays from 5, 10, 15, 20, 23, 28 and 30°, three multisines and the
transport pulse, three times each (about 25 min for a pole with low friction). Load it with *Protocol…*
in the Experiments tab and keep *Auto-advance* ticked. When the GUI asks to stop the pole, leave it: the
campaign goes on when the swing has died out. A fault still pauses the campaign.

**Mass and length.** Enter the load mass and the length (pivot to load) above the experiment list before you
start; both are saved with every recording from then on (`parameters.load_mass_kg`, `cable.length_m`). An
entered length replaces the one the hoist sensor measured, which is kept as `cable.measured`. Recordings
already made are changed in the Data tab of `igor_gui.py`.

### What the operator sees and does

1. **Moving.** The cart goes to the start position and holds there.
2. **"Stop the pole"** (amber). Stop the pendulum and let it hang still. The GUI waits until the
   swing is below 0.3° and steady for 1.5 s.
3. **"Set the pole to +30.0°, now 15.2°"** (amber). Bring the pendulum to the angle shown. The
   current value updates live. When the angle is within ±1° and steady for 0.6 s, the panel
   turns green.
4. **"NOW RELEASE (29.8°)"** (green). Logging has started. Release the pendulum cleanly without
   pushing it. The release is detected automatically. The suggested instant is found by fitting
   the start of the gravity-driven motion, and it is shown as a green line in the *Last record*
   plot. Drag the line and click *Accept* to correct it.
5. **Measuring** (blue). Keep away from the pendulum. The excitation starts right after the
   release is detected; for a free decay the cart is just held. The record ends automatically:
   - free decays: when the swing amplitude has fallen below 0.5° (or after 90 s);
   - driven records: after the excitation, a 6 s settle and then a decayed swing, or 25 s at
     most;
   - pumped free decays: after the pump, a 6 s settle and then a swing below 0.5° (or after 90 s);
   - with a pump startup the GUI shows *Pumping* until the pump is done, and the conditions above
     count from then (the 90 s limit counts from the start);
   - friction programs: when the program is done.

   *Finish experiment now* ends a record by hand.
6. **Saved.** After 2 s the next experiment loads (untick *auto-advance* to confirm each one with
   *Next*). *Redo last record* and *Skip experiment* are always available.

STOP (button, Esc or Space) writes 0 V at once. A fault pauses the campaign. Recover with
*Reset fault* and then *Resume after fault*; the interrupted experiment is redone.

### Edge barrier (all experiments)

Once the rail is calibrated, every segment except homing runs under a speed-dependent barrier
(`crane_ident/safety.py`, settings `limits.barrier_*`). The braking distance grows with speed, so
the margin does too:

    b(v) = clearance + v · latency + v² / (2 · decel)      (defaults 0.03 m, 0.06 s, 2 m/s²)

That is 3 cm at rest, 5 cm at 0.2 m/s, 10 cm at 0.4 m/s and 24 cm at 0.8 m/s.

- **Trip:** when the distance to the end stop ahead falls below b(v), the cart brakes at `decel`.
  The rig then faults and the campaign pauses.
- **Hard limit:** closer than `barrier_hard` (1 cm) to either end stop, the output goes to 0 V at
  once.
- **Planning:** experiments are planned so that the reference never enters the barrier.
  Multisine and pulse amplitudes shrink if necessary, and moves and trajectories that would enter
  it are refused before they start. A correctly tracked experiment never trips the barrier.
- **Fixed 10 cm minimum:** set `barrier_clearance = 0.10`. Targets are then kept at least 11 cm
  from the end stops, and the experiments use correspondingly less of the rail.

### Session start (every time the rig is switched on)

1. *Connect*. The saved calibration loads automatically.
2. **New setup or changed wiring:** *Direction check*. Two slow open-loop voltage ramps (+, then −)
   run until the cart moves 2 mm. The check confirms that +V moves the encoder toward +x and
   reports the breakaway voltage in each direction. Set `homing.max_voltage` well above it
   (≥ 1.5×). No position loop runs during this check, so a sign error cannot run away.
3. **First session ever, or the mechanics changed:** *Full rail calibration*.
   - **Wait:** the cart stands at 0 V until it has been still for `start_settle_s`.
   - **Creep:** it then creeps to the −x end stop. A reference advances at `homing.speed` (3 cm/s)
     and a position loop pushes the cart after it, only ever toward the end stop. The reference
     never leads by more than `max_lead`, and once the cart catches up after a stick-slip jump the
     push drops to 0 V. Friction stops the cart, so it moves in short jumps and its average speed
     cannot exceed `homing.speed`.
   - **Contact:** the reference is at full lead, the voltage is at the cap and the cart doesn't
     move for `stall_window_s`.
   - **Settle:** the cart is pushed with `settle_voltage` until the position has been stable for
     `settle_s`. The mean position over that window becomes s = 0.
   - **Other end:** the same at the +x end gives L, which is saved as the default.
   - **Rejection:** a length below 0.2 m (a sticky spot taken for the end stop) is rejected.
   - **Faults:** motion against the commanded direction (wrong sign), no end stop within
     `max_travel`, the timeout, overspeed (0 V), and back-off tracking error. The heartbeat and
     STOP also apply.
4. **Later sessions:** *Home left end only*. Only the −x end is touched again; L comes from the
   saved calibration. If the PoKeys was not power-cycled, the saved raw positions are still valid
   and homing is optional.

Every procedure (homing, direction check, pendulum zero) saves its telemetry to
`data/procedures/` for diagnosis.

5. *Pendulum zero*. The pendulum hangs still and its mean angle over 4 s becomes θ = 0.
6. **Sign check.** Push the pendulum tip toward +s: θ must become positive. If not, tick *Invert
   θ sign* and reconnect.
7. *Experiments* tab: *Start campaign*, or *Continue session…* to resume an interrupted campaign.
   Runs that were already recorded are skipped.

A complete campaign is 51 runs: about 50 min of rig time, plus homing and the time the operator
spends setting angles.
