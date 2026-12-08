"""Labels, units and explanations for every rig setting (GUI form labels and tooltips).

Keys are ``section.key`` (or ``key`` for top-level settings). ``live`` = False marks settings that
only take effect on reconnect; everything else is pushed to the running rig process on *Apply*.
"""
from __future__ import annotations

SECTIONS = {
    "": "General",
    "homing": "Homing (rail calibration)",
    "servo": "Position servo",
    "limits": "Safety limits",
    "move": "Point-to-point moves",
    "pole": "Pendulum at rest",
    "operator": "Operator guidance",
    "sim": "Simulator only",
}

HELP: dict[str, tuple[str, str, str]] = {
    # ---------------------------------------------------------------- general
    "hardware_config": ("Hardware config", "",
                        "CHAT_SAC hardware JSON (PoKeys address, encoder scaling, output stage). "
                        "Relative paths are relative to the igor_ident folder. Changes need a reconnect."),
    "backend": ("Backend", "", "sim = simulator, pokeys = real rig. Chosen in the top bar; changes need a reconnect."),
    "theta_sign": ("θ sign", "",
                   "+1 or -1. Pushing the pendulum tip toward +s (away from the s = 0 end stop) must make θ "
                   "positive; otherwise flip it and redo the pendulum zero."),
    # ---------------------------------------------------------------- homing
    "homing.speed": ("Creep speed", "m/s",
                     "Average speed of the homing reference. The cart follows it in small stick-slip jumps but "
                     "can never get ahead of it, so this is the real average speed. 0.01-0.04 is reasonable."),
    "homing.max_voltage": ("Voltage cap", "V",
                           "Largest voltage used while homing. It must be clearly above the breakaway voltage "
                           "everywhere on the rail (run the Direction check to measure it), otherwise a sticky spot "
                           "is mistaken for the end stop. Also the force pushed into the end stop."),
    "homing.kp": ("Lead gain", "V/m",
                  "Voltage per metre the reference leads the cart. Breakaway voltage / kp is the lead needed to "
                  "start moving (1.6 V / 250 V/m = 6.4 mm)."),
    "homing.ki": ("Integral gain", "V/(m·s)",
                  "Slowly adds push while the cart is stuck behind the reference; cleared as soon as the cart "
                  "catches up, so it cannot cause a runaway."),
    "homing.max_lead": ("Max reference lead", "m",
                        "The reference never runs further than this ahead of the cart. kp × max_lead must exceed "
                        "the voltage cap so the cap is reached at the end stop. Also bounds each stick-slip jump."),
    "homing.overspeed": ("Overspeed", "m/s",
                         "Above this speed toward the end stop the output is 0 V (coast) until the cart slows."),
    "homing.stall_window_s": ("Stall window", "s",
                              "Contact = no motion (range below stall distance) for this long with the reference "
                              "at full lead and the output at the voltage cap."),
    "homing.stall_distance": ("Stall distance", "m",
                              "Position range treated as 'not moving' (encoder resolution is 0.044 mm)."),
    "homing.settle_voltage": ("Settle push", "V",
                              "Constant voltage pushing the cart against the end stop while waiting for a stable "
                              "position."),
    "homing.settle_s": ("Settle time", "s",
                        "After contact, the position must stay within the stall distance for this long; the end "
                        "position is the mean over this window."),
    "homing.start_settle_s": ("Start wait", "s",
                              "Before creeping, wait at 0 V until the cart has been still this long (max 10 s)."),
    "homing.wrong_way_distance": ("Wrong-way limit", "m",
                                  "If the cart moves this far opposite to the commanded direction, homing faults: "
                                  "the output or encoder sign is wrong in the hardware config."),
    "homing.max_travel": ("Max travel", "m", "Fault if no end stop is found within this distance."),
    "homing.timeout_s": ("Timeout", "s", "Fault if creeping takes longer than this."),
    "homing.backoff": ("Back-off", "m",
                       "Distance moved away from the end stop after it is found (must exceed the rail margin)."),
    # ---------------------------------------------------------------- servo
    "servo.kp": ("Kp", "V/m", "Position error gain of the trolley servo (moves, trajectories, holding)."),
    "servo.kd": ("Kd", "V·s/m", "Velocity error gain."),
    "servo.ki": ("Ki", "V/(m·s)", "Integral gain (removes the steady error caused by friction)."),
    "servo.i_limit_v": ("Integral limit", "V", "Clamp of the integral term."),
    "servo.deadband_m": ("Hold deadband", "m",
                         "While holding, position errors smaller than this are ignored (stops limit cycling "
                         "on stiction)."),
    "servo.v_filter_alpha": ("Velocity filter α", "",
                             "First-order filter on the encoder velocity, 0..1 (1 = unfiltered differences)."),
    "servo.ff_mass": ("FF mass", "V/(m/s²)", "Acceleration feed-forward = (M + m) / force-per-volt."),
    "servo.ff_viscous_pos": ("FF viscous +", "V/(m/s)", "Viscous friction feed-forward, moving toward +s."),
    "servo.ff_viscous_neg": ("FF viscous −", "V/(m/s)", "Viscous friction feed-forward, moving toward −s."),
    "servo.ff_coulomb_pos": ("FF Coulomb +", "V", "Coulomb friction feed-forward, moving toward +s."),
    "servo.ff_coulomb_neg": ("FF Coulomb −", "V", "Coulomb friction feed-forward, moving toward −s."),
    "servo.ff_coulomb_speed": ("FF Coulomb smoothing", "m/s", "tanh(v / this) smooths the Coulomb sign change."),
    "servo.ff_profile_x": ("FF profile positions", "m",
                           "Rail positions of the position-dependent Coulomb correction (comma separated; "
                           "filled by the friction analysis)."),
    "servo.ff_profile_pos": ("FF profile +", "V", "Extra Coulomb feed-forward at those positions, moving toward +s."),
    "servo.ff_profile_neg": ("FF profile −", "V", "Extra Coulomb feed-forward at those positions, moving toward −s."),
    # ---------------------------------------------------------------- limits
    "limits.max_voltage": ("Max voltage", "V", "Absolute output limit for every segment."),
    "limits.rail_margin": ("Rail margin", "m", "Distance kept from each end stop outside homing."),
    "limits.max_speed": ("Max speed", "m/s", "Upper bound for excitation and move speeds."),
    "limits.max_accel": ("Max acceleration", "m/s²", "Upper bound for excitation accelerations; also the braking rate."),
    "limits.max_tracking_error": ("Max tracking error", "m", "A larger servo error during a move or hold faults."),
    "limits.heartbeat_timeout_s": ("Heartbeat timeout", "s",
                                   "The rig stops if the GUI has not been heard from for this long. Reconnect to apply.",),
    "limits.barrier_clearance": ("Barrier clearance", "m",
                                 "Edge barrier: the cart must be able to stop at least this far from an end stop. "
                                 "It brakes when the distance to the end stop ahead is below "
                                 "clearance + v·latency + v²/(2·decel) (3 cm at rest, 10 cm at 0.4 m/s with the "
                                 "defaults), then faults. Targets are never planned inside clearance + 1 cm. "
                                 "Set 0.10 for a fixed 10 cm minimum (experiments then use less of the rail)."),
    "limits.barrier_latency_s": ("Barrier latency", "s",
                                 "Reaction time assumed by the barrier: velocity filter + actuator delay + one "
                                 "control period. Larger = earlier braking at speed."),
    "limits.barrier_decel": ("Barrier deceleration", "m/s²",
                             "Braking rate when the barrier trips; must be reliably achievable (below Max "
                             "acceleration). Smaller = earlier braking at speed."),
    "limits.barrier_hard": ("Hard edge limit", "m",
                            "Closer than this to an end stop (outside homing): 0 V and fault immediately."),
    # ---------------------------------------------------------------- move
    "move.speed": ("Move speed", "m/s", "Peak speed of moves to start positions."),
    "move.accel": ("Move acceleration", "m/s²", "Peak acceleration of moves to start positions."),
    # ---------------------------------------------------------------- pole
    "pole.l_eff_nominal": ("Nominal equivalent length", "m",
                           "Used to plan excitations before l is estimated from the free decays."),
    "pole.rest_deg": ("Rest amplitude", "deg", "The pole counts as at rest when it swings less than this."),
    "pole.rest_rate_deg_s": ("Rest rate", "deg/s", "... and its angular rate stays below this."),
    "pole.rest_time_s": ("Rest time", "s", "... for this long."),
    # ---------------------------------------------------------------- operator
    "operator.angle_tolerance_deg": ("Angle tolerance", "deg",
                                     "The operator's angle counts as reached within this tolerance."),
    "operator.steady_time_s": ("Steady time", "s", "The angle must be held this long before 'NOW RELEASE'."),
    "operator.release_threshold_deg": ("Release threshold", "deg",
                                       "Deviation from the held angle that is taken as the release."),
    # ---------------------------------------------------------------- sim
    "sim.friction_scale": ("Friction scale", "", "Scales the CHAT_SAC PS600 cart friction. Reconnect to apply."),
    "sim.pole_viscous": ("Pole viscous", "N·m·s/rad", "Pivot viscous friction. Reconnect to apply."),
    "sim.pole_coulomb": ("Pole Coulomb", "N·m", "Pivot Coulomb friction. Reconnect to apply."),
    "sim.pole_smooth_speed": ("Pole Coulomb smoothing", "rad/s", "Reconnect to apply."),
    "sim.encoder_offset": ("Encoder offset", "m", "Unknown encoder zero emulated by the simulator."),
    "sim.initial_x": ("Initial position", "m", "Simulator start position (rail centre = 0)."),
    "sim.spatial_friction_v": ("Spatial friction", "",
                               "amplitude V, wavelength m, extra bias + V, extra bias − V (comma separated)."),
    "sim.static_ratio": ("Static / Coulomb ratio", "",
                         ">1 makes the breakaway force larger than the sliding force (stick-slip). Reconnect to apply."),
    "sim.seed": ("Seed", "", "Random seed of the operator emulation."),
    "sim.auto_operator": ("Emulate operator", "", "The simulator stops, sets and releases the pole by itself."),
}

NOT_LIVE = {"hardware_config", "backend", "limits.heartbeat_timeout_s"} | {k for k in HELP if k.startswith("sim.")}


def help_for(path: str) -> tuple[str, str, str]:
    if path in HELP:
        return HELP[path]
    return (path.split(".")[-1], "", "")


__all__ = ["HELP", "NOT_LIVE", "SECTIONS", "help_for"]
