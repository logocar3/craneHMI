"""Explanations of every configuration setting for the configuration editor's tooltips.

Each entry says what a setting does and what to expect when it is raised or
lowered (or switched on/off, or set to each choice). The texts are practical
rules of thumb for this cart-pole task, not guarantees: every change should be
judged on independent evaluations.

Lookup order for a field ``name`` in section ``section``:
``"section.name"`` → (D3PO only) ``"ppo.name"`` → (off-policy algorithm sections only)
``"offpolicy.name"`` → ``"name"``.
Simulator parameters use the section ``"simulator"``.
No Qt or torch import: the texts are unit-tested for completeness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import Any, Mapping


@dataclass(frozen=True)
class Help:
    what: str
    up: str = ""                       # effect of a larger value
    down: str = ""                     # effect of a smaller value
    on: str = ""                       # booleans
    off: str = ""
    choices: Mapping[str, str] = field(default_factory=dict)
    note: str = ""


def H(what, up="", down="", note=""):
    return Help(what, up=up, down=down, note=note)


def B(what, on, off, note=""):
    return Help(what, on=on, off=off, note=note)


def C(what, choices, note=""):
    return Help(what, choices=dict(choices), note=note)


NEW_RUN = "Changes the network input layout: only for a new run."
ALGORITHM_SECTIONS = ("sac", "td3", "tqc", "sac_lexicographic", "ppo", "d3po")
ON_POLICY_SECTIONS = ("ppo", "d3po")

HELP: dict[str, Help] = {
    # ------------------------------------------------------------------ overview page
    "overview.algorithm": C(
        "Learning algorithm.",
        {"SAC": "stochastic off-policy actor-critic with automatic exploration; a robust default",
         "TD3": "deterministic actor with action noise; often precise final control, less exploration",
         "TQC": "SAC with truncated quantile critics; less value overestimation, more compute",
         "SAC · lexicographic": "SAC with hard balancing constraints and prioritized objectives",
         "PPO": "on-policy; needs many more transitions, no replay",
         "D3PO": "on-policy multi-objective PPO: one policy for every weighting of the reward objectives "
                 "(needs reward.objectives)"}),
    "overview.plan": C(
        "How the training conditions change over the run.",
        {"Fixed plant": "the same plant all the time",
         "Friction curriculum": "friction rises from 0 to 100 % in gated steps",
         "Learning schedule": "explicit stages with their own plant, randomization, reward and gate",
         "Staged curriculum": "legacy friction/delay/penalty stages"}),
    # ------------------------------------------------------------------ environment / observation
    "environment.history_length": H(
        "Number of past measurement frames given to the policy. Together with the stride it sets how far back "
        "the policy can look (length × stride × control Δt; 16 × 10 × 2 ms = 0.32 s).",
        "The policy can infer velocity, delay and friction from a longer past; larger network input and "
        "slower updates.",
        "Smaller input and faster updates, but less information to estimate velocities and the input delay.",
        NEW_RUN),
    "environment.history_stride": H(
        "Control samples between two consecutive history frames.",
        "Longer time span with the same input size, but coarser timing (fast pole motion is undersampled).",
        "Finer timing but a shorter span. With stride 1 the history itself must cover the largest input delay.",
        NEW_RUN),
    "environment.recent_action_steps": H(
        "Number of most recent raw commands added to the observation. With stride > 1 it must cover the "
        "largest input delay, so the policy knows which commands are still in the actuator queue.",
        "More knowledge of pending and recent commands (helps with delay and smooth control); larger input.",
        "Smaller input; must stay ≥ the largest input delay of every stage.",
        NEW_RUN),
    "environment.episode_seconds": H(
        "Length of one episode. Must be a multiple of the control period.",
        "More time to swing up and to hold; fewer resets per transition budget; slower evaluations.",
        "Faster episodes and evaluations, but there may not be time for swing-up plus the final hold.",
        "The success hold is measured at the end of the episode."),
    "environment.success_angle_deg": H(
        "An episode succeeds when the pole stays within this angle of upright for the whole final hold.",
        "Looser criterion: success is easier, balancing may be less precise.",
        "Stricter, more precise balancing required; success rates and gate passes drop."),
    "environment.success_cart_position": H(
        "Largest |x| allowed during the final hold for success. Unset: derived from the rail.",
        "Looser centering requirement.",
        "The cart must stay closer to the centre while balancing; harder task."),
    "environment.success_hold_seconds": H(
        "How long the pole must stay upright (within angle and position limits) at the end of an episode.",
        "Demands sustained stabilization; harder, more trustworthy success.",
        "Easier: a short balance already counts, including lucky passes through upright."),
    "environment.operating_clearance": H(
        "Software boundary inside the rail: an episode terminates when the cart comes this close to the rail end.",
        "Safer margin (useful on hardware), but less usable track for swing-up.",
        "More track available; 0 terminates only at the physical rail."),
    "environment.reward_history_steps": H(
        "Past control samples kept for reward expressions with lags or derivatives (lag, deriv, trimmed_std). "
        "Not seen by the policy.",
        "Longer reward windows become possible; more replay memory per transition.",
        "Less memory; 0 allows only instantaneous rewards.",
        "Fixed for a run (replay layout)."),
    "environment.include_time": B(
        "Adds the elapsed fraction of the episode to the observation.",
        "The policy can time its swing-up and hold relative to the episode end (needed by some objectives).",
        "Time-invariant policy, which suits deployment without an episode clock.",
        NEW_RUN),
    "environment.task": C(
        "What the policy has to do.",
        {"swingup": "Swing the pole up from hanging and balance it upright near the centre (success_* settings).",
         "tracking": "Keep the pole hanging: the cart has to reach random position references with as little pole "
                     "swing as possible. Once the cart has met every reference_* tolerance for reference_hold_seconds, "
                     "the reference counts as reached and a new one is drawn. The policy also sees the reference and "
                     "its position error; rewards can use x_ref, target_reached, sway (pole angle from hanging) and the "
                     "success checks in_x, in_v, in_sway, in_phi_dot (1 inside the matching tolerance) and "
                     "targets_reached (references reached so far in the episode)."},
        NEW_RUN + " Must be the same in every stage."),
    "environment.reference_range": H(
        "Tracking: references are drawn uniformly in ±this position (m). Unset: 0.6 × the operating limit.",
        "Longer moves, more chances to swing the pole and to reach the rail.",
        "Short, gentle moves; an easier start for a curriculum."),
    "environment.reference_min_step": H(
        "Tracking: a new reference is at least this far from the cart's position when it is drawn (m). "
        "Must exceed reference_position_tolerance.",
        "Every new reference is a real move.",
        "Allows small corrections as references, which are quick to reach."),
    "environment.reference_position_tolerance": H(
        "Tracking: largest |x − reference| that counts as at the reference (m).",
        "References are reached sooner and less precisely.",
        "More precise positioning required; with friction, very small values may be unreachable."),
    "environment.reference_velocity_tolerance": H(
        "Tracking: largest cart speed that counts as stopped at the reference (m/s).",
        "A cart that is still creeping already counts.",
        "The cart has to come to a real stop."),
    "environment.reference_angle_tolerance_deg": H(
        "Tracking: largest pole angle from hanging straight down that counts as calm (°).",
        "Some residual swing is accepted.",
        "The pole has to be nearly still; the policy must damp the swing actively."),
    "environment.reference_angular_velocity_tolerance": H(
        "Tracking: largest pole angular rate that counts as calm (rad/s).",
        "Some residual swing is accepted.",
        "The pole has to be nearly still."),
    "environment.reference_hold_seconds": H(
        "Tracking: how long every reference tolerance has to hold before the reference counts as reached (s).",
        "Proves the cart really settled; fewer references per episode.",
        "Faster reference changes; a passing moment of calm may already count."),
    "environment.reference_success_targets": H(
        "Tracking: an episode succeeds (stage gates, policy protection) once this many references were reached "
        "without a rail contact.",
        "Harder success: several settled moves within one episode.",
        "Easier success; 1 means one settled move."),
    "environment.reference_end_on_reach": H(
        "Tracking: end the episode as soon as the reference is reached, so every episode is one move from the "
        "start position to one reference. The end is a true terminal state (the learner does not bootstrap past "
        "it) and is not a failure: the reward's terminated stays 0 on that step and final_success is true. "
        "Requires reference_success_targets = 1.",
        "On: one move per episode; reaching the reference quickly pays because the episode (and its per-step "
        "costs) stops there.",
        "Off: a new reference is drawn after each reached one and the episode runs to its time limit."),
    "environment.reward_inputs": H(
        "Inputs that condition the policy and the reward: a list of [low, high] ranges, e.g. [[0.5, 2.0]]. "
        "At every reset each input is drawn uniformly in its range; the policy sees it (scaled to [-1, 1], "
        "after the other inputs) and the reward uses it as input1, input2, … (e.g. -input1*abs(sway)). The "
        "policy learns behaviour for every value in the range; choose the value when testing or deploying "
        "(Reward inputs field in the simulator tab, research_evaluate.py --reward-inputs). Changes the network "
        "input: same in every stage, fixed for a run.",
        "More inputs or wider ranges: a more flexible policy that needs more training.",
        "None: no extra inputs (the default)."),
    "environment.start_sway_input": H(
        "Number of the reward input (1 = input1) that is a per-episode pole sway limit in degrees. Each episode "
        "then starts with the pole within ± half of its drawn limit from hanging (never wider than the default "
        "±0.05 rad), so a penalty for leaving the limit is never caused by the start itself. Needs a positive "
        "range for that input.",
        "Every start is inside the episode's limit.",
        "None: the pole starts within ±0.05 rad (±2.9°) of hanging, whatever the limit."),
    "environment.reference_start_range": H(
        "Tracking: each episode starts with the cart at a uniformly random position in ± this range (m), still "
        "at rest with the pole hanging. The first reference is then drawn anywhere in ± reference_range, at "
        "least reference_min_step away from the start. Unset: the cart starts within ±5 cm of the centre.",
        "Starts all over the rail: moves in every direction and from every position (needed with "
        "position-dependent friction).",
        "Starts near the centre: every first move begins there."),

    # ------------------------------------------------------------------ training
    "training.total_transitions": H(
        "Training budget: transitions summed over all parallel environments (64 envs × 1 step = 64).",
        "Longer training and more chances to improve; longer runtime.",
        "Shorter run; later curriculum stages may never be reached."),
    "training.num_envs": H(
        "Parallel simulated environments.",
        "More data per collection step and more diverse states; better GPU use. Each environment gets less "
        "simulated time and the update-to-data ratio falls unless updates per batch rises too.",
        "Each environment runs longer trajectories; lower throughput; higher update-to-data ratio."),
    "training.rollout_steps": H(
        "Control steps collected in every environment before each block of gradient updates.",
        "Fewer, larger update blocks; the policy used for collection is staler; lower update-to-data ratio.",
        "More frequent updates with more overhead; higher update-to-data ratio."),
    "training.updates_per_batch": H(
        "Gradient updates after each collection block. Updates per new transition = "
        "updates ÷ (environments × rollout steps).",
        "Learns more from each transition (sample-efficient), but slower in wall-clock time and the critic "
        "can overfit or become unstable.",
        "Faster wall-clock progress, less learning per transition."),
    "training.learning_starts": H(
        "Transitions collected with random actions before the first gradient update.",
        "More diverse initial replay; learning starts later.",
        "Learning starts sooner, on little data, with a higher risk of early overfitting."),
    "training.random_action_hold_steps": H(
        "During random warm-up, each random command is held for this many control samples.",
        "Longer random pushes that actually move the cart and pole (better exploration of swing-up states).",
        "1 = a new random command every sample, which at 500 Hz is mostly jitter that the plant filters out."),
    "training.seed": H(
        "Master random seed: network initialization, environment randomization and replay sampling.",
        note="Use different seeds for independent repeats. The same seed and configuration reproduce a run."),
    "training.device": C(
        "Device of the simulator, and of the learner unless training.learner_device is set. "
        "cuda never silently falls back to cpu.",
        {"auto": "cuda if available, otherwise cpu",
         "cpu": "usually fastest with stick/slip friction and up to ~100 environments",
         "cuda": "large batches, many environments and smooth friction"}),
    "training.dtype": C(
        "Numeric precision of networks and simulation.",
        {"float32": "fast; enough for training",
         "float64": "more precise physics and gradients, much slower on GPUs"}),
    "training.snapshot_every": H(
        "Transitions between actor snapshots sent to the independent evaluator.",
        "Fewer evaluations and less evaluator load; progress and best policies are seen less often.",
        "Finer progress tracking; more evaluator work and disk use."),
    "training.checkpoint_every": H(
        "Transitions between full, resumable learner checkpoints.",
        "Less disk use and time spent saving; more work is lost after a crash.",
        "Safer against crashes; more disk use and pauses for saving."),
    "training.log_every_seconds": H(
        "Interval of status and TensorBoard logging.",
        "Less overhead, coarser plots.",
        "Finer plots, more overhead and larger logs."),
    "training.save_replay": B(
        "Stores the replay buffer in regular checkpoints.",
        "Exact resume, but checkpoints become large (hundreds of MB).",
        "Small checkpoints; a resumed run refills replay with warm-up transitions."),
    "training.keep_best_training_checkpoints": H(
        "Full learner checkpoints kept for superseded best policies, in addition to every best pair an "
        "alias still names (latest, per stage, verified, ...). Older pairs keep their actor and score "
        "but can no longer be resumed from. 0 keeps all of them (can fill the disk with replay included).",
        "More superseded best states you can resume from; more disk use.",
        "Less disk use; only aliased and the newest best states stay resumable."),
    "training.cuda_graph_updates": B(
        "Records one SAC update as a CUDA graph and replays it, removing the Python/launch overhead that "
        "dominates small-network updates (CUDA learner only; SAC and TD3; the computed update is unchanged).",
        "Several times more gradient updates per second on CUDA.",
        "Every update is issued eagerly through TorchRL (slower; useful for debugging)."),
    "training.learner_device": C(
        "Device of the SAC learner (networks, optimizers, replay). Not set: training.device runs both the "
        "simulator and the learner. With ~100-200 environments the simulator is fastest on cpu and the "
        "update on cuda with CUDA graph updates, so set Device = cpu and Learner device = cuda "
        "(about 2.5x more transitions/s in benchmarks/sac_update). SAC and TD3 only.",
        {"cuda": "fast SAC updates (with CUDA graph updates); transitions move to the GPU once per rollout",
         "cpu": "learner on the CPU even if the simulator runs on cuda"}),
    "training.best_checkpoint_include_replay": B(
        "Includes the replay buffer in the learner checkpoint saved with the best policy.",
        "Resuming or rolling back to the best policy is exact; larger files.",
        "Smaller best checkpoints; restoring them refills replay first."),
    "training.torch_threads": H(
        "CPU threads PyTorch may use in the learner process.",
        "Faster CPU math for large networks and batches, but competes with the evaluator and the simulator.",
        "1 avoids oversubscription when several processes share the CPU."),

    # ------------------------------------------------------------------ evaluation
    "evaluation.episodes": H(
        "Episodes per independent evaluation of a snapshot.",
        "More reliable success rates (one episode = 100 ÷ N percentage points); slower evaluations.",
        "Faster but noisier evaluations; gates and the best policy are decided on less evidence."),
    "evaluation.seed": H(
        "First seed of the held-out evaluation episodes, separate from training seeds.",
        note="Keep it fixed so evaluations are comparable; change it only to test on a different episode set."),
    "evaluation.device": C(
        "Device of the independent evaluation worker.",
        {"cpu": "recommended, especially with stick/slip friction", "cuda": "only with smooth friction",
         "auto": "cuda if available"}),
    "evaluation.record_episodes": H(
        "Episodes per evaluation saved as recordings for the replay viewer.",
        "More recordings to inspect; more disk use and evaluation time.",
        "Less disk use; 0 records nothing."),
    "evaluation.poll_seconds": H(
        "How often the evaluator looks for new snapshots.",
        "Less idle CPU use; evaluations start later.",
        "Evaluations start sooner after a snapshot."),
    "evaluation.auto_start": B(
        "Starts the evaluator worker together with the learner.",
        "Evaluations, curriculum gates and best-policy tracking work automatically.",
        "You start the evaluator yourself; gates wait until results arrive."),
    "evaluation.final_wait_seconds": H(
        "At the end of training, how long to wait for pending evaluations.",
        "More complete final results; a longer shutdown.",
        "Faster exit; the last snapshots may stay unevaluated."),

    # ------------------------------------------------------------------ logging / reward
    "logging.tensorboard": B("Writes TensorBoard event files.", "Plots in TensorBoard.", "No TensorBoard files."),
    "logging.mlflow": B("Logs metrics and parameters to MLflow.", "Runs appear in MLflow (needs the mlflow package).",
                        "No MLflow logging."),
    "logging.mlflow_uri": H("MLflow tracking server or folder. Unset: local ./mlruns."),
    "logging.experiment": H("Experiment name used to group runs in MLflow."),
    "reward.expression": H(
        "Reward per control step as an expression of measured signals.",
        note="Scale matters: larger rewards change the balance against SAC's entropy term (automatic alpha "
             "compensates slowly). Multiplying by dt / 0.02 keeps the scale independent of the control rate. "
             "Large terminal penalties make the policy cautious near the rail. Tracking task: x_ref is the "
             "reference of the step (0 for swing-up), target_reached is 1 on the step that reached it, sway is "
             "the pole angle from hanging (0 = straight down). in_x, in_v, in_sway and in_phi_dot are 1 when the step "
             "met the reference position, cart speed, pole angle and pole rate tolerance of the current stage "
             "(the success check itself), e.g. 2*in_x + 2*in_x*in_sway for a tiered bonus. targets_reached "
             "counts the references reached so far in the episode (this step included): 10*targets_reached "
             "pays +10 per sample after the first reference, +20 after the second, ... first_x, first_v, "
             "first_sway and first_phi_dot pay a tier once per reference: each is 1 only on the first step that "
             "in_x, in_x*in_v, in_x*in_v*in_sway or all four held, e.g. 25*(first_x + first_v + first_sway + "
             "first_phi_dot). delta_x, delta_v, delta_sway and delta_phi_dot are the same tiers as enter/leave "
             "events: +1 on the step a tier starts to hold, -1 on the step it stops, e.g. 25*(delta_x + delta_v "
             "+ delta_sway + delta_phi_dot) pays a tier on entering and takes it back on leaving."),
    "reward.revision": H("Counter bumped by live reward edits.", note="Normally leave unchanged."),
    "reward.objectives": H(
        "Optional vector reward: a list of {name, expression}, one per objective. Multi-objective learners "
        "(D3PO) train on these; the scalar expression above is still what evaluation reports.",
        note="On the reward canvas, draw a rectangle or lasso around the blocks of each objective."),

    # ------------------------------------------------------------------ algorithm hyperparameters (shared)
    "hidden_sizes": H(
        "Width of each hidden layer; the number of entries is the depth.",
        "More capacity (swing-up, stiction, delay); slower updates, needs more data, can overfit.",
        "Faster and often smoother policies; may underfit the task.",
        "Fixed for the lifetime of a run."),
    "actor_hidden_sizes": H(
        "Separate layer sizes for the actor. Unset: the hidden sizes.",
        "More expressive policy; slower.", "Simpler, smoother policy."),
    "critic_hidden_sizes": H(
        "Separate layer sizes for the critic(s). Unset: the hidden sizes.",
        "More accurate value estimates (often worth it); slower updates.",
        "Faster, but value errors make the actor's learning signal noisier."),
    "learning_rate": H(
        "Adam step size of every optimizer that has no rate of its own.",
        "Faster learning but noisier, with a higher risk of divergence or policy collapse.",
        "More stable and slower; learning can stall."),
    "actor_learning_rate": H(
        "Step size of the actor optimizer. Unset: the learning rate.",
        "The policy changes faster; more prone to collapse when the critic is still wrong.",
        "The policy follows the critic more cautiously; more stable, slower."),
    "critic_learning_rate": H(
        "Step size of the critic optimizer. Unset: the learning rate.",
        "Values adapt faster; noisier targets and possible divergence.",
        "Smoother value estimates; slower adaptation after stage changes."),
    "alpha_learning_rate": H(
        "Step size of the automatic entropy temperature. Unset: the learning rate.",
        "Exploration reacts faster to the entropy target; alpha can oscillate.",
        "Exploration level changes slowly."),
    "lr_schedule": C(
        "How learning rates change during training.",
        {"constant": "rates stay as configured (except protection rollbacks)",
         "plateau": "rates are multiplied by the plateau factor when evaluation return stops improving"}),
    "lr_plateau_factor": H(
        "Multiplier applied to the learning rates at each plateau reduction.",
        "Closer to 1: gentler reductions.",
        "Sharper drops; learning can freeze quickly."),
    "lr_plateau_patience": H(
        "Consecutive evaluations without improvement tolerated before a reduction.",
        "Waits longer; reduces less often (robust to noisy evaluations).",
        "Reduces quickly; may cut the rate during ordinary noise."),
    "lr_plateau_cooldown": H(
        "Evaluations after a reduction that are not counted as bad.",
        "More time to profit from the new rate before another cut.", "Reductions can follow each other closely."),
    "lr_plateau_min_delta": H(
        "Increase of mean evaluation return (absolute, in return units) that counts as an improvement.",
        "Small gains no longer count: reductions happen more often.",
        "Even tiny gains reset the patience: fewer reductions."),
    "lr_min_factor": H(
        "Lowest learning rate as a fraction of the initial rate.",
        "Rates never drop far; learning stays active.",
        "Allows very small rates for fine-tuning, but learning can effectively stop."),
    "lr_plateau_grace_evaluations": H(
        "Evaluations at the start of every stage that never count as bad.",
        "More time to adapt to a new stage before any reduction.", "Reductions can start right after a stage change."),
    "lr_schedule_alpha": B(
        "Also applies the plateau schedule to the entropy-temperature optimizer.",
        "Alpha adapts more slowly after reductions.", "Alpha keeps its rate and stays responsive (usual)."),
    "lr_restart_on_stage_change": B(
        "Resets learning rates to their initial values at each curriculum stage change.",
        "Full learning speed for every new stage.",
        "Reduced rates carry over; later stages learn more cautiously."),
    "actor_scale_mode": C(
        "How the policy's action standard deviation is parameterized.",
        {"softplus": "softplus of a network output; can grow without a hard bound",
         "bounded_log_std": "log std squashed into [log std min, log std max]; more stable exploration"}),
    "log_std_min": H(
        "Lower bound of the policy's log standard deviation (bounded_log_std mode).",
        "Keeps a minimum of exploration noise; less precise final control.",
        "Allows nearly deterministic actions; risk of premature loss of exploration."),
    "log_std_max": H(
        "Upper bound of the policy's log standard deviation (bounded_log_std mode).",
        "Allows very wide exploration; more random behaviour early on.",
        "Limits exploration noise; can make discovering the swing-up harder."),
    "policy_update_interval": H(
        "Critic updates per actor update (TD3's delayed policy update).",
        "The actor learns from a more accurate critic but changes more slowly.",
        "1 = actor and critic update together; faster policy change, noisier."),
    "target_update_interval": H(
        "Gradient updates between two soft updates of the target networks.",
        "Targets change less often: more stable, slower value propagation.", "Targets follow every update."),
    "gamma": H(
        "Discount per control step. Effective horizon ≈ control Δt ÷ (1 − γ); 0.9995 at 500 Hz ≈ 4 s.",
        "Longer horizon (plans swing-up and recovery further ahead); slower and less stable value learning.",
        "Shorter horizon and faster learning, but the policy can become myopic and stop swinging up.",
        "Change it together with the control rate to keep the same horizon in seconds."),
    "tau": H(
        "Soft target-network update rate: target ← τ · online + (1 − τ) · target.",
        "Targets follow faster: quicker learning, less stable.",
        "More stable targets, slower value propagation."),
    "alpha_init": H(
        "Initial entropy temperature (weight of the exploration bonus).",
        "More random exploration at the start.", "More exploitative from the start; may miss the swing-up."),
    "min_alpha": H(
        "Lower limit of the learned entropy temperature. Unset: no limit.",
        "Guarantees more exploration throughout; less precise final control.",
        "Lets exploration fade further."),
    "max_alpha": H(
        "Upper limit of the learned entropy temperature. Unset: no limit.",
        "Allows strong exploration.", "Caps exploration; prevents alpha from blowing up after reward changes."),
    "fixed_alpha": B(
        "Keeps alpha at its initial value instead of tuning it towards the target entropy.",
        "Predictable exploration; you must choose alpha well.", "Automatic tuning to the target entropy (usual)."),
    "target_entropy": H(
        "Desired policy entropy for automatic alpha. auto = −(action dimension) = −1.",
        "Less negative: the policy keeps more randomness.",
        "More negative: the policy becomes more deterministic."),
    "offpolicy.batch_size": H(
        "Transitions sampled from replay per gradient update.",
        "Smoother gradients, more GPU work per update.",
        "Noisier gradients, cheaper updates."),
    "replay_capacity": H(
        "Largest number of transitions stored in replay (summed over environments).",
        "Remembers older experience (stability, retention); more memory; slower to forget outdated behaviour.",
        "Fresher data, adapts faster, but forgets earlier situations sooner (risk of collapse)."),
    "replay_device": C(
        "Where the replay buffer lives.",
        {"same": "the learner's device", "cpu": "saves GPU memory; slower sampling for a cuda learner",
         "cuda": "fast sampling; uses GPU memory"}),
    "max_grad_norm": H(
        "Gradient norm above which gradients are clipped. Unset: no clipping.",
        "Less clipping; large updates possible.", "More conservative updates; can slow learning."),
    # TD3
    "exploration_noise": H(
        "Standard deviation of Gaussian noise added to actions while collecting (action range ±1).",
        "More exploration, jerkier commands.", "More precise behaviour; can get stuck without a swing-up."),
    "target_policy_noise": H(
        "Noise added to the target actions when computing critic targets (target smoothing).",
        "Smoother, more pessimistic values; more bias.", "Less smoothing; value overestimation more likely."),
    "target_noise_clip": H(
        "Clip of the target-policy noise.", "Allows larger smoothing perturbations.", "Tighter smoothing."),
    # TQC
    "num_critics": H("Number of quantile critics.", "Better value estimates; more compute.", "Faster, noisier values."),
    "num_quantiles": H("Quantiles predicted by each critic.", "Finer return distribution; more compute.",
                       "Coarser distribution, cheaper."),
    "top_quantiles_to_drop_per_net": H(
        "Highest quantiles discarded per critic when forming targets (controls overestimation).",
        "More pessimistic, safer values; can become too cautious.", "More optimistic; overestimation more likely."),
    "quantile_huber_kappa": H("Huber threshold of the quantile loss.",
                              "Closer to squared loss: faster but outlier-sensitive.",
                              "Closer to absolute loss: robust, slower."),
    # PPO
    "ppo.batch_size": H("Minibatch size for each PPO gradient step.", "Smoother gradients, fewer steps per epoch.",
                        "More, noisier steps per epoch."),
    "ppo.rollout_steps": H(
        "Steps per environment collected before each PPO update.",
        "Longer, less biased advantage estimates; fewer updates.", "More frequent updates on shorter rollouts."),
    "gae_lambda": H("GAE bias/variance trade-off.", "Lower bias, higher variance of advantages.",
                    "Lower variance, more bias from the value function."),
    "clip_epsilon": H("PPO ratio clip range.", "Larger policy steps; faster but less stable.",
                      "Smaller, safer policy steps."),
    "value_clip": H("Clip range of value updates. Unset: off.", "Allows larger value changes.",
                    "Value function changes slowly."),
    "value_coefficient": H("Weight of the value loss.", "Faster value fitting.", "Policy loss dominates."),
    "entropy_coefficient": H("Weight of the entropy bonus.", "More exploration.", "More deterministic policy."),
    "normalize_advantage": B("Normalizes advantages per batch.", "Scale-independent, usually more stable.",
                             "Raw advantages; sensitive to reward scale."),
    "target_kl": H("KL divergence that stops an update early. Unset: off.", "Allows larger policy changes.",
                   "Stops earlier; safer, slower."),
    "epochs": H("Passes over each rollout.", "Learns more per rollout; risk of overfitting to it.",
                "Less reuse, more stable."),
    # D3PO (Ambadkar et al., 2026, arXiv 2602.07764)
    "d3po.normalize_advantage": B(
        "Normalizes each objective's advantages separately per rollout (before the preference weighting).",
        "Every objective contributes on the same scale; the preference alone sets their balance.",
        "Raw advantages: objectives with larger returns dominate regardless of the preference."),
    "d3po.preference_floor": H(
        "Minimum weight of each objective in every training preference (one per reward objective; unset: "
        "none). Preferences are floor + (1 - sum of floors) x a Dirichlet draw.",
        "That objective keeps priority in every episode (e.g. reaching the goal over effort).",
        "More of the trade-off is explored, including preferences that ignore the objective."),
    "d3po.advantage_scale": C(
        "What each objective's centred advantages are divided by (with normalize advantage on).",
        {"advantage": "their own standard deviation (the paper): every objective at unit scale",
         "return": "the standard deviation of that objective's returns: objectives stay comparable, but one "
                   "that is constant for most steps (time, a threshold far from the reference) does not turn "
                   "value-fit noise into a full-size gradient"}),
    "d3po.value_clip": H(
        "Clip range of value updates. Unset: off (the paper's plain mean squared error per objective).",
        "Allows larger value changes.", "Value heads change slowly."),
    "diversity_coefficient": H(
        "Weight λ_div of the diversity regularizer (paper: 0.01).",
        "Policies for different preferences are pushed harder to differ in proportion to their distance; "
        "too large distracts from the returns.",
        "0 turns the regularizer off: nearby preferences may collapse onto the same behaviour."),
    "diversity_scale": H(
        "Target slope α: the KL divergence between the policies for w and a nearby w′ should equal "
        "α · |w − w′|₁ (paper: 1).",
        "Policies change more strongly with the preference.",
        "Policies change less with the preference (0 asks them to be identical)."),
    "preference_noise": H(
        "Standard deviation of the Gaussian perturbation that turns a preference w into the nearby w′ "
        "(then projected back onto the simplex) for the diversity term.",
        "Compares more distant preferences.", "Compares very close preferences; the KL target becomes tiny."),
    "preference_concentration": H(
        "Dirichlet concentration of the preference w drawn at the start of every training episode. "
        "1 = uniform over all weightings.",
        "Preferences concentrate around equal weights; extreme trade-offs are trained less.",
        "Preferences concentrate near single objectives (corners of the simplex)."),
    "evaluation_preference": H(
        "Weights of the reward objectives that the evaluated and exported policy uses (normalized to sum 1). "
        "Unset: equal weights. One weight per reward objective, in order.",
        note="Fixed for a run: evaluation, checkpoints and hardware export use this preference."),

    # ------------------------------------------------------------------ curriculum gates (shared by all plans)
    "final_success_threshold": H(
        "Fraction of validation episodes that must succeed for a check to pass.",
        "Stricter gate: longer stages, more robust skills before advancing.",
        "Advances sooner, possibly with a weak skill that later collapses."),
    "rail_hit_threshold": H(
        "Largest fraction of validation episodes allowed to hit the rail or operating boundary.",
        "Tolerates crashes when advancing.", "0 = no rail hits allowed (safest)."),
    "consecutive_passes": H(
        "Passing checks required in a row to advance.",
        "More reliable advancement, slower.", "Faster advancement; a lucky batch can be enough."),
    "validation_episodes": H(
        "Episodes per validation check.",
        "More reliable success estimate; slower checks.", "Faster, noisier checks."),
    "eval_every": H(
        "Training transitions between validation checks.",
        "Less evaluation overhead; readiness is noticed later.", "Readiness is noticed sooner; more overhead."),
    "min_stage_steps": H(
        "Minimum training transitions in a stage before it may pass.",
        "Forces more practice per stage (consolidation).", "Stages can pass as soon as checks succeed."),
    "transition_warmup": H(
        "Fresh transitions collected after a stage change before gradient updates resume.",
        "Replay holds more new-stage data before learning resumes.",
        "Learning resumes sooner on mostly old-stage data."),
    "continue_after_complete": B(
        "Keeps training in the last stage after it passes, until the budget is used.",
        "Uses the full budget to refine the final skill.", "Stops as soon as the final stage passes."),
    "curriculum.increment": H(
        "Friction fraction added per curriculum stage (0.1 = 11 stages from 0 to 100 %).",
        "Fewer, bigger jumps: faster, but each step is harder.", "Smoother progression with more stages."),

    # ------------------------------------------------------------------ staged curriculum (legacy)
    "staged_curriculum.delay_ranges": H(
        "Input-delay range [min, max] in samples for each delay stage.",
        note="Larger delays make control harder; the action history must cover the largest delay."),
    "staged_curriculum.friction_upper_bounds": H(
        "Upper friction fraction of each friction stage.",
        note="Larger final values train on stronger friction; more entries give a smoother progression."),
    "staged_curriculum.friction_lower_ratio": H(
        "Each stage's lower friction bound = upper bound × this ratio.",
        "Narrower friction range per stage.", "Wider range per stage (more robustness, harder)."),
    "staged_curriculum.penalty_fractions": H(
        "Fractions of the full input and edge penalties applied in the final penalty stages.",
        note="Ramps the penalties in gradually so the swing-up is not discouraged early."),
    "staged_curriculum.input_penalty_max": H(
        "Full weight of the control-effort penalty.", "Smoother, lower-voltage control; swing-up may get harder.",
        "More aggressive control allowed."),
    "staged_curriculum.edge_penalty_max": H(
        "Full weight of the soft penalty near the operating boundary.", "Keeps the cart further from the ends.",
        "Uses more of the track."),
    "staged_curriculum.edge_soft_zone": H(
        "Distance inside the operating boundary over which the edge penalty rises.",
        "The penalty starts further from the boundary.", "Penalty only very close to the boundary."),
    "staged_curriculum.terminal_penalty": H(
        "Penalty for hitting the boundary.", "More cautious near the rail; may avoid bold swing-ups.",
        "Rail hits are cheaper; riskier behaviour."),
    "staged_curriculum.reward_reference_dt": H(
        "Control period at which the reward terms have their nominal scale (rewards are scaled by dt ÷ this).",
        note="Normally leave at 0.02."),
    "learning_schedule.mode": C("Kind of learning schedule.", {"stages": "explicit stages", "adaptive":
                                                               "adaptive randomization"}),
    "learning_schedule.defaults": H("Settings every stage inherits."),
    "learning_schedule.stages": H("The ordered list of stages."),
    "learning_schedule.adaptive": H("Settings of the adaptive schedule."),

    # ------------------------------------------------------------------ multi-objective (SAC · lexicographic)
    "multiobjective.window_seconds": H(
        "Length of the final balancing window in which the requirements and costs are measured.",
        "Longer sustained balance required; harder.", "Shorter window; easier to qualify."),
    "multiobjective.angle_limit_deg": H(
        "Hard requirement: every final-window sample must have |φ| ≤ this.",
        "Looser upright requirement.", "Stricter; feasibility takes longer to reach."),
    "multiobjective.position_limit": H(
        "Hard requirement: every final-window sample must have |x| ≤ this.",
        "Looser centering requirement.", "Stricter; feasibility takes longer to reach."),
    "multiobjective.x_reference": H(
        "Unit of the cart-centering cost: mean |x| ÷ this.",
        "The x cost becomes numerically smaller (less weight in comparisons).", "The x cost grows."),
    "multiobjective.angle_reference_deg": H(
        "Unit of the angle-precision cost: mean |φ| ÷ this.",
        "The φ cost becomes numerically smaller.", "The φ cost grows."),
    "multiobjective.u_reference": H(
        "Unit of the effort cost: mean (u ÷ this)².",
        "The effort cost becomes smaller.", "The effort cost grows."),
    "multiobjective.signal_source": C(
        "Which signals are scored.", {"state": "true simulator state (physical motion)",
                                      "measurement": "measured position and angle (with noise/quantization)"}),
    "multiobjective.objective_order": H("Priority order of the soft objectives x, phi and u (each once).",
                                        note="Earlier objectives are protected while later ones are refined."),
    "multiobjective.objective_tolerances": H(
        "Absolute cost slack kept for each objective once a later objective is refined.",
        note="Larger tolerances give later objectives more room at the expense of earlier ones."),
    "multiobjective.qualification_checks": H(
        "Consecutive fully feasible evaluations needed before refinement starts.",
        "More reliable feasibility before refining.", "Refinement starts sooner."),
    "multiobjective.objective_patience": H(
        "Evaluations without improvement before moving to the next objective.",
        "Spends longer on each objective.", "Moves on faster."),
    "multiobjective.min_phase_steps": H(
        "Minimum transitions per objective phase.", "More training per phase.", "Phases may be short."),
    "multiobjective.objective_min_delta": H(
        "Cost decrease that counts as an improvement.", "Small gains no longer count: phases end sooner.",
        "Tiny gains keep a phase going."),
    "multiobjective.refine_after_curriculum": B(
        "Refinement waits until the dynamics curriculum is complete.",
        "Objectives are refined on the final dynamics only.", "Refinement may start during the curriculum."),
    "multiobjective.rollback_on_failure": B(
        "Restores the admitted actor after a hard failure or an exceeded protected budget.",
        "The policy cannot drift away from the admitted one for long.", "The optimizer keeps its own actor."),
    "multiobjective.cost_gamma": H(
        "Discount of the cost critics.", "1 = undiscounted final-window cost (recommended).",
        "Discounts distant costs; critic values then mean something different."),
    "multiobjective.angle_violation_budget": H(
        "Allowed expected angle-violation cost during training.", "Tolerates violations while training.",
        "0 = no violations tolerated (recommended)."),
    "multiobjective.position_violation_budget": H(
        "Allowed expected position-violation cost during training.", "Tolerates violations while training.",
        "0 = no violations tolerated (recommended)."),
    "multiobjective.dual_learning_rate": H(
        "Step size of the constraint multipliers.", "Constraints are enforced faster; multipliers can oscillate.",
        "Smoother but slower enforcement."),
    "multiobjective.dual_initial": H("Initial constraint multiplier.", "Constraints weigh more from the start.",
                                     "Constraints start weak."),
    "multiobjective.dual_max": H("Upper limit of the constraint multipliers.", "Allows very strong enforcement.",
                                 "Caps how strongly constraints can dominate the reward."),
    "multiobjective.project_constraints": B(
        "Projects each actor step so it does not worsen protected constraints (first order).",
        "Safer refinement; some steps become zero.", "Plain Lagrangian updates."),
    "multiobjective.projection_iterations": H("Iterations of the step projection.", "More accurate projection.",
                                              "Cheaper; more zero steps."),
    "multiobjective.projection_tolerance": H("Convergence tolerance of the projection.", "Looser, cheaper.",
                                             "Stricter, more iterations."),
    "multiobjective.failure_soft_cost": H(
        "Soft cost charged per missing window sample when an episode ends early.",
        "Early termination is penalized more.", "Early termination is cheaper."),

    # ------------------------------------------------------------------ state restarts
    "state_restarts.enabled": B(
        "Starts some episodes from archived states visited earlier (e.g. near upright).",
        "More practice in hard or useful situations; changes the training state distribution.",
        "All episodes start normally."),
    "state_restarts.probability": H(
        "Chance that a reset starts from an archived state.", "More archive starts, less swing-up practice.",
        "Mostly normal starts."),
    "state_restarts.capacity": H("Archived cells kept.", "More diverse archive; more memory.",
                                 "Smaller archive of the best states."),
    "state_restarts.capture_every_transitions": H(
        "Transitions between capture opportunities.", "Archive updates less often.", "Archive refreshes often."),
    "state_restarts.max_candidates_per_capture": H(
        "States copied per capture.", "Archive fills faster; more copying.", "Cheaper captures."),
    "state_restarts.warmup_transitions": H(
        "No captures or archive starts before this many transitions.", "Archive starts later.",
        "Archive starts early, from a weak policy."),
    "state_restarts.min_remaining_seconds": H(
        "Episode time that must remain after a captured state.", "Only early states are captured.",
        "Late states can be captured too (must still fit the final hold)."),
    "state_restarts.extra_clearance": H(
        "Extra distance inside the operating boundary for captured states.", "Only well-centred states.",
        "States near the boundary allowed."),
    "state_restarts.cell_widths": H(
        "Cell sizes for x [m], v [m/s], φ [rad], ω [rad/s]; one state is kept per cell.",
        "Coarser cells: fewer, more distinct states.", "Finer cells: more similar states."),
    "state_restarts.quality_weights": H("Weights of upright, centred, low v and low ω in the quality score.",
                                        note="Raise a weight to favour states with that property."),
    "state_restarts.position_scale": H("Scale of the centred term exp(−|x| ÷ scale).", "Off-centre states score higher.",
                                       "Favours well-centred states."),
    "state_restarts.velocity_scale": H("Scale of the low-velocity term.", "Fast states score higher.",
                                       "Favours slow cart motion."),
    "state_restarts.angular_velocity_scale": H("Scale of the low-angular-velocity term.",
                                               "Fast pole motion scores higher.", "Favours calm pole motion."),
    "state_restarts.min_quality": H("States below this quality are not archived.", "Only good states.",
                                    "Also mediocre states."),
    "state_restarts.priority_exponent": H("Sharpness of quality-based selection.", "Picks mostly the best states.",
                                          "Selection closer to uniform."),
    "state_restarts.visit_penalty": H("Down-weighting of often-used states.", "Spreads starts over more states.",
                                      "The best states are reused often."),
    "state_restarts.uniform_fraction": H("Share of archive picks made uniformly.", "More diversity.",
                                         "More quality-driven picks."),
    "state_restarts.seed": H("Offset of the archive's random generator from the training seed."),

    # ------------------------------------------------------------------ policy protection
    "policy_protection.enabled": B(
        "Keeps a best verified policy that only the promotion gate can replace, plus protected replay "
        "and confirmed-regression rollback.",
        "Training is protected against losing a policy that worked; adds evaluations and disk use.",
        "Original behaviour (no protection)."),
    "policy_protection.eval_every_transitions": H(
        "Aggregate transitions between candidate evaluations.",
        "Less evaluator load; regressions and improvements are noticed later.",
        "Faster detection and promotion; more evaluator work."),
    "policy_protection.evaluation.development_episodes": H(
        "Episodes of one development evaluation, shared equally among the scenario groups.",
        "More reliable comparisons (smaller differences detectable); slower evaluations.",
        "Faster, but promotions and rollbacks are decided on noisier numbers."),
    "policy_protection.evaluation.confirmation_episodes": H(
        "Episodes of a confirmation on fresh seeds before a promotion.",
        "Fewer lucky promotions; slower.", "Faster promotions; more risk of promoting by luck."),
    "policy_protection.evaluation.fixed_seed": H(
        "First seed of the fixed development episodes (candidate and best see the same episodes).",
        note="Must not overlap training or confirmation seeds. Changing it restarts comparisons."),
    "policy_protection.evaluation.confirmation_seed": H(
        "First seed of the fresh confirmation blocks.", note="Must lie above the development seeds."),
    "policy_protection.evaluation.min_group_episodes": H(
        "Minimum episodes per scenario group.", "Each group is measured more reliably.",
        "Small groups allowed (one episode can be many percentage points)."),
    "policy_protection.evaluation.scenarios": H(
        "Scenario groups of the suite. Empty = one group per training stage.",
        note="More groups test more conditions but split the episode budget."),
    "policy_protection.evaluation.protected_groups": H(
        "Groups whose success must not regress. Unset: groups the verified best has mastered."),
    "policy_protection.evaluation.baseline_groups": H(
        "Groups that need the minimum baseline success. Unset: the first group."),
    "policy_protection.evaluation.target_groups": H(
        "Groups whose success must improve for a promotion. Unset: all groups."),
    "policy_protection.evaluation.critical_groups": H(
        "Groups checked for rail and boundary violations. Unset: all groups."),
    "policy_protection.evaluation.protect_threshold": H(
        "Success rate of the verified (or, before verification, provisional) best at which a group counts as "
        "mastered and is defended by retention checks and rollback.",
        "Fewer groups are protected; more freedom to trade them off.",
        "More groups are protected; promotions become harder."),
    "policy_protection.evaluation.suite_version": H(
        "Bump to declare the suite changed; comparisons then restart.", note="Normally leave unchanged."),
    "policy_protection.promotion.metric": C(
        "What decides which policy is the best one to protect.",
        {"success": "success rate (final-hold criterion), then lower control effort",
         "return": "mean evaluation return alone, as progress from the untrained policy (0 %) to a perfect, "
                   "fully upright episode (100 %); success is only reported. Uses the reward the run started "
                   "with, so live reward edits do not change the yardstick"}),
    "policy_protection.promotion.min_return_improvement": H(
        "Return metric: progress gain needed to replace the best (0.02 = 2 % of the way from untrained to perfect).",
        "Fewer, clearer promotions.", "Smaller gains are promoted (more likely noise)."),
    "policy_protection.promotion.max_group_return_regression": H(
        "Return metric: progress a candidate may lose on a protected group and still count as retaining it.",
        "Tolerates larger reward losses.", "Stricter retention; fewer recovery points."),
    "policy_protection.evaluation.protect_return_progress": H(
        "Return metric: a group is defended once the best policy reached this progress "
        "(fraction of the way from the untrained return to a perfect episode).",
        "Protection starts later; early, fragile progress is not defended.",
        "Protection starts earlier; noise among near-random policies can trigger rollbacks."),
    "policy_protection.regression.return_drop": H(
        "Return metric: progress loss against the best that counts as a suspected regression.",
        "Only large reward collapses trigger rollbacks.", "Rolls back on smaller reward drops."),
    "policy_protection.promotion.min_baseline_success": H(
        "Success required on the baseline groups before a policy can be verified. Later promotions must also "
        "beat the verified best. Deployment readiness is checked separately (deploy minimum success).",
        "Protection starts later; weak early policies are not protected.",
        "Protection starts earlier, from partly working policies."),
    "policy_protection.promotion.max_group_success_regression": H(
        "Largest success drop on a protected group that still allows a promotion.",
        "Tolerates trading off mastered groups.", "Strict retention; promotions rarer."),
    "policy_protection.promotion.max_group_safety_regression": H(
        "Largest increase of the rail/boundary violation rate allowed against the verified best, on every "
        "critical group (safety is checked before success).",
        "More successful but riskier policies can replace the best.",
        "Safer progression; 0 = never accept more rail hits than the best."),
    "policy_protection.promotion.max_critical_violation_rate": H(
        "Absolute cap of the rail/boundary violation rate on critical groups for verification. 1 = no cap: "
        "safety is then judged relative to the verified best (max group safety regression).",
        "Accepts policies that hit the rail more often.",
        "0 = only rail-free policies can be verified (strict; nothing is protected until then)."),
    "policy_protection.promotion.min_target_improvement": H(
        "Absolute success-rate gain required on the target groups.",
        "Only clear improvements are promoted (fewer, more reliable promotions).",
        "Small gains are promoted; more likely due to noise."),
    "policy_protection.promotion.allow_effort_tiebreaker": B(
        "At equal success, accepts a candidate with clearly lower control effort.",
        "Smoother, lower-voltage policies can replace the best.", "Only success improvements count."),
    "policy_protection.promotion.min_effort_improvement": H(
        "Relative decrease of mean squared voltage that counts as an effort improvement.",
        "Only large effort savings count.", "Small savings count."),
    "policy_protection.promotion.improvement_confidence": H(
        "Required paired-bootstrap probability that the improvement is real. 0 disables.",
        "Fewer promotions by luck; needs more episodes.", "No statistical test."),
    "policy_protection.promotion.require_confirmation": B(
        "Confirms a candidate on fresh seeds before promotion.",
        "Protects against overfitting the fixed development seeds.", "Faster promotions, less reliable."),
    "policy_protection.promotion.confirmation_margin": H(
        "Extra tolerance on the confirmation run.", "Confirmation passes more easily.", "Stricter confirmation."),
    "policy_protection.promotion.keep_provisional": B(
        "Keeps the best unverified candidate until a policy verifies.",
        "Something usable exists early.", "Nothing until the first verified policy."),
    "policy_protection.checkpoint.keep_recent_training": H(
        "Stable recovery checkpoints kept as rollback targets.", "More rollback choices; more disk use.",
        "Less disk use."),
    "policy_protection.checkpoint.save_deployment": B(
        "Writes a self-contained deployment file for each verified policy that is deployable.",
        "Ready-to-deploy file in deploy/.", "No deployment file."),
    "policy_protection.checkpoint.deploy_min_success": H(
        "Success needed on every baseline group for a verified policy to count as deployable "
        "(and to be written to deploy/).",
        "Only very reliable policies are deployed.", "Less reliable policies are deployed."),
    "policy_protection.checkpoint.deploy_max_violation_rate": H(
        "Largest rail/boundary violation rate on critical groups for a deployable policy.",
        "Policies that sometimes hit the rail can be deployed.", "0 = only rail-free policies are deployed."),
    "policy_protection.protected_replay.enabled": B(
        "Keeps transitions of whole successful episodes and mixes them into every batch.",
        "Reduces forgetting of mastered skills.", "Ordinary replay only."),
    "policy_protection.protected_replay.sample_fraction": H(
        "Share of every training batch drawn from the protected reservoir.",
        "Stronger retention of mastered behaviour; less learning from new experience.",
        "More learning from new data; more forgetting."),
    "policy_protection.protected_replay.max_transitions": H(
        "Reservoir size.", "Remembers more successful episodes; more memory.", "Smaller, fresher reservoir."),
    "policy_protection.protected_replay.staging_transitions": H(
        "Per-run staging buffer for episodes in progress.", "Finer stride (more transitions per episode kept).",
        "Coarser stride; less memory."),
    "policy_protection.protected_replay.harvest_every_steps": H(
        "Control steps between moving successful episodes into the reservoir.",
        "Fewer host synchronizations; larger staging needed.", "Episodes arrive sooner; more synchronization."),
    "policy_protection.protected_replay.stratify_by_stage": B(
        "Balances the reservoir and sampling across training stages.",
        "Early stages are not crowded out by later ones.", "One pool, dominated by the most recent successes."),
    "policy_protection.regression.enabled": B(
        "Rolls back to the newest good learner state after a confirmed regression.",
        "Collapses are undone automatically.", "Regressions are only logged."),
    "policy_protection.regression.success_drop_absolute": H(
        "Success drop on a protected group that counts as a suspected regression.",
        "Only large drops trigger rollbacks.", "Rolls back on smaller drops (more sensitive to noise)."),
    "policy_protection.regression.confirmation_checks": H(
        "Consecutive suspected regressions needed for a rollback.",
        "Fewer false rollbacks; slower reaction.", "Reacts faster; noisy dips can trigger rollbacks."),
    "policy_protection.regression.rollback_learning_rate_factor": H(
        "Learning rates are multiplied by this after a rollback.",
        "Closer to 1: keeps learning speed (may collapse again).", "More cautious learning after a rollback."),
    "policy_protection.regression.cooldown_transitions": H(
        "Minimum transitions between rollbacks.", "Rollbacks are rarer.", "Rollbacks can follow each other closely."),
    "policy_protection.regression.use_provisional": B(
        "Until a policy is verified, measures regressions against the best unverified (provisional) policy "
        "and rolls back to its saved learner state.",
        "A collapse is undone even before the first verification.",
        "No rollback until a policy is verified."),
    "policy_protection.regression.max_rollbacks_per_run": H(
        "Rollbacks allowed before automatic recovery stops.", "More automatic recoveries.",
        "Gives up sooner (avoids rollback loops)."),
    "policy_protection.actor_anchor.enabled": B(
        "Adds a penalty pulling the actor towards the verified best on states where it worked.",
        "Discourages drift away from working behaviour.", "Plain actor updates."),
    "policy_protection.actor_anchor.weight": H(
        "Weight of the anchoring penalty.", "Stronger pull: safer but slower improvement.",
        "Weaker pull; 0 disables it."),
    "policy_protection.actor_anchor.batch_size": H(
        "Reservoir observations per anchoring term.", "Smoother penalty, more compute.", "Cheaper, noisier."),

    # ------------------------------------------------------------------ simulator (PS600 plant)
    "simulator.cart_mass": H("Moving cart plus belt-reflected mass.", "Heavier cart: slower response to force.",
                             "Lighter cart: more responsive, more sensitive."),
    "simulator.pole_mass": H("Pole mass.", "Larger reaction forces on the cart.", "The pole affects the cart less."),
    "simulator.com_length": H("Distance from the pivot to the pole's centre of mass.",
                              "Slower pole dynamics (easier to balance, harder to swing up).",
                              "Faster pole dynamics; harder to balance."),
    "simulator.pole_length": H("Pole length used for drawing only."),
    "simulator.pole_inertia": H("Pole moment of inertia about the pivot. Unset: 4/3 · m · l².",
                                "The pole turns more slowly.", "The pole turns faster."),
    "simulator.gravity": H("Gravitational acceleration.", "Faster falling.", "Slower falling."),
    "simulator.cart_viscous": H("Cart viscous friction (force ∝ velocity).", "More damping; more voltage needed.",
                                "Less damping; the cart coasts."),
    "simulator.cart_coulomb": H("Cart kinetic (sliding) friction force.", "Harder to move precisely.",
                                "Smoother motion."),
    "simulator.cart_static": H("Breakaway force needed to start moving a resting cart (stiction mode).",
                               "Stronger stick/slip: small corrections become hard.", "Weaker stiction."),
    "simulator.pole_viscous": H("Pole joint viscous friction.", "More damping of the pole.", "Free-swinging pole."),
    "simulator.pole_coulomb": H("Pole joint kinetic friction torque.", "Harder fine balancing.", "Frictionless joint."),
    "simulator.cart_smooth_speed": H("Velocity scale of the tanh friction approximation (smooth mode).",
                                     "Softer friction near zero speed.", "Closer to sharp Coulomb friction."),
    "simulator.pole_smooth_speed": H("Velocity scale of the pole's tanh friction (smooth mode).",
                                     "Softer friction near zero speed.", "Closer to sharp Coulomb friction."),
    "simulator.friction_mode": C("Friction model.", {
        "stiction": "stick/slip with breakaway force; realistic, slow on CUDA",
        "smooth": "tanh approximation; faster, easier to learn"}),
    "simulator.cart_positive_scale": H("Multiplier of cart friction when moving in +x.", "Stronger friction in +x.",
                                       "Weaker friction in +x."),
    "simulator.cart_negative_scale": H("Multiplier of cart friction when moving in −x.", "Stronger friction in −x.",
                                       "Weaker friction in −x."),
    "simulator.age_years": H("Plant age; interpolates the 20-year friction multipliers.", "More worn plant: more friction.",
                             "Newer plant."),
    "simulator.cart_coulomb_multiplier_20y": H("Cart Coulomb friction multiplier at 20 years.",
                                               "Stronger ageing effect.", "Weaker ageing effect."),
    "simulator.cart_viscous_multiplier_20y": H("Cart viscous friction multiplier at 20 years.",
                                               "Stronger ageing effect.", "Weaker ageing effect."),
    "simulator.pole_friction_multiplier_20y": H("Pole friction multiplier at 20 years.", "Stronger ageing effect.",
                                                "Weaker ageing effect."),
    "simulator.force_limit": H("Largest actuator force.", "More authority (faster swing-up).",
                               "Weaker actuator: swing-up needs more pumping."),
    "simulator.force_per_volt": H("Force per volt of command.", "Stronger response to the same command.",
                                  "Weaker response."),
    "simulator.position_limit": H("Rail half-length; contact terminates an episode.", "More track.",
                                  "Less track; harder swing-up."),
    "simulator.control_dt": H("Control period.", "Slower control rate: cheaper, coarser control.",
                              "Faster control: finer, more steps per second.",
                              "Fixed per stage. Keep γ consistent with it."),
    "simulator.integration_substeps": H("Physics integration steps per control step.", "More accurate, slower.",
                                        "Faster, less accurate."),
    "simulator.input_delay_samples": H("Actuator delay in control samples.", "Harder control (more lag).",
                                       "More immediate response."),
    "simulator.input_delay_range": H("Legacy delay range per episode. Prefer randomizing input delay samples."),
    "simulator.x_quantum": H("Position sensor resolution.", "Coarser position measurement.", "Finer measurement."),
    "simulator.angle_bins": H("Angle encoder counts per revolution.", "Finer angle measurement.",
                              "Coarser measurement."),
    "simulator.x_noise_std": H("Position measurement noise.", "Noisier position (more robust, harder).",
                               "Cleaner measurement."),
    "simulator.angle_noise_std": H("Angle measurement noise.", "Noisier angle.", "Cleaner measurement."),
    "simulator.friction_scale": H("Scales every friction term at once (randomization only). Unit "
                                  "<i>relative ×</i>: a multiple of the plant's friction (1 = as configured). "
                                  "Unit <i>absolute N</i> (<code>unit: newton</code>): the average cart sliding "
                                  "(Coulomb) friction force in N; static, viscous and pivot friction follow by "
                                  "the same factor.",
                                  "Stronger friction overall.", "Weaker friction overall."),

    # ------------------------------------------------------------------ spatial (position-dependent) friction
    "simulator.spatial_friction_difficulty": H(
        "Scales the rail friction profile: amplitude = max peak-to-peak × difficulty × rail severity. "
        "Only used when spatial friction is enabled. Can be set per stage, randomized, or grown by the "
        "adaptive curriculum (initial range [0, 0], allowed [0, 1]).",
        "Larger bumps and steps along the rail: harder positioning and balancing, more robust policies.",
        "Smoother rail; 0 = no spatial variation (original behaviour)."),
    "simulator.spatial_friction": H(
        "Settings block of the position-dependent friction profile (see the Plant page).",
        note="A stage override replaces the whole block."),
    "simulator.spatial_friction.enabled": B(
        "Draws a new smooth random friction profile along the rail at every full reset and keeps it for the "
        "episode. Adds the same offset to Coulomb (and static) friction in both directions, ≤ 1 N peak-to-peak.",
        "Policies must cope with friction that changes with position (rail wear, defects).",
        "Original simulator: friction is the same everywhere."),
    "simulator.spatial_friction.max_peak_to_peak_N": H(
        "Upper bound of the whole spatial variation over the rail (|offset| ≤ half of it). At most 1 N.",
        "Larger possible friction variation.", "Gentler variation; 0 disables it."),
    "simulator.spatial_friction.grid_points": H(
        "Samples per rail profile (lookup table, 4 bytes each per environment).",
        "Finer detail of narrow bumps; more memory and generation time.",
        "Cheaper; narrow bumps (~1.5 cm) need ≳ 2 × rail length / 1.5 cm points."),
    "simulator.spatial_friction.interpolation": C(
        "How the profile is evaluated between samples (all stay within the bound).",
        {"smoothstep": "C1, never overshoots; zero slope at every sample",
         "pchip": "C1, shape preserving, realistic slopes; one more table per environment",
         "linear": "C0 (kinks at samples); fastest"}),
    "simulator.spatial_friction.raw_range_floor": H(
        "Minimum raw range used for normalization, so nearly flat random fields stay nearly flat.",
        "More rails come out flatter than the amplitude allows.",
        "Even tiny raw variations are stretched to the full amplitude."),
    "simulator.spatial_friction.severity_range": H(
        "Range of the per-rail severity multiplier (uniform).",
        "Rails closer to the full amplitude.", "More mild rails."),
    "simulator.spatial_friction.bump_lambda_range": H(
        "Range of the expected number of local bumps (defects) per rail; the count is Poisson.",
        "More, denser bumps.", "Fewer bumps; 0 = none."),
    "simulator.spatial_friction.transition_lambda_range": H(
        "Range of the expected number of smooth steps between rail regions; the count is Poisson.",
        "More regions with different friction.", "Fewer steps; 0 = none."),
    "simulator.spatial_friction.bump_count_cap": H(
        "Most bumps per rail (draws above it are capped).", "Allows very dense rails; more generation work.",
        "Caps density; cheaper generation."),
    "simulator.spatial_friction.transition_count_cap": H(
        "Most transitions per rail.", "Allows more steps; more generation work.", "Caps the number of steps."),
    "simulator.spatial_friction.bump_amplitude_std_range": H(
        "Range of the bump amplitude spread (relative units before scaling).",
        "Bumps dominate over trend and steps.", "Bumps are minor relative to trend and steps."),
    "simulator.spatial_friction.typical_bump_width_m": H(
        "Range of a rail's typical bump width (log-uniform). Physical metres: adapt to the rail length.",
        "Broader, gentler bumps.", "Narrower, sharper bumps."),
    "simulator.spatial_friction.log_width_std_range": H(
        "Range of the spread of bump widths around the typical width (log scale).",
        "Bump widths vary more within a rail.", "Bumps on a rail have similar widths."),
    "simulator.spatial_friction.bump_width_limits_m": H(
        "Clip of every bump width [minimum, maximum] in metres.",
        "Allows broader or limits narrow bumps.", "Allows narrower bumps."),
    "simulator.spatial_friction.trend_std_range": H(
        "Range of the spread of the linear + quadratic trend (gradual wear along the rail).",
        "Stronger gradual change from one end to the other.", "Little or no trend."),
    "simulator.spatial_friction.transition_amplitude_std_range": H(
        "Range of the spread of step heights between regions.",
        "Larger steps between regions.", "Smaller steps; 0 = no steps."),
    "simulator.spatial_friction.transition_width_m": H(
        "Range of step widths (log-uniform, metres).", "Gradual transitions.", "Abrupt transitions."),
    "simulator.spatial_friction.apply_to_static": B(
        "Adds the offset to static (breakaway) friction as well as Coulomb friction.",
        "The static-Coulomb difference stays as configured everywhere (default).",
        "Only Coulomb friction varies; the amplitude is then limited to twice the static-Coulomb gap "
        "(0.2 N for the default plant)."),
    "simulator.spatial_friction.resample_on_full_reset": B(
        "Draws a new rail at every full reset.",
        "Every episode sees a different rail (domain randomization).",
        "Each environment keeps its first rail for the whole run; later difficulty changes do not apply."),
}

for _quantity, _unit in (("cart_static", "breakaway force"), ("cart_coulomb", "kinetic friction"),
                         ("cart_viscous", "viscous friction"), ("pole_coulomb", "kinetic friction torque"),
                         ("pole_viscous", "viscous friction")):
    for _direction, _sign in (("positive", "+"), ("negative", "−")):
        HELP[f"simulator.{_quantity}_{_direction}"] = H(
            f"{_quantity.split('_')[0].capitalize()} {_unit} when moving in the {_sign} direction. "
            "Unset: the shared value (cart terms times the direction multiplier).",
            f"Stronger friction in the {_sign} direction (asymmetric plant).",
            f"Weaker friction in the {_sign} direction.")


def lookup(section: str, name: str) -> Help | None:
    """The explanation of ``section.name``, or None."""
    keys = [f"{section}.{name}"]
    if section == "d3po":
        keys.append(f"ppo.{name}")
    if section in ALGORITHM_SECTIONS and section not in ON_POLICY_SECTIONS:
        keys.append(f"offpolicy.{name}")
    if not section.startswith(("policy_protection", "simulator", "state_restarts", "multiobjective")):
        keys.append(name)
    for key in keys:
        if key in HELP:
            return HELP[key]
    return None


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (tuple, list)):
        return ", ".join(_format_value(item) for item in value) or "[]"
    return str(value)


def tooltip_html(section: str, name: str, *, label: str = "", unit: str = "", default: Any = None,
                 short: str = "", none_label: str = "", kind: str = "") -> str:
    """Rich-text tooltip: name, meaning, effect of increasing/decreasing, default."""
    item = lookup(section, name)
    parts = [f"<b>{escape(label or name)}</b> &nbsp;<code>{escape(name)}</code>"]
    what = item.what if item else short
    if what:
        parts.append(escape(what))
    if item:
        if item.up:
            parts.append(f"<b>▲ Increase:</b> {escape(item.up)}")
        if item.down:
            parts.append(f"<b>▼ Decrease:</b> {escape(item.down)}")
        if item.on:
            parts.append(f"<b>✓ On:</b> {escape(item.on)}")
        if item.off:
            parts.append(f"<b>✗ Off:</b> {escape(item.off)}")
        for choice, meaning in item.choices.items():
            parts.append(f"<b>{escape(choice)}:</b> {escape(meaning)}")
        if item.note:
            parts.append(f"<i>{escape(item.note)}</i>")
    if default is None and none_label and none_label != "not set":
        parts.append(f"<span style='color:#8a99ad'>Default: unset ({escape(none_label)})</span>")
    elif default is not None and kind not in ("yaml", "expression"):
        text = _format_value(default) + (f" {unit}" if unit else "")
        parts.append(f"<span style='color:#8a99ad'>Default: {escape(text)}</span>")
    return "<qt>" + "<br>".join(parts) + "</qt>"


__all__ = ["HELP", "Help", "lookup", "tooltip_html"]
