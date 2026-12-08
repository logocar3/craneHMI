# Cart-pole v4.3: changes and implementation brief

**Purpose:** implement independent actor/critic architectures and prioritized simulator-state restarts in a project with a structure similar to the PS600 cart-pole research application.

**Reference change:** PS600 research platform v4.2 → v4.3.0, verified on 22 November 2026.

**Audience:** an implementation agent with access to the target repository. This document is self-contained; the reference module names identify responsibilities and do not require an identical directory layout.

## 1. Task for the receiving agent

Implement both features through configuration, training, checkpoint/resume, evaluation, and the GUI:

1. Allow the actor and critics to have independently configurable hidden-layer lists. The requested new SAC configuration is actor `[64, 64]`, critics `[256, 256]`, actor learning rate `0.0001`, and critic learning rate `0.0003`.
2. Let training restart selected episodes from useful states actually visited earlier in the simulator. Preserve the complete physical/history/actuator context, use a configurable priority distribution, retain ordinary starts, and evaluate policies from ordinary starts exclusively.

First inspect the target code and map the responsibilities below to its modules. Implement missing behavior and adapt existing compatible behavior. If a listed algorithm, GUI framework, curriculum, or HPO system is absent, apply the relevant contracts to the components that exist; adding unrelated algorithms or replacing the application framework is outside this change.

Complete the implementation and meaningful verification. Report changed files, configuration examples, tests, and any capability that could not be implemented in the target repository. Do not describe a proposed field as implemented until its execution, persistence, and validation paths work.

### What changed in the reference implementation

| Area | Before | v4.3 behavior |
| --- | --- | --- |
| Architecture | One shared `hidden_sizes` list | Optional actor and critic overrides, with independent fallback to the legacy list |
| Training starts | Normal environment reset distribution | Optional mixture of normal starts and prioritized archived simulator states |
| Checkpoints | Existing learner, replay and simulator state | Also archive contents/RNG, active-row restart provenance and cumulative origin statistics |
| Evaluation | Independent normal-start episodes | Same start distribution, with explicit provenance checks for restart-enabled training |
| Training statistics | Combined episode statistics | Normal-start and archive-start returns/success reported separately |
| GUI | Existing run/configuration controls | New-run architecture/restart editor, parameter preview, and read-only restart diagnostics |
| Example configuration | Existing presets | Additional `research_sac_restarts.yaml`; old presets retain their original settings |

### Invariants to preserve

- Keep the existing calibrated physics, reward implementation, action scaling, observation layout, delays and integration behavior. The reference retains 500 Hz control and 2.25 N/V; derive these from configuration rather than introducing new constants into restart logic.
- Do not expose privileged simulator velocities or archive provenance to an actor that previously observed only measurements and their history.
- Keep independent learning and evaluation processes, immutable actor snapshots, the run manager, and the existing best actor/full-checkpoint pairing.
- Existing configurations without the new fields must retain their old meaning. If configuration hashes are persisted, preserve their canonical representation too.
- Choose architecture and restart settings when creating an experiment. Keep existing supported scalar optimization controls available during training.
- This feature does not change SAC's objective, implement prioritized experience replay, or add policy distillation.

## 2. Terminology and design rationale

The appropriate term is **restart distributions**, here implemented as a **prioritized restart distribution** over an archive of visited simulator states. Ordinary replay reuses recorded transitions; a restart creates new transitions from a saved state using the current policy.

Tavakoli et al., *Exploring Restart Distributions*, describes resetting from past observations to improve exploration and notes compatibility with on-policy and off-policy methods. It also warns that changing the starting distribution can change preferred policies within a restricted policy class. This supports using a normal-start mixture and evaluating the original task independently. [R1]

Go-Explore supplies a related archive-and-return idea. This implementation is a smaller mechanism integrated with the existing learner; it does not reproduce the complete Go-Explore exploration and robustification system. [R2]

The quality score, state cells, visit penalty, default probabilities and compatibility rules below are application design choices. They are not published optimal settings or evidence that this cart-pole will converge faster.

## 3. Discover the target architecture before editing

Locate these responsibilities and write down their target equivalents:

| Responsibility | Reference location |
| --- | --- |
| Typed algorithm settings, live-field whitelist | `cartpole_rl/research/algorithm_configs.py` |
| Experiment parsing, validation, canonical serialization | `cartpole_rl/research/config.py` |
| Actor/critic construction and optimizer state | `sac.py`, `ppo.py`, `td3.py`, `tqc.py`, `lexicographic_sac.py` |
| Batched environment, histories, partial reset | `torchrl_env.py` |
| Simulator physical state, actuator queue and per-episode parameters | Existing simulator owned by the environment |
| Collection, reward edits, stages, checkpoint orchestration | `runner.py` |
| Actor-only evaluation and recorded episodes | `evaluator.py`, `benchmark_evaluation.py` |
| Stage/ADR qualification and best-pair promotion | `runner.py`, `adaptive_evaluation.py`, `adaptive_runtime.py`, `best_checkpoints.py` |
| Automatic hyperparameter search | `hpo.py`, `hpo_config.py` |
| New-run settings and monitoring | `viewer.py` and its dialogs |

Check the angle convention: the reference uses `phi = 0` for upright. Also identify the action dimension, observation construction, horizon semantics, history validity, sampled versus fixed physical parameters, and every RNG stream. If the target uses a different convention, adapt the formulas and tests explicitly.

## 4. Feature A: independent network architectures

### 4.1 Configuration and backward compatibility

Add these optional fields to each supported algorithm's settings:

```yaml
algorithm: sac
sac:
  hidden_sizes: [128, 128]          # Existing fallback remains valid.
  actor_hidden_sizes: [64, 64]
  critic_hidden_sizes: [256, 256]
  actor_learning_rate: 0.0001
  critic_learning_rate: 0.0003
```

Resolution must be independent for each family:

```python
def resolved_hidden_sizes(settings, role):
    assert role in {"actor", "critic"}
    widths = getattr(settings, role + "_hidden_sizes", None)
    if widths is None:
        widths = settings.hidden_sizes
    validate_nonempty_positive_integer_list(widths)
    return tuple(widths)
```

An empty list is invalid; it is not a request to fall back. Reject booleans, zero/negative widths, fractional widths, strings in the serialized schema, and unsupported container types. The GUI may parse human-readable text into a valid list before schema validation.

Examples:

| Authored settings | Actor | Critics |
| --- | --- | --- |
| Only `hidden_sizes: [128, 128]` | 128 × 128 | 128 × 128 |
| `hidden_sizes: [256, 256]`, actor override `[64, 64]` | 64 × 64 | 256 × 256 |
| Both new fields present | Explicit actor list | Explicit critic list |

Normalize lists to the project's internal immutable representation. In Python dataclasses, add the new fields as keyword-only if positional construction was previously supported; do not shift the old positional parameters.

Omit absent/null override fields from canonical serialization. Omit the default-disabled restart block discussed later as well. Otherwise a previously unchanged experiment may acquire a different configuration hash merely because new defaults were introduced.

### 4.2 Network construction

Use a shared, tensor-free helper module for architecture resolution and preview. Every construction path must use it: training, target-network creation, actor export, checkpoint reconstruction, GUI previews, and any algorithm-specific factory.

| Algorithm | Actor widths control | Critic widths control |
| --- | --- | --- |
| SAC | Stochastic actor | Both scalar Q-networks |
| TD3 | Deterministic actor and its target | Both Q-networks and their targets |
| TQC | Stochastic actor | Every quantile critic and its target |
| PPO | Stochastic actor | State-value network |
| Lexicographic SAC | Stochastic actor | Every reward and cost critic and corresponding target |

Each critic has independent learned weights. In v4.3, critics share the configured critic topology; there are no separate Q1/Q2 width fields. Preserve the existing output heads, activation functions, distribution transforms, target-update rules and loss implementations.

Build optimizers from the correct parameter groups. Verify that actor and critic tensors are not accidentally shared. Target networks must match their corresponding online networks and retain the existing gradient-free behavior.

### 4.3 Parameter-count preview

For dense layer widths `[d_in, *hidden, d_out]`, including biases:

```python
parameters = sum((left + 1) * right
                 for left, right in zip(widths, widths[1:]))
```

Derive `d_in` from the actual observation schema. In the reference, a scalar stochastic policy has two outputs, while TD3 has one. Q-networks consume observation plus action; PPO's value network consumes observation only. TQC's critic head has `num_quantiles` outputs.

For the requested SAC setup with exactly 67 observation inputs:

| Network | Dimensions | Parameters |
| --- | --- | ---: |
| Actor | 67 → 64 → 64 → 2 | 8,642 |
| Q1 | 68 → 256 → 256 → 1 | 83,713 |
| Q2 | 68 → 256 → 256 → 1 | 83,713 |
| Both target critics | Same as Q1 and Q2 | 167,426 additional |

Automatic SAC temperature tuning adds one trainable scalar in the reference. Do not hardcode 67 inputs, one action, a two-output stochastic head, or a fixed critic count when adapting this to another project. Parameter counts are not inference-time measurements.

### 4.4 Snapshots, resume, live edits and HPO

Actor-only snapshots must store the resolved actor architecture, observation specification and actor weights. In the reference this remains `actor_spec.hidden_sizes`; it must contain the actor override rather than the legacy shared setting. Replay/evaluation must construct the actor without loading critic weights.

Full checkpoints retain both declared architecture fields and all existing networks, target networks, optimizer state and replay/rollout state. Validate configuration compatibility before loading tensors. The reference pins normalized saved settings and experiment identity, not just effective tensor dimensions: adding an explicit override equal to an inherited width can still change identity. Preserve the project's existing strict resume rules and test legacy absent-field hydration.

Reject architecture edits through the live optimization API. Existing scalar learning rates remain live-editable. Exclude width lists from a scalar HPO search schema; each candidate continuation must retain one architecture. Comparing architectures requires separate new runs/studies unless the target already has an explicit architecture-search protocol.

No automatic padding, truncation, partial model loading, or silent reinitialization is part of this change. Resizing an already trained policy would require a separate transfer/distillation feature.

## 5. Feature B: restart configuration

Add a top-level, strictly validated `state_restarts` settings object. The following contains all 18 fields and their class defaults; **the feature is disabled unless explicitly enabled**:

```yaml
state_restarts:
  enabled: false
  probability: 0.25
  capacity: 2048
  capture_every_transitions: 5000
  max_candidates_per_capture: 16
  warmup_transitions: 10000
  min_remaining_seconds: 2.0
  extra_clearance: 0.02
  cell_widths: [0.05, 0.5, 0.2617993877991494, 1.0]
  quality_weights: [1.0, 0.25, 0.1, 0.1]
  position_scale: 0.2
  velocity_scale: 1.0
  angular_velocity_scale: 3.0
  min_quality: 0.15
  priority_exponent: 1.0
  visit_penalty: 0.5
  uniform_fraction: 0.2
  seed: 1337
```

The new example preset overrides `enabled: true` and `priority_exponent: 2.0`. Do not confuse these preset choices with the class defaults.

| Field | Contract and units |
| --- | --- |
| `enabled` | Boolean; instantiate the training runtime only when true |
| `probability` | Finite value in `[0, 1)`; probability of trying an archived start after an ordinary reset |
| `capacity` | Integer 1–100000; maximum archived cell representatives |
| `capture_every_transitions` | Positive integer; aggregate environment transitions between capture opportunities |
| `max_candidates_per_capture` | Integer 1–1024; maximum individual snapshots copied per capture |
| `warmup_transitions` | Nonnegative integer; no archive capture or selection before this count |
| `min_remaining_seconds` | Positive finite time; complete success-window requirement also applies |
| `extra_clearance` | Nonnegative finite metres inside the existing operating boundary |
| `cell_widths` | Four positive finite values for x [m], v [m/s], wrapped phi [rad], omega [rad/s] |
| `quality_weights` | Four nonnegative finite weights, in uprightness/centering/low-v/low-omega order; finite positive total |
| `position_scale` | Positive finite metres |
| `velocity_scale` | Positive finite m/s |
| `angular_velocity_scale` | Positive finite rad/s |
| `min_quality` | Finite value in `[0, 1]` |
| `priority_exponent` | Nonnegative finite quality exponent |
| `visit_penalty` | Nonnegative finite exponent penalizing repeated selections |
| `uniform_fraction` | Finite value in `[0, 1]`; uniform fraction of archive selection, separate from normal-start probability |
| `seed` | Integer 0 through `2**63 - 1`; archive RNG offset |

Reject unknown fields, nonfinite values, and booleans used as numeric settings. The reference uses an independent sampler RNG seeded with `(training_seed + state_restarts.seed) % 2**63`.

Count capture/warm-up intervals in **aggregate transitions**, not optimizer updates or single-environment elapsed steps. Batched collection rounds capture opportunities to vector-step boundaries. There is no archive work in the feature-disabled path.

Validate that every effective scheduled environment leaves room for genuine history plus a full remaining balancing window. Use the task's effective success settings, including constrained-mode overrides. Reject extra clearance that eliminates the nominal interior region. Eligibility must still check actual per-episode sampled limits.

## 6. Full-state snapshot and restore contract

Provide per-row environment methods equivalent to:

```python
def restart_context(self) -> str: ...
def capture_restart_state(self, row: int) -> dict: ...
def validate_restart_state(self, snapshot: dict, *, require_current_ranges=True) -> bool: ...
def restore_restart_state(self, row: int, snapshot: dict, *, return_output=True): ...
```

Keep a simulator restart snapshot separate from a full learner-resume snapshot. They have different RNG and accounting semantics.

### 6.1 What the archive stores

| Category | Required information | Exact reference fields |
| --- | --- | --- |
| Physical state | Cart position/velocity, pole angle/angular velocity | `state = [x, v, phi, omega]` |
| Measurements | Current measured/quantized sensor values | `measurement` |
| Friction/contact | Flags and state needed by the integrator | `rail_hit`, `clearance_violation`, `friction_force`, `sticking` |
| Actuation | Commands, applied force, selected delay, pending inputs | `last_commanded_force`, `last_applied_force`, `input_delay_samples`, `_queue` |
| Dynamics draw | Every actual per-episode sampled parameter | `_episode_parameters`, `episode_friction_scale`, `episode_range_version` |
| Policy context | Raw measurement/action history and indexing | `_frames`, `_actions`, `_cursor`, `_last_action` |
| Reward context | Full-rate historical reward inputs and validity | `_reward_frames`, `_reward_history_valid` |
| Time | Original elapsed control-step count | `_steps` |
| Identity | Schema version, task-context fingerprint, source episode | `version`, `context`, `source_episode_id` |

Archive metadata additionally stores a unique archive ID, cell, quality, visit count, aggregate source transition and original start step.

Store detached CPU copies with the batch-row dimension removed. Copy only selected rows. Add any other state required by the target simulator, such as actuator lag or a recurrent observer; the list above is the reference implementation's complete state, not permission to omit extra target-specific dynamics.

### 6.2 Capture eligibility

A candidate must be nonterminal, finite, boundary-compliant, supported by current physical ranges, and past synthetic reset-history padding.

Define:

```python
history_steps = max(raw_history_length - 1, reward_history_steps)
required_seconds = max(min_remaining_seconds,
                       success_hold_seconds + control_dt)
required_remaining_steps = ceil_to_control_grid(required_seconds / control_dt)
```

Require:

```python
elapsed_steps >= history_steps
reward_history_valid >= reward_history_steps
horizon_steps - elapsed_steps >= required_remaining_steps
abs(x) < sampled_position_limit - operating_clearance - extra_clearance
```

Use rounding consistent with the environment's integer control grid, including its small floating-point tolerance. In the reference, `raw_history_length - 1 = (history_length - 1) * history_stride`.

The extra control sample before the success window prevents collecting an entry already inside that final balancing window. Initial configuration validation checks whether at least one eligible elapsed step can exist. In the reference it uses a minimum history span of at least one step.

### 6.3 Validate before mutating live state

Validate exact schema fields/version/context, tensor shapes and dtypes, CPU storage, finite floating values, history cursor, history-validity count, clock range, boundary flags and position, delay/queue consistency, sampled parameters, and source range-version validity. Convert parameter bounds to the stored parameter dtype before comparison so a valid float32 boundary draw is not rejected by Python-float rounding.

For archive loading, validate sampled draws against the full allowed envelope. Before selecting/restoring a row, validate against the current allowed ranges. A stored entry that is temporarily outside current ranges can remain in the archive.

### 6.4 Restore only immediately after an ordinary reset

The receiving row must have just completed a normal reset, have step count zero, and not be done. Then:

1. Validate the entire selected snapshot before writing live tensors.
2. Restore its actual sampled parameters and simulator buffers.
3. Recompute derived physical coefficients and any relevant friction-path eligibility flags.
4. Restore current measurement, policy/reward histories, queue, history cursor, last action and original elapsed step.
5. Keep the new normal reset's RNG streams/counters and new episode identity.
6. Reset suffix accounting as described below.
7. Rebuild the current observation without resampling measurements or inventing history.

Do not copy the archived episode's seeds or RNG counters into an ordinary archive restart. A full learner resume, in contrast, restores all live RNG streams exactly.

### 6.5 Preserve the clock; restart only the accounting

If a state was captured at 7 seconds in a 12-second task, it has 5 seconds remaining after restoration. Preserve the time feature if the actor already observes one. Do not add a new time input solely as part of this port without handling architecture compatibility separately.

Reset accumulated episode return, balanced-step totals, episode-success and done/terminated/truncated flags. Initialize hold and maximum-hold counters from whether the restored initial sample is within the goal; do not credit its earlier hold duration. Initialize minimum-clearance tracking from the restored physical position.

The archive return is the **sum over the remaining suffix**, not the original full-episode return. Existing numerical derivative rewards must immediately use the restored genuine preceding samples. This includes control-jitter penalties computed from recent derivatives; zero-padding the reward history at an archive restart would change the task.

## 7. Archive quality, diversity and priority

### 7.1 Physical quality

For the reference convention where `phi = 0` is upright:

```python
features = [
    (1 + cos(phi)) / 2,
    exp(-abs(x) / position_scale),
    exp(-abs(v) / velocity_scale),
    exp(-abs(omega) / angular_velocity_scale),
]
quality = sum(w * f for w, f in zip(quality_weights, features)) / sum(quality_weights)
```

Reject candidates below `min_quality`. Physical velocity can help select simulator states without becoming a policy input. The score is independent of the editable scalar reward and does not choose states using an estimated maximum Q-value.

### 7.2 Cells and representative replacement

Compute the cell from `(x, v, wrap(phi), omega)`, using `floor(component / cell_width)` for each component. Use one consistent wrap interval; v4.3 uses `[-pi, pi)`.

Store one representative per cell. Replace an existing representative only if the new quality is higher, or if equal quality has an earlier elapsed step. Within a capture batch, new cells get first opportunity, then higher quality; the reference breaks remaining ties by row index. Consider at most one candidate per cell in that capture and copy at most `max_candidates_per_capture` snapshots.

### 7.3 Sampling and bounded capacity

For entry `i`, with quality `q_i` and visit count `n_i`:

```python
log_weight = (
    priority_exponent * log(min(1.0, q_i + 1e-8))
    - visit_penalty * log1p(n_i)
)
weight = exp(max(-700.0, log_weight))
```

On each eligible reset, first draw the normal/archive mixture coin using `probability`. On an archive choice, select uniformly with probability `uniform_fraction`; otherwise select in proportion to current weights. Increment the selected entry's visit count. Use ordinary reset when no compatible entry is available.

At capacity, compare a new-cell candidate's weight, with zero visits, against the lowest incumbent weight. Reject a lower-weight candidate. Admit equal or higher weight; on a tie retire the oldest tied incumbent by archive ID. Compare **weight to weight**, not raw quality to weight. Test the case `priority_exponent = 0`, which removes quality weighting but must still allow turnover among equal-priority cells.

The mixture probability is not a promise that exactly 25% of a finite run's episodes or transitions will be archived. Warm-up, eligibility and randomness affect the realized proportions; archived continuations are usually shorter.

### 7.4 Performance requirements

- Capture at the configured aggregate interval, not every physical integration substep.
- Copy a bounded number of rows; never snapshot/deepcopy the full batched environment every control tick.
- Store archive tensors on CPU and transfer only selected rows to the simulator device.
- Cache compatible entries by context, current ranges and range version. Invalidate on entry changes, archive load, context changes, or changed ranges/version.
- Refresh eligibility using scalar parameter bounds and counters; fully validate the chosen snapshot before mutation.
- Do not evaluate all archived states through the critic every training step.

Archive selection can still cause CPU/GPU synchronization. Do not claim zero overhead or a CUDA speedup without measurement.

## 8. Context identity and adaptive randomization

Separate **task compatibility** from **current-domain eligibility**.

Task context includes nominal simulator configuration, numeric dtype, observation/history layout, time conventions, horizon, success settings, reward definition/revision, fixed randomization, and the full allowed adaptive-randomization envelope. A generic archive may also accept an explicit external context identifier. Do not inject a stage index indiscriminately when stages have compatible state semantics.

Exclude the current ADR range version and the changing current bounds for adaptive parameters from task identity. When forming the fingerprint, replace those current bounds with their allowed envelope while retaining non-adaptive fixed randomization.

Consequences:

| Change | Required behavior |
| --- | --- |
| Compatible ADR expansion | Keep entries; newly supported entries can become eligible |
| ADR contraction | Keep entries; draws outside current bounds become ineligible |
| Changed physical constants, observation/history schema, horizon or success rules | Clear incompatible archive entries |
| Reward definition or revision changes | Clear incompatible entries; reset partial-episode accounting with the existing reward-update procedure |
| Scalar optimizer learning-rate update | Keep compatible archive and live simulator state |
| Compatible stage transition with unchanged task semantics | Archive may remain; reset row provenance if the environment was reset |

Restore the original sampled friction, delay, mass, force limit, noise settings and other draws. Do not resample dynamics while preserving history produced under different dynamics. Record the saved source range version and the current selection range version separately.

This creates a training mixture over state-and-dynamics combinations that is generally **not uniform over the current ADR parameter range**. Ordinary resets may be uniform; priority-selected archived starts are biased. Independent normal-start evaluation remains the task-comparison standard.

## 9. Collector integration: order is essential

Use a learner-only orchestration object, such as `StateRestartRuntime`, around the archive. It owns active-row origin labels and statistics. Do not put training restarts in the general evaluation reset path.

The following is semantic pseudocode. Adapt the container APIs while preserving the order:

```python
observation = clone(current_observation)
action, policy_extras = choose_action(observation)
following = env.step(action)

# Labels belong to the episode producing this real transition.
following.restart_origin = current_origin
following.restart_start_step = current_start_step
following.restart_source_transition = current_source_transition

compute_or_attach_reward_context_and_constraint_costs(following)
account_completed_normal_start_constraint_costs(following)

# Clone now; reset/restore may otherwise overwrite tensor views.
retain_real_transition(observation, action, policy_extras, clone(following))
update_statistics_by_origin(following)
archive.capture_if_due(env, aggregate_transitions + num_envs)

done_mask = clone(following.done)
current = env.reset_done(following)
mark_reset_rows_as_normal(done_mask)

events = archive.try_restore(env, done_mask, aggregate_transitions + num_envs)
mark_selected_rows_as_archived(events)
if events:
    current = env.current_output()

reset_per_episode_exploration_helpers(done_mask)
aggregate_transitions += num_envs
```

Retaining a transition may mean cloning it into a pending rollout list; immediate replay-buffer insertion is unnecessary. Preserve existing reward-history refill rules when those intentionally defer capture after a reward edit.

Never insert the reset jump into replay. The completed episode's terminal `next_observation` must remain the true terminal observation. Only the subsequent transition starts from the archived observation. Preserve PPO's policy extras/ordered rollout and proper episode boundary in GAE. Preserve established termination/truncation bootstrapping semantics; in the reference, the task has a real finite horizon and archive restarts do not create extra remaining task time.

Use the normal reset before archive restoration to establish fresh episode IDs and RNG streams. Reset held-random-action or similar per-episode exploration helpers as for an ordinary episode. Do not alter active neighboring rows.

Reference transition provenance is stored under `next`:

```text
restart_origin             bool: false normal, true archive
restart_start_step         int64: 0 normal, archived original elapsed step otherwise
restart_source_transition  int64: -1 normal, archive capture transition otherwise
```

These are replay/diagnostic metadata, not actor observations.

## 10. Evaluation, best policies, curricula and constraints

### 10.1 Independent evaluation

Never create or consult a restart archive in independent evaluation, policy replay evaluation, fixed benchmarks, stage qualification, ADR distribution/frontier checks, best/latest comparison, HPO tuning evaluations, or HPO confirmation evaluations.

Publish:

```yaml
start_distribution: normal_only
archive_restarts_used: 0
training_uses_state_restarts: true  # Describes the source learner.
```

Require explicit normal-start evidence when qualifying policies from a restart-enabled experiment. The reference helper accepts a mapping only if `start_distribution == "normal_only"` and `archive_restarts_used` has exact integer type and equals zero. A boolean or missing field is not valid proof.

Bind the normal-start requirement into evaluation requests/results alongside existing immutable actor identity, configuration/reward identity, seed, freshness and completion checks. The origin fields supplement those checks; they do not replace them. ADR must validate every required evaluation group before advancing or changing ranges. Preserve compatibility for historical evaluations from feature-disabled runs according to existing schema rules.

A fixed benchmark can clear its own restart settings because restarts do not define the evaluation task, while retaining `training_uses_state_restarts` as source provenance. Never use archive-start training success to promote a best actor or qualify a stage.

### 10.2 Constrained lexicographic SAC

Archived suffix transitions may train reward and cost critics. However, automatic constraint multiplier updates must use completed **normal-start episodes only**:

```python
dual_ended = done & ~current_restart_origin
completed_cost_sum += (episode_costs * dual_ended[:, None]).sum(0)
completed_cost_count += dual_ended.sum()
```

Use these totals with the existing multiplier-update implementation; a zero count remains a no-op. Clear per-episode cost accumulators for all completed rows, including archive-origin rows. Do not count an easier archived continuation as a completed execution of the original constrained task.

The reference archive eligibility preserves the complete final balancing window, but normal-start qualification remains required. Finite evaluation evidence is not a guarantee of zero violations in future episodes.

## 11. Checkpoints and exact continuation

Full learner checkpoints must include:

- Existing networks, targets, optimizers, temperature, update counters, replay/rollout state and ordinary simulator continuation state.
- Archive schema/settings, CPU snapshots, cells, quality, visits, IDs and source metadata.
- Archive sampler state/effective seed, next archive ID, next capture transition and archive counters.
- Task-context identity and optional external context identifier.
- Active-row origin, archive start step and source transition.
- Cumulative normal/archive totals and start counts.
- Context-reset/discarded-partial-episode counters and last restart provenance.

The reference full-checkpoint key is `state_restart_state`. Add the complete restart settings to resume semantics, so an ordinary run cannot silently become a restart-enabled run during resume. Instantiate/load the restart runtime after restoring the simulator, allowing validation against its active state and ranges.

Normalize archive tensors back to CPU even if the enclosing checkpoint was loaded with a GPU `map_location`. Validate version/settings, capacity, unique IDs/cells, nonnegative integer counters, shapes/dtypes, finite values, clocks, physical bounds, parameter envelopes and quality recalculated from the saved physical state before installing archive state. Rebuild compatibility caches after loading.

For active-row provenance, require that start steps are not ahead of the live simulator clock. Normal rows have start step zero/source `-1`; archived rows have positive start steps and nonnegative source transitions. Keep cumulative counts internally consistent.

**Exact continuation has a precise meaning:** when all required replay and live state are saved, the next simulator transitions, sampler selections and optimizer updates must match an uninterrupted run under the same deterministic runtime. The reference preserves cumulative telemetry but deliberately clears per-log-window interval counters on load; `last_capture` is not checkpointed. Do not promise identical log-window plot points or wall-clock timestamps.

If the application supports a non-exact resume that resets environments or omits replay, retain that distinction visibly. Do not report exact learning continuation without the required saved state. HPO resource-level continuation must include the archive and sampler alongside the existing full learner state.

When testing continuation, compare used replay entries rather than unused allocated capacity, which can contain uninitialized values. Account for framework-specific parameter storage when checking targets; functional target tensors are not necessarily returned by an ordinary module `.parameters()` iterator.

## 12. Metrics and GUI

### 12.1 Separate training distributions

Maintain cumulative and current-log-interval totals for normal and archived origins: transitions, completed episodes, sum of episode returns, successes, and boundary failures. Calculate means/rates only when completed episodes exist; report unavailable values as null rather than fabricated zero performance.

Reference status shape:

```text
status.state_restarts
  enabled, method, probability, archive_size, capacity
  normal:  transitions, episodes, successes, boundary_failures,
           mean_return, success_rate, boundary_rate
  archive: same fields
  normal_starts, archive_starts
  archive_start_episode_fraction, archive_transition_fraction
  context_resets, discarded_partial_episodes
  last_restart
  evaluation_start_distribution = "normal_only"
  archive_return_semantics = "remaining episode suffix only"
```

`last_restart` includes the archive/source episode IDs, source aggregate transition, source/current range versions, original start step, start seconds, remaining seconds and current learner transition.

When restarts are enabled, retain normal-start meaning for existing `training/episode_return` and `training/final_success_rate` plots. Add `training/archive_episode_return`, `training/archive_final_success_rate`, normal/archive completed-episode counts, and detailed `state_restarts/normal/*` / `state_restarts/archive/*` metrics. Overall transition reward can still describe all collected training transitions; label it accurately.

Distinguish archive **episode-start fraction** from archive **transition fraction**. The latter can be smaller because suffixes are shorter. Resetting a task/reward discards partial-episode accounting; it must not award success to an abandoned episode. Compatible archive entries may survive that reset if the task identity permits it.

### 12.2 New-experiment editor

Add **Networks and state restarts…** under the training controls. Provide:

- Actor hidden layers and critic hidden layers; label the second field **Value hidden layers** for PPO.
- Human-readable comma/space/array input, parsed into strict lists. Blank means inherit `hidden_sizes`.
- A tensor-free preview with actual input dimension, actor parameters, each critic/value count and training-only target counts.
- Restart enablement, probability, capacity, capture interval, warm-up and minimum remaining time.
- The full editable YAML for all advanced settings.
- **Validate / preview**, **Save copy…**, and **Use for new experiment**.

Merge only form fields that actually changed into the current YAML draft. Do not round and rewrite untouched high-precision values, or overwrite later YAML architecture edits with stale form values. Offer an explicit reload-from-YAML action. Editing either surface invalidates the old preview/saved-draft state until validated again.

Save to a new configuration filename without overwriting the source or an existing file. Verify the selected saved file still matches the validated draft. Selecting the new configuration must not start a learner automatically.

Prevent architecture/restart changes for a launched, saved or resumed destination. An already open editor must become read-only if its destination becomes locked. Drafting a future experiment can coexist with a running learner, but the existing run manager still governs launch admission.

### 12.3 Restart diagnostics

Add a read-only **State restarts** panel showing current aggregate step, archive occupancy, requested probability, actual start/transition fractions, normal/archive completed episodes and transitions, successes, success rates, mean returns, and latest restart provenance.

The panel reads immutable/status data only. Switching tabs, inspecting a policy, or opening this panel must not step or reset the learner's simulator or alter replay. Keep normal GUI timer/dialog/plot shutdown cleanup. Illustrative screenshots must identify illustrative data.

## 13. Reference module changes

Use this as a responsibility map. The port need not reproduce these exact filenames.

### New production modules

| Module | Responsibility |
| --- | --- |
| `network_architectures.py` | Resolve/validate architecture fields and calculate previews without Torch/Qt allocation |
| `restart_config.py` | Strict typed restart settings and defaults |
| `state_restarts.py` | `PrioritizedRestartArchive`: capture, priority, compatibility, selection, checkpoint state |
| `restart_runtime.py` | Learner orchestration, per-row provenance, origin metrics and resume |
| `evaluation_origins.py` | Explicit normal-start qualification evidence |
| `new_run_gui.py` | New-experiment editor and YAML/form integration |

### Modified production modules

| Modules | Change |
| --- | --- |
| `algorithm_configs.py`, `config.py` | Optional architecture fields, restart schema, validation and canonical backward compatibility |
| `sac.py`, `ppo.py`, `td3.py`, `tqc.py`, `lexicographic_sac.py` | Separate network construction, actual actor export specification and saved settings |
| `torchrl_env.py` | Per-row full-state capture/validation/restore and task identity |
| `runner.py` | Runtime lifecycle, collection ordering, provenance, live-edit/stage integration, checkpoints, metrics and normal-only constraint statistics |
| `evaluator.py`, `benchmark_evaluation.py` | Normal-start evidence and source-training provenance |
| `adaptive_evaluation.py`, `adaptive_runtime.py` | Bind and check normal-start evidence in adaptive gates |
| `best_checkpoints.py` | Reject invalid-origin qualification for restart-enabled captures |
| `hpo.py`, `hpo_config.py` | Preserve topology/archive continuation, validate benchmark origin and exclude widths from scalar search |
| `viewer.py` | Editor entry point, run locking and read-only origin diagnostics |
| `__init__.py` | Release version |

The reference did not require changing the scalar/batched physics equations, reward-history evaluator, recorded replay format implementation, or original presets. Existing snapshot utilities already supported actor specifications; agent construction now supplies the correct actor widths. Inspect the target's utilities before changing their format unnecessarily.

New supporting files include `configs/research_sac_restarts.yaml`, three user guides, a GUI screenshot renderer, a bounded workflow-verification script, and five focused test modules listed below.

## 14. Example experiment and implementation order

### 14.1 New preset

Create a complete new preset by copying a suitable current experiment and adding the two features. In the reference, `research_sac_restarts.yaml` derives from the existing adaptive-friction preset and sets:

```yaml
algorithm: sac
sac:
  actor_hidden_sizes: [64, 64]
  critic_hidden_sizes: [256, 256]
  actor_learning_rate: 0.0001
  critic_learning_rate: 0.0003
state_restarts:
  enabled: true
  probability: 0.25
  priority_exponent: 2.0
training:
  total_transitions: 100000000
```

This is a merge fragment, not a complete simulator/task YAML. Include the complete validated configuration in the actual preset. The reference retains 500 Hz, 2.25 N/V and its existing editable ADR curriculum. Do not silently replace a different target repository's calibrated geometry, reward, delay schedule, success rules or friction values with unrelated defaults.

### 14.2 Suggested implementation sequence

1. Inventory target interfaces and capture a baseline regression result and existing configuration identities.
2. Implement shared architecture resolution, strict validation and backward-compatible serialization.
3. Wire all available learner factories, targets, optimizers, actor export and resume; verify actual parameters and next-update continuation.
4. Implement the per-row environment snapshot API and physical/history/noise equivalence checks before adding archive selection.
5. Implement bounded archive selection, eligibility, context/range handling and archive RNG persistence.
6. Integrate the learner runtime in the collector with real-transition retention before reset, per-origin telemetry and checkpoint state.
7. Wire reward/stage resets, constrained statistics, independent evaluation, best selection and HPO/ADR consumers where present.
8. Add the new-run editor and read-only diagnostics, reusing existing process and file-ownership infrastructure.
9. Add a complete new preset and user documentation. Run focused integration checks followed by the applicable complete suite.
10. Deliver code and evidence, explicitly distinguishing successful software checks from learning-performance claims.

## 15. Acceptance tests and definition of done

These tests address the main correctness risks. Adapt APIs and fixtures to the target rather than copying tests that merely repeat implementation expressions.

### A. Architecture and compatibility

- [ ] Neither override, actor-only override, critic-only override and both overrides resolve correctly.
- [ ] YAML/JSON round trips preserve configuration meaning and historical hashes when optional fields are absent.
- [ ] Invalid widths are rejected before network allocation; legacy positional constructors remain compatible if supported.
- [ ] Actual actor/critic/target parameter counts match the preview for every available algorithm, history layout and output head.
- [ ] Actor and critic parameter storage are independent; targets have the correct topology and gradient behavior.
- [ ] Real optimizer updates change both appropriate network groups with finite metrics.
- [ ] Actor-only export/reload produces identical deterministic actions without critic weights.
- [ ] A full checkpoint reproduces the next update; architecture-changing resume is rejected before loading.
- [ ] Live edits reject architecture fields; scalar HPO keeps architecture fixed and rejects unsupported width-list search.

### B. Environment restoration and archive

- [ ] With deterministic dynamics, an archived row produces the expected next state, observation, delayed input and derivative-based reward after restoration.
- [ ] Neighboring vector rows remain unchanged.
- [ ] Restored observation/action/reward histories and cursors match; the original elapsed clock is retained.
- [ ] New normal-reset RNG/episode identity survives archive restoration; subsequent noise need not repeat the archived episode's future.
- [ ] Terminal, nonfinite, boundary-adjacent, insufficient-history and insufficient-remaining-time states are rejected.
- [ ] Delay queue size, sampled delay and all parameter draws are compatible before mutation; malformed snapshots leave live rows unchanged.
- [ ] Capacity, per-capture copy limit, one representative per cell and equal-quality earlier-time replacement are enforced.
- [ ] Weight-based eviction works at `priority_exponent = 0`; repeated visits reduce priority when configured.
- [ ] Archive sampler state resumes reproducibly.
- [ ] ADR contraction excludes an out-of-range entry and later expansion can re-admit it without changing stored dynamics.
- [ ] Reward/incompatible task changes invalidate entries; an optimizer-only change preserves them.
- [ ] Loading via GPU map-location restores archive storage to CPU and validates it.

### C. Training, evaluation and accounting

- [ ] Real short training uses both normal and archive origins and performs optimizer updates.
- [ ] Replay retains the true final transition before reset; there is no reset jump transition.
- [ ] PPO rollouts, when supported, retain the correct log-probability/value extras and episode boundaries.
- [ ] Provenance belongs to the episode producing each transition, with correct start/source steps.
- [ ] Full save/resume reproduces the next collected transitions, selections and updates, including active archived rows.
- [ ] Normal-start and archive-start return/success statistics remain separate; unavailable means are null.
- [ ] Task resets discard partial-episode success accounting correctly.
- [ ] Constrained multipliers consume completed normal-start costs only, while archived costs still reach critics.
- [ ] An independent evaluator starts at normal time zero and never invokes archive restoration; recorded total reward matches its evaluation result.
- [ ] Evaluation and replay inspection do not mutate the learner, optimizer, replay, simulator, RNG or archive.
- [ ] Missing/invalid archive-origin qualification evidence cannot advance a restart-enabled gate, promote a best pair or rank a result where the requirement applies.
- [ ] Existing actor/configuration identity, seed/freshness/completion checks still run.
- [ ] A real multi-resource HPO candidate, if supported, continues architecture, optimizer, replay, simulator and archive state; tuning and confirmation evaluate normal starts.

### D. GUI and release

- [ ] Width parsing and parameter preview use the same validated settings as actual construction.
- [ ] Form/YAML merge preserves untouched precision and advanced settings; editing invalidates stale validation.
- [ ] Save-copy does not overwrite source/existing files; selecting a draft does not launch training.
- [ ] Saved/resumed/launched-run locks apply even if the dialog was already open.
- [ ] Origin metrics display correctly without direct access to mutable learner objects.
- [ ] Tab switching and normal GUI shutdown exit cleanly.
- [ ] Original calibrated physics and existing presets are unchanged unless a specific target integration requires a documented change.

Reference focused tests:

```text
tests/test_network_architectures.py
tests/test_state_restarts.py
tests/test_restart_training.py
tests/test_restart_hpo.py
tests/test_new_run_settings_gui.py
```

Reference commands, when running inside the reference project with its dependencies installed:

```bash
python -m pytest tests/test_network_architectures.py tests/test_state_restarts.py tests/test_restart_training.py tests/test_restart_hpo.py tests/test_new_run_settings_gui.py
python scripts/verify_network_restarts.py --output diagnostics/new_restart_verification
python -m pytest tests -q
```

Choose a fresh output directory for the workflow script. It preserves prior evidence. Use the platform's offscreen Qt setting for headless GUI tests when needed, and inspect the process exit code rather than only the count of passing assertions.

## 16. Reference verification, limitations and sources

### 16.1 What was verified in v4.3

The completed reference suite passed **917 tests and 3,097 subtests**, with three platform-dependent skips, zero failures/errors and normal process exit. The skips require native Windows file-sharing behavior or actual CUDA hardware. This is evidence for the supplied reference release; a port must run its own tests.

A real bounded CPU workflow collected 272 original transitions, performed 68 SAC updates, selected archived states nine times and retained eight cells. A checkpoint at 256 transitions reproduced the following 16 transitions and archive state exactly after resume. A separate evaluator process ran while training continued, evaluated two ordinary-start episodes, and recorded a 41-sample replay beginning at time zero. Evaluation and replay reading left learner state unchanged.

That small workflow used an 8-unit actor and 16 × 16 critics to keep the check inexpensive. The requested 64 × 64 / 256 × 256 parameter counts are verified separately. The original and resumed branches together generated 288 new training transitions; do not mislabel this as a full training experiment.

Reference evidence lives in `diagnostics/v43_test_summary.json`, `diagnostics/v43_process_result.json`, `diagnostics/v43_tests.xml`, and `diagnostics/v43_workflow/summary.json`. User guides are `docs/NETWORK_ARCHITECTURES.md`, `docs/STATE_RESTARTS.md`, and `docs/GUI_NETWORK_RESTARTS.md`. Paths are relative to the reference project root.

The v4.3 release archive SHA-256 is `a741b5fba7d38da9ece415c82c7102c89a18994d8c254359c9c92188fa0940a1`. This identifies the source package from which this brief was checked; it is not a checksum for a future port.

### 16.2 Scope limits

No full 100-million-transition convergence experiment, native CUDA restart benchmark, target CPU inference timing, distillation, demonstration import, greedy-Q priority, look-ahead planning, heterogeneous Q1/Q2 topology, or full Go-Explore system was added. Larger critics and restart mixtures are experimental choices whose learning benefit must be evaluated on the original task.

All semantic settings described above are configurable. Numeric guards such as finite validation, positive sampling floors and explicit capacity bounds are implementation safeguards; document them rather than turning task properties into hidden constants.

### 16.3 Primary references

- **[R1]** Tavakoli, Levdik, Islam, Smith and Kormushev, *Exploring Restart Distributions*, RLDM 2019; arXiv version updated in 2020. <https://arxiv.org/abs/1811.11298>. Author-hosted paper: <https://kormushev.com/papers/Tavakoli_RLDM-2019.pdf>.
- **[R2]** Ecoffet et al., *First return, then explore*, Nature, 2021. <https://www.nature.com/articles/s41586-020-03157-9>. Related archive-and-return work; the feature here is an application-specific restart mechanism.

### Suggested instruction to give the receiving agent

> Implement both features in this brief in the attached repository. Inspect the current configuration, environment, collector, checkpoints, evaluation and GUI first, then map the specified responsibilities to the existing structure. Preserve calibrated physics, observation semantics and legacy configuration/checkpoint behavior. Complete the code, configuration, GUI integration and applicable acceptance tests; provide a runnable updated project and a concise report of implementation and verification. Treat the reference results as examples of evidence, not as test results for your port.
