# Historical documentation

These original guides, fix notes and status records describe the repository
at its [previous revision](https://github.com/docxology/active_torchference/tree/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4).
Their paths and examples refer to that layout.

- [Original quick start](QUICKSTART.md) and [architecture guide](ARCHITECTURE.md)
  document the setup and runtime at that revision.
- [Original method reference](METHOD_REFERENCE.md) and [fix notes](FINAL_FIXES_AND_IMPROVEMENTS.md)
  record the methods and implementation work documented at the time.
- [August 2026 manuscript status](manuscript-status-2026-08-29.md) records the
  earlier inventory. The [current methods note](../manuscript/README.md) and
  [pinned build guide](../manuscript-build.md) describe the authored note and its reader.

The [current documentation](../README.md) links the maintained CPU quick
start, method references, and numerical verification instructions.

## 2026-12-20: Scope of the archived output guide

The [original output guide](OUTPUT_STRUCTURE.md) shows an example layout from
the earlier implementation. The
[historical logger](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L138-L150)
used `.pkl` checkpoint names. `experiment_info.json` illustrates the metadata category. The
tracked legacy runs retain selected configurations, episode files and figures.
The file inventory lacks that example metadata file and the historical
checkpoints. Use the retained samples to inspect recorded values. Reproducing
a run also requires the generating source, runtime, and settings.

See the [maintained output guide](../OUTPUT_STRUCTURE.md) for the current
`.pt` checkpoint paths, `metadata/run.json`, and the saved-run verification
and replay commands.

## 2026-12-20: Archived method reference link

The table of contents now points to the existing
[ActiveInferenceAgent section](METHOD_REFERENCE.md#activeinferenceagent).

### Archived method reference errata

The [archived method reference](METHOD_REFERENCE.md) records selected
interfaces at revision `fc13dc2e11214136a597c9d6609bc03a0a5bfdc4`. Its historical text is retained below the
scope note. For today's interfaces, use the [package API index](../api/README.md),
[detailed API reference](../API.md), and [method guide](../METHOD_REFERENCE.md).

- The archive contains 79 callable headings, including constructors and
  utility functions. Its summary reports 82 because it counts one extra
  entry each under `ActiveInferenceAgent`, `BeliefState`, and `Logger`.
- The [historical `ExperimentRunner.run()` signature](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/runner.py#L137-L145)
  defaults to `num_episodes=10`, `max_steps_per_episode=100`,
  `deterministic=False`, `render=False`, `save_every=10`, and `verbose=True`.
  The [current runner](https://github.com/docxology/active_torchference/blob/1ee07502151c3e161deec728b76647d151e87140/active_torchference/orchestrators/runner.py#L158-L179)
  also has a keyword-only `retain_episodes=True` option.
- [Historical `get_history()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/agent.py#L274-L317)
  returns the stored dictionary directly. In addition to the five fields
  listed in the archive, it contains `belief_stds`, `efe_per_policy`,
  `efe_per_policy_per_timestep`, `efe_components`, `action_samples`, and
  `best_policy_idx`.
- [Historical `Visualizer.show()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L652-L654)
  only prints a notice. Plot methods can save PNG files when a destination
  is configured. The historical class also includes
  [`plot_efe_per_action()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L382-L402),
  [`plot_epistemic_pragmatic_balance()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L475-L495),
  [`plot_belief_with_uncertainty()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L560-L578), and
  [`generate_html_report()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L656-L669).
  The report returns `None` without a save directory. With one, it writes
  `analysis_report.html` with inline PNG renderings and returns its path
  as a string. [Report output](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L777-L818)

The [archived API examples and fixes report](#2026-12-20-archived-api-examples-and-fixes-report)
section records other verified historical behavior and the limits of its
retained test and performance evidence.

#### 2026-12-21: Ordering and configuration serialization

- The archived [table of contents](METHOD_REFERENCE.md#table-of-contents)
  follows document order. `Animator` appears after `Visualizer`, and utility
  functions appear last.
- At the archived revision, [`Config`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/config.py#L33-L43)
  declares `num_belief_iterations`. The dictionary returned by
  [`Config.to_dict()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/config.py#L79-L101)
  omits that field.

#### 2026-12-21: Runner defaults, default goal, and plot returns

At the archived revision:

- [`ExperimentRunner(agent, environment, logger=None, config=None)`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/runner.py#L19-L25)
  requires the agent and environment.
  [`run_episode(max_steps=100, deterministic=False, render=False)`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/runner.py#L62-L67)
  and [`evaluate(num_episodes=10, max_steps_per_episode=100, verbose=True)`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/runner.py#L214-L219)
  can each be called without arguments.
- When `goal_position` is omitted, [`ContinuousEnvironment`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/environment.py#L79-L96)
  creates an all-ones goal tensor of length `config.obs_dim` on the configured
  device and dtype. With the [default observation dimension of two](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/config.py#L33-L36),
  this gives the two-element goal shown in the archive.
- [`Visualizer.plot_beliefs()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L84-L100)
  and [`plot_actions()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L218-L234)
  return `None` when their corresponding history lists are empty.
  [`plot_trajectory_2d()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L132-L159)
  returns `None` when the observation history is empty or has fewer than two
  coordinates per observation.

#### 2026-12-22: Output directories and animation formats

At the archived revision:

- [`OutputManager`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/output_manager.py#L25-L70)
  creates the experiment directory and its category folders, including
  `logs_dir`, `checkpoints_dir`, and `visualizations_dir`. With no
  experiment name it uses `exp_YYYYMMDD_HHMMSS` from the local clock.
  The constructor stops after creating the directory structure.
- [`get_path()` and `get_experiment_summary()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/output_manager.py#L72-L123)
  return a path for a known category and a dictionary of the directory
  locations respectively. An unknown category raises `ValueError`.
  [`list_experiments()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/output_manager.py#L140-L155)
  returns the names of all direct child directories.
- The archived animator uses PillowWriter and supplies GIF filenames by
  default for [trajectory](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/animator.py#L36-L41),
  [beliefs](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/animator.py#L134-L138),
  and [comprehensive](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/animator.py#L218-L223)
  animation. The archive's GIF/video directory label is a category
  description. The [maintained output guide](../OUTPUT_STRUCTURE.md)
  describes current artifact verification.

#### 2026-12-22: Logged steps and saved JSON

At the archived revision, [`log_step()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L73-L102)
keeps the timestep and selected metrics in memory. It does not write a
step file or save either input dictionary wholesale. [`log_episode()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L104-L120)
writes `data/episode_NNNN.json` for the supplied number and increments
the episode counter after a successful write. Reusing a number replaces
that JSON file but increments the counter again. The
[summary’s episode count](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L204-L220) counts writes rather than
distinct files. [`save_metrics()` and `save_config()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L152-L182)
write JSON to `logs/metrics.json` by default and `config/config.json`
respectively.

#### 2026-12-22: Plot destinations and figure cleanup

At the archived revision, [`Visualizer(output_manager=None, save_dir=None)`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L19-L37)
uses the output manager’s visualization directory whenever one is supplied.
Otherwise it creates the directory given by `save_dir`, if supplied.
With neither argument, these plot methods return figures without writing PNGs.

- [`plot_free_energy(history, title="Free Energy Over Time")`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L39-L82)
  reads the `vfe` and `efe` series and returns a figure even when both
  series are empty. With a save destination it writes `free_energy.png`.
- [`plot_comprehensive_summary(history, goal=None)`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L266-L380)
  reads `vfe`, `efe`, `observations`, `beliefs`, and `actions`. It returns
  the summary figure and saves `summary.png` when a destination is configured.
- [`close_all()`](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/visualizer.py#L820-L822)
  closes all open Matplotlib figures in the process, including figures
  created outside the visualizer.

## 2026-12-20 Documentation of the historical inference methods

The [archived architecture guide](ARCHITECTURE.md#testing-strategy)
describes a coverage target above 90 percent and a test-driven development
practice. The target is a development goal. The
[historical VFE test](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/tests/test_free_energy.py#L15-L35)
checks non-negativity on one fixture whose observation loss omits the Gaussian
normalizing constant. A normalized continuous Gaussian density can exceed
one, so its negative log likelihood can be negative. See the
[maintained architecture guide](../ARCHITECTURE.md) and
[numerical tests](../../tests/test_free_energy.py).

The [archived belief and policy guide](BELIEF_AND_POLICY_UPDATES.md) describes
the earlier fixed-step updates. That implementation stores `precision_prior`
and adds the unweighted prior KL to the observation loss. The current
implementation multiplies the KL by `precision_prior` and uses `prior_std`
to set the prior's standard deviation. A fixed-size gradient step can
increase VFE, and `vfe_final` is the last loss evaluated before an update.

Both implementations repeat one sampled action across each candidate's
rollout. The horizon sum gives each candidate's EFE, and the mean across
candidates drives the policy update. `best_policy_idx` identifies the
lowest-scoring sample. The agent chooses its action from the updated policy
distribution. The evaluator reports `mean_efe`, and `plan()` reports that
mean as `efe`. See the maintained [belief and policy guide](../BELIEF_AND_POLICY_UPDATES.md)
and [method reference](../METHOD_REFERENCE.md#continuous-objectives) for the
current scoring calculation.

## 2026-12-20 Archived API examples and fixes report

The [archived API guide](API.md) and [October 2025 fixes report](FINAL_FIXES_AND_IMPROVEMENTS.md)
describe the older implementation. The linked archive revision includes
`OscillatorEnvironment` and exports `ExperimentRunner`, `Logger`,
`Visualizer`, `Animator`, and `OutputManager` from
`active_torchference.orchestrators`. Use the [maintained API reference](../API.md)
and [output guide](../OUTPUT_STRUCTURE.md) for the current interfaces.

- `PolicyEvaluator.evaluate_policy(...)` returns three values in the archived
  revision. Unpack `per_candidate_efe, per_timestep_efe, info`. The archived
  example raises `ValueError` because it unpacks the tuple into two variables.
- `ContinuousEnvironment.reset()` returns the observation tensor. Use
  `obs = env.reset()` in the fixes report and the historical complete-analysis
  demo. Unpacking a two-element observation there passes only the first
  coordinate to the agent. `env.step(action)` returns the observation and an
  information dictionary.
- The archived history stores copies of the belief mean and standard
  deviation tensors and includes `efe_per_policy` and
  `efe_per_policy_per_timestep`. The comprehensive GIF plots up to ten
  candidate traces with a mean line when candidate history is present.
  Historical `Visualizer.show()` prints a notice. Plot methods can write PNG
  files when a save destination is configured. `generate_html_report()` writes
  an HTML file with inline PNG renderings.

The fixes report records what its author observed in one development snapshot.
Its test count and timing, telemetry, and performance numbers have no
accompanying run log, complete settings, or benchmark protocol in the archive.
Use the current [verification commands](../../AGENTS.md#commands-from-the-repository-root)
and [pinned build guide](../manuscript-build.md) to assess a specific checkout.
Convergence and release readiness require separate evidence.
