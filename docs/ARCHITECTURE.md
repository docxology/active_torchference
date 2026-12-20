# Architecture

The agent combines a Gaussian `BeliefState`, generative observation and
transition models, free-energy objectives, and a `PolicyEvaluator`.
The environment owns the simulated state, its transition, and the goal;
the agent's own rollouts are predictions, not steps in that environment.

## One interaction step

1. The environment supplies the current observation (from `reset()` or
   the previous transition) and the current goal
   (`get_preferred_observation()`).
2. `agent.perceive(observation)` updates the beliefs for that observation.
3. `agent.plan(preferred_obs)` evaluates candidate actions against that
   goal and refines the policy distribution.
4. `agent.act()` samples from the updated policy or returns its mean in
   deterministic mode. `agent.step()` combines steps 2–4.
5. `environment.step(action)` applies the action and returns the
   observation for the next inference step.

`ExperimentRunner` follows this order and stops when the environment
reports `done` or the step cap is reached. A moving goal can differ
before and after the transition: in the oscillator, the goal used to
plan at step `t` is the target at `t`, while the transition's `goal`
and `distance_to_goal` refer to `t + 1`. See the
[episode data contract](API.md#running-an-experiment) for how these
steps align in recorded data.

## Environment axes

| CLI choice | Action and observation mapping |
| --- | --- |
| `continuous` | Action coordinates move state coordinates in the same order, scaled by `0.1`. Only overlapping axes move: a scalar moves axis 0, excess action coordinates are ignored, and axes without an action stay unchanged. Observations are noisy measurements of the full state. |
| `grid` | The first two action coordinates control `x` and `y`; at least two are required, and extras are ignored. Each moves one cell when below `-0.5` or above `0.5`, with coordinates clamped to the grid. Observations are `[x / grid_size, y / grid_size]`, truncated or zero-padded to `obs_dim`. |
| `oscillator` | Movement and observation use the continuous mapping. The goal uses sine on axis 0 and cosine on axis 1, with phase `frequency * time_step`, scaled by `amplitude`. It is truncated to the observed axes; higher axes have zero target. |

## Randomness and reproducibility

`Config(seed=...)` calls `torch.manual_seed`, affecting PyTorch's default
generators, not a private generator owned by an agent or environment.
Construct the seeded config before initializing the agent and starting
the episode. Initialization, candidate sampling, and stochastic
environment resets or observation noise can all consume those generators.
Other Torch draws in the same process can change the result. Python and
NumPy have separate generators. By default, an episode reset leaves the
shared random stream in place.

[Environment isolation](ISOLATION.md) gives each CPU episode a private
generator. `_environment_stream.py` derives its seed from the trial seed
and episode index. The runner records the first observation before the
agent acts. During verification, a fresh environment replays saved actions
and checks the resulting observations and distances. Agent inference is
unnecessary for this check.

`deterministic=True` (CLI `--deterministic`) selects the policy mean at
execution; it does not disable candidate sampling or environment noise,
or request deterministic PyTorch kernels. `temperature` scales the
Gaussian sampling variance (the standard deviation is multiplied by
`sqrt(temperature)`), not the deterministic action mean. Predictive
cubature in the EFE computation uses deterministic points, separately
from candidate action sampling. See the
[update guide](BELIEF_AND_POLICY_UPDATES.md) for the objective details and
the [output guide](OUTPUT_STRUCTURE.md) for the settings needed to replay
a run. Matching seeds is not a guarantee of bitwise equality across
devices or software versions.

## Studies and reports

`cli.py` parses modes. `_experiment.py` owns shared run validation and execution.
`study.py` reserves a fresh parent, creates a normal run per seed and calls
`_verification.py` before aggregating. `_comparison.py` provides typed equality
for saved configurations, checkpoints and trial results. The output manager
installs a completed manifest atomically.

The [paired comparison and report tools](STUDIES.md) consume verified studies.
`study_comparison.py` aligns seeds, tests reset agreement for isolated
trials and computes differences. Both exporters use `report/_evidence.py`
to select diagnostics, recheck trial fingerprints and embed numerical
traces and browser assets in a single file. `paired_report.py` computes
sensitivity on the paired differences before rounding for display.
