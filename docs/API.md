# API reference

Import the core interfaces from `active_torchference` and the runner
and logger from `active_torchference.orchestrators`.

| Interface | Use |
| --- | --- |
| `Config(...)` | Configure dimensions, device, dtype, seed, and inference settings. |
| `ActiveInferenceAgent(config)` | Call `perceive(observation)`, `plan(preferred_obs)`, and `act(deterministic=False)` separately, or use `step(observation, preferred_obs, deterministic=False)` to return `(action, info)`. |
| `Environment` | Implement `reset()`, `step(action)`, and `get_preferred_observation()`. The bundled classes are `ContinuousEnvironment`, `GridWorld`, and `OscillatorEnvironment`. |
| `BeliefState(config)` | Hold the Gaussian belief mean, log standard deviation, and prior. |
| `VariationalFreeEnergy`, `ExpectedFreeEnergy` | Evaluate the objectives and their component diagnostics. |
| `PolicyEvaluator` | Produce per-candidate and per-timestep scores through model rollouts. |
| `ExperimentRunner(agent, environment, logger=...)` | Use `run_episode(max_steps=...)` for an in-memory episode, or `run(...)` and `evaluate(...)` for persisted experiments. |
| `Logger(output_manager=...)`, `OutputManager(...)` | Write and organize the run's artifacts. |

The [study API](STUDIES.md#python-api) exposes `study.run_study` and
`study.verify_study` for verified multi-seed evidence,
`study_comparison.compare_studies` for paired differences,
`study_report.write_study_report` for one study and
`paired_report.write_paired_report(left, right, destination)` for two.
Each exporter writes a new standalone HTML file outside the input directories.
To [match environmental draws](ISOLATION.md), pass `isolate_environment=True`
to both calls to `run_study` on CPU. For an environment you drive yourself,
pass `episode_seed` to the constructor and call `reset()` once per episode.

See [architecture](ARCHITECTURE.md) for the agent/environment interaction
and [belief and policy updates](BELIEF_AND_POLICY_UPDATES.md) for scoring
shapes and the meaning of the diagnostic minimum.

Agent observations and preferences are real, finite tensors of shape
`(obs_dim,)`. A scalar tensor is also accepted when `obs_dim=1`. Perception
and planning still optimize beliefs and actions inside `torch.no_grad()`
by enabling gradients for the updates; `torch.inference_mode()` is not
supported for those calls.

`BeliefState.set_prior()` requires real tensors: a finite mean and a
strictly positive, finite standard deviation. These constraints must
hold when the prior is stored and read back in the configured dtype.
`BeliefState.update()` raises `FloatingPointError` without applying a
candidate that would give a non-finite mean or a standard deviation
that is zero or non-finite.

In the `info` returned by `step()`, `belief_mean`, `belief_std`, and the
VFE diagnostics (`vfe` and `vfe_*`) come from `perceive()`, even if a
`plan()` override returns the same keys. `predicted_obs` reports the
planner's prediction when supplied, and `info["action"]` is the action
returned by `act()`. Step history snapshots tensors as independent,
detached CPU copies, including tensors inside tuple diagnostics. Named
tuple fields are preserved, including `.values` and `.indices` on
PyTorch results such as `torch.max(..., dim=0)`.

## Configuration

`Config` is a dataclass. Dimensions, belief and policy iteration counts,
`num_rollouts`, and `horizon` must be positive integers. `precision_obs`,
`precision_state`, `precision_prior`, and `temperature` must be finite and
strictly positive. Learning rates must be finite and nonnegative; EFE
weights must be finite. `precision_prior` weights the Gaussian prior KL;
it does not set a second absolute precision.

`OscillatorEnvironment` requires finite `frequency` and `amplitude` and
a finite, nonnegative `noise_std`.

`to_dict()` returns a JSON-compatible snapshot of the configuration,
with the device and dtype represented as strings. `from_dict()` accepts
that snapshot or a partial dictionary; omitted fields use constructor
defaults. The `extra` field is for JSON-compatible metadata.

```python
import json

from active_torchference import Config

config = Config(seed=42, device="cpu", num_rollouts=4)
text = json.dumps(config.to_dict())
restored = Config.from_dict(json.loads(text))
```

By default, constructing a config with a seed, including through
`from_dict()`, [seeds PyTorch's default RNGs](ARCHITECTURE.md#randomness-and-reproducibility).
To inspect a saved configuration without restarting those streams, use
`Config.from_dict(json.loads(text), apply_seed=False)`. This validates
and retains `seed` without applying it.

## Running an experiment

```python
from tempfile import mkdtemp

from active_torchference import ActiveInferenceAgent, Config, OscillatorEnvironment, OutputManager
from active_torchference.orchestrators import ExperimentRunner, Logger

config = Config(seed=42, device="cpu")
output = OutputManager(
    output_root=mkdtemp(prefix="torchference-"),
    experiment_name="trial",
    exist_ok=False,
)
runner = ExperimentRunner(
    ActiveInferenceAgent(config),
    OscillatorEnvironment(config),
    logger=Logger(output_manager=output),
)
result = runner.run(
    num_episodes=1, max_steps_per_episode=3, deterministic=True, verbose=False
)
experiment_dir = runner.logger.output_manager.experiment_dir
print(experiment_dir, result["episodes"][0]["steps"])
```

`run()` returns `{"config": ..., "episodes": [...]}` and retains episode
trajectories in that list by default. Pass `retain_episodes=False` to
return `"episodes": []` and release each completed trajectory instead.
This does not change [run artifacts](OUTPUT_STRUCTURE.md), callbacks,
metrics, or the agent's final episode history. The CLI uses this option
for normal runs and replay. `evaluate()` persists results with
deterministic action selection and only a final checkpoint.
When reusing the runner, each subsequent `run()` or `evaluate()` writes to
a fresh directory. Read `runner.logger.output_manager.experiment_dir`
after each call; the original `OutputManager` may still point to an
earlier run.

`run_episode()` runs in memory without writing artifacts. It returns one
episode dictionary with `steps`, `done`, `total_vfe`, `total_efe`, `avg_vfe`,
`avg_efe`, `actions`, `beliefs`, `observations`, and `preferred_observations`.
Each action and inferred belief corresponds to the **pre-step** input;
`preferred_observations` logs the goal used for that action. The returned
`observations` are **post-step**, with no initial reset observation. This
differs from the observations in `agent.get_history()`, which are the
inputs to `agent.step()`. Observations and goals are captured when the
environment returns them, so reusing sensor buffers does not change
earlier inputs or recorded samples.

The first standalone `run_episode()` after a completed or aborted `run()`
or `evaluate()` starts with fresh in-memory logger metrics. The episode
does not create a directory. The first subsequent explicit logger save
(for example, `runner.logger.save_metrics()`) uses a separate experiment
directory and leaves the earlier run's artifacts unchanged.

Step callbacks receive `(step, agent_info, env_info)`; episode callbacks
receive `(episode, episode_data)` during `run()` and `evaluate()`.
Each callback gets its own snapshot, including independent tensor data.
Changing that data does not affect other callbacks, what is logged or
returned, or when the episode ends.

## Restoring an agent

Use a trusted [`.pt` checkpoint](OUTPUT_STRUCTURE.md) to restore an agent
on CPU:

```python
import torch

from active_torchference import ActiveInferenceAgent, Config

checkpoint = torch.load(
    experiment_dir / "checkpoints" / "final_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)
agent = ActiveInferenceAgent(Config.from_dict({**checkpoint["config"], "device": "cpu"}))
agent.load_state(checkpoint)
```

`agent.save_state()` returns a dictionary containing the config, model
weights, posterior, priors, and policy state. `agent.load_state()`
validates the checkpoint before changing the agent. A failed load leaves
the agent unchanged; a successful load clears stale step history. Legacy
state dictionaries without model weights leave the receiving agent's
weights unchanged, and a legacy config without `num_belief_iterations`
uses the current constructor default. Checkpoints restore agent state,
not the simulator state or the RNG position. Use
[CLI replay](QUICKSTART.md#verify-or-replay-a-saved-run) to rerun a saved
CLI experiment from the start.

Action sampling and checkpoint validation compute the temperature-scaled
action spread in float32 for float16 and bfloat16 policies. At a very
small positive temperature the spread can round to zero in working
precision, leaving no sampling noise on that coordinate; even a nonzero
spread can yield actions that round to the mean. Non-finite action
spreads are rejected, and posterior belief and prior spreads must remain
finite and strictly positive.
