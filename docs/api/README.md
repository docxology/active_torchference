# Active Torchference API index

The package's [root initializer](../../active_torchference/__init__.py)
defines the names available from `active_torchference`. For input shapes,
configuration details, checkpoints, and examples, use the
[detailed API reference](../API.md).

| Interface | Package-root names | Source |
| --- | --- | --- |
| Configuration | `Config` | [Experiment dimensions and settings](../../active_torchference/config.py) |
| Agent | `ActiveInferenceAgent` | [Perception, planning, action and checkpoint interface](../../active_torchference/agent.py) |
| Environment | `Environment`, `ContinuousEnvironment`, `GridWorld`, `OscillatorEnvironment` | [Environment contract and bundled scenarios](../../active_torchference/environment.py) |
| Beliefs | `BeliefState` | [Belief state and prior](../../active_torchference/beliefs.py) |
| Objectives | `VariationalFreeEnergy`, `ExpectedFreeEnergy` | [Objective evaluation](../../active_torchference/free_energy.py) |
| Planning | `PolicyEvaluator` | [Candidate scoring and rollout diagnostics](../../active_torchference/policy.py) |
| Artifacts | `OutputManager` | [Experiment paths and output organization](../../active_torchference/output_manager.py) |

## Runners and reports

Import `ExperimentRunner`, `Logger`, and `OutputManager` from
[the orchestration package](../../active_torchference/orchestrators/__init__.py).
`Animator` and `Visualizer` load when accessed from that package. See
[experiment execution](../API.md#running-an-experiment) for in-memory
episodes and persisted runs.

The [study Python API](../STUDIES.md#python-api) documents running a new
study, verifying saved evidence, comparing recorded runs, and exporting reports. The
[isolation guide](../ISOLATION.md) describes when environmental draws can be
matched across policies.

## Command line and files

The [package manifest](../../pyproject.toml) installs `active-torchference`.
The [CLI module](../../active_torchference/cli.py) owns argument parsing and
dispatch. Start from the [CPU quick start](../QUICKSTART.md) for a local
experiment, then use [output and verification guidance](../OUTPUT_STRUCTURE.md)
to locate artifacts and distinguish verified runs from archival examples.

The [objective reference](../BELIEF_AND_POLICY_UPDATES.md) describes scoring
shapes and the assumptions behind reported diagnostics. The
[architecture guide](../ARCHITECTURE.md) connects those interfaces to the
environment, agent, and runner.

## Layout note

The Python package lives at the repository root (`active_torchference/`) because the historical build backend predates the `src/` layout; `docs/API.md` is the canonical API guide and `docs/archive/API.md` is a retained historical snapshot, not a second active source of truth. The root `package.json` is only for Playwright browser tests.
