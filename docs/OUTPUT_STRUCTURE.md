# Outputs and numerical validation

## Experiment artifacts

The `experiment_dir` in the [CLI summary](QUICKSTART.md#run-a-seeded-experiment)
contains the following files after a successful run:

| Path | Contents |
| --- | --- |
| `config/config.json` | Resolved `Config`, including the effective seed. |
| `metadata/run.json` | CLI run options: `environment`, `episodes`, `max_steps_per_episode`, `deterministic`, and `seed`. |
| `metadata/environment.json` | Software and host details for the run: `active_torchference`, `python_version`, `python_implementation`, `torch_version`, `numpy_version`, `platform`, `machine`, `device`, and `dtype`. |
| `data/episode_0000.json`, … | One file per episode, numbered from zero. Tensor samples from the [episode dictionary](API.md#running-an-experiment) are stored as JSON lists. |
| `logs/metrics.json` | Step metrics, including VFE, EFE, and distance to goal. The CLI leaves `custom` empty (`{}`). |
| `checkpoints/episode_10_checkpoint.pt`, … | Agent state after every 10 completed episodes (one-based numbering), including the last episode if it falls on that interval. |
| `checkpoints/final_checkpoint.pt` | Final agent state on every successful run, written with `torch.save`. See [restoring an agent](API.md#restoring-an-agent). |

`--steps` is the runner's episode cap. It does not mark an episode as
`done` if reached before the environment finishes. The default CLI
environments have their own timeouts: 100 steps for continuous
navigation, 50 for the 5×5 grid, and 200 for the oscillator. Those
timeouts set `done: true`, as does reaching a navigation goal.

## Verify CLI evidence

[`active-torchference --verify RUN_DIR`](QUICKSTART.md#verify-or-replay-a-saved-run)
checks the saved config and metadata, episode count and stopping,
agreement between episodes and metrics, and all expected checkpoints.
Continuous distances must change consistently with the applied movement.
Model weights must agree across checkpoints, and a periodic save at the
final episode must match the complete final checkpoint state. Verification
works after relocating a run, rejects symbolic links and multiply-linked
files, and does not rerun the experiment or alter the source.

On success (exit `0`), stdout is one JSON object with `verified: true`,
`experiment_dir` (the current location), `environment`, `seed`, `episodes`,
`total_steps`, `vfe_mean`, and `efe_mean`. Both means use all recorded
steps, not an average of episode means. Invalid evidence exits `1` with
a diagnostic on stderr and nothing on stdout. Misuse, including adding
any option other than `--help` to `--verify`, exits `2`.

Checkpoints are loaded on CPU without requiring the original accelerator.
Verification does not retain the full run's trajectories in memory.
Only inspect trusted PyTorch artifacts. These checks establish internal
consistency, not where the data came from or whether rerunning will
produce the same result. `--replay` instead reads just the config and run
metadata (with the same link restrictions) and starts a new experiment;
`--config` reuses agent settings while letting you choose the runner options.

## Compare CLI evidence

[`active-torchference --compare LEFT RIGHT`](QUICKSTART.md#compare-two-saved-runs)
uses the same verification checks and file/link restrictions as `--verify`
on both runs, even if it has already found a difference. Compare only trusted
PyTorch artifacts: checkpoints are read on CPU, regardless of the recorded
device. The command does not rerun experiments, change RNG state, write
files, or generate plots.

Comparison visits the resolved config (including `extra`), run options,
metrics, then episodes in numeric order (including every belief and sample),
with each periodic checkpoint immediately after its episode and the final
checkpoint last. Scalar types and values must match; lists must have the
same order and length. In metrics and episode JSON, numbers compare as exact
decimal values: `0.1250` equals `1.25e-1` but differs from
`0.12500000000000000001`, and an integer differs from a floating-point number
even at the same value. Checkpoint tensors must match in shape, stored dtype,
and exact values. Run location, JSON formatting, file bytes, tensor
identities, and unrelated files do not affect equality.
Equal evidence does not establish provenance or guarantee that a future
replay will reproduce it.

For valid runs, stdout is one JSON object with absolute `left` and `right`
paths, `equal`, and `first_difference`. Equal runs exit `0` and report
`first_difference` as `null`; unequal runs exit `1` and report the first
difference as an object such as:

```json
{"artifact": "data/episode_0000.json", "pointer": "/beliefs/0/0"}
```

`artifact` is the canonical path relative to either run root; `pointer`
is an RFC 6901 JSON Pointer to the differing value or tensor. Object key
order does not affect equality; differences are visited in lexicographic
key order. Neither valid
outcome writes to stderr. Invalid evidence takes precedence over
differences: it exits `1` with a path diagnostic on stderr and no stdout.
Invalid usage (including any other option except `--help`) exits `2`.

## Studies

The [multi-seed workflow](STUDIES.md#verify-the-evidence) groups ordinary
runs under a parent containing `study.json`. Verify the whole folder with
`--verify-study DIR`. Use `--compare-studies LEFT RIGHT` to compute descriptive
differences after matching the seeds. Add `--html pair.html` to create an
interactive comparison outside both study directories. Omit `--html` to
receive the full comparison as JSON. Keep the reports and CSV exports
separate from the original evidence.

New studies use `schema_version` 2 and record the same software and host
details in a `runtime` object in `study.json`. Studies created before
that field was added (`schema_version` 1) and runs without
`metadata/environment.json` remain verifiable and comparable. The recorded
environment is provenance only: comparison ignores differences in versions and
platforms.

For [isolated CPU runs](ISOLATION.md), `metadata/run.json` records the
environment generator scheme and trial seed. Each episode JSON adds
`initial_observation` before the first action. Transition arrays still
contain one item per action. The study records the scheme once for the
whole set and the comparison reports reset agreement without including
the observation vectors.

## Python runs and demo artifacts

In Python, `ExperimentRunner.run()` and `evaluate()` write the config,
episodes, metrics, and final checkpoint through `Logger(output_manager=...)`.
The CLI writes `metadata/run.json` and `metadata/environment.json` separately.
Reusing the runner starts a fresh persisted run; read the current directory from
`runner.logger.output_manager.experiment_dir` after each call.
CLI runs, including replay, release completed episode trajectories after
saving them, while retaining metrics and the final episode's agent history.
`run_episode()` does not write artifacts. In `run()`, `save_every` sets
the interval for additional checkpoints (default: 10 completed episodes);
`evaluate()` writes only the final checkpoint.

`OutputManager(..., exist_ok=False)` reserves a fresh directory and raises
`FileExistsError` if the name is taken; its Python default allows reuse of
an explicitly named directory for compatibility. An automatically generated
name always reserves a fresh directory.

Use `OutputManager.new_run("example", output_root="output")` to keep a
readable name without reusing an existing run: it uses `output/example`
when available and creates a uniquely suffixed sibling otherwise.
`reserve_run_directory()` from `active_torchference.output_manager` follows
the same rule but creates an empty directory, useful as the parent for a
comparison with several managed runs.

The [examples](../examples/README.md) use fresh directories for direct
runs and may also write plots or animations in `visualizations/` or
`animations/`. The example harness starts each demo in its own new working
directory, so the artifacts use their unsuffixed names there. Use
[`--verify-root`](../examples/README.md#verify-a-saved-demo-collection) on
the collection root containing `report.json`, not `--verify`. Tracked
artifacts are snapshots of earlier runs, not output from the current
checkout.

## Numerical validation

After the [CPU installation](QUICKSTART.md#install), run the headless
validators from the repository root:

```sh
make validate PYTHON=.venv/bin/python
```

By default, each `make validate` invocation creates a unique working
directory under `.validation-run/`. The scripts exercise small, seeded
CPU cases and write
`validation/outputs/vfe_validation.png` and
`validation/outputs/efe_validation.png` relative to that working directory,
leaving the checkout's tracked snapshots alone. `make clean` preserves
this validation evidence. See the
[validator guide](../validation/README.md) for the checks and their
limits, the [manuscript build guide](manuscript-build.md) for figure
staging, and the [methods note](manuscript/03_evidence.md) for recorded
historical evidence.
