# Outputs and numerical validation

## Experiment artifacts

The `experiment_dir` in the [CLI summary](QUICKSTART.md#run-a-seeded-experiment)
contains the following files after a successful run:

| Path | Contents |
| --- | --- |
| `config/config.json` | Resolved `Config`, including the effective seed. |
| `metadata/run.json` | CLI run options: `environment`, `episodes`, `max_steps_per_episode`, `deterministic`, and `seed`. |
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
Only inspect trusted PyTorch artifacts. These checks establish internal
consistency, not where the data came from or whether rerunning will
produce the same result. `--replay` instead reads just the config and run
metadata (with the same link restrictions) and starts a new experiment;
`--config` reuses agent settings while letting you choose the runner options.

## Python runs and demo artifacts

In Python, `ExperimentRunner.run()` and `evaluate()` write the config,
episodes, metrics, and final checkpoint through `Logger(output_manager=...)`.
The CLI writes `metadata/run.json` separately. Reusing the runner starts a
fresh persisted run; read the current directory from
`runner.logger.output_manager.experiment_dir` after each call.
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
