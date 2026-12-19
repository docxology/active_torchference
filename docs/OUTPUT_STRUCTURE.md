# Outputs and numerical validation

## Experiment artifacts

The `experiment_dir` in the [CLI summary](QUICKSTART.md#run-a-seeded-experiment)
contains the following files after a successful run:

| Path | Contents |
| --- | --- |
| `config/config.json` | Resolved `Config`, including the effective seed. |
| `metadata/run.json` | CLI run options: `environment`, `episodes`, `max_steps_per_episode`, `deterministic`, and `seed`. |
| `data/episode_0000.json`, … | One file per episode, numbered from zero. Tensor samples from the [episode dictionary](API.md#running-an-experiment) are stored as JSON lists. |
| `logs/metrics.json` | Step metrics, including VFE and EFE and, when the environment provides it, distance to its goal. |
| `checkpoints/final_checkpoint.pt` | Final agent state written with `torch.save`. Use `torch.load(..., weights_only=True)` as shown in [restoring an agent](API.md#restoring-an-agent). |

The summary also reports the effective seed, environment, and
`vfe_mean` and `efe_mean` across all completed steps. Use
[`--replay RUN_DIR`](QUICKSTART.md#run-a-seeded-experiment) to rerun a CLI
experiment from the start. Replay requires the complete `config/config.json`
and `metadata/run.json`, with matching recorded seeds, but no checkpoint.
Only `--output-root` and `--name` can be overridden, and the destination
must be fresh and outside the source run. Use the same software and
runtime settings for reproducibility. Use `--config` instead to reuse
agent configuration while choosing your own runner options.

In Python, `ExperimentRunner.run()` and `evaluate()` write the config,
episodes, metrics, and final checkpoint through `Logger(output_manager=...)`.
The CLI writes `metadata/run.json` separately. Reusing the runner starts a
fresh persisted run; read the current directory from
`runner.logger.output_manager.experiment_dir` after each call.
`run_episode()` does not write artifacts. In `run()`, `save_every` sets
the interval for additional checkpoints, named
`episode_<number>_checkpoint.pt` with a one-based episode count.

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
directory, so the artifacts use their unsuffixed names there. Tracked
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
