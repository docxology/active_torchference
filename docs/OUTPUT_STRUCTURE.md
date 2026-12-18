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
`vfe_mean` and `efe_mean` across all completed steps. To replay, pass
`config/config.json` as `--config` and match the environment, episode
count, step cap, and action mode from `metadata/run.json`. Choose a new
experiment name or output root; the CLI does not reuse an existing run
directory.

In Python, `ExperimentRunner.run()` writes the config, episodes, metrics,
and checkpoint through `Logger(output_manager=...)`. The CLI writes
`metadata/run.json` separately. `save_every` sets the interval for
additional checkpoints, named `episode_<number>_checkpoint.pt` with a
one-based episode count. `OutputManager(..., exist_ok=False)` reserves a
fresh directory and raises `FileExistsError` if the name is taken; the
Python default allows reuse of an explicitly named directory for
compatibility. An automatically generated name always reserves a fresh
directory.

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

After the [CPU installation](QUICKSTART.md#install), start from the
repository root and run the validators in a disposable working directory:

```sh
repo=$(pwd -P)
validation_root=$(mktemp -d "${TMPDIR:-/tmp}/torchference-validation.XXXXXX")
(
  cd "$validation_root" || exit
  MPLBACKEND=Agg "$repo/.venv/bin/python" "$repo/validation/validate_vfe_computation.py" &&
    MPLBACKEND=Agg "$repo/.venv/bin/python" "$repo/validation/validate_efe_computation.py"
)
```

The scripts exercise small, seeded CPU cases and write
`validation/outputs/vfe_validation.png` and
`validation/outputs/efe_validation.png` relative to that working directory,
leaving the checkout's tracked snapshots alone. See the
[validator guide](../validation/README.md) for the checks and their
limits, the [manuscript build guide](manuscript-build.md) for figure
staging, and the [methods note](manuscript/03_evidence.md) for recorded
historical evidence.
