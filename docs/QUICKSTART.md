# CPU quick start

## Install

`pyproject.toml` requires Python 3.11 or newer; the checkout's
`.python-version` selects 3.15.2 by default. Use a supported interpreter
for which PyTorch and the other dependencies provide wheels on your
platform. The commands below explicitly select Python 3.12.

From the repository root, create a virtual environment with [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12 .venv
```

On Linux, choose a matching wheel from the [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/)
and run the command below. For example, the index lists PyTorch 2.15.0+cpu
wheels for CPython 3.12 on x86-64 and ARM64 Linux with glibc 2.28 or newer.
The command lets uv select a compatible version.

On Apple Silicon with macOS 14 or newer, skip this command and install
from PyPI in the next step. PyPI lists a CPython 3.12 wheel for that
platform in [PyTorch 2.16.0](https://pypi.org/project/torch/2.16.0/#files).

```sh
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu torch
```

On either platform, install the checkout with the test extra:

```sh
uv pip install --python .venv/bin/python -e '.[test]'
```

Use `make install PYTHON=.venv/bin/python` for a runtime-only install
or `make install-dev PYTHON=.venv/bin/python` to include the test
dependencies and development tools. Both use `uv pip` and work even
when the virtual environment does not have `pip`.

The [December 20 CPU checks](https://github.com/docxology/active_torchference/pull/33)
passed 1,067 tests on Apple Silicon with CPython 3.12.16 and PyTorch
2.16.0. The [earlier checkpoint regression](https://github.com/docxology/active_torchference/pull/23)
reported 109 passing tests with CPython 3.12 and CPU PyTorch 2.5.1.

These records cover Apple Silicon execution on CPython 3.12.16 and list
Linux wheel availability. Linux execution with the example 2.15.0+cpu
wheel and execution on CPython 3.14 or 3.15 remain unverified here.

Check the installation and run the tests from the repository root:

```sh
.venv/bin/python -I check_installation.py
.venv/bin/python -m pytest -q
```

To check the built wheel rather than the editable installation, run:

```sh
UV_PYTHON=3.12 make check-wheel PYTEST_ARGS=-q
```

This runs the CLI smoke test, the packaged tests (including example
tests), and the numerical validators against the isolated wheel. It
also checks lint and formatting in the checkout.

## Run a seeded experiment

```sh
run_root=$(mktemp -d "${TMPDIR:-/tmp}/torchference.XXXXXX")
.venv/bin/active-torchference --environment oscillator --episodes 1 --steps 3 \
  --seed 42 --deterministic --output-root "$run_root" --name trial
```

The command prints a single JSON summary to stdout, including
`experiment_dir`, `episodes`, and `total_steps`, without progress logs.
`--steps` caps each episode; an environment's goal or its own timeout
can end the episode sooner. Choose `continuous` (the default), `grid`,
or `oscillator`.
The default output root is `output/`; use a disposable root as shown to
keep new runs separate from tracked artifacts. `--name` is a single
directory name that must be unused under the chosen root. Omit it to
generate a fresh name automatically.

The CLI releases completed episode trajectories after saving them, while
keeping metrics and the agent's final episode history. This also applies
to `--replay`.

## Explore several seeds

Use the fresh `run_root` from the previous step.

```sh
.venv/bin/active-torchference --environment continuous --seeds 7 13 19 \
  --episodes 2 --steps 10 --output-root "$run_root" --name study
.venv/bin/active-torchference --verify-study "$run_root/study"
.venv/bin/active-torchference --report-study "$run_root/study" --html "$run_root/study.html"
```

Open `study.html` from the output folder. The [study guide](STUDIES.md)
covers paired comparisons, interpretation and exporting CSV data.
To compare action selection, try the [two-policy example](ISOLATION.md).
It uses `--isolate-environment` on both sides so an extra policy sample
cannot shift the next episode's initial observation.

## Verify or replay a saved run

Move the whole run directory and verify it in its new location. The
installed `active-torchference` command works outside the checkout;
this example uses its equivalent `python -I -m active_torchference`
with the virtual environment's interpreter and Python's isolated mode:

```sh
mv "$run_root/trial" "$run_root/relocated-trial"
python="$PWD/.venv/bin/python"
(cd "$run_root" && "$python" -I -m active_torchference --verify "$run_root/relocated-trial")
```

`--verify` accepts no other options except `--help`. On success (exit
`0`), stdout is one JSON object: the usual run summary with the current
`experiment_dir` and `"verified": true`. Invalid evidence gives a
diagnostic on stderr, no stdout, and exit `1`; invalid command usage
exits `2`. Verification checks saved evidence on CPU, even if the run
used an accelerator. It does not keep a full run of trajectories in memory,
run an experiment, or modify the artifacts. Only verify trusted PyTorch
checkpoints: a pass shows internal consistency, not proof of origin or
reproducibility.

To **rerun** the experiment from the start instead, use `--replay`:

```sh
.venv/bin/active-torchference --replay "$run_root/relocated-trial" \
  --output-root "$run_root" --name replay
```

Replay reads only the complete `config/config.json` and `metadata/run.json`
from the source. It neither verifies the rest of the evidence nor restores
the checkpoint. Only `--output-root` and `--name` may accompany it; the
destination must be fresh and outside the source run directory. The CLI
reuses the recorded seed and run options. For reproducibility, use the
same code, software versions, device, and dtype. See
[randomness and reproducibility](ARCHITECTURE.md#randomness-and-reproducibility)
for what `--deterministic` does and does not control.

## Compare two saved runs

Compare the relocated trial with the replay you just created:

```sh
.venv/bin/active-torchference --compare "$run_root/relocated-trial" "$run_root/replay"
```

Unlike replay, comparison does not rerun either experiment. It verifies
both runs, even after finding a difference, and compares their recorded
values exactly. Use only trusted runs; both sets of checkpoints are read
on CPU. No artifacts are changed.

For valid evidence, stdout contains one JSON object with the absolute
`left` and `right` paths, `equal`, and `first_difference`. Equality exits
`0` with `"first_difference": null`; a difference exits `1` and reports
the artifact and JSON Pointer. Neither writes to stderr. If either run
is invalid, exit `1` instead reports the offending path on stderr with
no stdout. Invalid usage, including adding options other than `--help`,
exits `2`. See [what comparison checks](OUTPUT_STRUCTURE.md#compare-cli-evidence).

## Start from a saved config

To start a new experiment using only the saved agent settings, use
`--config` and choose the run options yourself. `python -m active_torchference`
invokes the same CLI:

```sh
.venv/bin/python -m active_torchference --environment oscillator --episodes 1 --steps 3 \
  --config "$run_root/relocated-trial/config/config.json" --deterministic \
  --output-root "$run_root" --name from-config
```

`--config` accepts a JSON object of [Config fields](API.md#configuration).
`--seed` overrides the config seed; if neither supplies a seed, the CLI
generates and records one.

For more workflows, see the [Python API](API.md), the
[bundled examples](../examples/README.md), and the
[numerical validators](OUTPUT_STRUCTURE.md#numerical-validation).
