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

On Linux, install PyTorch from its CPU wheel index first. On macOS, skip
this command: the standard PyPI PyTorch wheel supports CPU execution.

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
`--steps` caps each episode; the environment can end an episode sooner.
Choose `continuous` (the default), `grid`, or `oscillator`.
The default output root is `output/`; use a disposable root as shown to
keep new runs separate from tracked artifacts. `--name` is a single
directory name that must be unused under the chosen root. Omit it to
generate a fresh name automatically.

Replay `trial` from the start in a new directory:

```sh
.venv/bin/active-torchference --replay "$run_root/trial" \
  --output-root "$run_root" --name replay
```

`--replay` reads the complete `config/config.json` and `metadata/run.json`
from the original run, not its checkpoint. Only `--output-root` and
`--name` may accompany it; the destination must be fresh and outside the
original run directory. The CLI reuses the recorded seed and run options.
For reproducibility, use the same code, software versions, device, and
dtype. See [randomness and reproducibility](ARCHITECTURE.md#randomness-and-reproducibility)
for what `--deterministic` does and does not control.

To start a new experiment using only the saved agent settings, use
`--config` and choose the run options yourself. `python -m active_torchference`
invokes the same CLI:

```sh
.venv/bin/python -m active_torchference --environment oscillator --episodes 1 --steps 3 \
  --config "$run_root/trial/config/config.json" --deterministic \
  --output-root "$run_root" --name from-config
```

`--config` accepts a JSON object of [Config fields](API.md#configuration).
`--seed` overrides the config seed; if neither supplies a seed, the CLI
generates and records one.

For more workflows, see the [Python API](API.md), the
[bundled examples](../examples/README.md), and the
[numerical validators](OUTPUT_STRUCTURE.md#numerical-validation).
