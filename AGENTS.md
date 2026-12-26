# AGENTS — active_torchference

Status: REAL (doc fleet, 2026-08-30)

`active_torchference` — a standalone PyTorch Active Inference framework (its own git
repo, nested inside the docxology workspace).

## Layout
- `active_torchference/` — the Python package (agent, beliefs, environment, free energy, policy, orchestrators).
- `examples/` — runnable demo scripts; write outputs under `output/<example_name>/`.
- `tests/` — pytest suite (unit + integration, incl. free-energy validation).
- `validation/` — explicit VFE/EFE validation scripts; artifacts in `validation/outputs/`.
- `output/` — generated experiment artifacts (per-example subdirs).
- [`docs/`](docs/README.md) — user and developer guides, API reference, and historical documentation.
- [`docs/manuscript/`](docs/manuscript/README.md) — software methods manuscript source.
- Root: `pyproject.toml` defines the package and the `[dev]` and `[test]` extras; `pytest.ini` configures pytest.

## Commands (from the repository root)
- `uv run --extra test pytest -q` — run the test suite.
- `uv run python check_installation.py` — check the installation.
- Run a seeded oscillator experiment in a fresh artifact directory:
  ```sh
  run_root=$(mktemp -d "${TMPDIR:-/tmp}/torchference.XXXXXX")
  uv run active-torchference --environment oscillator --steps 3 --seed 42 --output-root "$run_root"
  ```
- See the [CPU quick start](docs/QUICKSTART.md) for interpreter and CPU wheel setup.

## Invariants
- Output artifacts under `output/` and `validation/outputs/` are GENERATED — rerun the examples/validators in fresh artifact directories (or a disposable checkout for validation) rather than editing existing artifacts.

- The Python package uses a root `active_torchference/` layout; `docs/api/` and `docs/API.md` describe the public API, with `docs/archive/` retained as historical snapshots. `package.json` only hosts browser-test tooling.
