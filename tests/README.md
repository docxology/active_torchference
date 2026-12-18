# tests

These pytest unit and integration tests cover the `active_torchference` package.
From the repository root, run the suite headlessly with:

```sh
MPLBACKEND=Agg uv run --extra test pytest -q
```

For a targeted check, pass the relevant test files, for example:

```sh
MPLBACKEND=Agg uv run --extra test pytest -q tests/test_policy.py tests/test_efe_per_policy.py
```

See the [CPU quick start](../docs/QUICKSTART.md) for interpreter and dependency setup.
