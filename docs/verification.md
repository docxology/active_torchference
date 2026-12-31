# Verification record — Active Torchference

## Local commands

```bash
python -m pytest -q
```

## Expectations

- Run the commands above on the exact commit under review.
- Record exact commands and results in PR descriptions and [CHANGELOG.md](../CHANGELOG.md).
- Keep documentation links valid and release metadata consistent across `pyproject.toml`/`package.json`, `CITATION.cff`, `CHANGELOG.md` and `codemeta.json`.

## Sidecar metadata

The [manifest](../.docxology/manifest.toml) identifies the repository as
`active_torchference`. The [lock file](../.docxology/.sidecar-lock.toml)
uses plain mode and records no recipients or sealed files. Run
`python -m pytest -q tests/test_repository_metadata.py` to check both
files. The installed-wheel test checks that they stay outside the package.
