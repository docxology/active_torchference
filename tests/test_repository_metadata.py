"""Check the public Sidecar metadata and its packaging boundary."""

import tomllib
from importlib.metadata import files
from pathlib import Path


def test_sidecar_metadata_is_repository_only():
    root = Path(__file__).resolve().parents[1]
    metadata = root / ".docxology"
    if not (root / "pyproject.toml").exists():
        # The installed-wheel gate stages only the tests and validation inputs.
        installed = files("active-torchference")
        assert installed
        assert all(".docxology" not in path.parts for path in installed)
        return

    manifest = tomllib.loads((metadata / "manifest.toml").read_text(encoding="utf-8"))
    assert manifest == {
        "schema_version": 1,
        "repo_id": "active_torchference",
        "repo_name": "active_torchference",
        "owner": "",
        "orcid": "",
        "tags": [],
        "license_note": "",
    }
    lock = tomllib.loads((metadata / ".sidecar-lock.toml").read_text(encoding="utf-8"))
    assert lock == {
        "schema_version": 2,
        "mode": "plain",
        "recipients": [],
        "sealed_files": {},
        "recipient_meta": {},
    }
