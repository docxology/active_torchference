"""Exercise the shipped, standalone study report with real trial evidence."""

import json
import re
from pathlib import Path

import pytest

from active_torchference.cli import main
from active_torchference.config import Config
from active_torchference.study import run_study
from active_torchference.study_report import write_study_report


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    config = Config(extra={"note": "</script><script>private_note()</script>"})
    result = run_study(
        [22, 33],
        environment="oscillator",
        episodes=2,
        steps=3,
        output_root=root,
        name="private-run",
        config=config,
    )
    return Path(result["study_dir"])


def test_report_is_portable_deterministic_and_excludes_config(study, tmp_path):
    report = tmp_path / "report.html"
    info = write_study_report(study, report)
    assert info["verified"] and Path(info["html"]) == report
    assert info["seeds"] == [22, 33]
    html = report.read_text(encoding="utf-8")
    assert "private_note" not in html and str(study) not in html
    assert "<script src" not in html and "https://" not in html
    assert "Not applicable" in html and "Seed" in html
    payload = json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', html)[1]
    )
    assert payload["episodes"] == 2
    assert len(payload["runs"]) == 2
    metrics = json.loads((study / "seed-22/logs/metrics.json").read_text())
    assert payload["runs"][0]["traces"]["distance_to_goal"] == metrics["distance_to_goal"]
    assert payload["runs"][0]["traces"]["timesteps"] == [0, 1, 2, 0, 1, 2]
    copy = tmp_path / "another.html"
    write_study_report(study, copy)
    assert copy.read_bytes() == report.read_bytes()


def test_cli_report_respects_existing_destinations(study, tmp_path, capsys):
    path = tmp_path / "test.html"
    args = ["--report-study", str(study), "--html", str(path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    original = path.read_bytes()
    for extra, code in [([], 1), (["--seed", "9"], 2), (["--html", str(path)], 2)]:
        with pytest.raises(SystemExit) as error:
            main(args + extra)
        assert error.value.code == code
        assert path.read_bytes() == original
    for invalid in [args[:2], args[2:], args + args]:
        with pytest.raises(SystemExit) as error:
            main(invalid)
        assert error.value.code == 2


def test_no_report_inside_study_or_at_link(study, tmp_path):
    with pytest.raises(ValueError):
        write_study_report(study, study / "seed-22" / "report.html")
    with pytest.raises(ValueError):
        write_study_report(study, tmp_path / "typo.json")
    path = tmp_path / "link.html"
    path.symlink_to(tmp_path / "missing.html")
    with pytest.raises((OSError, ValueError)):
        write_study_report(study, path)
    assert path.is_symlink() and not path.exists()


def test_corrupt_evidence_produces_no_html(tmp_path):
    root = run_study([11, 12], environment="grid", steps=1, output_root=tmp_path)
    trial = Path(root["study_dir"]) / "seed-12"
    (trial / "logs/metrics.json").write_text("{}")
    html = tmp_path / "evidence.html"
    with pytest.raises((OSError, ValueError)):
        write_study_report(root["study_dir"], html)
    assert not html.exists()


def test_report_rejects_alias_of_input_directory(study, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(study, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        write_study_report(study, alias / "bad.html")
    # On a case-insensitive volume, resolve() need not canonicalize case.
    other = study.with_name(study.name.swapcase())
    if other.exists() and other.samefile(study):
        with pytest.raises(ValueError, match="outside"):
            write_study_report(study, other / "bad.html")
    assert not (study / "bad.html").exists()
