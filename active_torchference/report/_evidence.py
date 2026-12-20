"""Read-only inputs and portable output helpers shared by both study views."""

import hashlib
import json
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from string import Template

from .._artifacts import evidence_path, read_object
from ..study import evidence_sha256, verify_study

COLUMNS = {
    "total_steps": "Steps",
    "distance_mean": "Distance",
    "terminal_distance_mean": "Endpoint distance",
    "vfe_mean": "VFE",
    "efe_mean": "EFE",
    "goal_rate": "Goal rate",
}
_TRACES = ("timesteps", "distance_to_goal", "vfe", "efe")


def report_path(destination: str | Path, *sources: Path) -> Path:
    """Compare directory identities to reject aliases on case-insensitive volumes."""
    target = Path(destination).absolute()
    parent = target.parent.resolve(strict=True)
    for source in sources:
        if any(source.samefile(directory) for directory in (parent, *parent.parents)):
            raise ValueError("Save the HTML report outside the study directory")
    return target


def _fingerprint(source: Path) -> str:
    path = evidence_path(source, source / "study.json")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def verified_input(source: Path):
    """Bind the complete read, including extra trace data, to the original manifest."""
    digest = _fingerprint(source)
    yield verify_study(source), digest
    if _fingerprint(source) != digest:
        raise ValueError("Study manifest changed while reading")


def display_runs(study: dict) -> list[dict]:
    """Select only numerical diagnostics and digests, omitting paths and user settings."""
    source = Path(study["study_dir"])
    result = []
    for run in study["runs"]:
        child = source / run["directory"]
        metrics = read_object(evidence_path(child, child / "logs/metrics.json"))
        if evidence_sha256(child, study["episodes"]) != run["evidence_sha256"]:
            raise ValueError(f"Trial changed while reading {child}")
        row = {key: run[key] for key in ("seed", "evidence_sha256", *COLUMNS)}
        row["traces"] = {key: metrics[key] for key in _TRACES}
        result.append(row)
    return result


def render_page(filename: str, script: str, data: dict, *, styles=("style.css",), **values) -> str:
    """Use one escaping boundary for the data script in each offline asset package."""
    assets = files("active_torchference.report")
    template = Template(assets.joinpath(filename).read_text(encoding="utf-8"))
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.substitute(
        style="\n".join(assets.joinpath(name).read_text(encoding="utf-8") for name in styles),
        script=assets.joinpath(script).read_text(encoding="utf-8"),
        payload=payload,
        **values,
    )
