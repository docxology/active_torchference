"""Render a verified, portable study without a server or plotting dependencies."""

import hashlib
import json
from html import escape
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Any

from ._artifacts import evidence_path, read_object
from .output_manager import write_new_html
from .study import evidence_sha256, verify_study

_COLUMNS = {
    "total_steps": "Steps",
    "distance_mean": "Distance",
    "terminal_distance_mean": "Endpoint",
    "vfe_mean": "VFE",
    "efe_mean": "EFE",
    "goal_rate": "Goal rate",
}
_TRACES = ("timesteps", "distance_to_goal", "vfe", "efe")


def _report_data(source: Path) -> tuple[dict, str]:
    """Exclude local paths and free-form config from the public-facing report."""
    manifest = source / "study.json"
    fingerprint = hashlib.sha256(evidence_path(source, manifest).read_bytes()).hexdigest()
    verified = verify_study(source)
    data = {
        field: verified[field]
        for field in ("environment", "episodes", "max_steps_per_episode", "deterministic", "runs")
    }
    for run in data["runs"]:
        child = source / run.pop("directory")
        metrics = read_object(evidence_path(child, child / "logs/metrics.json"))
        if evidence_sha256(child, data["episodes"]) != run["evidence_sha256"]:
            raise ValueError(f"Trial changed while reading {child}")
        run["traces"] = {key: metrics[key] for key in _TRACES}
    if hashlib.sha256(evidence_path(source, manifest).read_bytes()).hexdigest() != fingerprint:
        raise ValueError("Study manifest changed while reading")
    return {**data, "aggregate": verified["aggregate"]}, fingerprint


def _number(value: float | None, key: str) -> str:
    if value is None:
        return "Not applicable"
    return f"{value:.1%}" if key == "goal_rate" else f"{value:.5g}"


def _cards(aggregate: dict) -> str:
    cards = []
    for key in ("terminal_distance_mean", "vfe_mean", "efe_mean", "goal_rate"):
        metric = aggregate[key]
        value = _number(metric["mean"] if metric else None, key)
        detail = f'± {_number(metric["std"], key)} SD' if metric else "Moving target"
        label = {"terminal_distance_mean": "Endpoint distance"}.get(key, _COLUMNS[key])
        cards.append(
            f"<article><span>{label}</span><strong>{value}</strong>"
            f"<small>{detail}</small></article>"
        )
    return "".join(cards)


def _render(data: dict, digest: str) -> str:
    assets = files("active_torchference").joinpath("report")
    template = Template(assets.joinpath("index.html").read_text(encoding="utf-8"))
    rows = []
    for run in data["runs"]:
        cells = "".join(f"<td>{_number(run[key], key)}</td>" for key in _COLUMNS)
        rows.append(f'<tr><th scope="row">{run["seed"]}</th>{cells}</tr>')
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.substitute(
        style=assets.joinpath("style.css").read_text(encoding="utf-8"),
        script=assets.joinpath("chart.js").read_text(encoding="utf-8"),
        payload=payload,
        title=escape(data["environment"].capitalize()),
        trials=len(data["runs"]),
        episodes=data["episodes"],
        steps=data["max_steps_per_episode"],
        policy="Deterministic" if data["deterministic"] else "Stochastic",
        cards=_cards(data["aggregate"]),
        headers="".join(f'<th scope="col">{name}</th>' for name in _COLUMNS.values()),
        rows="".join(rows),
        digest=digest,
    )


def write_study_report(study_dir: str | Path, destination: str | Path) -> dict[str, Any]:
    """Create a self-contained HTML snapshot from trusted study evidence.

    The destination must be a new .html file outside the study directory,
    in an existing directory. The snapshot contains numerical traces but
    omits free-form config, the checkpoint, and local filesystem paths.
    """
    source = Path(study_dir).absolute()
    target = Path(destination).absolute()
    # Path spelling alone cannot detect case aliases on insensitive volumes.
    parent = target.parent.resolve(strict=True)
    if any(source.samefile(directory) for directory in (parent, *parent.parents)):
        raise ValueError("Save the HTML report outside the study directory")
    data, digest = _report_data(source)
    write_new_html(target, _render(data, digest))
    return {
        "html": str(target),
        "study_sha256": digest,
        "verified": True,
        "seeds": [row["seed"] for row in data["runs"]],
    }
