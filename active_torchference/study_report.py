"""Render a verified, portable study without a server or plotting dependencies."""

from html import escape
from pathlib import Path
from typing import Any

from .output_manager import write_new_html
from .report._evidence import COLUMNS, display_runs, render_page, report_path, verified_input


def _report_data(source: Path) -> tuple[dict, str]:
    """Exclude local paths and free-form config from the public-facing report."""
    with verified_input(source) as (study, digest):
        fields = ("environment", "episodes", "max_steps_per_episode", "deterministic", "aggregate")
        data = {key: study[key] for key in fields}
        data["runs"] = display_runs(study)
        data["mode"] = study.get("environment_rng", "shared")
    return data, digest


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
        label = COLUMNS[key]
        cards.append(
            f"<article><span>{label}</span><strong>{value}</strong>"
            f"<small>{detail}</small></article>"
        )
    return "".join(cards)


def _render(data: dict, digest: str) -> str:
    rows = []
    for run in data["runs"]:
        cells = "".join(f"<td>{_number(run[key], key)}</td>" for key in COLUMNS)
        rows.append(f'<tr><th scope="row">{run["seed"]}</th>{cells}</tr>')
    return render_page(
        "index.html",
        "chart.js",
        data,
        mode=(
            "Isolated CPU episodes" if data["mode"] == "cpu-episode-v1" else "Shared random stream"
        ),
        title=escape(data["environment"].capitalize()),
        trials=len(data["runs"]),
        episodes=data["episodes"],
        steps=data["max_steps_per_episode"],
        policy="Deterministic" if data["deterministic"] else "Stochastic",
        cards=_cards(data["aggregate"]),
        headers="".join(f'<th scope="col">{name}</th>' for name in COLUMNS.values()),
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
    target = report_path(destination, source)
    data, digest = _report_data(source)
    write_new_html(target, _render(data, digest))
    return {
        "html": str(target),
        "study_sha256": digest,
        "verified": True,
        "seeds": [row["seed"] for row in data["runs"]],
    }
