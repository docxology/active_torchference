"""Inspect the raw values and sensitivity of paired, verified multi-seed diagnostics."""

from fractions import Fraction
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any

from .output_manager import write_new_html
from .report._evidence import COLUMNS, display_runs, render_page, report_path, verified_input


def _sensitivity(values: list[int | float]) -> dict:
    """Compute all leave-one-out means in linear time after sorting for the median."""
    # Removing a large term from a floating-point total can erase the small terms.
    # Exact binary rationals avoid that cancellation and intermediate overflow.
    total = sum(map(Fraction, values), Fraction(0))
    n = len(values)
    ordered = sorted(values)
    return {
        "median": mean(ordered[(n - 1) // 2 : n // 2 + 1]),
        "without": [float((total - Fraction(value)) / (n - 1)) for value in values],
    }


def _comparison_data(left: dict, right: dict) -> dict:
    from .study_comparison import _compare_verified

    comparison = _compare_verified(left, right)
    rows = []
    for study in (left, right):
        rows.append({run["seed"]: run for run in display_runs(study)})
    pairs = [
        {**pair, "left": rows[0][pair["seed"]], "right": rows[1][pair["seed"]]}
        for pair in comparison["pairs"]
    ]
    metrics = {}
    for key, label in COLUMNS.items():
        aggregate = comparison["aggregate"][key]
        metrics[key] = (
            None
            if aggregate is None
            else {
                "label": label,
                "left": left["aggregate"][key]["mean"],
                "right": right["aggregate"][key]["mean"],
                "delta": aggregate,
                **_sensitivity([pair["deltas"][key] for pair in pairs]),
            }
        )
    # Differences in free-form metadata can contain private keys as well as values.
    differences = comparison["settings_differences"]
    changes = [
        row for row in differences if row["pointer"].split("/")[:3] != ["", "config", "extra"]
    ]
    return {
        "environment": left["environment"],
        "episodes": left["episodes"],
        "max_steps": left["max_steps_per_episode"],
        "reset_alignment": comparison.get("reset_alignment"),
        "mode": left.get("environment_rng", "shared"),
        "pairs": pairs,
        "metrics": metrics,
        "changes": changes,
        "hidden_changes": len(differences) - len(changes),
    }


def _setting(item: dict) -> str:
    if item["pointer"] == "/deterministic":
        labels = {True: "Policy mean", False: "Sampled action"}
        return f'<li>Action selection · {labels[item["left"]]} → {labels[item["right"]]}</li>'
    pointer = escape(item["pointer"])
    sides = [escape(str(item.get(side, "absent"))) for side in ("left", "right")]
    return f"<li><code>{pointer}</code> {sides[0]} → {sides[1]}</li>"


def _alignment(data: dict) -> str:
    proof = data["reset_alignment"]
    if proof is None:
        return "Shared random stream · initial observations unavailable"
    matching, total, unique = proof["matching"], proof["total"], proof["distinct_streams"]
    summary = (
        f"{matching} of {total} initial observations matched · {unique} distinct environment seeds"
    )
    if unique < total:
        summary += f" · {total-unique} reused"
    return summary


def _render(data: dict, left_digest: str, right_digest: str) -> str:
    available = {k: m for k, m in data["metrics"].items() if m is not None}
    rows = []
    for pair in data["pairs"]:
        cells = "".join(f'<td>{pair["deltas"][key]:+.5g}</td>' for key in available)
        rows.append(f'<tr><th scope="row">{pair["seed"]}</th>{cells}</tr>')
    settings = "".join(_setting(row) for row in data["changes"])
    if data["hidden_changes"]:
        settings += f'<li>Private metadata differences omitted ({data["hidden_changes"]})</li>'
    isolated = data["mode"] == "cpu-episode-v1"
    return render_page(
        "paired.html",
        "paired.js",
        data,
        styles=("style.css", "paired.css"),
        title=escape(data["environment"].capitalize()),
        count=len(data["pairs"]),
        episodes=data["episodes"],
        steps=data["max_steps"],
        mode="Isolated CPU episodes" if isolated else "Shared random stream",
        alignment=_alignment(data),
        caution=(
            "Both sides use a separate, repeatable CPU environment stream for each seed and episode. "
            "Agent randomness can still differ. An action changes subsequent states."
            if isolated
            else "These runs share randomness between the model and environment. The same seed can "
            "produce different initial states or noise when settings change."
        ),
        headers="".join(f'<th scope="col">{m["label"]}</th>' for m in available.values()),
        rows="".join(rows),
        settings=settings or "<li>All recorded settings match.</li>",
        left_hash=left_digest,
        right_hash=right_digest,
    )


def write_paired_report(
    left: str | Path, right: str | Path, destination: str | Path
) -> dict[str, Any]:
    """Verify two trusted saved studies and write a new standalone HTML comparison.

    The destination must be outside both inputs. Settings under Config.extra,
    local paths, observations, actions and checkpoints are omitted from the report.
    """
    a, b = Path(left).absolute(), Path(right).absolute()
    path = report_path(destination, a, b)
    with verified_input(a) as (baseline, lhash), verified_input(b) as (candidate, rhash):
        data = _comparison_data(baseline, candidate)
    write_new_html(path, _render(data, lhash, rhash))
    return {
        "verified": True,
        "html": str(path),
        "left_sha256": lhash,
        "right_sha256": rhash,
        "seeds": [row["seed"] for row in data["pairs"]],
        "environment_rng": data["mode"],
    }
