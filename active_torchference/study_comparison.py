"""Paired, descriptive comparisons of two verified multi-seed studies."""

from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path
from sys import float_info
from typing import Any

from ._artifacts import evidence_path, read_object
from ._environment_stream import episode_key
from ._verification import _episode_paths
from .study import _METRICS, _aggregate, evidence_sha256, verify_study

_MISSING = object()
_MATCHED_OPTIONS = ("environment", "episodes", "max_steps_per_episode")


def _settings_differences(left: Any, right: Any, pointer: str) -> Iterator[dict[str, Any]]:
    """Diff resolved JSON settings in key/index order, distinguishing absence from null."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            token = key.replace("~", "~0").replace("/", "~1")
            yield from _settings_differences(
                left.get(key, _MISSING), right.get(key, _MISSING), f"{pointer}/{token}"
            )
    elif isinstance(left, list) and isinstance(right, list):
        for index, (a, b) in enumerate(zip_longest(left, right, fillvalue=_MISSING)):
            yield from _settings_differences(a, b, f"{pointer}/{index}")
    elif type(left) is not type(right) or left != right:
        change = {"pointer": pointer}
        if left is not _MISSING:
            change["left"] = left
        if right is not _MISSING:
            change["right"] = right
        yield change


def _matched_seeds(left: dict, right: dict) -> list[int]:
    if left.get("environment_rng") != right.get("environment_rng"):
        raise ValueError("incompatible environment_rng: both studies must use the same mode")
    for key in _MATCHED_OPTIONS:
        if left[key] != right[key]:
            raise ValueError(f"incompatible {key}: {left[key]!r} vs {right[key]!r}")
    for key in ("obs_dim", "action_dim"):
        a, b = left["config"][key], right["config"][key]
        if a != b:
            raise ValueError(f"incompatible config/{key}: {a} vs {b}")
    a, b = set(left["seeds"]), set(right["seeds"])
    if a != b:
        raise ValueError(
            f"incompatible seeds: left only {sorted(a - b)}, right only {sorted(b - a)}"
        )
    return sorted(a)


def _deltas(left: dict, right: dict) -> dict[str, float | int | None]:
    result = {}
    for metric in _METRICS:
        if left[metric] is None:  # Both trials track an oscillator with no fixed goal.
            result[metric] = None
            continue
        value = right[metric] - left[metric]
        if not -float_info.max <= value <= float_info.max:
            raise ValueError(f"non-finite delta for {metric} at seed {left['seed']}")
        result[metric] = value
    return result


def compare_studies(left: str | Path, right: str | Path) -> dict[str, Any]:
    """Verify both trusted studies and summarize RIGHT minus LEFT for each matched seed.

    Require equal environments, RNG modes, observation/action dimensions, episode counts,
    step budgets and seed sets. Other config and deterministic-mode differences
    are returned as JSON Pointers and their corresponding values. Missing sides
    are omitted. Sign counts describe the raw deltas, with no directional
    preference or statistical inference. Each seed contributes equally.
    """
    return _compare_verified(verify_study(left), verify_study(right))


def _reset_alignment(left: dict, right: dict, seeds: list[int]) -> dict:
    """Measure actual reset agreement without exporting the observation vectors."""
    streams = set()
    mismatches = []
    episodes = left["episodes"]
    sides = [
        (Path(study["study_dir"]), {r["seed"]: r for r in study["runs"]}) for study in (left, right)
    ]
    for seed in seeds:
        children = [root / runs[seed]["directory"] for root, runs in sides]
        paths = [_episode_paths(child, episodes) for child in children]
        for index, files in enumerate(zip(*paths, strict=True)):
            streams.add(episode_key(seed, index))
            resets = []
            for child, path in zip(children, files, strict=True):
                episode = read_object(evidence_path(child, path))
                if "initial_observation" not in episode:
                    raise ValueError(f"{path}: missing initial_observation")
                resets.append(episode["initial_observation"])
            if resets[0] != resets[1]:
                mismatches.append({"seed": seed, "episode": index + 1})
        for child, (_, runs) in zip(children, sides, strict=True):
            if evidence_sha256(child, episodes) != runs[seed]["evidence_sha256"]:
                raise ValueError(f"Trial changed during comparison: {child}")
    total = len(seeds) * episodes
    return {
        "total": total,
        "matching": total - len(mismatches),
        "distinct_streams": len(streams),
        "mismatches": mismatches,
    }


def _compare_verified(baseline: dict, candidate: dict) -> dict[str, Any]:
    """Compare verified summaries and check the paired reset vectors for isolated runs."""
    seeds = _matched_seeds(baseline, candidate)
    left_by_seed = {run["seed"]: run for run in baseline["runs"]}
    right_by_seed = {run["seed"]: run for run in candidate["runs"]}
    pairs = [
        {"seed": seed, "deltas": _deltas(left_by_seed[seed], right_by_seed[seed])} for seed in seeds
    ]
    aggregate = _aggregate([pair["deltas"] for pair in pairs])
    for metric, summary in aggregate.items():
        if summary is None:
            continue
        values = [pair["deltas"][metric] for pair in pairs]
        summary.update(
            negative=sum(value < 0 for value in values),
            zero=sum(value == 0 for value in values),
            positive=sum(value > 0 for value in values),
        )

    return {
        **(
            {"reset_alignment": _reset_alignment(baseline, candidate, seeds)}
            if "environment_rng" in baseline
            else {}
        ),
        "left": baseline["study_dir"],
        "right": candidate["study_dir"],
        "verified": True,
        **{key: baseline[key] for key in (*_MATCHED_OPTIONS, "environment_rng") if key in baseline},
        "seeds": seeds,
        "settings_differences": [
            difference
            for key in ("config", "deterministic")
            for difference in _settings_differences(baseline[key], candidate[key], f"/{key}")
        ],
        "pairs": pairs,
        "aggregate": aggregate,
    }
