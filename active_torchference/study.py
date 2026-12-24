"""Independent seeded trials with a portable, verifiable summary.

Each child is an ordinary CLI experiment. The study manifest contains only
relative paths and is published after every trial has passed verification.
"""

import hashlib
import json
from collections.abc import Sequence
from itertools import chain
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch

from ._artifacts import evidence_path, read_object, validate_config
from ._comparison import _RecordedFloat, _first_difference
from ._environment import ENVIRONMENT_PATH, read_environment
from ._environment_stream import ENVIRONMENT_RNG
from ._experiment import (
    _load_saved_settings,
    _trial_options,
    _validate_device_availability,
    _validate_run_config,
    run_experiment,
    validate_run_options,
)
from ._verification import _checkpoint_paths, _episode_paths, verify_run
from .config import Config
from .output_manager import _atomic_output, _reserve_study_directory

_SCHEMA_VERSION = 2
_LEGACY_SCHEMA_VERSIONS = (1,)
_MANIFEST = "study.json"
_METRICS = (
    "total_steps",
    "vfe_mean",
    "efe_mean",
    "distance_mean",
    "terminal_distance_mean",
    "goal_rate",
)


def _study_seeds(seeds: Sequence[int]) -> list[int]:
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes, bytearray)):
        raise ValueError("seeds must be an ordered sequence of integers")
    result = list(seeds)
    if len(result) < 2:
        raise ValueError("a study requires at least two seeds")
    # The CPU generator can produce the same stream for seeds separated by 2**32.
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in result):
        raise ValueError("study seeds must be integers in [0, 4294967295]")
    if len(set(result)) != len(result):
        raise ValueError("study seeds must be distinct")
    return result


def evidence_sha256(child: Path, episodes: int) -> str:
    """Bind the names and bytes of a verified trial's required files in canonical order."""
    digest = hashlib.sha256()
    settings = ["config/config.json", "metadata/run.json", "logs/metrics.json"]
    environment_path = child / ENVIRONMENT_PATH
    if environment_path.exists() or environment_path.is_symlink():
        settings.append(ENVIRONMENT_PATH)
    paths = chain(
        (child / name for name in settings),
        _episode_paths(child, episodes),
        (path for path, _ in _checkpoint_paths(child, episodes)),
    )
    for path in paths:
        digest.update(path.relative_to(child).as_posix().encode("utf-8") + b"\0")
        with evidence_path(child, path).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _diagnostics(metrics: dict[str, Any], environment: str) -> dict[str, Any]:
    """Summarize steps and episode endpoints after verification of all boundaries."""
    distances = metrics["distance_to_goal"]
    # The timestep resets to zero after every completed episode, including
    # one-step episodes. The last recorded step always ends the last episode.
    terminal = [distances[i - 1] for i, t in enumerate(metrics["timesteps"]) if i and t == 0]
    terminal.append(distances[-1])
    goal_rate = None
    if environment == "continuous":
        goal_rate = sum(d < 0.1 for d in terminal) / len(terminal)
    elif environment == "grid":
        goal_rate = sum(d == 0 for d in terminal) / len(terminal)
    return {
        "total_steps": len(distances),
        "vfe_mean": mean(metrics["vfe"]),
        "efe_mean": mean(metrics["efe"]),
        "distance_mean": mean(distances),
        "terminal_distance_mean": mean(terminal),
        "goal_rate": goal_rate,
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Give each seed one vote, including when episode lengths differ."""
    result = {}
    for metric in _METRICS:
        values = [row[metric] for row in runs]
        result[metric] = (
            None
            if values[0] is None
            else {
                "mean": mean(values),
                "std": pstdev(values),
                "min": min(values),
                "max": max(values),
            }
        )
    return result


def _manifest(
    root: Path,
    seeds: list[int],
    shared: dict[str, Any] | None = None,
    *,
    schema_version: int = _SCHEMA_VERSION,
) -> dict[str, Any]:
    """Rebuild the study from the trials, never following manifest-supplied paths."""
    directories = [f"seed-{seed}" for seed in seeds]
    found = {p.name for p in root.iterdir() if p.name.startswith("seed-")}
    if missing := set(directories).difference(found):
        raise ValueError(f"{root}: missing seed directories: {sorted(missing)}")
    if unexpected := found.difference(directories):
        raise ValueError(f"{root}: unexpected seed entries: {sorted(unexpected)}")

    runs = []
    environment = None
    for seed, directory in zip(seeds, directories, strict=True):
        child = root / directory
        config, options = _load_saved_settings(child)
        if options["seed"] != seed:
            raise ValueError(f"{child}: expected seed {seed}, found {options['seed']}")
        settings = {**options, "config": config.to_dict()}
        del settings["seed"], settings["config"]["seed"]
        settings.pop("environment_seed", None)
        if shared is None:
            shared = settings
        elif (pointer := _first_difference(shared, settings)) is not None:
            raise ValueError(f"{child}: inconsistent study settings at {pointer}")
        if schema_version >= 2:
            child_environment = read_environment(child)
            if child_environment is None:
                raise ValueError(f"{child}: missing {ENVIRONMENT_PATH}")
            if environment is None:
                environment = child_environment
            elif (pointer := _first_difference(environment, child_environment)) is not None:
                raise ValueError(f"{child}: inconsistent environment metadata at {pointer}")
        metrics = verify_run(child, config, options)
        runs.append(
            {
                "directory": directory,
                "seed": seed,
                **_diagnostics(metrics, options["environment"]),
                "evidence_sha256": evidence_sha256(child, options["episodes"]),
            }
        )
        del metrics

    assert shared is not None  # The seed list was validated before opening any trials.
    manifest = {
        "schema_version": schema_version,
        **shared,
        "seeds": seeds,
        "runs": runs,
        "aggregate": _aggregate(runs),
    }
    if schema_version >= 2:
        manifest["runtime"] = environment
    return manifest


def verify_study(path: str | Path) -> dict[str, Any]:
    """Verify trusted child evidence and recompute all study details on CPU.

    Returns the manifest with its current absolute directory and verification
    status. This checks internal consistency, not authorship or reproducibility.
    Raises ValueError or OSError for inconsistent or missing evidence.
    """
    root = Path(path).absolute()
    manifest_path = root / _MANIFEST
    try:
        recorded = read_object(evidence_path(root, manifest_path), preserve_decimals=True)
        version = recorded.get("schema_version")
        if type(version) is not int or version not in (_SCHEMA_VERSION, *_LEGACY_SCHEMA_VERSIONS):
            raise ValueError(f"unsupported study schema_version {version!r}")
        seeds = _study_seeds(recorded.get("seeds"))
    except ValueError as exc:
        raise ValueError(f"{manifest_path}: {exc}") from exc
    actual = _manifest(root, seeds, schema_version=version)
    # Compare the exact decimal values emitted by the writer. A different
    # decimal can round to the same binary64 value on ordinary JSON input.
    expected = json.loads(json.dumps(actual, allow_nan=False), parse_float=_RecordedFloat)
    if (pointer := _first_difference(recorded, expected)) is not None:
        raise ValueError(f"{manifest_path}: study evidence disagrees at {pointer}")
    return {**actual, "study_dir": str(root), "verified": True}


def run_study(
    seeds: Sequence[int],
    *,
    config: Config | None = None,
    environment: str = "continuous",
    episodes: int = 1,
    steps: int = 10,
    deterministic: bool = False,
    isolate_environment: bool = False,
    output_root: str | Path = "output",
    name: str | None = None,
) -> dict[str, Any]:
    """Run at least two distinct unsigned 32-bit seeds in a fresh directory.

    The ordered seeds override the supplied config seed. Each trial starts
    from new models and a new environment. Set isolate_environment=True to
    give each episode a private CPU environment generator whose draws do not
    depend on agent sampling or earlier episodes. A failed study retains any partial
    evidence without publishing a completed manifest. The CPU generator
    state is restored on exit. Accelerator runs may reseed accelerator RNGs.
    """
    seeds = _study_seeds(seeds)
    options = {
        "environment": environment,
        "episodes": episodes,
        "max_steps_per_episode": steps,
        "deterministic": deterministic,
    }
    if isolate_environment is True:
        options["environment_rng"] = ENVIRONMENT_RNG
    validate_run_options(_trial_options(options, seeds[0]))
    if config is None:
        config = Config()
    if not isinstance(config, Config):
        raise TypeError("config must be a Config instance")
    values = config.to_dict()
    del values["seed"]
    base = validate_config({**values, "seed": seeds[0]})
    _validate_run_config(base, environment, isolate_environment=isolate_environment)
    _validate_device_availability(base)
    root = _reserve_study_directory(Path(output_root).absolute(), name)

    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            trial = Config.from_dict({**values, "seed": seed}, apply_seed=False)
            try:
                run_experiment(trial, _trial_options(options, seed), root, f"seed-{seed}")
            except (OSError, ArithmeticError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{root}: trial seed {seed} failed: {exc}") from exc

    try:
        manifest = _manifest(root, seeds, {**options, "config": values})
    except ValueError as exc:
        raise RuntimeError(f"cannot verify completed trials: {exc}") from exc
    with _atomic_output(root / _MANIFEST) as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {**manifest, "study_dir": str(root), "verified": True}
