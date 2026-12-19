#!/usr/bin/env python3
"""Run examples in isolated directories and validate their generated artifacts."""

import argparse
from base64 import b64decode
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from itertools import chain, islice
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
from struct import error as StructError
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageSequence
import torch

from active_torchference import ActiveInferenceAgent, Config
from examples.epistemic_pragmatic_balance import (
    COMPARISON_OUTPUT,
    COMPARISON_PLOT,
    SEED as SWEEP_SEED,
    SWEEP_SETTINGS,
    balance_run_name,
)


@dataclass(frozen=True)
class _Example:
    output_name: str
    timeout: int
    episodes: int = 1
    plots: tuple[str, ...] = ()
    animations: tuple[str, ...] = ()
    max_steps: int | None = None
    environment: str | None = None
    deterministic: bool = False


@dataclass(frozen=True)
class _Episode:
    steps: int
    done: bool
    total_vfe: float
    total_efe: float
    observations: list[list[float]]
    actions: list[list[float]]
    final_belief: list[float]


@dataclass(frozen=True)
class _RunEvidence:
    config: dict | None
    episodes: list[_Episode]


_ROOT = Path(__file__).resolve().parent
_CONFIG_FIELDS = frozenset(field.name for field in fields(Config) if field.init)
_BELIEF_PLOTS = ("free_energy.png", "beliefs.png")
_NAVIGATION_PLOTS = _BELIEF_PLOTS + ("trajectory.png", "summary.png")
_ANALYSIS_PLOTS = (
    "beliefs_with_uncertainty.png",
    "efe_per_action.png",
    "epistemic_pragmatic_balance.png",
)
_REPORT_PLOTS = ("free_energy.png",) + _ANALYSIS_PLOTS
_ANIMATIONS = ("trajectory_animation.gif", "beliefs_animation.gif", "comprehensive_animation.gif")
_IMAGE_TRAILERS = {"PNG": b"\0\0\0\0IEND\xaeB`\x82", "GIF": b";"}
_CUSTOM_METRICS = {"grid": "unique_positions", "oscillator": "tracking_error"}
_GRID_SIZE = 5
_FLOAT32_EPS = float(torch.finfo(torch.float32).eps)
_EXAMPLES = {
    "unified_output_example": _Example(
        "unified_demo",
        120,
        3,
        _NAVIGATION_PLOTS + ("actions.png",),
        _ANIMATIONS,
        max_steps=50,
        environment="navigation",
    ),
    "simple_navigation": _Example(
        "simple_navigation",
        180,
        5,
        _NAVIGATION_PLOTS + ("actions.png",),
        _ANIMATIONS,
        max_steps=32,
        environment="navigation",
    ),
    "gridworld_exploration": _Example(
        "gridworld_exploration",
        120,
        3,
        _NAVIGATION_PLOTS,
        max_steps=40,
        environment="grid",
    ),
    "custom_environment": _Example(
        "oscillator_tracking",
        240,
        3,
        _NAVIGATION_PLOTS + ("tracking_error.png",),
        max_steps=128,
        environment="oscillator",
    ),
    "epistemic_pragmatic_balance": _Example(
        COMPARISON_OUTPUT, 300, max_steps=24, environment="navigation", deterministic=True
    ),
    "complete_analysis_demo": _Example(
        "complete_analysis",
        120,
        plots=_BELIEF_PLOTS + _ANALYSIS_PLOTS + ("analysis_report.html",),
        animations=("beliefs_animation.gif",),
        max_steps=16,
        environment="navigation",
        deterministic=True,
    ),
    "comprehensive_fixes_demo": _Example(
        "comprehensive_fixes",
        120,
        plots=_NAVIGATION_PLOTS + ("actions.png",) + _ANALYSIS_PLOTS,
        animations=_ANIMATIONS,
        max_steps=12,
        environment="navigation",
        deterministic=True,
    ),
}


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text}")
    return value


def _number(value) -> bool:
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _positive_int(value) -> bool:
    return type(value) is int and value > 0


def _read_object(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        data = json.load(file, parse_float=_finite_float, parse_constant=_finite_float)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _validate_config(config: dict) -> Config:
    if missing := _CONFIG_FIELDS - config.keys():
        raise ValueError(f"missing configuration fields: {', '.join(sorted(missing))}")
    if unexpected := config.keys() - _CONFIG_FIELDS:
        names = ", ".join(sorted(map(str, unexpected)))
        raise ValueError(f"unexpected configuration fields: {names}")
    return Config.from_dict(config, apply_seed=False)


def _read_config(path: Path) -> dict:
    config = _read_object(path)
    _validate_config(config)
    return config


def _read_episode(path: Path, config: dict | None, example: _Example) -> _Episode:
    episode = _read_object(path)
    steps = episode.get("steps")
    if not _positive_int(steps):
        raise ValueError("steps must be a positive integer")
    done = episode.get("done")
    if type(done) is not bool:
        raise ValueError("done must be a boolean")
    cap = example.max_steps
    if cap is not None:
        if steps > cap:
            raise ValueError(f"steps exceeds the per-episode cap of {cap}")
        if steps < cap:
            if example.environment == "oscillator":
                raise ValueError(f"expected {cap} steps; early termination is not possible")
            if not done:
                raise ValueError(f"expected {cap} steps unless done")
    if example.environment == "oscillator" and done:
        raise ValueError("oscillator cannot report done within the step cap")
    for key, dimension in (
        ("observations", "obs_dim"),
        ("preferred_observations", "obs_dim"),
        ("actions", "action_dim"),
        ("beliefs", "hidden_dim"),
    ):
        values = episode.get(key)
        width = config[dimension] if config is not None else None
        if (
            not isinstance(values, list)
            or len(values) != steps
            or any(
                not isinstance(row, list)
                or not row
                or (width is not None and len(row) != width)
                or not all(map(_number, row))
                for row in values
            )
        ):
            raise ValueError(
                f"{key} must contain {steps} finite vectors of the configured dimension"
            )
    if example.output_name == COMPARISON_OUTPUT:
        if any(preferred != [2.0, 2.0] for preferred in episode["preferred_observations"]):
            raise ValueError("sweep preferred_observations must all equal [2.0, 2.0]")
        if any(len(action) != 2 for action in episode["actions"]):
            raise ValueError("sweep actions must have two coordinates")
    for metric in ("vfe", "efe"):
        total, average = episode.get(f"total_{metric}"), episode.get(f"avg_{metric}")
        if not _number(total) or not _number(average) or not math.isclose(total / steps, average):
            raise ValueError(f"total_{metric} and avg_{metric} must be finite and agree with steps")
    return _Episode(
        steps,
        done,
        episode["total_vfe"],
        episode["total_efe"],
        episode["observations"],
        episode["actions"],
        episode["beliefs"][-1],
    )


def _check_goal_stop(distances: list[float], episode: _Episode, index: int, *, grid: bool) -> None:
    for step, distance in enumerate(distances):
        if distance < 0:
            raise ValueError(f"episode {index:04d} distance_to_goal cannot be negative")
        reached = distance == 0 if grid else distance < 0.1
        if step < episode.steps - 1:
            if reached:
                raise ValueError(
                    f"episode {index:04d} continued after reaching its goal at step {step}"
                )
        elif episode.done != reached:
            raise ValueError(f"episode {index:04d} done disagrees with its last distance_to_goal")


def _grid_cell(observation: list[float], step: int) -> tuple[int, int]:
    if len(observation) == 2 and all(
        -_FLOAT32_EPS <= coordinate <= 1.0 for coordinate in observation
    ):
        x, y = (round(coordinate * _GRID_SIZE) for coordinate in observation)
        if all(
            0 <= axis < _GRID_SIZE
            and math.isclose(coordinate, axis / _GRID_SIZE, rel_tol=0.0, abs_tol=_FLOAT32_EPS)
            for axis, coordinate in zip((x, y), observation)
        ):
            return x, y
    raise ValueError(f"observation at recorded step {step} is not a normalized 5x5 grid cell")


def _check_grid_coverage(
    episodes: list[_Episode], counts: list[float], distances: list[float]
) -> None:
    visited = set()
    observations = chain.from_iterable(episode.observations for episode in episodes)
    for step, (observation, count, distance) in enumerate(zip(observations, counts, distances)):
        cell = _grid_cell(observation, step)
        if distance != sum(_GRID_SIZE - 1 - axis for axis in cell):
            raise ValueError(f"distance_to_goal disagrees with grid cell at recorded step {step}")
        visited.add(cell)
        if count != len(visited):
            raise ValueError(
                f"custom.unique_positions disagrees with cumulative grid coverage "
                f"at recorded step {step}"
            )


def _check_oscillator_distances(episode: _Episode, distances: list[float], index: int) -> None:
    x = y = travel = 0.0
    for step, (action, recorded) in enumerate(zip(episode.actions, distances)):
        if len(action) != 2:
            raise ValueError(f"episode {index:04d} oscillator actions must have two coordinates")
        dx, dy = (0.1 * value for value in action)
        x += dx
        y += dy
        travel += math.hypot(dx, dy)
        phase = 0.05 * (step + 1)
        expected = math.hypot(x - 2 * math.sin(phase), y - 2 * math.cos(phase))
        # The environment accumulates in float32; account for rounding along the path.
        tolerance = (step + 4) * _FLOAT32_EPS * (2.0 + travel)
        if (
            recorded < 0
            or not math.isfinite(expected)
            or not math.isfinite(tolerance)
            or not math.isclose(recorded, expected, rel_tol=0.0, abs_tol=tolerance)
        ):
            raise ValueError(
                f"episode {index:04d} distance_to_goal disagrees with oscillator replay at step {step}"
            )


def _read_metrics(path: Path, episodes: list[_Episode], example: _Example) -> dict:
    metrics = _read_object(path)
    timesteps = metrics.get("timesteps")
    if (
        not isinstance(timesteps, list)
        or not timesteps
        or any(type(step) is not int for step in timesteps)
    ):
        raise ValueError("timesteps must be a nonempty integer series")
    count = len(timesteps)
    if episodes:
        expected_steps = chain.from_iterable(range(episode.steps) for episode in episodes)
        if count != sum(episode.steps for episode in episodes) or any(
            a != b for a, b in zip(timesteps, expected_steps)
        ):
            raise ValueError("timesteps disagree with the sequence of episode lengths")

    def check_series(values, key):
        if not isinstance(values, list) or len(values) != count or not all(map(_number, values)):
            raise ValueError(f"{key} must contain {count} finite values")

    for key in ("vfe", "efe", "distance_to_goal"):
        check_series(metrics.get(key), key)
    for key in ("vfe", "efe"):
        values = iter(metrics[key])
        for index, episode in enumerate(episodes):
            # Match the runner's stepwise accumulation, including for signed EFE.
            total = 0.0
            for value in islice(values, episode.steps):
                total += value
            if not math.isclose(total, getattr(episode, f"total_{key}"), abs_tol=1e-9):
                raise ValueError(f"{key} total disagrees with episode {index:04d}")
    custom = metrics.get("custom")
    if not isinstance(custom, dict):
        raise ValueError("custom must be a JSON object")
    custom_metric = _CUSTOM_METRICS.get(example.environment)
    if custom_metric is not None:
        check_series(custom.get(custom_metric), f"custom.{custom_metric}")

    distances = metrics["distance_to_goal"]
    if example.environment == "grid":
        _check_grid_coverage(episodes, custom["unique_positions"], distances)
    elif example.environment == "oscillator" and custom["tracking_error"] != distances:
        raise ValueError("custom.tracking_error disagrees with distance_to_goal")

    start = 0
    for index, episode in enumerate(episodes):
        end = start + episode.steps
        if example.environment in ("navigation", "grid"):
            _check_goal_stop(
                distances[start:end], episode, index, grid=example.environment == "grid"
            )
        elif example.environment == "oscillator":
            _check_oscillator_distances(episode, distances[start:end], index)
        start = end
    return metrics


def _check_checkpoint(
    path: Path, config: dict | None, last_episode: _Episode | None, *, deterministic: bool
) -> None:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (
        EOFError,
        IndexError,
        KeyError,
        OverflowError,
        RuntimeError,
        TypeError,
        UnpicklingError,
    ) as error:
        raise ValueError(f"unreadable PyTorch checkpoint: {error}") from error
    if not isinstance(state, dict):
        raise ValueError("expected a saved agent state")
    for section in ("models", "beliefs", "policy", "config"):
        if not isinstance(state.get(section), dict):
            raise ValueError(f"checkpoint {section} must be a dictionary")

    restore_config = _validate_config(state["config"])
    if config is not None and state["config"] != config:
        raise ValueError("checkpoint configuration disagrees with config.json")
    restore_config.device = torch.device("cpu")

    for name in ("generative", "transition"):
        model = state["models"].get(name)
        if not isinstance(model, dict) or not model:
            raise ValueError(f"checkpoint models.{name} must be a nonempty state dictionary")
        if not all(isinstance(key, str) for key in model):
            raise ValueError(f"checkpoint models.{name} parameter names must be strings")
    for section, names, width in (
        (
            "beliefs",
            ("mean", "log_std", "prior_mean", "prior_log_std"),
            restore_config.hidden_dim,
        ),
        ("policy", ("action_mean", "action_log_std"), restore_config.action_dim),
    ):
        for name in names:
            vector = state[section].get(name)
            if (
                not isinstance(vector, list)
                or len(vector) != width
                or not all(map(_number, vector))
            ):
                raise ValueError(
                    f"checkpoint {section}.{name} must be a vector of {width} finite numbers"
                )

    try:
        with torch.random.fork_rng(devices=[]):
            ActiveInferenceAgent(restore_config).load_state(state)
    except (OverflowError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"could not restore checkpoint: {error}") from error
    if last_episode is not None:
        # Both artifacts serialize the same post-update tensors as numeric lists.
        if state["beliefs"]["mean"] != last_episode.final_belief:
            raise ValueError(
                "checkpoint belief mean disagrees with the final episode's last belief"
            )
        if deterministic and state["policy"]["action_mean"] != last_episode.actions[-1]:
            raise ValueError("checkpoint action mean disagrees with the final deterministic action")


class _ReportContents(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources: list[str | None] = []
        self.metrics: dict[str, list[str]] = {}
        self._label: str | None = None
        self._field: str | None = None
        self._text: list[str] = []
        self._reading_text = False

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.sources.append(dict(attrs).get("src"))
        if tag == "dt" or (tag == "dd" and self._label is not None):
            self._field = tag
            self._text.clear()
            self._reading_text = True
        elif self._field == "dd":
            # The summary value is the text before its description span.
            self._reading_text = False
        elif self._field is None:
            self._label = None

    def handle_endtag(self, tag):
        if tag == self._field:
            text = "".join(self._text).strip()
            if tag == "dt":
                self._label = text
            elif self._label is not None:
                self.metrics.setdefault(self._label, []).append(text)
                self._label = None
            self._field = None
            self._reading_text = False
        elif self._field is None:
            self._label = None

    def handle_data(self, data):
        if self._reading_text:
            self._text.append(data)


def _check_report(path: Path, metrics: dict | None, config: dict | None) -> None:
    text = path.read_text(encoding="utf-8").strip()
    if text[:15].lower() != "<!doctype html>" or text[-7:].lower() != "</html>":
        raise ValueError("expected a complete HTML report")
    parser = _ReportContents()
    parser.feed(text)
    parser.close()
    if len(parser.sources) != len(_REPORT_PLOTS):
        raise ValueError(
            f"expected {len(_REPORT_PLOTS)} embedded plots, found {len(parser.sources)}"
        )

    prefix = "data:image/png;base64,"
    seen: set[bytes] = set()
    for source, plot in zip(parser.sources, _REPORT_PLOTS):
        if not source or not source.startswith(prefix):
            raise ValueError(f"expected an embedded PNG for {plot}")
        try:
            embedded = b64decode(source[len(prefix) :], validate=True)
        except ValueError as error:
            raise ValueError(f"invalid base64 for embedded {plot}") from error
        try:
            # The producer embeds the exact bytes it saves in each detached plot.
            if not embedded or embedded != path.with_name(plot).read_bytes():
                raise ValueError(f"embedded {plot} does not match the saved plot")
        except FileNotFoundError as error:
            raise ValueError(f"saved plot for embedded {plot} is missing") from error
        digest = sha256(embedded).digest()
        if digest in seen:
            raise ValueError(f"embedded {plot} duplicates another report plot")
        seen.add(digest)

    if config is not None:
        candidates = str(config["num_rollouts"])
        if parser.metrics.get("Candidates per step") != [candidates]:
            raise ValueError(
                f"Candidates per step disagrees with config.json (expected {candidates})"
            )
    if metrics is not None:
        expected = (
            ("Recorded steps", str(len(metrics["timesteps"]))),
            ("Mean VFE", f"{np.mean(metrics['vfe'], dtype=np.float64):.4f}"),
            ("Mean weighted EFE", f"{np.mean(metrics['efe'], dtype=np.float64):.4f}"),
        )
        for label, value in expected:
            if parser.metrics.get(label) != [value]:
                raise ValueError(f"{label} disagrees with metrics.json (expected {value})")


def _check_media(path: Path, *, expected_frames: int | None = None) -> None:
    image_format = path.suffix[1:].upper()
    trailer = _IMAGE_TRAILERS[image_format]
    with path.open("rb") as file:
        size = file.seek(0, os.SEEK_END)
        file.seek(max(0, size - len(trailer)))
        if file.read(len(trailer)) != trailer:
            raise ValueError(f"incomplete {image_format} image")
        try:
            if image_format == "GIF":
                frame_count = 0
                with Image.open(file, formats=["GIF"]) as image:
                    for frame in ImageSequence.Iterator(image):
                        frame.load()
                        frame_count += 1
                if expected_frames is not None and frame_count != expected_frames:
                    raise ValueError(f"expected {expected_frames} GIF frames, found {frame_count}")
            else:
                with Image.open(file, formats=["PNG"]) as image:
                    image.verify()
                with Image.open(file, formats=["PNG"]) as image:
                    image.load()
        except (Image.DecompressionBombError, OSError, StructError, SyntaxError) as error:
            raise ValueError(f"invalid {image_format} image: {error}") from error


def _sweep_start(episode: _Episode, config: dict) -> tuple[list[float], list[float]]:
    dtype = getattr(torch, config["dtype"].removeprefix("torch."))
    eps = torch.finfo(dtype).eps
    position, tolerance = [], []
    for observation, action in zip(episode.observations[0], episode.actions[0]):
        movement = 0.1 * action
        position.append(observation - movement)
        tolerance.append(eps * (1.0 + abs(observation) + abs(movement)))
    return position, tolerance


class _ArtifactValidator:
    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.errors: list[str] = []

    def check(self, path: Path, reader):
        name = path.relative_to(self.work_dir)
        try:
            return reader(path)
        except FileNotFoundError:
            self.errors.append(f"{name}: missing")
        except (OSError, ValueError) as error:
            self.errors.append(f"{name}: {error}")
        return None

    def experiment(self, directory: Path, example: _Example, weights=None) -> _RunEvidence:
        config_path = directory / "config/config.json"
        config = self.check(config_path, _read_config)
        if (
            config is not None
            and weights is not None
            and (config["epistemic_weight"], config["pragmatic_weight"]) != weights
        ):
            self.errors.append(
                f"{config_path.relative_to(self.work_dir)}: expected weights {weights}"
            )
        data_dir = directory / "data"
        expected = [data_dir / f"episode_{episode:04d}.json" for episode in range(example.episodes)]
        for path in sorted(set(data_dir.glob("episode_*.json")).difference(expected)):
            self.errors.append(f"{path.relative_to(self.work_dir)}: unexpected episode file")
        episodes = []
        last_episode = None
        for path in expected:
            last_episode = self.check(path, lambda file: _read_episode(file, config, example))
            if last_episode is not None:
                episodes.append(last_episode)
        if len(episodes) != example.episodes:
            episodes.clear()
        metrics = self.check(
            directory / "logs/metrics.json",
            lambda file: _read_metrics(file, episodes, example),
        )
        self.check(
            directory / "checkpoints/final_checkpoint.pt",
            lambda file: _check_checkpoint(
                file, config, last_episode, deterministic=example.deterministic
            ),
        )
        for filename in example.plots:
            path = directory / "visualizations" / filename
            if path.suffix == ".html":
                self.check(path, lambda file: _check_report(file, metrics, config))
            else:
                self.check(path, _check_media)
        expected_frames = last_episode.steps if last_episode is not None else None
        for filename in example.animations:
            self.check(
                directory / "animations" / filename,
                lambda file: _check_media(file, expected_frames=expected_frames),
            )
        return _RunEvidence(config, episodes)

    def validate(self, example: _Example) -> None:
        directory = self.work_dir / "output" / example.output_name
        if example.output_name == COMPARISON_OUTPUT:
            self.check(directory / COMPARISON_PLOT, _check_media)
            runs = {balance_run_name(*weights): weights for weights in SWEEP_SETTINGS}
            for path in sorted(directory.glob("*/")):
                if path.name not in runs:
                    self.errors.append(f"{path.relative_to(self.work_dir)}: unexpected balance run")
            reference = reference_start = None
            for subrun, weights in runs.items():
                run_dir = directory / subrun
                run = self.experiment(run_dir, example, weights)
                config = run.config
                if config is None:
                    continue
                path = run_dir.relative_to(self.work_dir)
                if config["seed"] != SWEEP_SEED:
                    self.errors.append(f"{path}/config/config.json: expected seed {SWEEP_SEED}")
                if reference is None:
                    reference = config
                else:
                    changed = sorted(
                        key
                        for key in config
                        if key not in ("seed", "epistemic_weight", "pragmatic_weight")
                        and config[key] != reference[key]
                    )
                    if changed:
                        self.errors.append(
                            f"{path}/config/config.json: "
                            f"non-weight settings differ across comparison arms: {', '.join(changed)}"
                        )
                if not run.episodes:
                    continue
                position, tolerance = _sweep_start(run.episodes[0], config)
                if not all(map(math.isfinite, position)):
                    self.errors.append(
                        f"{path}/data/episode_0000.json: non-finite initial position"
                    )
                    continue
                if reference_start is None:
                    reference_start = position, tolerance
                else:
                    first, first_tolerance = reference_start
                    if any(
                        not math.isclose(a, b, rel_tol=0.0, abs_tol=a_tol + b_tol)
                        for a, b, a_tol, b_tol in zip(position, first, tolerance, first_tolerance)
                    ):
                        self.errors.append(
                            f"{path}/data/episode_0000.json: initial position differs across "
                            "comparison arms"
                        )
        else:
            self.experiment(directory, example)


def _run_example(script: Path, work_dir: Path, example: _Example) -> dict:
    work_dir.mkdir()
    log_path = work_dir / "process.log"
    validation = _ArtifactValidator(work_dir)
    started = time.monotonic()
    returncode = None
    env = {**os.environ, "MPLBACKEND": "Agg"}
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_ROOT)
    with log_path.open("wb") as log:
        try:
            result = subprocess.run(
                [sys.executable, str(script)],
                cwd=work_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=example.timeout,
                check=False,
            )
            returncode = result.returncode
            if returncode != 0:
                validation.errors.append(f"child exited with status {returncode}")
        except subprocess.TimeoutExpired:
            validation.errors.append(f"child timed out after {example.timeout}s")
        except OSError as error:
            validation.errors.append(f"could not start child: {error}")
    elapsed = time.monotonic() - started
    if returncode == 0:
        validation.validate(example)
    artifacts = sorted(
        path.relative_to(work_dir).as_posix()
        for path in (work_dir / "output").rglob("*")
        if path.is_file()
    )
    return {
        "success": not validation.errors,
        "returncode": returncode,
        "execution_time": elapsed,
        "work_dir": str(work_dir),
        "log": str(log_path),
        "artifacts": artifacts,
        "errors": validation.errors,
    }


def _write_reports(output_root: Path, results: dict[str, dict]) -> int:
    timestamp = datetime.now(timezone.utc).isoformat()
    successful = sum(result["success"] for result in results.values())
    failed = len(results) - successful
    report = {
        "timestamp": timestamp,
        "total_examples": len(results),
        "successful": successful,
        "failed": failed,
        "results": results,
    }
    (output_root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "EXAMPLE VALIDATION REPORT",
        f"Generated: {timestamp}",
        f"Successful: {successful}/{len(results)}; Failed: {failed}",
    ]
    for name, result in results.items():
        status = "PASSED" if result["success"] else "FAILED"
        lines.extend(
            (
                "",
                f"{name}: {status} ({result['execution_time']:.2f}s)",
                f"  Working directory: {result['work_dir']}",
                f"  Child log: {result['log']}",
            )
        )
        lines.extend(f"  Error: {error}" for error in result["errors"])
        lines.append(f"  Artifacts: {len(result['artifacts'])}")
        lines.extend(f"    {artifact}" for artifact in result["artifacts"])
    text = "\n".join(lines) + "\n"
    (output_root / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Reports and results: {output_root}")
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="new directory for artifacts and reports")
    parser.add_argument(
        "--example", action="append", choices=_EXAMPLES, help="run only this example (repeatable)"
    )
    args = parser.parse_args(argv)
    try:
        if args.output_root is None:
            output_root = Path(
                tempfile.mkdtemp(prefix="active-torchference-examples-", dir=Path.cwd())
            )
        else:
            output_root = args.output_root.expanduser().absolute()
            output_root.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(f"could not create a fresh output directory: {error}")

    scripts = _ROOT / "examples"
    results = {}
    for name in dict.fromkeys(args.example or _EXAMPLES):
        print(f"Running {name}...", flush=True)
        results[name] = _run_example(scripts / f"{name}.py", output_root / name, _EXAMPLES[name])
    return int(_write_reports(output_root, results) != 0)


if __name__ == "__main__":
    sys.exit(main())
