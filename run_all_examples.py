#!/usr/bin/env python3
"""Run examples in isolated directories or verify an existing collection."""

import argparse
from base64 import b64decode
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from itertools import chain
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from stat import S_ISREG
from struct import error as StructError
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageSequence
import torch

from active_torchference import Config
from active_torchference._artifacts import (
    Episode,
    check_checkpoint,
    check_series,
    evidence_path,
    read_episode,
    read_metrics,
    read_object,
    validate_config,
)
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
class _RunEvidence:
    settings: dict
    config: Config
    first_episode: Episode | None


_ROOT = Path(__file__).resolve().parent
_PROCESS_LOG = "process.log"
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
_GRID_MAX = _GRID_SIZE - 1
_MOVEMENT_SCALE = 0.1
_OSCILLATOR_FREQUENCY = 0.05
_OSCILLATOR_AMPLITUDE = 2.0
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


def _read_run_settings(path: Path) -> tuple[dict, Config]:
    settings = read_object(path)
    return settings, validate_config(settings)


def _read_demo_episode(path: Path, settings: dict | None, example: _Example) -> Episode:
    episode = read_episode(path, settings)
    cap = example.max_steps
    if cap is not None:
        if episode.steps > cap:
            raise ValueError(f"steps exceeds the per-episode cap of {cap}")
        if episode.steps < cap:
            if example.environment == "oscillator":
                raise ValueError(f"expected {cap} steps; early termination is not possible")
            if not episode.done:
                raise ValueError(f"expected {cap} steps unless done")
    if example.environment == "oscillator" and episode.done:
        raise ValueError("oscillator cannot report done within the step cap")
    if example.output_name == COMPARISON_OUTPUT:
        if any(preferred != [2.0, 2.0] for preferred in episode.preferred_observations):
            raise ValueError("sweep preferred_observations must all equal [2.0, 2.0]")
        if any(len(action) != 2 for action in episode.actions):
            raise ValueError("sweep actions must have two coordinates")
    return episode


def _check_goal_stop(distances: list[float], episode: Episode, index: int, *, grid: bool) -> None:
    for step, distance in enumerate(distances):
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
    episodes: list[Episode], counts: list[float], distances: list[float]
) -> None:
    visited = set()
    observations = chain.from_iterable(episode.observations for episode in episodes)
    for step, (observation, count, distance) in enumerate(zip(observations, counts, distances)):
        cell = _grid_cell(observation, step)
        if distance != sum(_GRID_MAX - axis for axis in cell):
            raise ValueError(f"distance_to_goal disagrees with grid cell at recorded step {step}")
        visited.add(cell)
        if count != len(visited):
            raise ValueError(
                f"custom.unique_positions disagrees with cumulative grid coverage "
                f"at recorded step {step}"
            )


def _check_grid_motion(episode: Episode, index: int) -> None:
    previous = None
    goal = _GRID_MAX / _GRID_SIZE
    for step, (observation, action, preferred) in enumerate(
        zip(episode.observations, episode.actions, episode.preferred_observations)
    ):
        if len(preferred) != 2 or any(abs(axis - goal) > _FLOAT32_EPS for axis in preferred):
            raise ValueError(
                f"episode {index:04d} preferred_observations disagree with grid goal at step {step}"
            )
        if len(action) < 2:
            raise ValueError(f"episode {index:04d} grid actions must have at least two coordinates")
        # Coverage already checked that these observations are normalized grid cells.
        cell = tuple(round(axis * _GRID_SIZE) for axis in observation)
        for axis, (coordinate, applied) in enumerate(zip(cell, action)):
            movement = 1 if applied > 0.5 else -1 if applied < -0.5 else 0
            if previous is None:
                # The reset cell is not recorded. Check reachability from any in-bounds cell.
                matches = max(0, movement) <= coordinate <= min(_GRID_MAX, _GRID_MAX + movement)
            else:
                matches = coordinate == max(0, min(_GRID_MAX, previous[axis] + movement))
            if not matches:
                raise ValueError(
                    f"episode {index:04d} grid observation disagrees with action at step {step}"
                )
        previous = cell


def _check_oscillator_tracking(episode: Episode, distances: list[float], index: int) -> None:
    x = y = travel = 0.0
    goal = (0.0, _OSCILLATOR_AMPLITUDE)
    wrong_target = None
    for step, (action, recorded) in enumerate(zip(episode.actions, distances)):
        if len(action) != 2:
            raise ValueError(f"episode {index:04d} oscillator actions must have two coordinates")
        dx, dy = (_MOVEMENT_SCALE * value for value in action)
        x += dx
        y += dy
        travel += math.hypot(dx, dy)
        phase = _OSCILLATOR_FREQUENCY * (step + 1)
        next_goal = (
            _OSCILLATOR_AMPLITUDE * math.sin(phase),
            _OSCILLATOR_AMPLITUDE * math.cos(phase),
        )
        expected = math.hypot(x - next_goal[0], y - next_goal[1])
        # The environment accumulates in float32; account for rounding along the path.
        tolerance = (step + 4) * _FLOAT32_EPS * (_OSCILLATOR_AMPLITUDE + travel)
        if (
            not math.isfinite(expected)
            or not math.isfinite(tolerance)
            or not math.isclose(recorded, expected, rel_tol=0.0, abs_tol=tolerance)
        ):
            raise ValueError(
                f"episode {index:04d} distance_to_goal disagrees with oscillator replay at step {step}"
            )
        if wrong_target is None:
            preferred = episode.preferred_observations[step]
            if len(preferred) != 2 or any(
                not math.isclose(actual, expected, rel_tol=_FLOAT32_EPS)
                for actual, expected in zip(preferred, goal)
            ):
                wrong_target = step
        goal = next_goal
    if wrong_target is not None:
        raise ValueError(
            f"episode {index:04d} preferred_observations disagree with pre-action oscillator "
            f"target at step {wrong_target}"
        )


def _check_sweep_distances(
    episode: Episode, distances: list[float], index: int, config: Config
) -> None:
    # The environment subtracts the goal and computes the norm in the saved dtype.
    tolerance = 4 * torch.finfo(config.dtype).eps
    for step, ((x, y), recorded) in enumerate(zip(episode.observations, distances)):
        expected = math.hypot(x - 2.0, y - 2.0)
        if not math.isclose(recorded, expected, rel_tol=tolerance):
            raise ValueError(
                f"episode {index:04d} distance_to_goal disagrees with sweep observation at step {step}"
            )


def _read_demo_metrics(
    path: Path, episodes: list[Episode], example: _Example, config: Config | None
) -> dict:
    metrics = read_metrics(path, episodes)
    custom = metrics["custom"]
    custom_metric = _CUSTOM_METRICS.get(example.environment)
    if custom_metric is not None:
        check_series(
            custom.get(custom_metric), f"custom.{custom_metric}", len(metrics["timesteps"])
        )

    distances = metrics["distance_to_goal"]
    if example.environment == "grid":
        _check_grid_coverage(episodes, custom["unique_positions"], distances)
    elif example.environment == "oscillator" and custom["tracking_error"] != distances:
        raise ValueError("custom.tracking_error disagrees with distance_to_goal")

    start = 0
    for index, episode in enumerate(episodes):
        end = start + episode.steps
        if example.environment in ("navigation", "grid"):
            episode_distances = distances[start:end]
            if example.output_name == COMPARISON_OUTPUT and config is not None:
                _check_sweep_distances(episode, episode_distances, index, config)
            grid = example.environment == "grid"
            _check_goal_stop(episode_distances, episode, index, grid=grid)
            if grid:
                _check_grid_motion(episode, index)
        elif example.environment == "oscillator":
            _check_oscillator_tracking(episode, distances[start:end], index)
        start = end
    return metrics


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


def _check_report(path: Path, metrics: dict | None, config: Config | None, work_dir: Path) -> None:
    text = path.read_text(encoding="utf-8").strip()
    if text[:15].lower() != "<!doctype html>" or text[-7:].lower() != "</html>":
        raise ValueError("expected a complete HTML report")
    parser = _ReportContents()
    try:
        parser.feed(text)
        parser.close()
    except AssertionError as error:
        raise ValueError(f"invalid HTML report: {error}") from error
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
            saved_plot = _evidence_file(work_dir, path.with_name(plot))
            if not embedded or embedded != saved_plot.read_bytes():
                raise ValueError(f"embedded {plot} does not match the saved plot")
        except FileNotFoundError as error:
            raise ValueError(f"saved plot for embedded {plot} is missing") from error
        digest = sha256(embedded).digest()
        if digest in seen:
            raise ValueError(f"embedded {plot} duplicates another report plot")
        seen.add(digest)

    if config is not None:
        candidates = str(config.num_rollouts)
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


def _sweep_start(episode: Episode, config: Config) -> tuple[list[float], list[float]]:
    eps = torch.finfo(config.dtype).eps
    position, tolerance = [], []
    for observation, action in zip(episode.observations[0], episode.actions[0]):
        movement = _MOVEMENT_SCALE * action
        position.append(observation - movement)
        tolerance.append(eps * (1.0 + abs(observation) + abs(movement)))
    return position, tolerance


def _sweep_motion_mismatch(episode: Episode, config: Config) -> int | None:
    precision = torch.finfo(config.dtype)
    eps = precision.eps
    subnormal = precision.tiny * eps
    for step in range(1, episode.steps):
        for previous, action, observed in zip(
            episode.observations[step - 1], episode.actions[step], episode.observations[step]
        ):
            movement = _MOVEMENT_SCALE * action
            # Allow for scaling and adding in the saved dtype, including near cancellation.
            tolerance = eps * abs(previous) + 2 * eps * abs(movement) + subnormal
            if not math.isclose(observed, previous + movement, rel_tol=0.0, abs_tol=tolerance):
                return step
    return None


def _evidence_file(root: Path, path: Path) -> Path:
    evidence_path(root, path)
    if not S_ISREG(path.lstat().st_mode):
        raise ValueError("expected a regular file")
    return path


def _directory_entries(
    root: Path, directory: Path, errors: list[str]
) -> Iterator[tuple[Path, bool]]:
    """List real entries with a directory flag, without following links."""
    try:
        with os.scandir(evidence_path(root, directory)) as scan:
            entries = sorted(scan, key=lambda entry: entry.name)
    except (OSError, ValueError) as error:
        errors.append(f"{directory.relative_to(root)}: {error}")
        return

    for entry in entries:
        path = directory / entry.name
        try:
            if entry.is_symlink():
                raise ValueError("symbolic links are not allowed")
            if entry.is_dir(follow_symlinks=False):
                yield path, True
            elif entry.is_file(follow_symlinks=False):
                yield evidence_path(directory, path), False
            else:
                raise ValueError("expected a directory or regular file")
        except (OSError, ValueError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")


def _check_readable(path: Path) -> None:
    # Logs and other unparsed evidence need not be nonempty or UTF-8.
    with path.open("rb", buffering=0) as file:
        file.read(1)


class _ArtifactValidator:
    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.errors: list[str] = []
        self._entries: dict[Path, list[tuple[Path, bool]]] = {}
        self._checked: set[Path] = set()
        pending = [work_dir]
        while pending:
            directory = pending.pop()
            entries = self._entries[directory] = list(
                _directory_entries(work_dir, directory, self.errors)
            )
            pending.extend(path for path, is_dir in entries if is_dir)

    def _artifact_files(self) -> Iterator[Path]:
        output_dir = self.work_dir / "output"
        return (
            path
            for directory, entries in self._entries.items()
            if directory.is_relative_to(output_dir)
            for path, is_dir in entries
            if not is_dir
        )

    def artifacts(self) -> list[str]:
        return sorted(path.relative_to(self.work_dir).as_posix() for path in self._artifact_files())

    def check(self, path: Path, reader):
        name = path.relative_to(self.work_dir)
        self._checked.add(path)
        try:
            return reader(_evidence_file(self.work_dir, path))
        except FileNotFoundError:
            self.errors.append(f"{name}: missing")
        except (OSError, ValueError) as error:
            self.errors.append(f"{name}: {error}")
        return None

    def experiment(self, directory: Path, example: _Example, weights=None) -> _RunEvidence | None:
        config_path = directory / "config/config.json"
        run_settings = self.check(config_path, _read_run_settings)
        settings, config = run_settings if run_settings is not None else (None, None)
        if (
            config is not None
            and weights is not None
            and (config.epistemic_weight, config.pragmatic_weight) != weights
        ):
            self.errors.append(
                f"{config_path.relative_to(self.work_dir)}: expected weights {weights}"
            )
        data_dir = directory / "data"
        expected = [data_dir / f"episode_{episode:04d}.json" for episode in range(example.episodes)]
        for path, _ in self._entries.get(data_dir, ()):
            if path.match("episode_*.json") and path not in expected:
                self.errors.append(f"{path.relative_to(self.work_dir)}: unexpected episode file")
        episodes = []
        last_episode = None
        for path in expected:
            last_episode = self.check(
                path, lambda file: _read_demo_episode(file, settings, example)
            )
            if last_episode is not None:
                episodes.append(last_episode)
        if len(episodes) != example.episodes:
            episodes.clear()
        metrics = self.check(
            directory / "logs/metrics.json",
            lambda file: _read_demo_metrics(file, episodes, example, config),
        )
        self.check(
            directory / "checkpoints/final_checkpoint.pt",
            lambda file: check_checkpoint(
                file, settings, last_episode, deterministic=example.deterministic
            ),
        )
        for filename in example.plots:
            path = directory / "visualizations" / filename
            if path.suffix == ".html":
                self.check(path, lambda file: _check_report(file, metrics, config, self.work_dir))
            else:
                self.check(path, _check_media)
        expected_frames = last_episode.steps if last_episode is not None else None
        for filename in example.animations:
            self.check(
                directory / "animations" / filename,
                lambda file: _check_media(file, expected_frames=expected_frames),
            )
        if run_settings is None:
            return None
        # A run with invalid metrics cannot establish a matched start.
        return _RunEvidence(
            *run_settings, episodes[0] if episodes and metrics is not None else None
        )

    def validate(self, example: _Example) -> None:
        directory = self.work_dir / "output" / example.output_name
        if example.output_name == COMPARISON_OUTPUT:
            self.check(directory / COMPARISON_PLOT, _check_media)
            runs = {balance_run_name(*weights): weights for weights in SWEEP_SETTINGS}
            for path, is_dir in self._entries.get(directory, ()):
                if is_dir and path.name not in runs:
                    self.errors.append(f"{path.relative_to(self.work_dir)}: unexpected balance run")
            reference = reference_start = None
            for subrun, weights in runs.items():
                run_dir = directory / subrun
                run = self.experiment(run_dir, example, weights)
                if run is None:
                    continue
                path = run_dir.relative_to(self.work_dir)
                if run.config.seed != SWEEP_SEED:
                    self.errors.append(f"{path}/config/config.json: expected seed {SWEEP_SEED}")
                if reference is None:
                    reference = run.settings
                else:
                    changed = sorted(
                        key
                        for key in run.settings
                        if key not in ("seed", "epistemic_weight", "pragmatic_weight")
                        and run.settings[key] != reference[key]
                    )
                    if changed:
                        self.errors.append(
                            f"{path}/config/config.json: "
                            f"non-weight settings differ across comparison arms: {', '.join(changed)}"
                        )
                if run.first_episode is None:
                    continue
                episode_path = f"{path}/data/episode_0000.json"
                position, tolerance = _sweep_start(run.first_episode, run.config)
                if not all(map(math.isfinite, position)):
                    self.errors.append(f"{episode_path}: non-finite initial position")
                    continue
                if reference_start is not None:
                    first, first_tolerance = reference_start
                    if any(
                        not math.isclose(a, b, rel_tol=0.0, abs_tol=a_tol + b_tol)
                        for a, b, a_tol, b_tol in zip(position, first, tolerance, first_tolerance)
                    ):
                        self.errors.append(
                            f"{episode_path}: initial position differs across comparison arms"
                        )
                        continue
                step = _sweep_motion_mismatch(run.first_episode, run.config)
                if step is not None:
                    self.errors.append(
                        f"{episode_path}: sweep observation disagrees with action at step {step}"
                    )
                elif reference_start is None:
                    reference_start = position, tolerance
        else:
            self.experiment(directory, example)

        for path in self._artifact_files():
            if path not in self._checked:
                self.check(path, _check_readable)


def _run_example(script: Path, work_dir: Path, example: _Example) -> dict:
    work_dir.mkdir()
    log_path = work_dir / _PROCESS_LOG
    errors = []
    started = time.monotonic()
    returncode = None
    env = {**os.environ, "MPLBACKEND": "Agg"}
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_ROOT)
    with log_path.open("wb") as log:
        try:
            result = subprocess.run(
                [sys.executable, "-u", str(script)],
                cwd=work_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=example.timeout,
                check=False,
            )
            returncode = result.returncode
            if returncode != 0:
                errors.append(f"child exited with status {returncode}")
        except subprocess.TimeoutExpired:
            errors.append(f"child timed out after {example.timeout}s")
        except OSError as error:
            errors.append(f"could not start child: {error}")
    elapsed = time.monotonic() - started
    validation = _ArtifactValidator(work_dir)
    validation.check(log_path, _check_readable)
    if returncode == 0:
        validation.validate(example)
    errors.extend(validation.errors)
    return {
        "success": not errors,
        "returncode": returncode,
        "execution_time": elapsed,
        "work_dir": str(work_dir),
        "log": str(log_path),
        "relative_work_dir": work_dir.name,
        "relative_log": f"{work_dir.name}/{_PROCESS_LOG}",
        "artifacts": validation.artifacts(),
        "errors": errors,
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
                f"  Working directory: {result['relative_work_dir']}",
                f"  Child log: {result['relative_log']}",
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


def _reported_artifacts(name: str, result: object, errors: list[str]) -> set[str] | None:
    source = f"report.json: results.{name}"
    if not isinstance(result, dict):
        errors.append(f"{source} must be a JSON object")
        return None

    if result.get("success") is not True:
        errors.append(f"{source}.success must be true")
    returncode = result.get("returncode")
    if type(returncode) is not int or returncode != 0:
        errors.append(f"{source}.returncode must be 0")
    if result.get("errors") != []:
        errors.append(f"{source}.errors must be an empty list")

    elapsed = result.get("execution_time")
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= sys.float_info.max:
        errors.append(f"{source}.execution_time must be a finite nonnegative number")
    work_dir, log = result.get("work_dir"), result.get("log")
    if not isinstance(work_dir, str) or not work_dir:
        errors.append(f"{source}.work_dir must be a nonempty string")
    else:
        # Producer paths are metadata and may come from another operating system.
        posix = PurePosixPath(work_dir)
        windows = PureWindowsPath(work_dir)
        directory = (
            windows if not posix.is_absolute() and (windows.drive or "\\" in work_dir) else posix
        )
        if directory.name != name:
            errors.append(f"{source}.work_dir must end in {name!r}")
        elif (
            isinstance(log, str)
            and log
            and type(directory)(log).parts != (*directory.parts, _PROCESS_LOG)
        ):
            errors.append(f"{source}.log must equal work_dir/{_PROCESS_LOG}")
    if not isinstance(log, str) or not log:
        errors.append(f"{source}.log must be a nonempty string")
    if "relative_work_dir" in result or "relative_log" in result:
        for field, expected in (
            ("relative_work_dir", name),
            ("relative_log", f"{name}/{_PROCESS_LOG}"),
        ):
            if result.get(field) != expected:
                errors.append(f"{source}.{field} must equal {expected!r}")

    paths = result.get("artifacts")
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        errors.append(f"{source}.artifacts must be a list of strings")
        return None
    declared = set(paths)
    if len(declared) != len(paths):
        errors.append(f"{source}.artifacts contains duplicate entries")
    return declared


def _verify_report(root: Path, errors: list[str]) -> int:
    try:
        report = read_object(_evidence_file(root, root / "report.json"))
    except FileNotFoundError:
        errors.append("report.json: missing")
        return 0
    except (OSError, ValueError) as error:
        errors.append(f"report.json: {error}")
        return 0

    results = report.get("results")
    if not isinstance(results, dict):
        errors.append("report.json: results must be a JSON object")
        return 0
    if not results:
        errors.append("report.json: results must include at least one example")
    timestamp = report.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp:
        errors.append("report.json: timestamp must be a nonempty string")
    successful = sum(
        isinstance(result, dict) and result.get("success") is True for result in results.values()
    )
    for field, expected in (
        ("total_examples", len(results)),
        ("successful", successful),
        ("failed", len(results) - successful),
    ):
        value = report.get(field)
        if type(value) is not int or value != expected:
            errors.append(f"report.json: {field} must equal {expected}")

    directories = {path.name for path, is_dir in _directory_entries(root, root, errors) if is_dir}
    for name in sorted(directories.difference(results)):
        errors.append(f"{name}: directory is not included in report.json results")

    for name, result in results.items():
        example = _EXAMPLES.get(name)
        if example is None:
            errors.append(f"report.json: unknown example {name!r}")
            continue
        declared = _reported_artifacts(name, result, errors)
        if name not in directories:
            errors.append(f"{name}: missing example directory")
            continue

        # Neither the producer's locations nor the declared inventory are read paths.
        work_dir = root / name
        validation = _ArtifactValidator(work_dir)
        validation.check(work_dir / _PROCESS_LOG, _check_readable)
        validation.validate(example)
        errors.extend(f"{name}/{error}" for error in validation.errors)
        if declared is not None:
            actual = set(validation.artifacts())
            for path in sorted(declared - actual):
                errors.append(f"{name}: missing artifact listed in report.json: {path!r}")
            for path in sorted(actual - declared):
                errors.append(f"{name}: artifact not listed in report.json: {path!r}")
    return len(results)


def _verify_collection(root: Path) -> int:
    errors: list[str] = []
    count = _verify_report(root, errors)
    if errors:
        for error in errors:
            print(f"{root}: {error}", file=sys.stderr)
        return 1
    print(f"Verified {count} example(s) in {root}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="new directory for artifacts and reports")
    parser.add_argument(
        "--example", action="append", choices=_EXAMPLES, help="run only this example (repeatable)"
    )
    parser.add_argument(
        "--verify-root", type=Path, help="check an existing collection without rerunning examples"
    )
    args = parser.parse_args(argv)
    if args.verify_root is not None:
        if args.example is not None or args.output_root is not None:
            parser.error("--verify-root cannot be combined with --example or --output-root")
        return _verify_collection(args.verify_root.expanduser().absolute())

    try:
        if args.output_root is None:
            output_root = Path(
                tempfile.mkdtemp(prefix="active-torchference-examples-", dir=Path.cwd())
            )
        else:
            output_root = args.output_root.expanduser().absolute()
            # Parent aliases are allowed, but the destination must not exist, even as a symlink.
            output_root.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(f"could not create a fresh output directory: {error}")

    scripts = _ROOT / "examples"
    results = {}
    for name in dict.fromkeys(args.example or _EXAMPLES):
        print(f"Running {name}...", flush=True)
        results[name] = _run_example(scripts / f"{name}.py", output_root / name, _EXAMPLES[name])
    return int(_write_reports(output_root, results) != 0)


if __name__ == "__main__":
    sys.exit(main())
