"""Exercise startup in fresh interpreters rather than sharing pytest's imports."""

import json
import os
import subprocess
import sys
from pathlib import Path

_ASSERT_NO_RENDERERS = """\
import sys


def assert_no_renderers():
    renderer_modules = {
        "active_torchference.orchestrators.animator",
        "active_torchference.orchestrators.visualizer",
    }
    loaded = sorted(
        name for name in sys.modules
        if name.partition(".")[0] == "matplotlib" or name in renderer_modules
    )
    assert not loaded, loaded
"""

_CLI = _ASSERT_NO_RENDERERS + """
import runpy

try:
    runpy.run_module("active_torchference", run_name="__main__", alter_sys=True)
finally:
    assert_no_renderers()
"""


def _run_python(tmp_path, source, *args):
    result = subprocess.run(
        [sys.executable, "-E", "-B", "-c", source, *args],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path / "mpl")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_cli_help_does_not_import_renderers(tmp_path):
    assert "usage: active-torchference" in _run_python(tmp_path, _CLI, "--help")


def test_cpu_experiment_does_not_import_renderers(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "device": "cpu",
                "seed": 19,
                "num_belief_iterations": 1,
                "num_policy_iterations": 1,
                "num_rollouts": 2,
                "horizon": 1,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "runs"
    summary = json.loads(
        _run_python(
            tmp_path,
            _CLI,
            "--config",
            str(config),
            "--environment",
            "oscillator",
            "--steps",
            "1",
            "--deterministic",
            "--output-root",
            str(output),
            "--name",
            "trial",
        )
    )
    assert (summary["episodes"], summary["total_steps"], summary["seed"]) == (1, 1, 19)
    experiment = output / "trial"
    assert Path(summary["experiment_dir"]) == experiment
    episode = json.loads((experiment / "data/episode_0000.json").read_text(encoding="utf-8"))
    assert episode["steps"] == 1


def test_renderer_classes_remain_available_as_lazy_public_exports(tmp_path):
    _run_python(
        tmp_path,
        _ASSERT_NO_RENDERERS + """
import active_torchference.orchestrators as orchestrators
from active_torchference.orchestrators import ExperimentRunner, Logger, OutputManager

names = {"ExperimentRunner", "Visualizer", "Animator", "Logger", "OutputManager"}
assert set(orchestrators.__all__) == names
assert names <= set(dir(orchestrators))
assert_no_renderers()

from active_torchference.orchestrators import Visualizer
from active_torchference.orchestrators.visualizer import Visualizer as ConcreteVisualizer

assert Visualizer is ConcreteVisualizer is orchestrators.Visualizer
assert "active_torchference.orchestrators.animator" not in sys.modules

exports = {}
exec("from active_torchference.orchestrators import *", exports)
from active_torchference.orchestrators.animator import Animator as ConcreteAnimator

assert exports["Animator"] is ConcreteAnimator is orchestrators.Animator
assert all(isinstance(exports[name], type) for name in names)
""",
    )
