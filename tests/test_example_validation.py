"""Check the example harness with real, small artifacts and child processes."""

import json
import os
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys
from zlib import crc32

import matplotlib.pyplot as plt
from PIL import Image
import pytest
import torch

import active_torchference
from active_torchference import ActiveInferenceAgent, Config, OutputManager
from active_torchference.orchestrators import Logger, Visualizer
from examples import epistemic_pragmatic_balance as balance
import run_all_examples as runner


def _write_run(directory, *, weights=(1.0, 1.0), seed=None, episode_steps=(2,)):
    config = Config(epistemic_weight=weights[0], pragmatic_weight=weights[1])
    config.seed = seed
    logger = Logger(
        output_manager=OutputManager(output_root=directory.parent, experiment_name=directory.name)
    )
    logger.save_config(config)
    for episode, steps in enumerate(episode_steps):
        total_vfe = total_efe = 0.0
        for step in range(steps):
            vfe, efe = 1.0 + step, 2.0 + step
            logger.log_step(step, {"vfe": vfe, "efe": efe}, {"distance_to_goal": 1.0})
            total_vfe += vfe
            total_efe += efe
        logger.log_episode(
            episode,
            {
                "steps": steps,
                "done": False,
                "observations": [[0.2, 0.3]] * steps,
                "preferred_observations": [[1.0, 1.0]] * steps,
                "actions": [[0.1, 0.2]] * steps,
                "beliefs": [[0.0, 0.0, 0.0, 0.5]] * steps,
                "total_vfe": total_vfe,
                "avg_vfe": total_vfe / steps,
                "total_efe": total_efe,
                "avg_efe": total_efe / steps,
            },
        )
    logger.save_metrics()
    with torch.random.fork_rng(devices=[]):
        logger.save_agent_state(ActiveInferenceAgent(config))


def _errors(work_dir, example):
    validator = runner._ArtifactValidator(work_dir)
    validator.validate(example)
    return validator.errors


@pytest.mark.parametrize(
    ("artifact", "replacement", "reason"),
    [
        ("config/config.json", "[1, 2]", "expected a JSON object"),
        ("config/config.json", "{}", "missing configuration fields"),
        ("config/config.json", {"dtype": "torch.int64"}, "dtype must be"),
        ("config/config.json", {"device": "not-a-device"}, "invalid device 'not-a-device'"),
        ("config/config.json", {"learning_rate_policy": -0.1}, "learning_rate_policy"),
        (
            "config/config.json",
            {"seed": 2**64},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        (
            "config/config.json",
            {"seed": -(2**63) - 1},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        (
            "config/config.json",
            {"seed": True},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        ("data/episode_0000.json", None, "missing"),
        ("data/episode_0000.json", {"preferred_observations": []}, "preferred_observations"),
        ("logs/metrics.json", {"vfe": [1.0]}, "vfe must contain 2 finite values"),
        (
            "logs/metrics.json",
            {"timesteps": [0, 0]},
            "timesteps disagree with the sequence of episode lengths",
        ),
        ("logs/metrics.json", {"efe": [1.0, float("nan")]}, "non-finite JSON number"),
        ("logs/metrics.json", {"efe": [2.0, 8.0]}, "efe total disagrees with episode 0000"),
        ("checkpoints/final_checkpoint.pt", "not a checkpoint", "unreadable PyTorch checkpoint"),
    ],
)
def test_invalid_experiment_artifacts(tmp_path, artifact, replacement, reason):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    path = directory / artifact
    if replacement is None:
        path.unlink()
    elif isinstance(replacement, dict):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(replacement)
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(replacement, encoding="utf-8")

    errors = _errors(tmp_path, runner._Example("demo", 5))
    assert any(error.startswith(f"output/demo/{artifact}: {reason}") for error in errors)


@pytest.mark.parametrize(
    ("keys", "replacement", "reason"),
    [
        (
            ("models", "transition"),
            None,
            "checkpoint models.transition must be a nonempty state dictionary",
        ),
        (
            ("models", "generative"),
            {1: torch.zeros(1)},
            "checkpoint models.generative parameter names must be strings",
        ),
        (
            ("models", "generative", "observation_model.0.weight"),
            torch.zeros(1, 1),
            "could not restore checkpoint:",
        ),
        (
            ("beliefs", "prior_mean"),
            None,
            "checkpoint beliefs.prior_mean must be a vector of 4 finite numbers",
        ),
        (
            ("beliefs", "prior_log_std"),
            [0.0],
            "checkpoint beliefs.prior_log_std must be a vector of 4 finite numbers",
        ),
        (
            ("beliefs", "mean"),
            [0.0] * 3,
            "checkpoint beliefs.mean must be a vector of 4 finite numbers",
        ),
        (
            ("policy", "action_log_std"),
            [[0.0, 0.0]],
            "checkpoint policy.action_log_std must be a vector of 2 finite numbers",
        ),
    ],
)
def test_malformed_checkpoint_payloads(tmp_path, keys, replacement, reason):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    checkpoint = directory / "checkpoints/final_checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    section = state
    for key in keys[:-1]:
        section = section[key]
    if replacement is None:
        del section[keys[-1]]
    else:
        section[keys[-1]] = replacement
    torch.save(state, checkpoint)
    rng_state = torch.random.get_rng_state()

    (error,) = _errors(tmp_path, runner._Example("demo", 5))
    assert error.startswith(f"{checkpoint.relative_to(tmp_path)}: {reason}")
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize("seed", [42, -(2**63), 2**64 - 1])
def test_seeded_config_validation_preserves_rng(tmp_path, seed):
    _write_run(tmp_path / "output/demo", seed=seed)
    rng_state = torch.random.get_rng_state()

    assert _errors(tmp_path, runner._Example("demo", 5)) == []
    assert torch.equal(torch.random.get_rng_state(), rng_state)


def test_comparative_artifacts(tmp_path):
    example = runner._EXAMPLES["epistemic_pragmatic_balance"]
    directory = tmp_path / "output" / balance.COMPARISON_OUTPUT
    for weights in balance.SWEEP_SETTINGS:
        _write_run(
            directory / balance.balance_run_name(*weights), weights=weights, seed=balance.SEED
        )
    summary = directory / balance.COMPARISON_PLOT
    with Image.new("RGB", (4, 4)) as image:
        image.save(summary)
    assert _errors(tmp_path, example) == []

    exploration = directory / balance.balance_run_name(*balance.SWEEP_SETTINGS[0])
    balanced_weights = balance.SWEEP_SETTINGS[1]
    balanced = directory / balance.balance_run_name(*balanced_weights)
    unexpected = directory / "balance_wrong"
    summary.rename(directory / "other_plot.png")
    exploration.rename(unexpected)
    _write_run(balanced, weights=(0.9, 1.0))
    errors = _errors(tmp_path, example)
    assert f"{summary.relative_to(tmp_path)}: missing" in errors
    assert f"{unexpected.relative_to(tmp_path)}: unexpected balance run" in errors
    assert f"{exploration.relative_to(tmp_path)}/data/episode_0000.json: missing" in errors
    assert (
        f"{balanced.relative_to(tmp_path)}/config/config.json: expected weights {balanced_weights}"
        in errors
    )


def test_complete_analysis_report_artifacts(tmp_path):
    example = runner._EXAMPLES["complete_analysis_demo"]
    directory = tmp_path / "output" / example.output_name
    _write_run(directory)
    history = {
        "beliefs": [[0.5, -0.5]],
        "vfe": [1.0],
        "efe": [-0.25],
        "efe_per_policy": [[-0.25]],
        "efe_components": [[{"epistemic": [0.5], "pragmatic": [-0.25], "efe": [-0.25]}]],
    }
    visualizer = Visualizer(save_dir=directory / "visualizations")
    plt.close(visualizer.plot_beliefs(history))
    report = Path(visualizer.generate_html_report(history))
    animation = directory / "animations/beliefs_animation.gif"
    with Image.new("RGB", (4, 4), "red") as first, Image.new("RGB", (4, 4), "blue") as second:
        first.save(animation, save_all=True, append_images=[second], duration=100)
    assert _errors(tmp_path, example) == []

    html = report.read_text(encoding="utf-8")
    image = re.search(r'<img src="data:image/png;base64,([^"]+)"[^>]*>', html)
    assert image is not None
    report.write_text(html[: image.start()] + html[image.end() :], encoding="utf-8")
    relative_report = report.relative_to(tmp_path)
    assert f"{relative_report}: expected 4 embedded plots, found 3" in _errors(tmp_path, example)

    # Truncating a whole base64 group leaves decodable data but an incomplete PNG.
    end = image.end(1)
    report.write_text(html[: end - 4] + html[end:], encoding="utf-8")
    assert f"{relative_report}: embedded free_energy.png does not match the saved plot" in _errors(
        tmp_path, example
    )

    report.write_text(html, encoding="utf-8")
    plot = report.with_name("epistemic_pragmatic_balance.png")
    plot.unlink()
    animation.write_bytes(animation.read_bytes()[:-1])
    errors = _errors(tmp_path, example)
    assert f"{plot.relative_to(tmp_path)}: missing" in errors
    assert f"{animation.relative_to(tmp_path)}: incomplete GIF image" in errors


@pytest.mark.parametrize(("episode_steps", "expected_frames"), [((2, 1), 1), ((1, 2), 2)])
def test_animation_uses_final_episode_length(tmp_path, episode_steps, expected_frames):
    directory = tmp_path / "output/demo"
    _write_run(directory, episode_steps=episode_steps)
    animation = directory / "animations/demo.gif"
    with Image.new("RGB", (4, 4)) as frame:
        frame.save(animation)

    example = runner._Example("demo", 5, episodes=len(episode_steps), animations=(animation.name,))
    errors = _errors(tmp_path, example)
    if expected_frames == 1:
        assert errors == []
    else:
        assert errors == [f"{animation.relative_to(tmp_path)}: expected 2 GIF frames, found 1"]


def test_png_rejects_corrupt_pixel_stream(tmp_path):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    plot = directory / "visualizations/demo.png"
    with Image.new("RGB", (4, 4), "red") as image:
        image.save(plot)
    data = plot.read_bytes()
    start = data.index(b"IDAT")
    length = int.from_bytes(data[start - 4 : start], "big")
    end = start + 4 + length
    corrupt_chunk = b"IDAT" + b"\0" * length
    checksum = crc32(corrupt_chunk).to_bytes(4, "big")
    plot.write_bytes(data[:start] + corrupt_chunk + checksum + data[end + 4 :])

    # A valid CRC and trailer do not establish that the PNG's pixels can be decoded.
    with Image.open(plot) as image:
        image.verify()
    (error,) = _errors(tmp_path, runner._Example("demo", 5, plots=(plot.name,)))
    assert error.startswith(f"{plot.relative_to(tmp_path)}: invalid PNG image:")


def test_artifact_failures_are_reported_even_when_children_exit_zero(tmp_path):
    # A complete but unrelated run must not make the failing child pass.
    previous = tmp_path / "output/demo"
    _write_run(previous)
    good_script = tmp_path / "good.py"
    good_script.write_text(
        f"from shutil import copytree\ncopytree({str(previous)!r}, 'output/demo')\n",
        encoding="utf-8",
    )
    bad_script = tmp_path / "bad.py"
    bad_script.write_text(
        "from pathlib import Path\n"
        "Path('output/demo/config').mkdir(parents=True)\n"
        "Path('output/demo/config/config.json').write_text('[]')\n"
        "print('child finished')\n",
        encoding="utf-8",
    )
    example = runner._Example("demo", 5)
    results = {
        "bad": runner._run_example(bad_script, tmp_path / "bad", example),
        "good": runner._run_example(good_script, tmp_path / "good", example),
    }
    assert runner._write_reports(tmp_path, results) == 1

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert (report["successful"], report["failed"]) == (1, 1)
    failed = report["results"]["bad"]
    assert failed["returncode"] == 0
    assert failed["success"] is False
    assert "output/demo/config/config.json: expected a JSON object" in failed["errors"]
    assert failed["artifacts"] == ["output/demo/config/config.json"]
    assert Path(failed["log"]).read_text(encoding="utf-8") == "child finished\n"
    text = (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert "bad: FAILED" in text and "good: PASSED" in text


def test_isolated_child_imports_parent_project(tmp_path):
    # The inherited path has another real copy of the harness, not the one the child should use.
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    copyfile(runner.__file__, inherited / "run_all_examples.py")

    directory = tmp_path / "output/demo"
    _write_run(directory)
    work_dir = tmp_path / "isolated"
    script = tmp_path / "child.py"
    script.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from shutil import copytree\n"
        "import active_torchference\n"
        "import run_all_examples\n"
        f"copytree({str(directory)!r}, 'output/demo')\n"
        "print(json.dumps([str(Path(run_all_examples.__file__).resolve()),\n"
        "                  str(Path(active_torchference.__file__).resolve()),\n"
        "                  str(Path.cwd().resolve())]))\n",
        encoding="utf-8",
    )
    launcher = (
        "from pathlib import Path\n"
        "import sys\n"
        "from run_all_examples import _Example, _run_example\n"
        "result = _run_example(Path(sys.argv[1]), Path(sys.argv[2]), _Example('demo', 20))\n"
        "if not result['success']:\n"
        "    raise SystemExit(result['errors'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", launcher, str(script), str(work_dir)],
        cwd=runner._ROOT,
        env={**os.environ, "PYTHONPATH": str(inherited)},
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    log = (work_dir / "process.log").read_text(encoding="utf-8")
    assert json.loads(log.splitlines()[-1]) == [
        str(Path(runner.__file__).resolve()),
        str(Path(active_torchference.__file__).resolve()),
        str(work_dir.resolve()),
    ]


@pytest.mark.parametrize(
    ("source", "returncode", "error"),
    [
        ("raise SystemExit(7)\n", 7, "child exited with status 7"),
        ("import time\ntime.sleep(60)\n", None, "child timed out after 1s"),
    ],
)
def test_child_failures(tmp_path, source, returncode, error):
    script = tmp_path / "child.py"
    script.write_text(source, encoding="utf-8")
    result = runner._run_example(script, tmp_path / "new", runner._Example("demo", 1))
    assert result["success"] is False
    assert result["returncode"] == returncode
    assert result["errors"] == [error]


def test_existing_output_root_is_not_reused(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("saved report\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        runner.main(["--output-root", str(tmp_path), "--example", "complete_analysis_demo"])
    assert error.value.code != 0
    assert report.read_text(encoding="utf-8") == "saved report\n"
