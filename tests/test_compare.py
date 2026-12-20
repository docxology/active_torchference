"""End-to-end comparisons of real saved CLI experiments."""

import json
import re
import subprocess
import sys
from collections import OrderedDict
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree

import pytest
import torch

from active_torchference.cli import main

_CONFIG = "config/config.json"
_RUN = "metadata/run.json"
_METRICS = "logs/metrics.json"
_EPISODE = "data/episode_0005.json"
_PERIODIC = "checkpoints/episode_10_checkpoint.pt"
_FINAL = "checkpoints/final_checkpoint.pt"


def _exit_code(args):
    try:
        return main(args)
    except SystemExit as exc:
        return exc.code


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _run(args):
    stdout, stderr = StringIO(), StringIO()
    with torch.random.fork_rng(devices=[]), redirect_stdout(stdout), redirect_stderr(stderr):
        status = _exit_code(args)
    assert status == 0, stderr.getvalue()
    assert not stderr.getvalue()
    return Path(json.loads(stdout.getvalue())["experiment_dir"])


def _generate(root, *, episodes=1, extra=None):
    root.mkdir(exist_ok=True)
    settings = root / "input.json"
    _write_json(
        settings,
        {
            "seed": 19,
            "device": "cpu",
            "dtype": "float32",
            "hidden_dim": 1,
            "obs_dim": 2,
            "action_dim": 2,
            "num_belief_iterations": 1,
            "num_policy_iterations": 1,
            "num_rollouts": 1,
            "horizon": 1,
            "learning_rate_policy": 0.0,
            "extra": {} if extra is None else extra,
        },
    )
    return _run(
        [
            "--environment",
            "oscillator",
            "--config",
            str(settings),
            "--episodes",
            str(episodes),
            "--steps",
            "3",
            "--deterministic",
            "--output-root",
            str(root),
            "--name",
            "source",
        ]
    )


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("compare-short"))


@pytest.fixture(scope="module")
def periodic_run(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("compare-periodic"), episodes=11)


@pytest.fixture
def short_pair(tmp_path, short_run):
    return tuple(copytree(short_run, tmp_path / side) for side in ("left", "right"))


@pytest.fixture
def evidence_pair(tmp_path, periodic_run):
    return tuple(copytree(periodic_run, tmp_path / side) for side in ("left", "right"))


def _snapshot(root):
    snapshot = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        contents = (
            path.readlink() if path.is_symlink() else None if path.is_dir() else path.read_bytes()
        )
        snapshot[path.relative_to(root)] = (info.st_mode, info.st_mtime_ns, info.st_nlink, contents)
    return snapshot


def _read_only_call(root, capsys, args):
    before = _snapshot(root)
    with chdir(root), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        rng_before = torch.get_rng_state()
        status = _exit_code(args)
        assert torch.equal(torch.get_rng_state(), rng_before)
    assert _snapshot(root) == before
    return status, capsys.readouterr()


def _assert_comparison(root, capsys, left, right, *, artifact=None, pointer=None):
    status, streams = _read_only_call(root, capsys, ["--compare", str(left), str(right)])
    equal = artifact is None
    assert status == (0 if equal else 1), streams.err
    assert streams.err == ""
    result = json.loads(streams.out)
    assert result == {
        "left": str(root / left),
        "right": str(root / right),
        "equal": equal,
        "first_difference": None if equal else {"artifact": artifact, "pointer": pointer},
    }
    assert result["equal"] is equal


def _assert_invalid(root, capsys, left, right, path):
    status, streams = _read_only_call(root, capsys, ["--compare", str(left), str(right)])
    assert status == 1
    assert streams.out == ""
    assert str(path) in streams.err


def test_compare_relocated_replay_ignores_serialization_and_unrelated_files(
    tmp_path, capsys, evidence_pair
):
    root = tmp_path.resolve()
    source, formatted = evidence_pair
    left = source.rename(root / "relocated-seed-run")
    replay = _run(["--replay", str(left), "--output-root", str(root), "--name", "generated-replay"])
    right = replay.rename(root / "relocated-replay")

    for artifact in (formatted, right):
        for path in artifact.rglob("*.json"):
            value = json.loads(
                path.read_text(encoding="utf-8"),
                object_pairs_hook=lambda pairs: dict(reversed(pairs)),
            )
            path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        for name in (_PERIODIC, _FINAL):
            path = artifact / name
            original = path.read_bytes()
            state = _load_checkpoint(path)
            torch.save(dict(reversed(tuple(state.items()))), path)
            assert path.read_bytes() != original
        (artifact / "data" / "notes.txt").write_text("not experiment evidence", encoding="utf-8")
        _assert_comparison(root, capsys, Path(left.name), Path(artifact.name))


def test_compare_resolved_extra_is_typed_and_keys_are_sorted(tmp_path, capsys):
    left = _generate(tmp_path / "left", extra={"z": 0, "a/~": {"~/": [None, True]}})
    right = _generate(tmp_path / "right", extra={"z": 0.0, "a/~": {"~/": [None, 1]}})
    # Both changes compare equal in Python, and the first inserted key is not the first difference.
    _assert_comparison(
        tmp_path, capsys, left, right, artifact=_CONFIG, pointer="/extra/a~1~0/~0~1/1"
    )


@pytest.mark.parametrize("field", ["beliefs", "observations"])
def test_compare_intermediate_episode_samples(tmp_path, capsys, evidence_pair, field):
    left, right = evidence_pair
    path = right / _EPISODE
    episode = _read_json(path)
    assert episode["steps"] == 3
    episode[field][1][0] += 0.125
    _write_json(path, episode)
    _assert_comparison(tmp_path, capsys, left, right, artifact=_EPISODE, pointer=f"/{field}/1/0")


@pytest.mark.parametrize(
    ("right_token", "pointer"),
    [
        pytest.param("0.12500000000000000001", "/beliefs/1/0", id="more-precision"),
        pytest.param("0.1250", None, id="trailing-zero"),
        pytest.param("1.25e-1", None, id="exponent"),
    ],
)
def test_compare_preserves_exact_json_numbers(
    tmp_path, capsys, evidence_pair, right_token, pointer
):
    left, right = evidence_pair
    for source, token in ((left, "0.125"), (right, right_token)):
        path = source / _EPISODE
        episode = _read_json(path)
        episode["beliefs"][1][0] = "DECIMAL"
        contents = json.dumps(episode, allow_nan=False).replace('"DECIMAL"', token, 1)
        path.write_text(contents, encoding="utf-8")

        status, streams = _read_only_call(tmp_path, capsys, ["--verify", str(source)])
        assert status == 0, streams.err
        assert streams.err == ""
        assert json.loads(streams.out)["verified"] is True

    artifact = _EPISODE if pointer is not None else None
    _assert_comparison(tmp_path, capsys, left, right, artifact=artifact, pointer=pointer)


def test_compare_deeply_nested_episode(tmp_path, capsys, short_pair):
    left, right = short_pair
    artifact = "data/episode_0000.json"
    left_path, right_path = left / artifact, right / artifact
    episode = left_path.read_text(encoding="utf-8").rstrip().removesuffix("}")

    # Decoder limits vary by interpreter. Leave room for the episode object
    # and for the CLI's deeper call stack when probing the decoder.
    depth = 1100
    while depth:
        probe_depth = depth + 32
        try:
            json.loads("[" * probe_depth + "0" + "]" * probe_depth)
        except RecursionError:
            depth //= 2
        else:
            break
    assert depth

    prefix = f'{episode},"deep/~":' + "[" * depth
    suffix = "]" * depth + "}"
    for path in (left_path, right_path):
        path.write_text(prefix + "0" + suffix, encoding="utf-8")

    status, streams = _read_only_call(tmp_path, capsys, ["--verify", str(left)])
    assert status == 0, streams.err
    assert streams.err == ""
    assert json.loads(streams.out)["verified"] is True
    _assert_comparison(tmp_path, capsys, left, right)

    right_path.write_text(prefix + "1" + suffix, encoding="utf-8")
    _assert_comparison(
        tmp_path, capsys, left, right, artifact=artifact, pointer="/deep~1~0" + "/0" * depth
    )


def test_compare_step_metrics_even_when_episode_total_is_unchanged(tmp_path, capsys, evidence_pair):
    left, right = evidence_pair
    path = right / _METRICS
    metrics = _read_json(path)
    metrics["vfe"][0] += 0.5
    metrics["vfe"][1] -= 0.5
    _write_json(path, metrics)
    _assert_comparison(tmp_path, capsys, left, right, artifact=_METRICS, pointer="/vfe/0")


def test_compare_periodic_state(tmp_path, capsys, evidence_pair):
    left, right = evidence_pair
    path = right / _PERIODIC
    state = _load_checkpoint(path)
    state["beliefs"]["log_std"][0] += 0.25
    torch.save(state, path)
    _assert_comparison(
        tmp_path, capsys, left, right, artifact=_PERIODIC, pointer="/beliefs/log_std/0"
    )


def test_compare_final_model_tensor(tmp_path, capsys, short_pair):
    left, right = short_pair
    path = right / _FINAL
    state = _load_checkpoint(path)
    name = "observation_model.0.weight"
    state["models"]["generative"][name][0, 0] += 0.5
    torch.save(state, path)
    _assert_comparison(
        tmp_path, capsys, left, right, artifact=_FINAL, pointer=f"/models/generative/{name}"
    )


def test_compare_equal_parameter_and_plain_tensor(tmp_path, capsys, short_pair):
    left, right = short_pair
    path = right / _FINAL
    state = _load_checkpoint(path)
    weights = state["models"]["generative"]
    name = "observation_model.0.weight"
    weights[name] = torch.nn.Parameter(weights[name])
    torch.save(state, path)

    for source in (left, right):
        status, streams = _read_only_call(tmp_path, capsys, ["--verify", str(source)])
        assert status == 0, streams.err
        assert streams.err == ""
        assert json.loads(streams.out)["verified"] is True
    _assert_comparison(tmp_path, capsys, left, right)


@pytest.mark.parametrize(
    ("left_key", "right_key", "pointer_key"),
    [
        pytest.param(True, 1, "1", id="bool-int"),
        pytest.param(1, 1.0, "1", id="int-float"),
        pytest.param(("flag", True), ("flag", 1), "('flag', 1)", id="tuple-members"),
        pytest.param(((1,), 2), ((1, 2),), "((1, 2),)", id="tuple-boundaries"),
        pytest.param(("flag", True), ("flag", True), None, id="equal-typed-keys"),
    ],
)
def test_compare_checkpoint_mapping_key_types(
    tmp_path, capsys, short_pair, left_key, right_key, pointer_key
):
    left, right = short_pair
    for source, mapping in (
        (left, {left_key: "on", "other": "unchanged"}),
        (right, OrderedDict([("other", "unchanged"), (right_key, "on")])),
    ):
        path = source / _FINAL
        state = _load_checkpoint(path)
        state["additional_state"] = {"mapping/~": [mapping]}
        torch.save(state, path)

    pointer = None if pointer_key is None else f"/additional_state/mapping~1~0/0/{pointer_key}"
    artifact = None if pointer is None else _FINAL
    _assert_comparison(tmp_path, capsys, left, right, artifact=artifact, pointer=pointer)


def test_compare_checkpoint_deep_tuple_keys(tmp_path, capsys, short_pair):
    left, right = short_pair
    for source in (left, right):
        key = True
        for _ in range(600):
            key = (key,)
        path = source / _FINAL
        state = _load_checkpoint(path)
        state["additional_state"] = {key: "on"}
        torch.save(state, path)

    _assert_comparison(tmp_path, capsys, left, right)


def test_compare_checkpoint_shared_references(tmp_path, capsys, short_pair):
    left, right = short_pair
    shared = {"samples": [1, 2]}
    for source, children in (
        (left, [shared, shared]),
        (right, [{"samples": [1, 2]}, {"samples": [1, 2]}]),
    ):
        path = source / _FINAL
        state = _load_checkpoint(path)
        state["additional_state"] = children
        torch.save(state, path)

    _assert_comparison(tmp_path, capsys, left, right)


def test_cli_rejects_recursive_checkpoint_data(tmp_path, short_pair):
    left, right = short_pair
    distinct = _generate(tmp_path / "ten-original", episodes=10)
    ten = copytree(distinct, tmp_path / "ten")
    short_checkpoints = (left / _FINAL, right / _FINAL)
    periodic_checkpoints = (ten / _PERIODIC, ten / _FINAL)

    loop = []
    loop.append(loop)
    for path in (*short_checkpoints, *periodic_checkpoints):
        state = _load_checkpoint(path)
        state["additional_state"] = loop
        torch.save(state, path)

    cases = [
        (["--verify", str(ten)], periodic_checkpoints),
        (["--verify", str(left)], (short_checkpoints[0],)),
        (["--compare", str(left), str(right)], short_checkpoints),
        # The runs already differ in episode count, but invalid evidence still takes precedence.
        (["--compare", str(distinct), str(right)], (short_checkpoints[1],)),
    ]
    before = _snapshot(tmp_path)
    # Bound all cyclic inputs in one process to catch a stuck traversal without reimporting torch
    # for each case.
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from active_torchference.cli import main

for args in json.loads(sys.argv[1]):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            status = main(args)
        except SystemExit as exc:
            status = exc.code
    print(json.dumps([status, stdout.getvalue(), stderr.getvalue()]), flush=True)
""",
            json.dumps([args for args, _ in cases]),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    for (args, artifacts), result in zip(cases, completed.stdout.splitlines(), strict=True):
        status, stdout, stderr = json.loads(result)
        assert status == 1, (args, stdout, stderr)
        assert stdout == "", (args, stdout)
        assert "Traceback" not in stderr, (args, stderr)
        assert any(str(path) in stderr for path in artifacts), (args, stderr)
        diagnostic = stderr
        for path in artifacts:
            diagnostic = diagnostic.replace(str(path), "")
        assert re.search(r"\b(?:cycle|cyclic)\b", diagnostic, re.IGNORECASE), (args, stderr)
    assert _snapshot(tmp_path) == before


def test_compare_different_episode_counts(tmp_path, capsys, short_run, periodic_run):
    left = copytree(short_run, tmp_path / "short")
    right = copytree(periodic_run, tmp_path / "long")
    _assert_comparison(tmp_path, capsys, left, right, artifact=_RUN, pointer="/episodes")


def test_compare_invalid_later_evidence_takes_precedence(tmp_path, capsys, short_run, periodic_run):
    left = copytree(short_run, tmp_path / "short")
    right = copytree(periodic_run, tmp_path / "long")
    path = right / _FINAL
    path.unlink()  # The run options already differ, but the other evidence still has to be read.
    _assert_invalid(tmp_path, capsys, left, right, path)
    _assert_invalid(tmp_path, capsys, right, left, path)


@pytest.mark.parametrize(
    ("problem", "artifact"),
    [
        ("symlink", ""),
        ("symlink", "data"),
        ("symlink", _FINAL),
        ("hardlink", _CONFIG),
        ("hardlink", _EPISODE),
        ("non-directory root", _RUN),
        ("missing root", "missing"),
    ],
)
def test_compare_rejects_untrusted_paths(tmp_path, capsys, evidence_pair, problem, artifact):
    left, right = evidence_pair
    path = right / artifact
    if problem == "symlink":
        external = path.rename(tmp_path / "external")
        path.symlink_to(external, target_is_directory=external.is_dir())
    elif problem == "hardlink":
        (tmp_path / "external").hardlink_to(path)
    else:
        right = path
    _assert_invalid(tmp_path, capsys, left, right, path)


def test_compare_rejects_linked_root_via_child(tmp_path, capsys, short_pair):
    left, right = short_pair
    alias = tmp_path / "alias"
    alias.symlink_to(right, target_is_directory=True)
    operand = alias / "data" / ".."

    _assert_invalid(tmp_path, capsys, left, operand, operand)
    _assert_invalid(tmp_path, capsys, operand, right, operand)


@pytest.mark.parametrize(
    "operand",
    [
        pytest.param("../{name}/storage/right", id="leading-parent"),
        pytest.param("storage/right/data/..", id="real-root-via-child"),
        pytest.param("alias/../right/data/..", id="parent-alias-via-child"),
    ],
)
def test_compare_accepts_root_spellings(tmp_path, capsys, short_pair, operand):
    left, right = short_pair
    storage = tmp_path / "storage"
    sibling = storage / "sibling"
    sibling.mkdir(parents=True)
    right = right.rename(storage / "right")
    (tmp_path / "alias").symlink_to(sibling, target_is_directory=True)

    status, streams = _read_only_call(
        tmp_path, capsys, ["--compare", str(left), operand.format(name=tmp_path.name)]
    )
    assert status == 0, streams.err
    assert streams.err == ""
    result = json.loads(streams.out)
    assert result["equal"] is True
    assert result["first_difference"] is None
    reported = Path(result["right"])
    assert reported.is_absolute() and reported.samefile(right)


@pytest.mark.parametrize(
    "override",
    [
        ("--verify", "left"),
        ("--replay", "left"),
        ("--environment", "oscillator"),
        ("--config", f"left/{_CONFIG}"),
        ("--seed", "19"),
        ("--episodes", "1"),
        ("--steps", "3"),
        ("--deterministic",),
        ("--output-root", "unexpected-output"),
        ("--name", "new-run"),
    ],
)
def test_compare_rejects_other_options(tmp_path, capsys, short_pair, override):
    status, streams = _read_only_call(tmp_path, capsys, ["--compare", "left", "right", *override])
    assert status == 2
    assert streams.out == ""
    diagnostic = streams.err.splitlines()[-1]
    assert "--compare" in diagnostic
    assert override[0] in diagnostic


@pytest.mark.parametrize("operands", [(), ("left",), ("left", "right", "extra")])
def test_compare_requires_exactly_two_operands(tmp_path, capsys, operands):
    status, streams = _read_only_call(tmp_path, capsys, ["--compare", *operands])
    assert status == 2
    assert streams.out == ""
    assert "--compare" in streams.err
