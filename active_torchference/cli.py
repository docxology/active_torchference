"""Run reproducible Active Inference experiments from the command line."""

import argparse
import json
from collections.abc import Sequence
from os.path import samestat
from pathlib import Path
from secrets import randbits
from stat import S_ISDIR

from ._artifacts import _JSON_NESTING_ERROR, read_object
from ._environment_stream import ENVIRONMENT_RNG
from ._experiment import (
    _ENVIRONMENTS,
    _load_saved_settings,
    _summarize,
    _trial_options,
    _validate_device_availability,
    _validate_run_config,
    run_experiment,
    validate_run_options,
)
from .config import Config
from .output_manager import _validate_basename


class _Once(argparse.Action):
    """Do not silently ignore an earlier source, destination or seed selection."""

    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            parser.error(f"{option_string} may only be supplied once")
        setattr(namespace, self.dest, True if self.nargs == 0 else values)


def _positive_int(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if count <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def _load_config(
    path: Path | None, seed: int | None, environment: str, *, isolate_environment: bool
) -> Config:
    try:
        values = read_object(path) if path is not None else {}
        if seed is not None:
            values["seed"] = seed
        elif values.get("seed") is None:
            values["seed"] = randbits(32 if isolate_environment else 63)
        config = Config.from_dict(values, apply_seed=False)
        _validate_run_config(config, environment, isolate_environment=isolate_environment)
    except RecursionError as exc:
        raise ValueError(f"{path}: {_JSON_NESTING_ERROR}") from exc
    except (TypeError, ValueError) as exc:
        if path is None:
            raise
        raise ValueError(f"{path}: {exc}") from exc
    return config


def _resolve_output_directory(path: Path) -> Path:
    try:
        info = path.stat()
    except FileNotFoundError:
        pass  # Allow cancellation through a missing directory without creating it.
    else:
        if not S_ISDIR(info.st_mode):
            raise NotADirectoryError(f"output path is not a directory: {path}")
    return path.resolve()


def _normalize_replay_root(root: Path) -> Path:
    absolute = root.absolute()
    directory = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        if part == "..":
            # Check traversal before canceling a component. Resolving the
            # whole path at once would silently discard a file before '..'.
            directory = _resolve_output_directory(directory).parent
        else:
            directory /= part
    return _resolve_output_directory(directory)


def _validate_destination(root: Path, name: str | None, source: Path | None) -> Path:
    source_stat = None
    if source is not None:
        root = _normalize_replay_root(root)
        source_stat = source.stat()

    for directory in (root, *root.parents):
        try:
            info = directory.stat()
        except FileNotFoundError:
            continue
        if not S_ISDIR(info.st_mode):
            raise NotADirectoryError(f"output path is not a directory: {directory}")
        if source_stat is None:
            break
        # Compare directory identities so aliases work on case-insensitive filesystems too.
        if samestat(info, source_stat):
            raise ValueError("replay output must be outside the source run directory")

    if name is not None:
        destination = root / _validate_basename(name, "Experiment name")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"experiment directory already exists: {destination}")
    return root


def _verify(parser: argparse.ArgumentParser, source: Path) -> int:
    from ._verification import verify_run

    try:
        source = source.absolute()
        config, options = _load_saved_settings(source)
        metrics = verify_run(source, config, options)
        summary = _summarize(source, options, metrics)
        summary["verified"] = True
        print(json.dumps(summary, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: invalid run evidence: {exc}\n")
    return 0


def _compare(parser: argparse.ArgumentParser, left: Path, right: Path) -> int:
    from ._verification import compare_runs

    try:
        left, right = left.absolute(), right.absolute()
        difference = compare_runs(
            (left, *_load_saved_settings(left)), (right, *_load_saved_settings(right))
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: invalid run evidence: {exc}\n")

    print(
        json.dumps(
            {
                "left": str(left),
                "right": str(right),
                "equal": difference is None,
                "first_difference": difference,
            },
            allow_nan=False,
        )
    )
    return 0 if difference is None else 1


def _compare_studies(
    parser: argparse.ArgumentParser, left: Path, right: Path, *, html: Path | None
) -> int:
    try:
        if html is None:
            from .study_comparison import compare_studies

            result = compare_studies(left, right)
        else:
            from .paired_report import write_paired_report

            result = write_paired_report(left, right, html)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ArithmeticError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: cannot compare studies: {exc}\n")
    return 0


def _read_study(parser: argparse.ArgumentParser, source: Path, html: Path | None) -> int:
    try:
        if html is None:
            from .study import verify_study

            result = verify_study(source)
        else:
            from .study_report import write_study_report

            result = write_study_report(source, html)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ArithmeticError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: cannot process study: {exc}\n")
    return 0


def _reject_overrides(parser: argparse.ArgumentParser, mode: str, supplied: dict) -> None:
    if supplied:
        overrides = ", ".join(f"--{option.replace('_', '-')}" for option in supplied)
        parser.error(f"--{mode.replace('_', '-')} cannot be combined with {overrides}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="active-torchference",
        description=__doc__,
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--environment", choices=_ENVIRONMENTS, action=_Once)
    parser.add_argument("--episodes", action=_Once, type=_positive_int)
    parser.add_argument(
        "--steps", action=_Once, type=_positive_int, help="maximum steps per episode"
    )
    parser.add_argument("--config", type=Path, action=_Once, help="JSON configuration file")
    parser.add_argument("--seed", type=int, action=_Once, help="override the configuration seed")
    parser.add_argument(
        "--seeds",
        type=int,
        action=_Once,
        nargs="+",
        metavar="SEED",
        help="run a study with two or more distinct seeds in 0..4294967295",
    )
    parser.add_argument(
        "--deterministic", action="store_true", help="select actions deterministically"
    )
    parser.add_argument(
        "--isolate-environment",
        action=_Once,
        nargs=0,
        help="use a private CPU stream per episode for resets and observation noise",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        action=_Once,
        metavar="RUN_DIR",
        help="rerun using saved configuration and settings",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        action=_Once,
        metavar="RUN_DIR",
        help="validate saved run evidence without rerunning the experiment",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        action=_Once,
        metavar=("LEFT", "RIGHT"),
        help="validate and compare two saved runs without rerunning either experiment",
    )
    parser.add_argument(
        "--compare-studies",
        type=Path,
        nargs=2,
        action=_Once,
        metavar=("LEFT", "RIGHT"),
        help="compare matched seeds (right minus left), optionally writing a report with --html",
    )
    parser.add_argument(
        "--verify-study",
        type=Path,
        action=_Once,
        metavar="DIR",
        help="verify each trial and recompute its study summary on CPU",
    )
    parser.add_argument(
        "--report-study",
        type=Path,
        action=_Once,
        metavar="DIR",
        help="verify a study and create an offline report with --html",
    )
    parser.add_argument("--html", type=Path, action=_Once, metavar="DEST", help="new HTML file")
    parser.add_argument("--output-root", type=Path, action=_Once)
    parser.add_argument("--name", action=_Once, help="new experiment or study directory name")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run, verify, compare or report on experiments and print a JSON result."""
    parser = _parser()
    supplied = vars(parser.parse_args(argv))
    for mode in ("compare", "verify", "compare_studies", "verify_study", "report_study"):
        if mode not in supplied:
            continue
        paths = supplied.pop(mode)
        html = None
        if mode in ("report_study", "compare_studies"):
            html = supplied.pop("html", None)
            if mode == "report_study" and html is None:
                parser.error("--report-study requires --html")
        _reject_overrides(parser, mode, supplied)
        if mode == "compare":
            return _compare(parser, *paths)
        if mode == "verify":
            return _verify(parser, paths)
        if mode == "compare_studies":
            return _compare_studies(parser, *paths, html=html)
        return _read_study(parser, paths, html)
    if "html" in supplied:
        parser.error("--html requires --report-study or --compare-studies")

    replay = supplied.pop("replay", None)
    output_root = supplied.pop("output_root", Path("output"))
    name = supplied.pop("name", None)
    if replay is not None:
        _reject_overrides(parser, "replay", supplied)

    isolate_environment = supplied.pop("isolate_environment", False)
    seeds = supplied.pop("seeds", None)
    if seeds is not None and "seed" in supplied:
        parser.error("--seeds cannot be combined with --seed")
    source = None
    try:
        if replay is not None:
            # Keep the lexical root for evidence validation, which rejects a
            # symlink at the run directory but allows aliases above it.
            source = replay.absolute()
            config, run_options = _load_saved_settings(source)
        else:
            environment_name = supplied.get("environment", "continuous")
            seed = supplied.get("seed") if seeds is None else seeds[0]
            config = _load_config(
                supplied.get("config"),
                seed,
                environment_name,
                isolate_environment=isolate_environment,
            )
            run_options = {
                "environment": environment_name,
                "episodes": supplied.get("episodes", 1),
                "max_steps_per_episode": supplied.get("steps", 10),
                "deterministic": supplied.get("deterministic", False),
            }
            if isolate_environment:
                run_options["environment_rng"] = ENVIRONMENT_RNG
            run_options = _trial_options(run_options, config.seed)
            validate_run_options(run_options)
        _validate_device_availability(config)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        description = "replay settings" if replay is not None else "configuration"
        parser.error(f"invalid {description}: {exc}")

    try:
        output_root = _validate_destination(output_root, name, source)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    try:
        if seeds is None:
            summary = run_experiment(config, run_options, output_root, name)
        else:
            from .study import run_study

            summary = run_study(
                seeds,
                config=config,
                environment=run_options["environment"],
                episodes=run_options["episodes"],
                steps=run_options["max_steps_per_episode"],
                deterministic=run_options["deterministic"],
                isolate_environment=isolate_environment,
                output_root=output_root,
                name=name,
            )
        print(json.dumps(summary, allow_nan=False))
    except FileExistsError as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: error: cannot write experiment output: {exc}\n")
    except (FloatingPointError, OverflowError) as exc:
        parser.exit(1, f"{parser.prog}: error: numerical failure: {exc}\n")
    except ValueError as exc:
        if seeds is not None:
            parser.error(f"invalid study: {exc}")
        parser.exit(1, f"{parser.prog}: error: experiment failed: {exc}\n")
    except RuntimeError as exc:
        parser.exit(1, f"{parser.prog}: error: experiment failed: {exc}\n")
    return 0
