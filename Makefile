PYTHON ?= python
CLI ?= active-torchference
NODE ?= node
UV ?= uv
PYTEST_ARGS ?=
BUILD_DIR ?= dist
VALIDATION_DIR ?=
QUALITY_PATHS := active_torchference tests examples validation check_installation.py run_all_examples.py
LINE_LENGTH := 100

UV_BUILD = "$(UV)" build --out-dir
LINT_FLAGS = --max-line-length=$(LINE_LENGTH) --extend-ignore=E203,W503,E501 $(QUALITY_PATHS)
FORMAT_FLAGS = --line-length=$(LINE_LENGTH) $(QUALITY_PATHS)

define run_validators
printf 'Validation directory: %s\n' "$$validation_dir"; \
cd -- "$$validation_dir"; \
for plot in validation/outputs/vfe_validation.png validation/outputs/efe_validation.png; do \
	if [ -e "$$plot" ] || [ -L "$$plot" ]; then \
		printf 'Refusing to overwrite %s; use a new VALIDATION_DIR\n' "$$validation_dir/$$plot" >&2; \
		exit 1; \
	fi; \
done; \
export MPLBACKEND=Agg; \
"$$python" "$$source_dir/validation/validate_vfe_computation.py"; \
"$$python" "$$source_dir/validation/validate_efe_computation.py"
endef

.PHONY: help install install-dev check-env test test-verbose test-coverage examples validate \
	browser-test build check check-wheel lint format format-check clean

help:
	@echo "Active Torchference - Development Commands"
	@echo "=========================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install package in editable mode"
	@echo "  make install-dev      Install with development dependencies"
	@echo "  make check-env        Check Python environment and installation"
	@echo ""
	@echo "Testing:"
	@echo "  make test             Run all tests"
	@echo "  make test-verbose     Run tests with verbose output"
	@echo "  make test-coverage    Run tests with coverage report"
	@echo "  make validate         Run headless VFE/EFE validators in a new .validation-run/ directory"
	@echo "                        (set VALIDATION_DIR to choose the destination)"
	@echo "  make browser-test     Run the offline HTML report browser tests"
	@echo "                        (set SHELL_BROWSER to a Chromium executable)"
	@echo ""
	@echo "Build:"
	@echo "  make build            Build the source distribution and wheel with uv"
	@echo "  make check-wheel      Build, smoke, and test the isolated wheel; run quality checks"
	@echo "                        (set UV_PYTHON to override .python-version)"
	@echo ""
	@echo "Examples:"
	@echo "  make examples         Run all examples with validation"
	@echo ""
	@echo "Code Quality:"
	@echo "  make check            Run tests, validators, lint, and format check"
	@echo "  make lint             Run linting (flake8)"
	@echo "  make format           Format code (Black)"
	@echo "  make format-check     Check formatting without changing files (Black)"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean            Remove caches and build metadata; keep evidence and archives"

install:
	"$(UV)" pip install --python "$(PYTHON)" -e .
	$(MAKE) check-env

install-dev:
	"$(UV)" pip install --python "$(PYTHON)" -e '.[dev]'
	$(MAKE) check-env

check-env:
	"$(PYTHON)" --version
	"$(PYTHON)" -I -c 'import sys, active_torchference; from importlib.metadata import version; \
	    print("Python executable:", sys.executable); \
	    print("active-torchference:", version("active-torchference"), active_torchference.__file__)'

test:
	MPLBACKEND=Agg "$(PYTHON)" -m pytest $(PYTEST_ARGS)

test-verbose:
	MPLBACKEND=Agg "$(PYTHON)" -m pytest -v $(PYTEST_ARGS)

test-coverage:
	MPLBACKEND=Agg "$(PYTHON)" -m pytest --cov=active_torchference --cov-report=html --cov-report=term $(PYTEST_ARGS)
	@echo "Coverage report generated in htmlcov/index.html"

examples:
	"$(PYTHON)" run_all_examples.py

validate:
	@set -eu; \
	python="$(PYTHON)"; \
	source_dir="$(CURDIR)"; \
	case "$$python" in /*) ;; */*) python="$$source_dir/$$python";; esac; \
	validation_dir="$(VALIDATION_DIR)"; \
	if [ -n "$$validation_dir" ]; then \
		mkdir -p -- "$$validation_dir"; \
	else \
		mkdir -p -- .validation-run; \
		validation_dir=$$(mktemp -d .validation-run/run.XXXXXX); \
	fi; \
	$(run_validators)

browser-test:
	@set -eu; \
	cli="$(CLI)"; \
	case "$$cli" in */*) ;; *) cli=$$(command -v "$$cli");; esac; \
	lab=$$(mktemp -d "$${TMPDIR:-/tmp}/torchference-browser.XXXXXX"); \
	trap 'rm -rf -- "$$lab"' EXIT; \
	export MPLBACKEND=Agg; \
	"$$cli" --environment oscillator --seeds 7 13 19 --isolate-environment --deterministic \
		--episodes 3 --steps 8 --output-root "$$lab" --name left > /dev/null; \
	"$$cli" --environment oscillator --seeds 19 13 7 --isolate-environment \
		--episodes 3 --steps 8 --output-root "$$lab" --name right > /dev/null; \
	"$$cli" --report-study "$$lab/left" --html "$$lab/study.html" > /dev/null; \
	"$$cli" --compare-studies "$$lab/left" "$$lab/right" --html "$$lab/paired.html" > /dev/null; \
	STUDY_HTML="$$lab/study.html" "$(NODE)" --test tests/study_browser.cjs; \
	STUDY_HTML="$$lab/paired.html" "$(NODE)" --test tests/paired_browser.cjs

build:
	$(UV_BUILD) "$(BUILD_DIR)"

check: test validate lint format-check

# Stage the sdist's test inputs without its package source.
# Keep this recipe nonrecursive so a dry run does not create scratch artifacts.
# Keep temporary build inputs outside the checkout so the sdist can't include them.
check-wheel:
	set -eu; \
	unset PYTHONPATH PYTHONHOME; \
	export MPLBACKEND=Agg; \
	checkout=$$(pwd -P); \
	temp_root=$$(CDPATH= cd -- "$${TMPDIR:-/tmp}" && pwd -P); \
	case "$$temp_root/" in "$${checkout%/}/"*) temp_root=$$(cd /tmp && pwd -P);; esac; \
	case "$$temp_root/" in "$${checkout%/}/"*) \
		echo "Set TMPDIR to a directory outside the checkout" >&2; exit 1;; \
	esac; \
	scratch=$$(mktemp -d "$$temp_root/active-torchference-wheel.XXXXXX"); \
	trap 'rm -rf -- "$$scratch"' EXIT; \
	mkdir "$$scratch/tmp"; \
	export TMPDIR="$$scratch/tmp"; \
	$(UV_BUILD) "$$scratch/dist"; \
	set -- "$$scratch"/dist/*.tar.gz; \
	if [ "$$#" -ne 1 ] || [ ! -f "$$1" ]; then \
		echo "Expected exactly one built source distribution in $$scratch/dist" >&2; exit 1; \
	fi; \
	sdist_root=$${1##*/}; \
	sdist_root=$${sdist_root%.tar.gz}; \
	mkdir "$$scratch/checks"; \
	tar -xzf "$$1" -C "$$scratch/checks" --strip-components 1 \
		"$$sdist_root/Makefile" "$$sdist_root/pytest.ini" \
		"$$sdist_root/check_installation.py" "$$sdist_root/run_all_examples.py" \
		"$$sdist_root/tests" "$$sdist_root/examples" "$$sdist_root/validation"; \
	set -- "$$scratch"/dist/*.whl; \
	if [ "$$#" -ne 1 ] || [ ! -f "$$1" ]; then \
		echo "Expected exactly one built wheel in $$scratch/dist" >&2; exit 1; \
	fi; \
	"$(UV)" venv "$$scratch/venv"; \
	python="$$scratch/venv/bin/python"; \
	"$(UV)" pip install --torch-backend cpu --python "$$python" "$$1[dev]"; \
	( cd "$$scratch"; \
		cli="$$scratch/venv/bin/active-torchference"; \
		original="$$scratch/runs/wheel-smoke"; \
		replay="$$scratch/replays/wheel-replay"; \
		"$$cli" --environment oscillator --episodes 1 --steps 3 --seed 42 --deterministic \
			--output-root "$$scratch/runs" --name wheel-smoke > summary.json; \
		"$$cli" --verify "$$original" > verified.json; \
		"$$cli" --replay "$$original" --output-root "$$scratch/replays" --name wheel-replay > replay-summary.json; \
		"$$cli" --compare "$$original" "$$replay" > comparison.json; \
		"$$python" -I -c 'import json, sys; from pathlib import Path; \
		    run, verified, replay = (json.loads(Path(name).read_text()) for name in ("summary.json", "verified.json", "replay-summary.json")); \
		    assert (run["episodes"], run["total_steps"], run["seed"]) == (1, 3, 42), run; \
		    assert Path(run.pop("experiment_dir")).samefile(sys.argv[1]), run; \
		    assert Path(verified.pop("experiment_dir")).samefile(sys.argv[1]), verified; \
		    assert Path(replay.pop("experiment_dir")).samefile(sys.argv[2]), replay; \
		    assert verified.pop("verified") is True and verified == run == replay, (run, verified, replay); \
		    comparison = json.loads(Path("comparison.json").read_text()); \
		    assert comparison["equal"] is True and comparison["first_difference"] is None, comparison; \
		    assert Path(comparison["left"]).samefile(sys.argv[1]), comparison; \
		    assert Path(comparison["right"]).samefile(sys.argv[2]), comparison' "$$original" "$$replay"; \
		cmp "$$original/logs/metrics.json" "$$replay/logs/metrics.json"; \
		cmp "$$original/data/episode_0000.json" "$$replay/data/episode_0000.json" ); \
	( cd "$$scratch/checks"; \
		"$$python" -E -c 'from pathlib import Path; from sysconfig import get_path; \
		    import active_torchference; \
		    package = Path(active_torchference.__file__).resolve(); \
		    assert package.is_relative_to(Path(get_path("purelib")).resolve()), package'; \
		"$$python" -I check_installation.py; \
		"$$python" -m pytest $(PYTEST_ARGS); \
		source_dir="$$scratch/checks"; \
		validation_dir="$$scratch/validation"; \
		mkdir "$$validation_dir"; \
		$(run_validators) ); \
	"$$python" -m flake8 $(LINT_FLAGS); \
	"$$python" -m black --check $(FORMAT_FLAGS)

lint:
	"$(PYTHON)" -m flake8 $(LINT_FLAGS)

format:
	"$(PYTHON)" -m black $(FORMAT_FLAGS)

format-check:
	"$(PYTHON)" -m black --check $(FORMAT_FLAGS)

clean:
	rm -rf -- active_torchference.egg-info .pytest_cache .mypy_cache htmlcov __pycache__
	rm -f -- .coverage
	find active_torchference examples tests validation -path validation/outputs -prune -o \
		-type d -name __pycache__ -prune -exec rm -rf -- {} +

