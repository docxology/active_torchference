PYTHON ?= python
UV ?= uv
PYTEST_ARGS ?=
BUILD_DIR ?= dist
VALIDATION_DIR ?= .validation-run
QUALITY_PATHS := active_torchference tests examples validation check_installation.py run_all_examples.py
LINE_LENGTH := 100

.PHONY: help install install-dev check-env test test-verbose test-coverage examples validate \
	build check check-wheel lint format format-check clean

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
	@echo "  make validate         Run headless VFE/EFE validators in $(VALIDATION_DIR)"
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
	@echo "  make clean            Remove cache and build files"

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
	mkdir -p -- "$(VALIDATION_DIR)"
	set -eu; \
	python="$(PYTHON)"; \
	case "$$python" in /*) ;; */*) python="$(CURDIR)/$$python";; esac; \
	cd "$(VALIDATION_DIR)"; \
	export MPLBACKEND=Agg; \
	"$$python" "$(CURDIR)/validation/validate_vfe_computation.py"; \
	"$$python" "$(CURDIR)/validation/validate_efe_computation.py"

build:
	"$(UV)" build --out-dir "$(BUILD_DIR)"

check: test validate lint format-check

# Stage the sdist's test inputs without its package source.
check-wheel:
	set -eu; \
	unset PYTHONPATH PYTHONHOME; \
	export MPLBACKEND=Agg; \
	scratch=$$(mktemp -d "$${TMPDIR:-/tmp}/active-torchference-wheel.XXXXXX"); \
	trap 'rm -rf -- "$$scratch"' EXIT; \
	$(MAKE) build BUILD_DIR="$$scratch/dist"; \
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
		"$$scratch/venv/bin/active-torchference" \
			--environment oscillator --episodes 1 --steps 3 --seed 42 --deterministic \
			--output-root "$$scratch/runs" --name wheel-smoke > summary.json; \
		"$$python" -I -c 'import json; from pathlib import Path; \
		    summary = json.loads(Path("summary.json").read_text()); \
		    assert (summary["episodes"], summary["total_steps"]) == (1, 3), summary; \
		    assert Path(summary["experiment_dir"], "checkpoints", "final_checkpoint.pt").is_file(), summary' ); \
	( cd "$$scratch/checks"; \
		"$$python" -E -c 'from pathlib import Path; from sysconfig import get_path; \
		    import active_torchference; \
		    package = Path(active_torchference.__file__).resolve(); \
		    assert package.is_relative_to(Path(get_path("purelib")).resolve()), package'; \
		"$$python" -I check_installation.py; \
		$(MAKE) test validate PYTHON="$$python" VALIDATION_DIR="$$scratch/validation" ); \
	$(MAKE) lint format-check PYTHON="$$python"

lint:
	"$(PYTHON)" -m flake8 --max-line-length=$(LINE_LENGTH) --extend-ignore=E203,W503,E501 $(QUALITY_PATHS)

format:
	"$(PYTHON)" -m black --line-length=$(LINE_LENGTH) $(QUALITY_PATHS)

format-check:
	"$(PYTHON)" -m black --check --line-length=$(LINE_LENGTH) $(QUALITY_PATHS)

clean:
	rm -rf -- build dist active_torchference.egg-info .pytest_cache htmlcov .validation-run validation/__pycache__
	rm -f -- .coverage
	find active_torchference examples tests -type d -name __pycache__ -prune -exec rm -rf -- {} +

