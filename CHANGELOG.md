# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added

- Added the public Sidecar manifest, empty plain lock and a test for the
  repository metadata. On macOS arm64 with Python 3.15.2 and PyTorch
  2.16.0, `python -m pytest -q` passed 1,078 tests with three warnings.
  `make validate` passed both numerical checks and `make browser-test`
  passed both offline report tests.

## [0.1.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.
