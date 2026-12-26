# Active Torchference

A PyTorch library for studying action and perception in small simulated
environments. The agent updates Gaussian beliefs by minimizing variational
free energy and uses expected free energy to evaluate and refine candidate
actions.

Use `active-torchference` to run a seeded experiment or the Python API to
compose your own perception, planning, and action loop. Start with the
[CPU quick start](docs/QUICKSTART.md) for installation and a three-step
oscillator run. Use `--verify RUN_DIR` to check a saved CLI run without
rerunning it, `--compare LEFT RIGHT` to verify and compare two saved runs
on CPU, or `--replay RUN_DIR` to start a new run from the recorded settings.
See the [output guide](docs/OUTPUT_STRUCTURE.md) for the artifacts and
[bundled examples](examples/README.md#verify-a-saved-demo-collection)
for verifying demo collections with `--verify-root`. To run experiments
in Python or restore just the agent state, see the [API reference](docs/API.md).

For a [multi-seed study](docs/STUDIES.md), use `--seeds 7 13 19`. Verify
the saved study, compare matching seeds across two settings, and explore
episode traces in an offline HTML report with a downloadable CSV.
On CPU, [isolate the environment](docs/ISOLATION.md) in both studies
to keep resets aligned when actions or episode lengths differ. Run
`--compare-studies LEFT RIGHT --html pair.html` to check those resets,
inspect both traces and see how the mean changes when you omit one seed.

The [documentation index](docs/README.md) links to the architecture and
method guides. The [methods manuscript](docs/manuscript/README.md)
describes the objectives and numerical checks.

The project is licensed under [MIT](LICENSE). See [CITATION.cff](CITATION.cff)
when citing the software.

## Testing

Run the test suite with the commands recorded in [docs/verification.md](docs/verification.md).
