# Active Torchference

A PyTorch library for studying action and perception in small simulated
environments. The agent updates Gaussian beliefs by minimizing variational
free energy and uses expected free energy to evaluate and refine candidate
actions.

Use `active-torchference` to run a seeded experiment or the Python API to
compose your own perception, planning, and action loop. Start with the
[CPU quick start](docs/QUICKSTART.md) for installation and a three-step
oscillator run. See the [API reference](docs/API.md) to use the runner in
Python and the [output guide](docs/OUTPUT_STRUCTURE.md) to inspect a run
or replay it from the start with `--replay RUN_DIR`. To restore just the
agent state, use its [checkpoint](docs/API.md#restoring-an-agent).

The [documentation index](docs/README.md) links to the architecture and
method guides. The [methods manuscript](docs/manuscript/README.md)
describes the objectives and numerical checks.

The project is licensed under [MIT](LICENSE). See [CITATION.cff](CITATION.cff)
when citing the software.
