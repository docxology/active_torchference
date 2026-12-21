# Working on the Active Torchference API index

- Match package exports against the
  [root initializer](../../active_torchference/__init__.py) and
  [orchestrator initializer](../../active_torchference/orchestrators/__init__.py).
  Update the [detailed reference](../API.md) when a call contract changes.
- Use the [CLI module](../../active_torchference/cli.py) for command behavior.
  Follow the [output guide](../OUTPUT_STRUCTURE.md) for artifact paths and
  run verification.
- Keep runtime claims tied to the tested Python and Torch setup. Follow
  the [CPU quick start](../QUICKSTART.md) for setup and the
  [manuscript guide](../manuscript-build.md) for publication replay.
