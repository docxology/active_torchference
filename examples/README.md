# examples

These Active Inference demos cover navigation, grid exploration, oscillator tracking,
and the balance between epistemic and pragmatic policy costs.

## Run and validate

After [installing the package](../docs/QUICKSTART.md#install), run the harness
from the repository root:

```sh
# Run all seven demos in a new directory under the current directory.
.venv/bin/python run_all_examples.py

# Or run just these two demos under a fresh scratch directory.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/torchference-demos.XXXXXX")
.venv/bin/python run_all_examples.py --output-root "$scratch/trial" \
  --example custom_environment --example epistemic_pragmatic_balance
```

`--example` is repeatable and takes the script basename without `.py`. The explicit
`--output-root` must not already exist; if omitted, the runner creates a uniquely named
`active-torchference-examples-*` directory in the current directory. Inside that root,
each demo has its own working directory with a `process.log` and new artifacts under
`output/`. The runner never validates against the repository's existing `output/` tree.
`report.txt` and `report.json` summarize all selected demos. The harness marks a demo
as failed if its subprocess exceeds a wall-clock timeout, exits unsuccessfully, or
produces missing or invalid artifacts. The harness timeout is separate from the
environment timeout and the episode step cap below. The runner exits nonzero if
any selected demo fails.

| `--example` | First-run directory under the example's `output/` | Episode step cap | Additional artifacts |
| --- | --- | --- | --- |
| `unified_output_example` | `unified_demo` | 50 | Navigation plots and three GIFs |
| `simple_navigation` | `simple_navigation` | 32 | Navigation plots and three GIFs |
| `gridworld_exploration` | `gridworld_exploration` | 40 | Navigation plots and position coverage metrics |
| `custom_environment` | `oscillator_tracking` | 128 | Tracking error plot and metrics |
| `epistemic_pragmatic_balance` | `epistemic_pragmatic_comparison` | 24 per arm | `comparison_summary.png` and three complete weight-specific runs |
| `complete_analysis_demo` | `complete_analysis` | 16 | Analysis plots, `analysis_report.html` with embedded plots, and a beliefs GIF |
| `comprehensive_fixes_demo` | `comprehensive_fixes` | 12 | Navigation and analysis plots and three GIFs |

To run a single script without the harness, use a command like
`.venv/bin/python examples/simple_navigation.py` from the repository root. A direct run
writes to `output/` relative to the current working directory. If the name shown
in the table is already taken, the script writes to a uniquely suffixed sibling
instead, leaving the earlier artifacts untouched. The weight sweep reserves a new
comparison directory in the same way, then writes its plot and all three subruns
inside it. The harness uses the unsuffixed names because it starts each demo in
a fresh working directory.

## Verify a saved demo collection

Keep `report.json` and the per-demo directories together. Move the collection
from the scratch example above, then verify it without running the demos again:

```sh
mv "$scratch/trial" "$scratch/relocated-trial"
.venv/bin/python run_all_examples.py --verify-root "$scratch/relocated-trial"
```

`--verify-root` cannot be combined with `--example` or `--output-root`. It
checks the complete report for the demos that were selected, their child logs,
and the actual artifact inventory and contents at the current location.
Evidence must be readable, regular, single-link files, including any extra
outputs listed in the report. It does not follow old producer paths or rewrite
reports, logs, or artifacts. Exit
status is `0` for valid evidence, `1` for validation failures, and `2` for
invalid usage. This is distinct from `active-torchference --verify`, which
expects a single CLI-produced run.

Each result in newer reports has `relative_work_dir` and `relative_log` relative
to the collection root. `artifacts` paths are relative to the demo's working
directory. Older reports without the relative fields also use the canonical
`<demo>/` and `<demo>/process.log` locations under the supplied root. In either
format, the recorded producer `work_dir` must end in the demo name and `log`
must name `process.log` directly inside it. These paths are checked as text,
using either POSIX or Windows syntax, and are never opened. You can verify
through an alias in a parent directory, but the collection root and evidence
inside it cannot be symbolic links.

Each run (including each weight setting in the comparison) must save
`config/config.json`, `data/episode_*.json`, `logs/metrics.json`, and
`checkpoints/final_checkpoint.pt`. These demos save only a final checkpoint:
they run fewer than the 10 episodes needed for the first periodic checkpoint.
The demo caps are below their native environment timeouts. Navigation and grid
episodes stop at the first recorded goal hit or reach the runner cap with
`done: false`; oscillator episodes reach the runner cap with `done: false`.
Logged series must be finite and agree with the episodes. The final checkpoint
must restore finite model data and match the last post-update belief mean and,
in deterministic demos, the last executed action.

The comparison arms must use their intended weights, seed 42, otherwise
identical settings, a common starting position, and the goal `[2, 2]`.
Each arm's distance to that goal must match the post-action observation, and
each position after the first must match the previous position plus `0.1` times
the applied action, within the precision of the saved dtype.

The oscillator records the target before each action, at phase `0.05 * t` and
amplitude `2`. Tracking error is checked after the action, against the target
at `t + 1` and the position derived from the actions, not the noisy observations.
Both checks start over at each episode.

Grid preferences must match the fixed goal in cell `(4, 4)` (normalized to
`[0.8, 0.8]`). Each axis moves one cell only when its action is above `0.5` or
below `-0.5`, and stops at the grid boundary. After each reset, the first
recorded cell must be reachable by its action from some in-bounds starting
cell; subsequent cells must follow from the preceding recorded cell and the
applied action. Coverage counts distinct post-action cells across episodes, and
distances must match the Manhattan distance to the goal.

The analysis report's step count, mean VFE, and mean weighted EFE must match the
logs, and its candidate count must match the configuration. Its four distinct
embedded PNGs must match the saved plots.

Checkpoint checks run on CPU; the original accelerator is not required. Verify
only trusted PyTorch artifacts. A pass means the supplied report and artifacts
are internally consistent, not that they came from a particular run or that a
rerun will reproduce them.
