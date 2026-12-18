# examples

These Active Inference demos cover navigation, grid exploration, oscillator tracking,
and the balance between epistemic and pragmatic policy costs.

## Run and validate

From the repository root, install the package in the Python environment you plan to
use (for example, `python -m pip install -e .`). Then run:

```sh
# Run all seven demos in a new directory under the current directory.
python run_all_examples.py

# Run only these two demos, saving results to a specific new directory.
python run_all_examples.py --output-root /tmp/torchference-trial \
  --example custom_environment --example epistemic_pragmatic_balance
```

`--example` is repeatable and takes the script basename without `.py`. The explicit
`--output-root` must not already exist; if omitted, the runner creates a uniquely named
`active-torchference-examples-*` directory in the current directory. Inside that root,
each demo has its own working directory with a `process.log` and new artifacts under
`output/`. The runner never validates against the repository's existing `output/` tree.
`report.txt` and `report.json` summarize all selected demos. An example fails validation
if it times out, exits unsuccessfully, or produces missing or invalid artifacts, even
if the other examples pass. The runner returns a nonzero exit code if any example fails.

| `--example` | First-run directory under the example's `output/` | Additional artifacts |
| --- | --- | --- |
| `unified_output_example` | `unified_demo` | Navigation plots and three GIFs |
| `simple_navigation` | `simple_navigation` | Navigation plots and three GIFs |
| `gridworld_exploration` | `gridworld_exploration` | Navigation plots and position coverage metrics |
| `custom_environment` | `oscillator_tracking` | Tracking error plot and metrics |
| `epistemic_pragmatic_balance` | `epistemic_pragmatic_comparison` | `comparison_summary.png` and three complete weight-specific runs |
| `complete_analysis_demo` | `complete_analysis` | Analysis plots, `analysis_report.html` with embedded plots, and a beliefs GIF |
| `comprehensive_fixes_demo` | `comprehensive_fixes` | Navigation and analysis plots and three GIFs |

To run a single script without the harness, use a command like
`python examples/simple_navigation.py` from the repository root. A direct run
writes to `output/` relative to the current working directory. If the name shown
in the table is already taken, the script writes to a uniquely suffixed sibling
instead, leaving the earlier artifacts untouched. The weight sweep reserves a new
comparison directory in the same way, then writes its plot and all three subruns
inside it. The harness uses the unsuffixed names because it starts each demo in
a fresh working directory.

Each run (including each weight setting in the comparison) is expected to save
`config/config.json`, `data/episode_*.json`, `logs/metrics.json`, and
`checkpoints/final_checkpoint.pt`. Validation checks that the episode and metric
series contain finite values and agree on the number of steps. The comparison
also checks that all three expected subruns used their intended weights.
