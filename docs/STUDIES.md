# Run and inspect a multi-seed study

Use a study to see how much a result varies across seeds. Each trial has its own
agent, environment, metrics, episode records and checkpoints. The study keeps
the trials separate and verifies them before writing its summary.

## Compare action selection on CPU

After the [CPU setup](QUICKSTART.md#install), run these commands from the checkout.
The two studies use the same seeds in different orders. The first selects the
policy mean and the second samples an action. Both use
[isolated CPU environments](ISOLATION.md) so one policy can finish an
episode early without changing the other resets.

```sh
lab=$(mktemp -d "${TMPDIR:-/tmp}/torchference-study.XXXXXX")
cli=.venv/bin/active-torchference
"$cli" --environment oscillator --seeds 7 13 19 29 41 --isolate-environment --deterministic \
  --episodes 3 --steps 32 --output-root "$lab" --name mean
"$cli" --environment oscillator --seeds 41 29 19 13 7 --isolate-environment \
  --episodes 3 --steps 32 --output-root "$lab" --name sampled
"$cli" --verify-study "$lab/mean"
"$cli" --report-study "$lab/mean" --html "$lab/mean.html"
"$cli" --compare-studies "$lab/mean" "$lab/sampled" > "$lab/differences.json"
"$cli" --compare-studies "$lab/mean" "$lab/sampled" --html "$lab/pair.html"
printf 'Open %s/pair.html and inspect %s/differences.json\n' "$lab" "$lab"
```

Open `mean.html` directly in a browser. Switch the metric, select an episode,
and move the step slider with the arrow keys. Toggle seeds to isolate a trace.
Every endpoint marks a real observation. Lines stop when a trial ends. The
summary cards and CSV keep the entire study even when some lines are hidden.
Without JavaScript, the full per-seed table and summary remain readable.

Look first at `settings_differences` in the JSON. In this example the expected
change is `/deterministic` from `true` to `false`. Then read
`aggregate.terminal_distance_mean`. Its mean is the average of the individual
seed differences. Use `pairs` to see whether all seeds moved in one direction,
or one large change dominated the mean.

## Explore the paired report

Open `pair.html`. Start with the settings and the count of matching resets.
For this example, expect 15 matching initial observations and 15 distinct
environment seeds. Then try the following.

1. Compare terminal distance. Select the largest bar to see the two seed
   values. A bar to the right means the sampled policy ended farther away,
   on average across that seed's episodes.
2. Switch episodes and drag the step slider. A shorter trace ends at its
   last observation. The step difference is available only while both
   trials have observations. The summary above the plot spans all episodes.
3. Under **How much does one seed matter?**, each point shows the mean
   difference after removing one pair. For differences of −2, −1 and +6,
   the mean is +1. Leaving out +6 gives −1.5. A sign change is a reason
   to inspect that trial and collect more seeds. The range measures
   sensitivity to this sample and has no confidence level.
4. Select **Download pairs** for the values, differences and leave-one-out
   means for every available metric in seed order. **Method and evidence**
   gives both study manifest fingerprints. The difference table also works
   with JavaScript disabled.

## How to read the numbers

| Field | Calculation within each seed |
| --- | --- |
| `total_steps` | Number of recorded transitions across episodes. |
| `vfe_mean` | Mean across steps of the last objective evaluated before the final belief update. |
| `efe_mean` | Mean of the agent's logged expected free energy across steps. |
| `distance_mean` | Mean post-transition distance across steps. Longer episodes receive more weight. |
| `terminal_distance_mean` | Mean of the last recorded distance of each episode, with equal weight per episode. |
| `goal_rate` | Fraction of episodes ending at the goal. The oscillator has a moving target, so this is `null`. |

A continuous trial reaches the goal at Euclidean distance below 0.1. A grid
trial reaches it at Manhattan distance zero. A timeout can set `done` without
satisfying either condition. In the oscillator, a decision uses the current
target and distance is measured after the target advances.

Every seed contributes once to the study mean, minimum, maximum and population
standard deviation. For example, seed means of 1 and 4 give a mean of 2.5 and
a population standard deviation of 1.5, regardless of the number of steps
in each trial. The standard deviation describes this set of seed outcomes.
It is neither a standard error nor a confidence interval.

**Pairing uses right minus left.** The comparison checks both studies, matches
by seed and returns the differences in ascending seed order. It requires equal
seed sets, environments, RNG modes, observation and action dimensions, episode counts
and step budgets. Other setting changes appear as JSON Pointers with the two
values. An absent field omits that side. For each supported metric, `negative`,
`zero` and `positive` count the signs of the differences. A positive distance
difference means greater distance on the right. Sign counts have no universal
interpretation as wins or losses.

**Check the resets.** For isolated trials, `reset_alignment.matching` counts
exactly equal initial observations among `total` seed and episode pairs.
`mismatches` lists the trial seed and one-based episode of each difference.
Changing numerical precision can change an observation. A `distinct_streams`
count below `total` flags an environment seed reused in another episode
or trial. Distinct seeds alone cannot establish statistical independence.

The default shared stream has no `reset_alignment`. Model initialization,
action samples and early stops can shift the environment's next draw.
In either mode, matching seeds cannot establish causality. Deterministic
action selection still allows other random draws.

## Python API

```python
from pathlib import Path
from tempfile import mkdtemp

from active_torchference.paired_report import write_paired_report
from active_torchference.study import run_study, verify_study
from active_torchference.study_comparison import compare_studies
from active_torchference.study_report import write_study_report

lab = Path(mkdtemp(prefix="torchference-"))
settings = dict(environment="continuous", episodes=2, steps=8, output_root=lab, isolate_environment=True)
a = run_study([7, 13], name="left", deterministic=True, **settings)
b = run_study([13, 7], name="right", deterministic=False, **settings)
print(verify_study(a["study_dir"])["aggregate"]["distance_mean"])
print(compare_studies(a["study_dir"], b["study_dir"])["settings_differences"])
write_study_report(a["study_dir"], lab / "left.html")
write_paired_report(a["study_dir"], b["study_dir"], lab / "pair.html")
```

Pass `config=Config(...)` to `run_study` to change the model settings. Supply
at least two distinct integers in the range 0 through 4,294,967,295.
The ordered study seeds override any seed in the configuration. This avoids
counting the same CPU random stream twice when larger seed values alias.
The study restores the caller's PyTorch CPU generator state. Accelerator
trials may reseed accelerator generators. Each trial records the Python,
PyTorch, NumPy, platform and device details in `metadata/environment.json`,
and the study copies them into the `runtime` object of `study.json` for
comparisons across machines.

## Verify the evidence

A new study reserves its own directory. A failed execution leaves partial
evidence there without a completed `study.json`. Preserve that directory for
diagnosis and use a fresh name for another attempt.

```text
mean/
  study.json
  seed-7/
    config/config.json
    metadata/run.json
    metadata/environment.json
    logs/metrics.json
    data/episode_0000.json
    ...
    checkpoints/final_checkpoint.pt
  seed-13/
    ...
```

Each child is a standard [saved CLI run](OUTPUT_STRUCTURE.md). Use `--verify`,
`--replay` and `--compare` on an individual child. For the entire study, move
the parent folder intact. `--verify-study` reconstructs every trial, checks
shared settings, recomputes the statistics and checks the file fingerprints
on CPU without rerunning inference. A child fingerprint covers canonical
relative filenames and the SHA-256 of the required file bytes, including
checkpoints. An equivalent run serialized again may have different bytes.
Use `--compare` to compare the contents of two saved runs.

Only load trusted PyTorch artifacts. Local consistency checks cannot establish
who created a study. The standalone HTML contains metric traces, seeds,
summaries and fingerprints. Paired HTML also includes differences in typed
settings and counts omitted differences under `config.extra`. Both reports
exclude free-form configuration, local source paths
and checkpoints. Review the data before sharing. The CLI JSON can include
paths and user-supplied settings. The report needs an existing writable
directory outside the study and an unused `.html` name. A filesystem that
supports hard links lets the writer install the completed file exclusively.

Successful commands emit one JSON object to stdout. Read failures and
incompatible studies exit with code 1. Invalid CLI combinations exit with code
2. Save the diagnostic from stderr. Avoid editing the manifest to silence a
failure. Recover the original evidence or run a fresh study.

## Test the browser report

The browser suites use the repository's pinned `playwright-core` dev
dependency. Install it and a matching Chromium once:

```sh
npm ci
npx playwright-core install chromium
```

`make browser-test` generates fresh study and paired reports in a temporary
directory, runs both suites, and removes the reports. Point `SHELL_BROWSER` at
the installed Chromium; CI runs the same target.

```sh
SHELL_BROWSER="$(node -e "console.log(require('playwright-core').chromium.executablePath())")" \
  make browser-test CLI="$cli"
```

To run a suite against the reports created above:

```sh
STUDY_HTML="$lab/mean.html" node --test tests/study_browser.cjs
STUDY_HTML="$lab/pair.html" node --test tests/paired_browser.cjs
```

These tests open local files with networking disabled and check plotted series,
step values, keyboard navigation, seed visibility, narrow layout and CSV rows.
