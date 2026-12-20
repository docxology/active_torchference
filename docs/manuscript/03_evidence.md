## Numerical evidence

The CPU VFE validator checks finite per-step scores, changes in latent
means, sensitivity to the observation, and a net within-step drop for a
fixed synthetic observation. On controlled belief and prior parameters
it checks the mean-based observation term, the weighted KL against a
Gaussian KL reference, and the sum reported as VFE.

The CPU EFE validator checks candidate and timestep axes, distinct
candidate scores, the diagnostic minimum, and the sum over timesteps
and mean over candidates. A separate cubature calculation on the sampled
actions checks the information proxy, goal term, and final observation
means. The weight comparison holds initial models, beliefs, policy and
candidate draws fixed: it uses `Config(seed=42)` for initialization and
resets the PyTorch RNG to the same state before each single-iteration
plan. Thus it measures reweighting the same candidate components, not the
effect of changing the weights on long-run behavior. The plots illustrate
the two sets of diagnostics. A render-only preview uses archived plots,
while a fresh build regenerates both plots with the current CPU validators.

![VFE diagnostics. Panels show values by timestep, within-step iterations, latent state evolution, and within-step change.](../../output/figures/vfe_validation.png){#fig:vfe_validation}

![EFE diagnostics. Panels show per-policy cost, horizon costs, optimization history and the candidate cost distribution.](../../output/figures/efe_validation.png){#fig:efe_validation}

The stored file `output/simple_navigation/data/episode_0000.json` is a
historical navigation example [@torchference]. Its episode diagnostics
are shown below, with the means rounded to four decimal places. The
plots and the archived episode have separate provenance.

| Logged field | Archived value |
| --- | ---: |
| Steps | 100 |
| Mean VFE | 46.1019 |
| Mean EFE | 11.2762 |

The row values describe that recorded trajectory. In particular, an episode
termination flag alone does not establish why the run ended.
