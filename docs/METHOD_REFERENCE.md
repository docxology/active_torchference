# Method reference

See the maintained [API reference](API.md) for current interfaces and the
[historical method listing](archive/METHOD_REFERENCE.md) for the earlier guide.
The archived [ActiveInferenceAgent section](archive/METHOD_REFERENCE.md#activeinferenceagent)
records the agent methods at that revision.

## Continuous objectives

- `VariationalFreeEnergy.compute()` takes the model prediction at the belief
  mean. It returns the negative Gaussian observation log likelihood up to
  a constant plus `precision_prior` times the diagonal Gaussian KL.
  `prior_std` determines the prior's spread; the weight does not change it.
- `PolicyEvaluator.evaluate_policy()` uses shared deterministic cubature
  points to score each sampled action repeated over the horizon. It rewards
  a diagonal Gaussian information proxy based on predictive variance and
  scores goal fit at the predictive mean. It returns horizon sums with
  shape `[num_rollouts]` and step costs with shape `[horizon, num_rollouts]`,
  plus diagnostics. `plan()` uses the mean of the horizon sums to update
  the policy, not the minimum.
- `ExpectedFreeEnergy.compute()` is a direct calculator, not a rollout.
  Without `state_entropy`, it reports `epistemic` as the diagonal
  information proxy `0.5 * sum(log1p(precision_obs * predicted_obs_std**2))`.
  With `state_entropy`, it instead reports `-state_entropy` and does not
  use `predicted_obs_std`; a positive epistemic weight then makes entropy
  a cost. The `pragmatic` term is the Gaussian goal log likelihood at
  `predicted_obs`.

For the formulas, sampling semantics, and a controlled seeded comparison,
see [belief and policy updates](BELIEF_AND_POLICY_UPDATES.md). The
[validation guide](OUTPUT_STRUCTURE.md) links the CPU validators; the
[manuscript evidence](manuscript/03_evidence.md) distinguishes their plots
from the archived episode.
