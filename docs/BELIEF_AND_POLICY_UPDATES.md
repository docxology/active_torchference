# Belief and policy updates

## Belief update

`perceive()` uses gradients of variational free energy (VFE) to update the
belief mean and log standard deviation. It evaluates the observation model
$g$ at the belief mean $\mu$, rather than averaging the likelihood over the
belief. The observation term is the negative Gaussian log likelihood up to
an additive constant: $\tfrac12\,\text{precision\_obs}\,\|o-g(\mu)\|^2$.

The complexity term is the KL divergence from the diagonal Gaussian belief to
its diagonal Gaussian prior, multiplied once by `precision_prior`. The
prior mean and `prior_std` define that prior; `precision_prior` does not
change `prior_std` or specify a second inverse variance. The reported
`vfe_likelihood` and weighted `vfe_complexity` sum to `vfe`.

## Policy update

`plan()` draws candidate actions from a diagonal Gaussian and repeats each
action at every step of its rollout. In $d$ latent dimensions, all candidates
start from the same $2d$ equally weighted cubature points
$\mu \pm \sqrt{d}\,\sigma_i e_i$, with one pair along each coordinate axis
$e_i$ and $\sigma_i$ the current belief standard deviation in that
coordinate. The transition model propagates each point at every horizon
step; the observation model maps the resulting states to predictions.

At each candidate and timestep, let $m$ and $v$ be the prediction mean and
the elementwise population variance across points (divide by $2d$).
The `epistemic` diagnostic is the diagonal Gaussian information proxy
$I=\tfrac12\sum_j\log(1+\text{precision\_obs}\,v_j)$, where
`precision_obs` is the observation noise precision. The `pragmatic`
diagnostic is the goal log likelihood evaluated at $m$, up to an additive
constant: $L=-\tfrac12\,\text{precision\_obs}\,\|o_{\mathrm{goal}}-m\|^2$.
It is not the average goal loss over the points.

The timestep cost is `-(epistemic_weight * I + pragmatic_weight * L)`.
For positive weights, larger $I$ or a mean closer to the goal lowers the cost.
The `[horizon, num_rollouts]` costs are summed over the horizon to give
`[num_rollouts]` scores, then averaged over candidates for the gradient
update. `best_policy_idx` reports the minimum-scoring sampled candidate;
it does not choose the returned action.

Planning keeps predictive moments, scores, and EFE diagnostics in working
precision through both reductions: at least `float32` for `float16` and
`bfloat16`, retaining higher precision when used by predictions or the goal.
Predicted observation snapshots, actions, and stored policy parameters retain
their original dtypes.

Each policy update checks that the proposed mean, log standard deviation, and
temperature-scaled standard deviation are finite before changing either
parameter. The scale is checked in sampling precision and may underflow to
zero. A non-finite update raises `FloatingPointError` and leaves both previous
parameters intact, including when the final action would be deterministic.

This proxy uses only diagonal predictive moments and does not measure exact
information gain. Direct calls to `ExpectedFreeEnergy.compute()` instead
accept an explicit `state_entropy` cost, as described in the
[method reference](METHOD_REFERENCE.md#continuous-objectives).

## Sampling and repeatability

The cubature points are deterministic given the belief and do not consume
random numbers. The candidate draws remain random. For a controlled CPU
comparison, start with `Config(seed=42, device="cpu")`, match model
initialization and starting beliefs and policy, and use matched PyTorch RNG
state immediately before planning when comparing the same candidate draws.
If only the weights differ, compare the first iteration: later candidates
can differ after the policy updates, even with matched random noise.

`act(deterministic=True)` returns the updated policy mean without a final
draw; it does not remove randomness from planning. For both candidate and
final stochastic actions, `temperature` multiplies the Gaussian variance
(standard deviation is scaled by $\sqrt{T}$). It does not directly scale the
deterministic mean or serve as a softmax temperature over EFE scores.
See the [CPU quick start](QUICKSTART.md) and
[numerical validation guide](OUTPUT_STRUCTURE.md).
