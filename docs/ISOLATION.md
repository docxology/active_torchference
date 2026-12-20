# Match environmental draws across trials

With the default shared random stream, a larger model or an extra action
sample can change the environment's next draw. Use `--isolate-environment`
on CPU to give every episode its own environment generator. An early stop
in one trial then leaves the next episode's reset aligned across trials.

## Compare two policies

From the checkout after [CPU setup](QUICKSTART.md#install), run the same
seeds with mean and sampled actions. The [paired comparison](STUDIES.md)
matches by seed even though the second command reverses the order.

```sh
lab=$(mktemp -d "${TMPDIR:-/tmp}/torchference-pair.XXXXXX")
cli=.venv/bin/active-torchference
"$cli" --isolate-environment --environment oscillator --seeds 7 19 \
  --episodes 2 --steps 3 --deterministic --output-root "$lab" --name mean
"$cli" --isolate-environment --environment oscillator --seeds 19 7 \
  --episodes 2 --steps 3 --output-root "$lab" --name sampled
"$cli" --compare-studies "$lab/mean" "$lab/sampled" --html "$lab/pair.html"
"$cli" --replay "$lab/mean/seed-7" --output-root "$lab" --name replay
"$cli" --compare "$lab/mean/seed-7" "$lab/replay"
```

Open `pair.html` to inspect the differences. The final command checks
the replay for exact agreement. Only inspect trusted PyTorch artifacts.

A single isolated run accepts `--seed` or generates and records a seed
when none is supplied. Use unsigned 32-bit integers, from 0 through
4294967295. In Python, pass `isolate_environment=True` to `run_study`
or `episode_seed=7` to any built-in environment constructor. Each
`reset()` advances the episode index. Construct a fresh environment
to restart at index zero.

## What the checks establish

The `cpu-episode-v1` scheme creates a private CPU `torch.Generator`.
For trial seed `s` and zero-based episode index `i`, its seed is
`(s ^ (0x9E3779B9 * (i + 1))) & 0xFFFFFFFF`. Continuous navigation draws
its initial position. Grid navigation draws its two starting coordinates.
The oscillator begins at zero. Continuous and oscillator observations use
the episode stream for additive noise, including at reset. Normal samples
are drawn in float64 and cast to the configured dtype before scaling.

Isolated trials record `environment_rng` and `environment_seed` in
`metadata/run.json`. The latter must equal the trial seed. Replay inherits
these settings and reads only the saved configuration and run metadata.
Verification also reconstructs each `initial_observation` and checks
post-action observations and goal distances using the saved actions.
The reconstructed observations must agree exactly. Floating-point distance
norms allow a relative difference of four machine epsilons of the stored
dtype. Study verification separately checks the file digests.
Legacy runs omit both fields and retain shared randomness. Paired
comparisons reject a mix of modes.

Matching the environmental draws leaves agent initialization and policy
sampling free to differ. Even with the same noise, different actions
can change states, observations and episode lengths. The 32-bit rule
does not guarantee statistical independence across all seed and episode
combinations. Keep the same software versions, CPU setup and dtype when
checking exact replay. PyTorch generator behavior and floating-point
rounding can differ across builds and precision settings.
