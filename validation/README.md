# Free-energy diagnostics

Run the scripts from a scratch directory using the Python environment where
`active_torchference` is installed. The example installs from the checkout;
substitute a wheel path to validate that wheel, or skip the install step if the
package you want to validate is already installed.

```sh
checkout=/absolute/path/to/checkout
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/torchference-validation.XXXXXX") &&
    cd "$run_dir" &&
    python -m pip install "$checkout" &&
    MPLBACKEND=Agg python "$checkout/validation/validate_efe_computation.py" &&
    MPLBACKEND=Agg python "$checkout/validation/validate_vfe_computation.py"
```

A failed check exits nonzero. The scripts write `efe_validation.png` and
`vfe_validation.png` under `validation/outputs/` inside the scratch directory,
leaving the checkout's artifacts untouched.

These scripts check small, seeded CPU cases for continuous observations:

- EFE: candidate and horizon totals, cubature-based information and goal
  terms, candidate score differences, the reported minimum, and the effect of
  changing one weight at a time with the same models, beliefs, and candidate
  draws. The minimum describes the evaluated candidates, not the action taken.
- VFE: finite per-step scores and latent mean changes, a net decrease for
  one fixed observation, sensitivity to observation content, and the sum of
  the likelihood term and the Gaussian KL weighted by `precision_prior`.

The plots illustrate these runs; the checks do not establish convergence,
calibration, or policy quality in general.
