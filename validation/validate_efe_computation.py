"""Seeded CPU diagnostics for continuous expected free energy (EFE)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from active_torchference import ActiveInferenceAgent, Config


def _planning_case(*, epistemic_weight=1.0, pragmatic_weight=1.0, iterations=1, horizon=4):
    config = Config(
        device="cpu",
        seed=42,
        hidden_dim=4,
        obs_dim=2,
        action_dim=2,
        num_rollouts=10,
        horizon=horizon,
        num_policy_iterations=iterations,
        precision_obs=1.7,
        epistemic_weight=epistemic_weight,
        pragmatic_weight=pragmatic_weight,
    )
    agent = ActiveInferenceAgent(config)
    with torch.no_grad():
        agent.beliefs.mean.copy_(torch.tensor([0.2, -0.5, 0.7, 0.1]))
        agent.beliefs.log_std.copy_(torch.tensor([0.3, 0.7, 1.1, 1.6]).log())
    return agent, torch.tensor([1.0, -1.0])


def _plan(agent, preferred_obs):
    # Reset candidate noise separately from the seed for model initialization.
    torch.manual_seed(43)
    return agent.plan(preferred_obs)


def _assert_finite_shape(values, shape):
    if values.shape != shape or not torch.isfinite(values).all():
        raise AssertionError(f"Expected finite EFE diagnostics of shape {shape}, got {values}")


def _assert_recomposition(planning, config):
    components = planning["efe_components"]
    if len(components) != config.horizon:
        raise AssertionError("Expected EFE components at every horizon step")
    recomposed = []
    for timestep in components:
        epistemic = timestep["epistemic"]
        pragmatic = timestep["pragmatic"]
        _assert_finite_shape(epistemic, (config.num_rollouts,))
        _assert_finite_shape(pragmatic, (config.num_rollouts,))
        efe = -(config.epistemic_weight * epistemic + config.pragmatic_weight * pragmatic)
        torch.testing.assert_close(timestep["efe"], efe)
        recomposed.append(efe)
    per_timestep = torch.stack(recomposed)
    torch.testing.assert_close(planning["efe_per_policy_per_timestep"], per_timestep)
    torch.testing.assert_close(planning["efe_per_policy"], per_timestep.sum(dim=0))


@torch.no_grad()
def _reference_components(agent, action_samples, preferred_obs):
    """Compute each candidate's cubature moments without using the planner."""
    mean = agent.beliefs.mean
    offsets = torch.diag(agent.beliefs.std * mean.numel() ** 0.5)
    points = torch.cat((mean + offsets, mean - offsets), dim=0)
    precision = agent.config.precision_obs
    epistemic, pragmatic, final_means = [], [], []
    for action in action_samples:
        states = points
        information, log_preference = [], []
        for _ in range(agent.config.horizon):
            states = agent.transition_model(states, action.expand(states.size(0), -1))
            predicted = agent.generative_model(states)
            predicted_mean = predicted.mean(dim=0)
            variance = (predicted - predicted_mean).square().mean(dim=0)
            information.append(0.5 * torch.log1p(precision * variance).sum())
            log_preference.append(
                -0.5 * precision * (preferred_obs - predicted_mean).square().sum()
            )
        epistemic.append(torch.stack(information))
        pragmatic.append(torch.stack(log_preference))
        final_means.append(predicted_mean)
    return torch.stack(epistemic, dim=1), torch.stack(pragmatic, dim=1), torch.stack(final_means)


def validate_efe_per_policy():
    agent, preferred_obs = _planning_case()
    planning = _plan(agent, preferred_obs)
    values = planning["efe_per_policy"]
    _assert_finite_shape(values, (agent.config.num_rollouts,))
    torch.testing.assert_close(planning["efe"], values.mean())
    print(f"1. Finite EFE reported for {values.numel()} candidates")
    return values


def validate_efe_per_timestep():
    agent, preferred_obs = _planning_case()
    planning = _plan(agent, preferred_obs)
    values = planning["efe_per_policy_per_timestep"]
    _assert_finite_shape(values, (agent.config.horizon, agent.config.num_rollouts))
    torch.testing.assert_close(values.sum(dim=0), planning["efe_per_policy"])
    print(f"2. EFE across {values.size(0)} horizon steps sums to each candidate total")
    return values


def validate_efe_components():
    agent, preferred_obs = _planning_case()
    planning = _plan(agent, preferred_obs)
    _assert_recomposition(planning, agent.config)
    components = planning["efe_components"]
    epistemic = torch.stack([step["epistemic"] for step in components])
    pragmatic = torch.stack([step["pragmatic"] for step in components])
    expected_epistemic, expected_pragmatic, final_means = _reference_components(
        agent, planning["action_samples"], preferred_obs
    )
    torch.testing.assert_close(epistemic, expected_epistemic, rtol=1e-5, atol=1e-9)
    torch.testing.assert_close(pragmatic, expected_pragmatic)
    torch.testing.assert_close(planning["predicted_obs"], final_means)
    if torch.allclose(epistemic[0], epistemic[0, 0]):
        raise AssertionError("First-step information proxy did not vary across candidates")
    print("3. Information proxy varies by candidate; both terms match the cubature reference")
    return components


def validate_policy_differentiation():
    agent, preferred_obs = _planning_case()
    values = _plan(agent, preferred_obs)["efe_per_policy"]
    spread = (values.max() - values.min()).item()
    if not torch.isfinite(values).all() or spread <= 1e-5:
        raise AssertionError(f"Expected distinct finite candidate EFE values, got {values}")
    print(f"4. Candidate EFE range: {spread:.6f}")
    return values


def validate_policy_minimum():
    agent, preferred_obs = _planning_case()
    planning = _plan(agent, preferred_obs)
    values = planning["efe_per_policy"]
    minimum, index = values.min(dim=0)
    if planning["best_policy_idx"] != index.item():
        raise AssertionError("Reported minimum EFE index differs from the candidate argmin")
    torch.testing.assert_close(planning["min_efe"], minimum)
    torch.testing.assert_close(planning["max_efe"], values.max())
    print(f"5. Candidate #{index.item()} has minimum EFE (diagnostic only, not action selection)")
    return index.item(), minimum


def validate_efe_weights():
    cases = (
        ("Baseline", {}),
        ("Higher epistemic weight", {"epistemic_weight": 2.0}),
        ("Higher pragmatic weight", {"pragmatic_weight": 2.0}),
    )
    results = {}
    for label, weights in cases:
        # Each case starts from the same model parameters, beliefs, and policy.
        # A single iteration compares candidate scores before the policy can diverge.
        agent, preferred_obs = _planning_case(**weights)
        planning = _plan(agent, preferred_obs)
        _assert_recomposition(planning, agent.config)
        values = planning["efe_per_policy"]
        if not weights:
            baseline = planning
        else:
            torch.testing.assert_close(
                planning["action_samples"], baseline["action_samples"], rtol=0, atol=0
            )
            for actual, original in zip(planning["efe_components"], baseline["efe_components"]):
                for component in ("epistemic", "pragmatic"):
                    torch.testing.assert_close(actual[component], original[component])
            if torch.allclose(values, baseline["efe_per_policy"]):
                raise AssertionError(f"{label} did not change the candidate EFE values")
        results[label] = values.mean().item()
    print(f"6. Reweighted the same candidates (mean EFE): {results}")
    return results


def generate_validation_plots(output_dir="validation/outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agent, preferred_obs = _planning_case(iterations=10, horizon=5)
    planning = _plan(agent, preferred_obs)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    per_policy = planning["efe_per_policy"].numpy()
    min_idx = planning["best_policy_idx"]
    colors = ["green" if i == min_idx else "blue" for i in range(len(per_policy))]
    axes[0, 0].bar(range(len(per_policy)), per_policy, color=colors, alpha=0.7)
    axes[0, 0].set(xlabel="Candidate index", ylabel="EFE", title=f"Candidate EFE (min: #{min_idx})")
    axes[0, 0].grid(True, alpha=0.3, axis="y")

    heatmap = axes[0, 1].imshow(planning["efe_per_policy_per_timestep"].numpy(), aspect="auto")
    axes[0, 1].set(xlabel="Candidate index", ylabel="Horizon step", title="EFE by Horizon Step")
    fig.colorbar(heatmap, ax=axes[0, 1])

    axes[1, 0].plot(planning["efe_history"], "b-o")
    axes[1, 0].set(xlabel="Planning iteration", ylabel="Mean EFE", title="Mean EFE by Iteration")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].hist(per_policy, bins=15, alpha=0.7, color="blue", edgecolor="black")
    axes[1, 1].axvline(
        per_policy[min_idx], color="green", linestyle="--", label="Candidate minimum"
    )
    axes[1, 1].set(xlabel="EFE", ylabel="Count", title="Candidate EFE Distribution")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis="y")

    path = output_dir / "efe_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    print("Seeded CPU EFE diagnostics")
    try:
        validate_efe_per_policy()
        validate_efe_per_timestep()
        validate_efe_components()
        validate_policy_differentiation()
        validate_policy_minimum()
        validate_efe_weights()
    except AssertionError as error:
        print(f"EFE validation failed: {error}", file=sys.stderr)
        return False
    generate_validation_plots()
    print("All EFE diagnostics passed on the seeded cases.")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
