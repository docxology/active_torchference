"""Seeded CPU diagnostics for continuous variational free energy (VFE)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal, kl_divergence

from active_torchference import ActiveInferenceAgent, Config


def _make_agent(*, hidden_dim=4, **settings):
    config = Config(device="cpu", seed=42, hidden_dim=hidden_dim, obs_dim=2, **settings)
    return ActiveInferenceAgent(config)


def _observations(count, obs_dim):
    return torch.randn(count, obs_dim, generator=torch.Generator().manual_seed(43))


def validate_vfe_per_timestep():
    agent = _make_agent()
    vfe_values = []
    for observation in _observations(20, agent.config.obs_dim):
        info = agent.perceive(observation)
        value = info["vfe"]
        if value.ndim != 0 or not torch.isfinite(value):
            raise AssertionError(f"Expected a finite scalar VFE for {observation}, got {value}")
        score = value.item()
        torch.testing.assert_close(score, info["vfe_history"][-1])
        vfe_values.append(score)
    print(f"1. Finite scalar VFE reported on {len(vfe_values)} successive observations")
    return vfe_values


def validate_vfe_per_latent_dimension():
    agent = _make_agent(hidden_dim=8, num_belief_iterations=10)
    observation = torch.tensor([1.0, 2.0])
    initial_mean = agent.beliefs.mean.detach().clone()
    for _ in range(5):
        info = agent.perceive(observation)
    changes = (info["belief_mean"] - initial_mean).abs()
    if not torch.all(torch.isfinite(changes) & (changes > 1e-6)):
        raise AssertionError(
            f"Expected finite, nonzero mean updates in all dimensions, got {changes}"
        )
    print(f"2. All {changes.numel()} latent means changed on the fixed observation")
    return changes


def validate_vfe_iteration_convergence():
    agent = _make_agent(num_belief_iterations=10, learning_rate_beliefs=0.2)
    info = agent.perceive(torch.tensor([1.5, 2.5]))
    history = torch.tensor(info["vfe_history"])
    if history.shape != (agent.config.num_belief_iterations,) or not torch.isfinite(history).all():
        raise AssertionError(f"Expected one finite VFE per belief iteration, got {history}")
    torch.testing.assert_close(history[0].item(), info["vfe_initial"])
    torch.testing.assert_close(history[-1].item(), info["vfe_final"])
    torch.testing.assert_close(history[-1], info["vfe"])
    reduction = (history[0] - history[-1]).item()
    if not torch.isfinite(history.diff()).all() or reduction <= 1e-6:
        raise AssertionError(f"Expected finite changes and a net VFE decrease, got {history}")
    print(
        f"3. Fixed-observation VFE changed finitely over {len(history)} iterations (net drop {reduction:.6f})"
    )
    return info["vfe_history"]


def validate_vfe_components():
    observation = torch.tensor([0.4, -1.2])
    belief_mean = torch.tensor([0.2, -0.4, 0.8, 0.1])
    belief_std = torch.tensor([0.6, 1.1, 0.8, 1.5])
    prior_mean = torch.tensor([-0.3, 0.2, 0.5, 0.0])
    prior_std = torch.tensor([1.2, 0.7, 1.3, 0.9])
    kl = kl_divergence(Normal(belief_mean, belief_std), Normal(prior_mean, prior_std)).sum()

    for weight in (1.0, 2.5):
        agent = _make_agent(precision_obs=1.7, precision_prior=weight)
        agent.beliefs.set_prior(prior_mean, prior_std)
        with torch.no_grad():
            agent.beliefs.mean.copy_(belief_mean)
            agent.beliefs.log_std.copy_(belief_std.log())
            prediction = agent.generative_model(belief_mean)
            likelihood = (
                0.5 * agent.config.precision_obs * (observation - prediction).square().sum()
            )
        # One iteration returns the objective at the controlled beliefs before the update.
        info = agent.perceive(observation, num_iterations=1)
        torch.testing.assert_close(info["vfe_likelihood"], likelihood)
        torch.testing.assert_close(info["vfe_complexity"], weight * kl)
        torch.testing.assert_close(info["vfe"], info["vfe_likelihood"] + info["vfe_complexity"])

    print("4. VFE sums correctly and precision_prior weights the same Gaussian KL")
    return info["vfe"].item(), info["vfe_likelihood"].item(), info["vfe_complexity"].item()


def validate_vfe_response_to_observations():
    agent = _make_agent()
    observations = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [-1.0, 3.0]])
    values = []
    for observation in observations:
        agent.reset()
        values.append(agent.perceive(observation)["vfe"])
    vfe = torch.stack(values)
    if not torch.isfinite(vfe).all() or torch.allclose(vfe, vfe[0]):
        raise AssertionError(
            f"Expected different finite VFE values with matched initial beliefs, got {vfe}"
        )
    print(f"5. Different observations produced different VFE values: {vfe.tolist()}")
    return vfe.tolist()


def generate_validation_plots(output_dir="validation/outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = _make_agent(hidden_dim=8, num_belief_iterations=10)
    per_step, histories, means = [], [], []
    for observation in _observations(50, agent.config.obs_dim):
        info = agent.perceive(observation)
        per_step.append(info["vfe"].item())
        histories.append(info["vfe_history"])
        means.append(info["belief_mean"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(per_step)
    axes[0, 0].set(xlabel="Timestep", ylabel="VFE", title="VFE by Timestep")
    axes[0, 0].grid(True, alpha=0.3)

    for step in (0, 10, 25, 49):
        axes[0, 1].plot(histories[step], label=f"Step {step}")
    axes[0, 1].set(xlabel="Belief update iteration", ylabel="VFE", title="Within-Step VFE")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    belief_means = torch.stack(means)
    for dim in range(4):
        axes[1, 0].plot(belief_means[:, dim].numpy(), label=f"Dim {dim}")
    axes[1, 0].set(xlabel="Timestep", ylabel="Belief mean", title="Latent State Evolution")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    drops = [history[0] - history[-1] for history in histories]
    axes[1, 1].bar(range(len(drops)), drops, alpha=0.7)
    axes[1, 1].set(
        xlabel="Timestep", ylabel="First − last recorded VFE", title="Within-Step VFE Change"
    )
    axes[1, 1].grid(True, alpha=0.3, axis="y")

    path = output_dir / "vfe_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    print("Seeded CPU VFE diagnostics")
    try:
        validate_vfe_per_timestep()
        validate_vfe_per_latent_dimension()
        validate_vfe_iteration_convergence()
        validate_vfe_components()
        validate_vfe_response_to_observations()
    except AssertionError as error:
        print(f"VFE validation failed: {error}", file=sys.stderr)
        return False
    generate_validation_plots()
    print("All VFE diagnostics passed on the seeded cases.")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
