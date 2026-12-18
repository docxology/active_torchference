"""Compare three EFE weight settings in matched-seed navigation episodes."""

from pathlib import Path

SEED = 42
COMPARISON_OUTPUT = "epistemic_pragmatic_comparison"
COMPARISON_PLOT = "comparison_summary.png"
# Keep the total weight fixed so a change in ratio does not rescale the whole objective.
SWEEP_SETTINGS = ((1.9, 0.1), (1.0, 1.0), (0.1, 1.9))


def balance_run_name(epistemic_weight: float, pragmatic_weight: float) -> str:
    return f"balance_e{epistemic_weight}_p{pragmatic_weight}"


def run_experiment_with_weights(
    epistemic_weight: float,
    pragmatic_weight: float,
    base_output_dir: Path,
):
    """Run one navigation episode, holding setup and seed fixed across settings."""
    import torch

    from active_torchference import (
        ActiveInferenceAgent,
        Config,
        ContinuousEnvironment,
        OutputManager,
    )
    from active_torchference.orchestrators import ExperimentRunner, Logger

    output_mgr = OutputManager.new_run(
        balance_run_name(epistemic_weight, pragmatic_weight), output_root=base_output_dir
    )
    config = Config(
        num_belief_iterations=3,
        num_policy_iterations=3,
        num_rollouts=6,
        epistemic_weight=epistemic_weight,
        pragmatic_weight=pragmatic_weight,
        seed=SEED,
    )
    agent = ActiveInferenceAgent(config)
    # With no observation noise, the plotted positions and logged distances use the same state.
    goal = torch.full((config.obs_dim,), 2.0, dtype=config.dtype, device=config.device)
    environment = ContinuousEnvironment(config, goal_position=goal, noise_std=0.0)
    logger = Logger(output_manager=output_mgr)
    runner = ExperimentRunner(agent, environment, logger)
    results = runner.run(
        num_episodes=1, max_steps_per_episode=24, deterministic=True, verbose=False
    )
    return {
        "config": config,
        "results": results,
        "history": agent.get_history(),
        "logger": logger,
        "output_mgr": output_mgr,
    }


def main():
    import matplotlib.pyplot as plt
    import torch

    from active_torchference.output_manager import reserve_run_directory

    base_output = reserve_run_directory(COMPARISON_OUTPUT)
    fig, ((trajectory_ax, vfe_ax), (distance_ax, efe_ax)) = plt.subplots(
        2, 2, figsize=(12, 8), layout="constrained"
    )
    for index, (epistemic, pragmatic) in enumerate(SWEEP_SETTINGS):
        label = f"Epistemic {epistemic:g}, pragmatic {pragmatic:g}"
        experiment = run_experiment_with_weights(epistemic, pragmatic, base_output)
        episode = experiment["results"]["episodes"][0]
        metrics = experiment["logger"].metrics
        print(
            f"{label}: {episode['steps']} steps, final distance {metrics['distance_to_goal'][-1]:.4f}, "
            f"mean VFE {episode['avg_vfe']:.4f}"
        )

        initial = experiment["history"]["observations"][0]
        positions = torch.stack([initial, *episode["observations"]])
        color = f"C{index}"
        trajectory_ax.plot(*positions.T, color=color, label=label)
        trajectory_ax.scatter(*positions[-1], marker="s", color=color, zorder=3)
        if index == 0:
            trajectory_ax.scatter(*initial, marker="o", color="black", label="Start", zorder=4)
            goal = episode["preferred_observations"][0]
            trajectory_ax.scatter(*goal, marker="*", color="red", s=120, label="Goal", zorder=4)

        steps = metrics["timesteps"]
        vfe_ax.plot(steps, metrics["vfe"], color=color)
        distance_ax.plot(steps, metrics["distance_to_goal"], color=color)
        efe_ax.plot(steps, metrics["efe"], color=color)

    trajectory_ax.set(title="Position trajectory (square: final position)", xlabel="X", ylabel="Y")
    trajectory_ax.set_aspect("equal", adjustable="datalim")
    trajectory_ax.legend(fontsize="small")
    vfe_ax.set(title="Pre-action variational free energy", xlabel="Decision step", ylabel="VFE")
    distance_ax.set(title="Post-action distance to goal", xlabel="Decision step", ylabel="Distance")
    efe_ax.set(
        title="Weighted expected free energy", xlabel="Decision step", ylabel="Mean candidate EFE"
    )
    for ax in fig.axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Navigation weight sweep: one episode per setting, matched seed {SEED}")

    comparison_path = base_output / COMPARISON_PLOT
    fig.savefig(comparison_path, dpi=150)
    plt.close(fig)
    print(f"Comparison saved to {comparison_path}")
    print(
        "These are descriptive traces for one seed. Weighted EFE uses a different objective "
        "in each setting and is not a cross-setting performance score."
    )


if __name__ == "__main__":
    main()
