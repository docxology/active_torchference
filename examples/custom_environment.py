"""Compare fixed-model rollouts against a moving goal in OscillatorEnvironment."""

import matplotlib.pyplot as plt
import torch

from active_torchference import ActiveInferenceAgent, Config, OscillatorEnvironment, OutputManager
from active_torchference.orchestrators import ExperimentRunner, Logger, Visualizer


def main():
    """Run the oscillator and compare observations with recorded preferences."""
    output_mgr = OutputManager.new_run("oscillator_tracking")
    config = Config(
        hidden_dim=12,
        obs_dim=2,
        action_dim=2,
        learning_rate_beliefs=0.2,
        learning_rate_policy=0.1,
        num_policy_iterations=5,
        horizon=5,
        epistemic_weight=0.3,
        pragmatic_weight=1.0,
        seed=42,
    )

    agent = ActiveInferenceAgent(config)
    environment = OscillatorEnvironment(config, frequency=0.05, amplitude=2.0)
    logger = Logger(output_manager=output_mgr)
    runner = ExperimentRunner(agent, environment, logger, config)

    def track_error(_step, _agent_info, env_info):
        logger.log_custom("tracking_error", env_info["distance_to_goal"])

    runner.add_step_callback(track_error)
    print("Running moving-goal rollouts with a fixed model...")
    # At 0.05 radians per step, 128 steps cover a full target cycle.
    episodes = runner.run(num_episodes=3, max_steps_per_episode=128)["episodes"]
    final_index = len(episodes) - 1
    final_episode = episodes[final_index]
    final_history = agent.get_history()
    episode_label = f"Episode {final_index} (final)"
    print(
        f"\nAll episodes are logged. Plots show {episode_label}, using zero-based episode numbers."
    )

    visualizer = Visualizer(output_manager=output_mgr)
    plt.close(visualizer.plot_free_energy(final_history, title=f"{episode_label}: Free Energy"))
    plt.close(visualizer.plot_beliefs(final_history, title=f"{episode_label}: Beliefs"))
    plt.close(visualizer.plot_comprehensive_summary(final_history))

    # The runner stores observations after each step, but preferences were
    # recorded before it. The agent history contains the observations used for planning.
    observations = torch.stack(final_history["observations"])
    preferences = torch.stack(final_episode["preferred_observations"])
    steps = final_episode["steps"]
    pre_action_times = range(steps)

    fig, axes = plt.subplot_mosaic(
        [["path", "x"], ["path", "y"]], figsize=(12, 6), layout="constrained"
    )
    path = axes["path"]
    path.plot(observations[:, 0], observations[:, 1], "C0-", label="Noisy observation")
    path.plot(preferences[:, 0], preferences[:, 1], "C1--", label="Preferred observation")
    path.set(xlabel="X position", ylabel="Y position", title="Paths in observation space")
    path.set_aspect("equal", adjustable="datalim")
    path.legend()
    for dimension, coordinate in enumerate(("x", "y")):
        ax = axes[coordinate]
        ax.plot(pre_action_times, observations[:, dimension], "C0-")
        ax.plot(pre_action_times, preferences[:, dimension], "C1--")
        ax.set_ylabel(f"{coordinate.upper()} position")
    axes["y"].set_xlabel("Environment timestep before action")
    fig.suptitle(f"{episode_label}: Observation and moving target before each action")
    fig.savefig(output_mgr.get_path("visualizations", "trajectory.png"), dpi=150)
    plt.close(fig)

    pre_action_error = torch.linalg.vector_norm(observations - preferences, dim=1)
    post_action_error = logger.metrics["custom"]["tracking_error"][-steps:]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(
        pre_action_times, pre_action_error, label="Pre-action: noisy observation vs. current target"
    )
    ax.plot(
        range(1, steps + 1),
        post_action_error,
        label="Post-action: environment state vs. advanced target",
    )
    ax.set(
        xlabel="Environment timestep within episode",
        ylabel="Euclidean distance to target",
        title=f"{episode_label}: Distance to moving target",
    )
    ax.legend()
    fig.savefig(output_mgr.get_path("visualizations", "tracking_error.png"), dpi=150)
    plt.close(fig)

    print(f"\nOutputs: {output_mgr.experiment_dir}")


if __name__ == "__main__":
    main()
