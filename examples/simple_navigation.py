"""Demonstrate active-inference rollouts toward a fixed goal in continuous 2D space.

The agent updates beliefs and its action distribution, not its fixed model
weights. The resulting trajectories illustrate behavior, not learned navigation.
"""

import matplotlib.pyplot as plt
import torch

from active_torchference import ActiveInferenceAgent, Config, ContinuousEnvironment, OutputManager
from active_torchference.orchestrators import Animator, ExperimentRunner, Logger, Visualizer


def main():
    """Run and save the continuous navigation demonstration."""
    output_mgr = OutputManager.new_run("simple_navigation")
    config = Config(
        hidden_dim=8,
        obs_dim=2,
        action_dim=2,
        learning_rate_beliefs=0.1,
        learning_rate_policy=0.05,
        num_policy_iterations=10,
        horizon=3,
        epistemic_weight=0.5,
        pragmatic_weight=1.0,
        seed=42,
    )

    agent = ActiveInferenceAgent(config)
    goal_position = torch.tensor([2.0, 2.0], device=config.device, dtype=config.dtype)
    environment = ContinuousEnvironment(config, goal_position=goal_position)
    logger = Logger(output_manager=output_mgr)
    runner = ExperimentRunner(agent, environment, logger, config)

    print("Running continuous navigation rollouts with a fixed model...")
    runner.run(num_episodes=5, max_steps_per_episode=32)

    final_history = agent.get_history()
    print(
        "\nAll episodes are logged. Plots and GIFs show only the final episode, "
        "using the observations before each action."
    )

    visualizer = Visualizer(output_manager=output_mgr)
    plt.close(visualizer.plot_free_energy(final_history, title="Final Episode: Free Energy"))
    plt.close(visualizer.plot_beliefs(final_history, title="Final Episode: Beliefs"))
    plt.close(
        visualizer.plot_trajectory_2d(
            final_history, goal=goal_position, title="Final Episode: Pre-action Observed Trajectory"
        )
    )
    plt.close(visualizer.plot_actions(final_history, title="Final Episode: Actions"))
    plt.close(visualizer.plot_comprehensive_summary(final_history, goal=goal_position))

    animator = Animator(output_manager=output_mgr)
    animator.animate_trajectory_2d(final_history, goal=goal_position)
    animator.animate_beliefs(final_history)
    animator.animate_comprehensive(final_history, goal=goal_position)

    print(f"\nOutputs: {output_mgr.experiment_dir}")


if __name__ == "__main__":
    main()
