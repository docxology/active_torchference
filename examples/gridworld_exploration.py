"""Measure grid coverage during fixed-model active-inference rollouts."""

import matplotlib.pyplot as plt

from active_torchference import ActiveInferenceAgent, Config, GridWorld, OutputManager
from active_torchference.orchestrators import ExperimentRunner, Logger, Visualizer


def main():
    """Run and save the grid world exploration demonstration."""
    output_mgr = OutputManager.new_run("gridworld_exploration")
    config = Config(
        hidden_dim=8,
        obs_dim=2,
        action_dim=2,
        learning_rate_beliefs=0.15,
        learning_rate_policy=0.1,
        num_policy_iterations=8,
        horizon=4,
        epistemic_weight=1.5,
        pragmatic_weight=1.0,
        seed=42,
    )

    agent = ActiveInferenceAgent(config)
    environment = GridWorld(config, grid_size=5, goal_position=(4, 4))
    logger = Logger(output_manager=output_mgr)
    runner = ExperimentRunner(agent, environment, logger, config)
    explored_positions = set()

    def track_exploration(_step, _agent_info, env_info):
        explored_positions.add(env_info["position"])
        logger.log_custom("unique_positions", len(explored_positions))

    runner.add_step_callback(track_exploration)
    print("Running grid world rollouts with a fixed model...")
    runner.run(num_episodes=3, max_steps_per_episode=40)

    final_history = agent.get_history()
    goal_observation = environment.get_preferred_observation()
    print("\nPlots show the final episode; trajectories use normalized pre-action observations.")
    visualizer = Visualizer(output_manager=output_mgr)
    plt.close(visualizer.plot_free_energy(final_history, title="Final Episode: Free Energy"))
    plt.close(visualizer.plot_beliefs(final_history, title="Final Episode: Beliefs"))
    plt.close(
        visualizer.plot_trajectory_2d(
            final_history,
            goal=goal_observation,
            title="Final Episode: Normalized Grid Observations",
        )
    )
    plt.close(visualizer.plot_comprehensive_summary(final_history, goal=goal_observation))

    total_positions = environment.grid_size**2
    print(
        f"\nAcross all logged episodes, actions ended in {len(explored_positions)} distinct "
        f"grid cells out of {total_positions} ({len(explored_positions) / total_positions:.1%})."
    )
    print(f"Outputs: {output_mgr.experiment_dir}")


if __name__ == "__main__":
    main()
