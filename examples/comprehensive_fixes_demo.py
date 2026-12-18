#!/usr/bin/env python3
"""Save a short navigation run with static plots and animated diagnostics."""

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import writers

from active_torchference import ActiveInferenceAgent, Config
from active_torchference.environment import ContinuousEnvironment
from active_torchference.orchestrators import (
    Animator,
    ExperimentRunner,
    Logger,
    OutputManager,
    Visualizer,
)


def main():
    config = Config(num_belief_iterations=3, num_policy_iterations=3, num_rollouts=6, seed=42)
    output = OutputManager.new_run("comprehensive_fixes")
    agent = ActiveInferenceAgent(config)
    logger = Logger(output_manager=output)
    runner = ExperimentRunner(agent, ContinuousEnvironment(config), logger)
    result = runner.run(num_episodes=1, max_steps_per_episode=12, deterministic=True, verbose=False)
    episode = result["episodes"][0]
    history = agent.get_history()
    # ContinuousEnvironment has a stationary preference. Use the one recorded by the runner.
    goal = episode["preferred_observations"][0]

    horizon, candidates = history["efe_per_policy_per_timestep"][0].shape
    mean_belief_std = torch.stack(history["belief_stds"]).mean().item()
    print(
        f"Recorded {episode['steps']} steps, with {candidates} candidate policies "
        f"and {horizon} lookahead steps per decision."
    )
    print(
        f"Mean posterior standard deviation across steps and belief dimensions: {mean_belief_std:.4f}"
    )

    viz = Visualizer(output_manager=output)
    for plot, kwargs in (
        (viz.plot_trajectory_2d, {"goal": goal}),
        (viz.plot_free_energy, {}),
        (viz.plot_beliefs, {}),
        (viz.plot_actions, {}),
        (viz.plot_comprehensive_summary, {"goal": goal}),
        (viz.plot_efe_per_action, {}),
        (viz.plot_epistemic_pragmatic_balance, {}),
        (viz.plot_belief_with_uncertainty, {}),
    ):
        fig = plot(history, **kwargs)
        if fig is None:
            raise RuntimeError(f"Could not generate {plot.__name__}")
        plt.close(fig)

    if writers.is_available("pillow"):
        animator = Animator(output_manager=output)
        for animate, kwargs in (
            (animator.animate_trajectory_2d, {"goal": goal}),
            (animator.animate_beliefs, {}),
            (animator.animate_comprehensive, {"goal": goal}),
        ):
            if animate(history, fps=6, **kwargs) is None:
                raise RuntimeError(f"Could not save {animate.__name__}")
    else:
        print("GIFs not generated: Matplotlib's Pillow writer is unavailable.")

    print(f"Experiment outputs: {output.experiment_dir}")


if __name__ == "__main__":
    main()
