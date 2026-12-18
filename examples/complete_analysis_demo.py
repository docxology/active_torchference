#!/usr/bin/env python3
"""Run a short navigation episode and save belief and policy diagnostics."""

from statistics import mean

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
    output = OutputManager.new_run("complete_analysis")
    agent = ActiveInferenceAgent(config)
    logger = Logger(output_manager=output)
    runner = ExperimentRunner(agent, ContinuousEnvironment(config), logger)
    result = runner.run(num_episodes=1, max_steps_per_episode=16, deterministic=True, verbose=False)
    history = agent.get_history()
    print(f"Recorded {result['episodes'][0]['steps']} navigation steps.")

    beliefs = torch.stack(history["beliefs"])
    belief_stds = torch.stack(history["belief_stds"])
    for dim, (means, stds) in enumerate(zip(beliefs.T, belief_stds.T, strict=True)):
        print(
            f"Belief {dim}: mean range [{means.min():.4f}, {means.max():.4f}], "
            f"average posterior std {stds.mean():.4f}"
        )
    if len(beliefs) > 1:
        changes = beliefs.diff(dim=0).abs().sum(dim=1)
        print(
            f"L1 change between consecutive belief means: "
            f"average {changes.mean():.4f}, maximum {changes.max():.4f}"
        )

    scores = torch.stack(history["efe_per_policy"])
    print(
        f"Mean within-step EFE std across {scores.shape[1]} candidate policies: "
        f"{scores.std(dim=1, unbiased=False).mean():.4f}"
    )
    for component in ("epistemic", "pragmatic"):
        average = mean(
            terms[component].mean().item() for step in history["efe_components"] for terms in step
        )
        print(f"Mean recorded {component} component (steps, horizons, candidates): {average:.4f}")

    viz = Visualizer(output_manager=output)
    plt.close(viz.plot_beliefs(history))
    # The offline report also saves the diagnostic figures it embeds as PNGs.
    viz.generate_html_report(history, title="Complete Analysis Report")

    if writers.is_available("pillow"):
        animator = Animator(output_manager=output)
        if animator.animate_beliefs(history, fps=6) is None:
            raise RuntimeError("Could not save the belief animation")
    else:
        print("Belief GIF not generated: Matplotlib's Pillow writer is unavailable.")

    print(f"Experiment outputs: {output.experiment_dir}")


if __name__ == "__main__":
    main()
