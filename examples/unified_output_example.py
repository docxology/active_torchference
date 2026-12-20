"""
Demonstrates unified output directory structure.

Configs, logs, checkpoints, visualizations, animations, and data are organized
into subdirectories of a single top-level output folder.
"""

import matplotlib.pyplot as plt
import torch
from active_torchference import Config, ActiveInferenceAgent, OutputManager
from active_torchference.environment import ContinuousEnvironment
from active_torchference.orchestrators import ExperimentRunner, Visualizer, Animator, Logger


def main():
    """Run experiment with unified output structure."""

    print("\n" + "=" * 70)
    print("Active Inference with Unified Output Directory Structure")
    print("=" * 70 + "\n")

    # Step 1: Reserve a fresh directory for this run
    output_mgr = OutputManager.new_run("unified_demo")

    # Print directory structure
    output_mgr.print_structure()

    # Step 2: Configure experiment
    config = Config(
        hidden_dim=8,
        obs_dim=2,
        action_dim=2,
        learning_rate_beliefs=0.1,
        learning_rate_policy=0.05,
        epistemic_weight=1.0,
        pragmatic_weight=1.0,
        seed=42,
    )

    # Step 3: Initialize agent and environment
    agent = ActiveInferenceAgent(config)
    goal_position = torch.tensor([2.0, 2.0])
    environment = ContinuousEnvironment(config, goal_position=goal_position)

    # Step 4: Create orchestrators with unified output manager
    logger = Logger(output_manager=output_mgr)
    visualizer = Visualizer(output_manager=output_mgr)
    animator = Animator(output_manager=output_mgr)

    print("✓ Output directories created:")
    print(f"  • Config:          {output_mgr.config_dir}")
    print(f"  • Logs:            {output_mgr.logs_dir}")
    print(f"  • Checkpoints:     {output_mgr.checkpoints_dir}")
    print(f"  • Visualizations:  {output_mgr.visualizations_dir}")
    print(f"  • Animations:      {output_mgr.animations_dir}")
    print(f"  • Data:            {output_mgr.data_dir}")
    print(f"  • Metadata:        {output_mgr.metadata_dir}\n")

    # Step 5: Run experiment
    runner = ExperimentRunner(agent, environment, logger, config)

    print("Running experiment...")
    runner.run(num_episodes=3, max_steps_per_episode=50, deterministic=False, verbose=True)

    # Step 6: Get agent history
    history = agent.get_history()

    # Step 7: Create visualizations (saved to visualizations/)
    print("\nGenerating visualizations...")
    plt.close(visualizer.plot_free_energy(history))
    if (figure := visualizer.plot_beliefs(history)) is not None:
        plt.close(figure)
    if (figure := visualizer.plot_trajectory_2d(history, goal=goal_position)) is not None:
        plt.close(figure)
    if (figure := visualizer.plot_actions(history)) is not None:
        plt.close(figure)
    plt.close(visualizer.plot_comprehensive_summary(history, goal=goal_position))

    # Step 8: Create animations (saved to animations/)
    print("\nGenerating animations...")
    trajectory_written = (
        animator.animate_trajectory_2d(history, goal=goal_position, fps=10) is not None
    )
    animator.animate_beliefs(history, fps=10)
    animator.animate_comprehensive(history, goal=goal_position, fps=5)

    # Step 9: Show files written for this run.
    print("\n" + "=" * 70)
    print("Files in This Run's Output Directory")
    print("=" * 70)

    # List contents of each directory
    for category, directory in [
        ("Config", output_mgr.config_dir),
        ("Logs", output_mgr.logs_dir),
        ("Checkpoints", output_mgr.checkpoints_dir),
        ("Visualizations", output_mgr.visualizations_dir),
        ("Animations", output_mgr.animations_dir),
        ("Data", output_mgr.data_dir),
        ("Metadata", output_mgr.metadata_dir),
    ]:
        files = [path for path in directory.iterdir() if path.is_file()]
        print(f"\n{category} ({len(files)} files):")
        for f in sorted(files)[:5]:  # Show first 5 files
            print(f"  • {f.name}")
        if len(files) > 5:
            print(f"  • ... and {len(files) - 5} more")

    print(f"\nExperiment directory: {output_mgr.experiment_dir}\n")

    # Show summary
    summary = output_mgr.get_experiment_summary()
    print("Experiment Summary:")
    for key, value in summary.items():
        if key != "subdirectories":
            print(f"  {key}: {value}")

    # Demonstrate accessing specific output files
    print("\n" + "=" * 70)
    print("Accessing Specific Output Files")
    print("=" * 70)

    for label, category, filename in [
        ("Config file", "config", "config.json"),
        ("Metrics file", "logs", "metrics.json"),
        ("Checkpoint", "checkpoints", "final_checkpoint.pt"),
        ("Visualization", "visualizations", "summary.png"),
        ("Animation", "animations", "trajectory_animation.gif"),
    ]:
        path = output_mgr.get_path(category, filename)
        if category == "animations" and not trajectory_written:
            status = "(not written this run)"
        else:
            status = "" if path.is_file() else "(not found)"
        print(f"{label}: {path} {status}".rstrip())
    print(f"Experiment output directory: {output_mgr.experiment_dir}\n")


if __name__ == "__main__":
    main()
