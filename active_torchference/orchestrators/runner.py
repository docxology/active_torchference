"""Experiment runner for Active Inference."""

from collections import deque
from copy import deepcopy
from numbers import Integral
from types import FunctionType, ModuleType
from typing import Any, Callable, Dict, Optional

import torch
from tqdm import tqdm

from active_torchference.config import Config
from active_torchference.agent import ActiveInferenceAgent
from active_torchference.environment import Environment
from active_torchference.orchestrators.logger import Logger


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _callback_snapshot(payload: Any) -> Any:
    # deepcopy cannot clone tensors attached to an autograd graph.
    memo: Dict[int, Any] = {}
    seen = set()
    pending = [payload]
    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        if isinstance(value, torch.Tensor):
            memo[identity] = value.detach().clone()
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif not isinstance(value, (type, FunctionType, ModuleType)):
            if isinstance(value, deque):
                pending.extend(value)
                if type(value) is deque:
                    continue
            # Read default instance state, including slots, without invoking custom hooks.
            state = object.__getstate__(value)
            if isinstance(state, tuple):
                attributes, slots = state
                if attributes is not None:
                    pending.append(attributes)
                pending.extend(slots.values())
            elif state is not None:
                pending.append(state)

    return deepcopy(payload, memo)


class ExperimentRunner:
    """
    Orchestrates Active Inference experiments.

    Manages agent-environment interaction loop with logging and callbacks.
    """

    def __init__(
        self,
        agent: ActiveInferenceAgent,
        environment: Environment,
        logger: Optional[Logger] = None,
        config: Optional[Config] = None,
    ):
        """
        Initialize experiment runner.

        Args:
            agent: Active Inference agent.
            environment: Environment for agent interaction.
            logger: Logger for experiment data (created if None).
            config: Configuration object.
        """
        self.agent = agent
        self.environment = environment
        self.config = config or agent.config
        self.logger = logger or Logger()

        # Callbacks
        self.step_callbacks = []
        self.episode_callbacks = []

    def add_step_callback(self, callback: Callable):
        """
        Add callback function called after each step.

        Args:
            callback: Function with signature (step, agent_info, env_info).
                Each callback receives its own snapshot of the step data.
        """
        self.step_callbacks.append(callback)

    def add_episode_callback(self, callback: Callable):
        """
        Add callback function called after each episode.

        Args:
            callback: Function with signature (episode, episode_data), where
                each callback receives its own snapshot of the episode data.
        """
        self.episode_callbacks.append(callback)

    def run_episode(
        self, max_steps: int = 100, deterministic: bool = False, render: bool = False
    ) -> Dict[str, Any]:
        """
        Run a single episode and collect step metrics in memory.

        Args:
            max_steps: Maximum steps per episode.
            deterministic: Use deterministic action selection.
            render: Render environment.

        Returns:
            Episode summary data.
        """
        _validate_positive_integer(max_steps, "max_steps")
        self.logger._start_episode()
        observation = self.environment.reset()
        self.agent.reset()

        episode_data = {
            "steps": 0,
            "total_vfe": 0.0,
            "total_efe": 0.0,
            "done": False,
            "observations": [],
            "actions": [],
            "beliefs": [],
            "preferred_observations": [],
        }

        for step in range(max_steps):
            preferred_obs = self.environment.get_preferred_observation()
            episode_data["preferred_observations"].append(
                preferred_obs.detach().to("cpu", copy=True)
            )
            action, agent_info = self.agent.step(
                observation, preferred_obs, deterministic=deterministic
            )
            episode_data["actions"].append(action.detach().to("cpu", copy=True))
            episode_data["beliefs"].append(agent_info["belief_mean"].detach().to("cpu", copy=True))

            observation, env_info = self.environment.step(action)
            episode_data["observations"].append(observation.detach().to("cpu", copy=True))
            done = env_info.get("done", False)
            if not isinstance(done, bool):
                done = bool(done)
                env_info = {**env_info, "done": done}

            episode_data["total_vfe"] += agent_info["vfe"].item()
            episode_data["total_efe"] += agent_info["efe"].item()
            episode_data["steps"] = step + 1
            episode_data["done"] = done

            self.logger.log_step(step, agent_info, env_info)

            for callback in self.step_callbacks:
                callback(step, *_callback_snapshot((agent_info, env_info)))

            if render:
                self.environment.render()

            if done:
                break

        # Average metrics
        episode_data["avg_vfe"] = episode_data["total_vfe"] / episode_data["steps"]
        episode_data["avg_efe"] = episode_data["total_efe"] / episode_data["steps"]

        return episode_data

    def run(
        self,
        num_episodes: int = 10,
        max_steps_per_episode: int = 100,
        deterministic: bool = False,
        render: bool = False,
        save_every: int = 10,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run multiple episodes with fresh metrics and persist their artifacts.

        Args:
            num_episodes: Number of episodes to run.
            max_steps_per_episode: Maximum steps per episode.
            deterministic: Use deterministic action selection.
            render: Render environment.
            save_every: Save checkpoint every N episodes.
            verbose: Show progress bar.

        Returns:
            Experiment results summary.
        """
        _validate_positive_integer(num_episodes, "num_episodes")
        _validate_positive_integer(max_steps_per_episode, "max_steps_per_episode")
        _validate_positive_integer(save_every, "save_every")

        results = {"episodes": [], "config": self.config.to_dict()}
        with self.logger._run_scope():
            self.logger.save_config(results["config"])

            episode_iterator = range(num_episodes)
            if verbose:
                episode_iterator = tqdm(episode_iterator, desc="Episodes")

            for episode in episode_iterator:
                episode_data = self.run_episode(
                    max_steps=max_steps_per_episode, deterministic=deterministic, render=render
                )
                results["episodes"].append(episode_data)
                self.logger.log_episode(episode, episode_data)

                for callback in self.episode_callbacks:
                    callback(episode, _callback_snapshot(episode_data))

                if (episode + 1) % save_every == 0:
                    self.logger.save_agent_state(
                        self.agent, checkpoint_name=f"episode_{episode + 1}"
                    )

                if verbose:
                    episode_iterator.set_postfix(
                        {
                            "steps": episode_data["steps"],
                            "vfe": f"{episode_data['avg_vfe']:.3f}",
                            "efe": f"{episode_data['avg_efe']:.3f}",
                        }
                    )

            self.logger.save_agent_state(self.agent, checkpoint_name="final")
            self.logger.save_metrics()

        # Print summary
        if verbose:
            self.logger.print_summary()

        return results

    def evaluate(
        self, num_episodes: int = 10, max_steps_per_episode: int = 100, verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate agent with deterministic policy.

        Args:
            num_episodes: Number of evaluation episodes.
            max_steps_per_episode: Maximum steps per episode.
            verbose: Show progress.

        Returns:
            Evaluation results.
        """
        _validate_positive_integer(num_episodes, "num_episodes")
        return self.run(
            num_episodes=num_episodes,
            max_steps_per_episode=max_steps_per_episode,
            deterministic=True,
            render=False,
            save_every=int(num_episodes) + 1,  # Don't save during eval
            verbose=verbose,
        )
