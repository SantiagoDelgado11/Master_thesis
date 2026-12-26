from __future__ import annotations

from dataclasses import dataclass, field

import torch

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv


@dataclass
class Trajectory:
    """One full episode. ``masks[i]`` is the action mask of ``states[i]``."""

    states: list[torch.Tensor] = field(default_factory=list)
    masks: list[torch.Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


def rollout_episode(env: FlowSolverEnv, agent: PPOAgent, sample: EpisodeSample) -> tuple[Trajectory, dict]:
    """Collect one episode with the stochastic policy. Returns the trajectory and the last step info.

    The agent must live on the environment's device: states and masks are used as returned.
    """
    trajectory = Trajectory()
    state, mask = env.reset(sample)
    done = False
    info: dict = {}

    with torch.no_grad():
        while not done:
            policy_step = agent.select_action(state.unsqueeze(0), mask.unsqueeze(0))
            next_state, next_mask, reward, done, info = env.step(policy_step.action)

            trajectory.states.append(state)
            trajectory.masks.append(mask)
            trajectory.actions.append(policy_step.action)
            trajectory.log_probs.append(policy_step.log_prob.squeeze())
            trajectory.values.append(policy_step.value.squeeze())
            trajectory.rewards.append(reward)

            state, mask = next_state, next_mask

    return trajectory, info
