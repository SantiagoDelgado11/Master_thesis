from __future__ import annotations

from dataclasses import dataclass

import torch

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv


@dataclass
class Trajectory:
    """Storage for one rollout trajectory."""

    states: list[torch.Tensor]
    actions: list[int]
    log_probs: list[torch.Tensor]
    values: list[torch.Tensor]
    rewards: list[float]
    dones: list[bool]


def rollout_episode(
    env: FlowSolverEnv,
    agent: PPOAgent,
    sample: EpisodeSample,
    device: str | torch.device,
) -> tuple[Trajectory, dict]:
    """Collect one episode with the stochastic policy. Returns the trajectory and the last step info."""
    trajectory = Trajectory(states=[], actions=[], log_probs=[], values=[], rewards=[], dones=[])

    state = env.reset(sample).to(device)
    done = False
    info: dict = {}

    while not done:
        with torch.no_grad():
            policy_step = agent.select_action(state.unsqueeze(0))

        next_state, reward, done, info = env.step(policy_step.action)

        trajectory.states.append(state.detach())
        trajectory.actions.append(policy_step.action)
        trajectory.log_probs.append(policy_step.log_prob.squeeze())
        trajectory.values.append(policy_step.value.squeeze())
        trajectory.rewards.append(float(reward))
        trajectory.dones.append(bool(done))

        state = next_state.to(device)

    return trajectory, info
