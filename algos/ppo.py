from __future__ import annotations

from collections import Counter

import torch

from agents.agent import PPOAgent
from environment.state_builder import StateBuilder
from solvers.base_flow_solver import LinearProblem, check_operator, randn_like
from solvers.solver_library import build_solver_library
from utils.flow_matching import flow_time
from utils.ppo_utils import load_agent_checkpoint


class PPO:
    """Inference-time PPO solver selector over forward flow-ODE steps (t = 0 -> 1)."""

    def __init__(
        self,
        model: torch.nn.Module,
        agent_weights: str,
        device: str | torch.device,
        solver_params: dict,
        noise_steps: int,
        hidden_dim: int = 256,
    ) -> None:
        self.device = torch.device(device)
        self.model = model
        self.solver_library = build_solver_library(model, noise_steps, solver_params)
        self.noise_steps = self.solver_library.steps
        self.state_builder = StateBuilder(action_count=self.solver_library.action_dim)
        self.agent = PPOAgent(
            state_dim=self.state_builder.state_dim,
            action_dim=self.solver_library.action_dim,
            hidden_dim=hidden_dim,
            flow_steps=self.solver_library.steps,
            time_feature=StateBuilder.TIME_FEATURE,
        ).to(self.device)
        # Fails if the agent was trained with other solvers or other solver parameters.
        load_agent_checkpoint(self.agent, agent_weights, self.device, self.solver_library)
        self.agent.eval()

    def sample(
        self,
        y: torch.Tensor,
        operator,
        sigma_n: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Same loop as FlowSolverEnv (same estimator, same state, same mask), without ground truth."""
        y = y.to(self.device)
        problem = LinearProblem(A=operator.forward_pass, At=operator.transpose_pass, y=y, sigma_n=sigma_n)
        back_projection = operator.transpose_pass(y)
        check_operator(operator.forward_pass, operator.transpose_pass, back_projection.shape, device=self.device)
        if generator is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            generator = torch.Generator(device=self.device).manual_seed(seed)
        x_t = randn_like(back_projection, generator)

        previous_x1_hat, residual_ratio, previous_action = None, None, None
        actions: list[int] = []

        with torch.no_grad():  # OT-ODE re-enables gradients inside its own step
            for timestep in range(self.noise_steps):
                t = flow_time(timestep, self.noise_steps)
                velocity = self.model(x_t, t)
                x1_hat = x_t + (1.0 - t) * velocity

                state, residual_ratio = self.state_builder.build(
                    y=y,
                    H=operator,
                    velocity=velocity,
                    x1_hat=x1_hat,
                    previous_x1_hat=previous_x1_hat,
                    previous_residual_ratio=residual_ratio,
                    flow_time=t,
                    previous_action=previous_action,
                )
                mask = self.solver_library.action_mask(t).to(self.device)
                action = self.agent.select_action(state.unsqueeze(0), mask.unsqueeze(0), deterministic=True).action

                x_t = self.solver_library.step(action, x_t, timestep, problem, v=velocity, generator=generator)
                previous_x1_hat, previous_action = x1_hat, action
                actions.append(action)

        solvers = [self.solver_library.get_solver(a).name for a in actions]
        return x_t, {"actions": actions, "solvers": solvers, "counts": dict(Counter(solvers))}
