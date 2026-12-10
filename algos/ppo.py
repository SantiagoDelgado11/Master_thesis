from __future__ import annotations

from collections import Counter

import torch

from agents.agent import PPOAgent
from environment.state_builder import StateBuilder
from utils.flow_matching import flow_time
from utils.ppo_utils import build_solver_library, load_agent_checkpoint


class PPO:
    """Inference-time PPO solver selector over forward flow-ODE steps (t = 0 -> 1)."""

    def __init__(
        self,
        model: torch.nn.Module,
        agent_weights: str,
        device: str | torch.device,
        img_size: int = 32,
        noise_steps: int = 100,
        channels: int = 3,
        hidden_dim: int = 256,
        flower_eta: float = 1.0,
        flowdps_zeta: float = 6.0,
        pnpflow_lambda: float = 1.0,
        noise_level_img: float = 0.0,
        pnpflow_zeta: float = 0.3,
    ) -> None:
        self.device = torch.device(device)
        self.noise_steps = int(noise_steps)
        self.state_builder = StateBuilder()
        self.solver_library = build_solver_library(
            model=model,
            device=self.device,
            image_size=img_size,
            channels=channels,
            flow_steps=self.noise_steps,
            flower_eta=flower_eta,
            flowdps_zeta=flowdps_zeta,
            pnpflow_lambda=pnpflow_lambda,
            pnpflow_noise_level_img=noise_level_img,
            pnpflow_zeta=pnpflow_zeta,
        )
        self.agent = PPOAgent(
            state_dim=self.state_builder.state_dim,
            action_dim=self.solver_library.action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)
        load_agent_checkpoint(self.agent, agent_weights, self.device)
        self.agent.eval()

    def sample(self, y: torch.Tensor, operator) -> tuple[torch.Tensor, dict]:
        """Same loop as FlowSolverEnv (same estimator, same state), without ground truth."""
        y = y.to(self.device)
        solver = self.solver_library.flower_solver
        model = solver.model
        x_t = torch.randn((1, solver.channels, solver.img_size, solver.img_size), device=self.device)

        previous_x1_hat, residual_ratio, previous_action = None, None, None
        actions: list[int] = []

        for timestep in range(self.noise_steps):
            t = flow_time(timestep, self.noise_steps)
            with torch.no_grad():
                velocity = model(x_t, t)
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
            with torch.no_grad():
                action = self.agent.select_action(state.unsqueeze(0), deterministic=True).action

            result = self.solver_library.apply_solver_step(
                action=action, x_t=x_t, timestep=timestep, y=y, Phi=operator, velocity=velocity
            )
            x_t = result.x_next.detach()
            previous_x1_hat, previous_action = x1_hat, action
            actions.append(action)

        solvers = [self.solver_library.get_solver(a).name for a in actions]
        return x_t, {"actions": actions, "solvers": solvers, "counts": dict(Counter(solvers))}
