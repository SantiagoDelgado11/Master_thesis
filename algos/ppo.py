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
        noise_steps: int = 1000,
        channels: int = 3,
        hidden_dim: int = 256,
        flower_eta: float = 1.0,
        flowdps_zeta: float = 0.0125,
        cg_iters: int = 5,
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
            pnpflow_cg_iters=cg_iters,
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

    @staticmethod
    def _consistency_mse(x_estimate: torch.Tensor, y: torch.Tensor, operator) -> float:
        residual = operator.forward_pass(x_estimate) - y
        return float(torch.mean(residual.square()).item())

    def sample(self, y: torch.Tensor, operator) -> tuple[torch.Tensor, dict]:
        y = y.to(self.device)
        x_t = torch.randn(
            (1, self.solver_library.flower_solver.channels, self.solver_library.flower_solver.img_size, self.solver_library.flower_solver.img_size),
            device=self.device,
        )
        x_estimate = torch.clamp(operator.transpose_pass(y).detach().to(self.device), -1.0, 1.0)
        previous_estimate = None
        velocity = None
        previous_action = 0
        previous_consistency = self._consistency_mse(x_estimate, y, operator)

        actions: list[int] = []
        solvers: list[str] = []

        for iteration, timestep in enumerate(range(self.noise_steps)):
            state = self.state_builder.build(
                y=y,
                H=operator,
                velocity=velocity,
                x_estimate=x_estimate,
                previous_estimate=previous_estimate,
                iteration=iteration,
                max_iterations=self.noise_steps,
                flow_time=flow_time(timestep, self.noise_steps),
                previous_action=previous_action,
                action_count=self.solver_library.action_dim,
                previous_consistency=previous_consistency,
            )

            with torch.no_grad():
                policy_step = self.agent.select_action(state.unsqueeze(0), deterministic=True)

            result = self.solver_library.apply_solver_step(
                action=policy_step.action,
                x_t=x_t,
                timestep=timestep,
                y=y,
                Phi=operator,
            )

            previous_estimate = x_estimate
            x_t = result.x_next.detach()
            x_estimate = torch.clamp(result.x1_estimate.detach(), -1.0, 1.0)
            velocity = result.velocity
            previous_action = policy_step.action
            previous_consistency = self._consistency_mse(x_estimate, y, operator)

            solver_name = self.solver_library.get_solver(policy_step.action).name
            actions.append(policy_step.action)
            solvers.append(solver_name)

        counts = Counter(solvers)
        return x_estimate, {"actions": actions, "solvers": solvers, "counts": dict(counts)}
