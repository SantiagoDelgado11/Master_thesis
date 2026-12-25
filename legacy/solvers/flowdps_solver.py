from __future__ import annotations

import torch

from legacy.solvers.base_flow_solver import BaseFlowStepSolver, FlowStepResult


class FlowDPSSolver(BaseFlowStepSolver):
    """Single forward flow step with posterior-sampling guidance (DPS ported to flow matching).

    1. x1_hat = x_t + (1 - t) v_theta(x_t, t)
    2. x_{t+dt} = x_t + dt * v_theta(x_t, t) - (zeta * dt) * grad_{x_t} ||y - A(x1_hat)||_2^2

    The exact posterior velocity is v + ((1 - t) / t) grad log p_t(y | x_t); a constant rate zeta
    is the usual DPS heuristic and has to be tuned.
    """

    name = "FlowDPS"

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        steps: int = 1000,
        img_size: int = 32,
        channels: int = 3,
        clip_denoised: bool = False,
        zeta: float = 6.0,
        max_step: float = 0.45,
    ) -> None:
        super().__init__(
            model=model,
            device=device,
            steps=steps,
            img_size=img_size,
            channels=channels,
            clip_denoised=clip_denoised,
        )
        # zeta is a guidance *rate*: the per-step size is zeta * dt, so the total guidance
        # does not depend on the number of steps. max_step keeps 1 - 2 * step > 0 (no overshoot).
        self.zeta = float(zeta)
        self.step_size = min(self.zeta * self.dt, float(max_step))

    def _conditioning(
        self,
        x_t: torch.Tensor,
        x_ode: torch.Tensor,
        x_1_hat: torch.Tensor,
        measurement: torch.Tensor,
        forward_pass,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        difference = measurement - forward_pass(x_1_hat)
        loss = torch.sum(difference.square())
        loss_grad = torch.autograd.grad(outputs=loss, inputs=x_t, allow_unused=False)[0]
        return x_ode - self.step_size * loss_grad, torch.sqrt(loss.detach())

    def step(
        self,
        x_t: torch.Tensor,
        timestep: int,
        y: torch.Tensor,
        H,
        velocity: torch.Tensor | None = None,  # ignored: the guidance needs the autograd graph
    ) -> FlowStepResult:
        t = self._time(timestep)
        x_t = x_t.detach().clone().requires_grad_(True)

        velocity = self._velocity(x_t, t)
        x1_hat = self._predict_x1(x_t, t, velocity)
        x_ode = x_t + self.dt * velocity

        conditioned_sample, distance = self._conditioning(
            x_t=x_t,
            x_ode=x_ode,
            x_1_hat=x1_hat,
            measurement=y,
            forward_pass=H.forward_pass,
        )
        return FlowStepResult(
            x_next=conditioned_sample.detach(),
            x1_estimate=self._clamp_estimate(x1_hat.detach()),
            info={"measurement_distance": float(distance.item())},
            velocity=velocity.detach(),
        )
