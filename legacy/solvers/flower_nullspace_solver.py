from __future__ import annotations

import torch

from legacy.solvers.base_flow_solver import BaseFlowStepSolver, FlowStepResult


class FlowerNullSpaceSolver(BaseFlowStepSolver):
    """Single forward flow step with null-space projection (DDNM -> Flow Matching / Flower).

    1. x1_hat = x_t + (1 - t) v_theta(x_t, t)
    2. x1_proj = A^+ y + (I - A^+ A) x1_hat
    3. x_{t+dt} = (1 - (t+dt)) x0_mix + (t+dt) x1_proj,
       x0_mix = eta * eps + sqrt(1 - eta^2) * x0_hat,   x0_hat = x_t - t v_theta(x_t, t)
    """

    name = "FlowerNullSpace"

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        steps: int = 1000,
        img_size: int = 32,
        channels: int = 3,
        eta: float = 1.0,
    ) -> None:
        super().__init__(
            model=model,
            device=device,
            steps=steps,
            img_size=img_size,
            channels=channels,
            clip_denoised=False,
        )
        self.eta = float(eta)

    def step(
        self,
        x_t: torch.Tensor,
        timestep: int,
        y: torch.Tensor,
        H,
        velocity: torch.Tensor | None = None,
    ) -> FlowStepResult:
        t = self._time(timestep)
        t_next = self._next_time(timestep)
        pseudo_inverse = getattr(H, "pseudo_inverse", H.transpose_pass)

        with torch.no_grad():
            if velocity is None:
                velocity = self._velocity(x_t, t)
            x1_t = self._predict_x1(x_t, t, velocity)
            A_pseudo_inverse_y = pseudo_inverse(y)
            x1_projected = x1_t - pseudo_inverse(H.forward_pass(x1_t)) + A_pseudo_inverse_y

            if t_next >= 1.0:
                x_next = x1_projected
            else:
                x0_t = self._predict_x0(x_t, t, velocity)
                c1 = self.eta
                c2 = max(0.0, 1.0 - self.eta**2) ** 0.5
                x0_mix = c1 * torch.randn_like(x_t) + c2 * x0_t
                x_next = self._interpolate(x1_projected, x0_mix, t_next)

        return FlowStepResult(
            x_next=x_next.detach(),
            x1_estimate=self._clamp_estimate(x1_projected.detach()),
            info={},
            velocity=velocity.detach(),
        )
