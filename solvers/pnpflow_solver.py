from __future__ import annotations

import torch

from algos.pnpflow import conjugate_gradient
from solvers.base_flow_solver import BaseFlowStepSolver, FlowStepResult


class PnPFlowSolver(BaseFlowStepSolver):
    """Single forward flow step with a proximal data-fidelity update (DiffPIR -> PnP-Flow).

    1. z = x1_hat = x_t + (1 - t) v_theta(x_t, t)
    2. x1_prox = argmin_x ||y - A x||^2 + rho_t ||x - z||^2   (solved with CG, same as DiffPIR)
       rho_t = lambda * sigma_n^2 / sigma_t^2,  sigma_t = (1 - t) / t  (noise-to-signal ratio of x_t)
    3. x_{t+dt} = (1 - (t+dt)) x0_mix + (t+dt) x1_prox,
       x0_mix = sqrt(1 - zeta) * x0_hat + sqrt(zeta) * eps,   x0_hat = x_t - t v_theta(x_t, t)
    """

    name = "PnPFlow"

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        steps: int = 1000,
        cg_iters: int = 5,
        img_size: int = 32,
        channels: int = 3,
        lambda_: float = 1.0,
        noise_level_img: float = 0.0,
        clip_denoised: bool = False,
        zeta: float = 1.0,
    ) -> None:
        super().__init__(
            model=model,
            device=device,
            steps=steps,
            img_size=img_size,
            channels=channels,
            clip_denoised=clip_denoised,
        )
        self.cg_iters = int(cg_iters)
        self.lambda_ = float(lambda_)
        self.noise_level_img = float(noise_level_img)
        self.zeta = float(zeta)

    def _rho(self, t: float) -> float:
        sigma_t = (1.0 - t) / max(t, 1e-8)
        sigma = max(1e-3, self.noise_level_img)
        return self.lambda_ * (sigma**2) / max(sigma_t**2, 1e-8)

    def step(
        self,
        x_t: torch.Tensor,
        timestep: int,
        y: torch.Tensor,
        H,
    ) -> FlowStepResult:
        t = self._time(timestep)
        t_next = self._next_time(timestep)

        with torch.no_grad():
            velocity = self._velocity(x_t, t)
            z = self._predict_x1(x_t, t, velocity).detach()

            rho_t = self._rho(t)
            b = H.transpose_pass(y) + rho_t * z

            def A_fn(v: torch.Tensor) -> torch.Tensor:
                return H.transpose_pass(H.forward_pass(v)) + rho_t * v

            x1 = conjugate_gradient(A_fn, b, x0=z, n_iter=self.cg_iters).detach()

            if t_next >= 1.0:
                x_next = x1
            else:
                x0_t = self._predict_x0(x_t, t, velocity)
                x0_mix = max(0.0, 1.0 - self.zeta) ** 0.5 * x0_t + max(0.0, self.zeta) ** 0.5 * torch.randn_like(x_t)
                x_next = self._interpolate(x1, x0_mix, t_next)

        return FlowStepResult(
            x_next=x_next.detach(),
            x1_estimate=self._clamp_estimate(x1.detach()),
            info={"rho_t": float(rho_t)},
            velocity=velocity.detach(),
        )
