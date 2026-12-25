from __future__ import annotations

import torch

from legacy.solvers.base_flow_solver import BaseFlowStepSolver, FlowStepResult


class PnPFlowSolver(BaseFlowStepSolver):
    """Single forward flow step with a proximal data-fidelity update (DiffPIR ported to flow matching).

    1. z = x1_hat = x_t + (1 - t) v_theta(x_t, t)
    2. x1_prox = argmin_x ||y - A x||^2 + rho_t ||x - z||^2 = z + A^T (y - A z) / (1 + rho_t)
       (closed form because A A^T = I)
       rho_t = lambda * sigma_n^2 / sigma_t^2,  sigma_t = (1 - t) / t  (noise-to-signal ratio of x_t)
       sigma_n = 0  =>  rho_t = 0: exact projection onto {A x = y}
    3. x_{t+dt} = (1 - (t+dt)) x0_mix + (t+dt) x1_prox,
       x0_mix = sqrt(1 - zeta) * x0_hat + sqrt(zeta) * eps,   x0_hat = x_t - t v_theta(x_t, t)
    """

    name = "PnPFlow"

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        steps: int = 1000,
        img_size: int = 32,
        channels: int = 3,
        lambda_: float = 1.0,
        noise_level_img: float = 0.0,
        clip_denoised: bool = False,
        zeta: float = 0.3,
    ) -> None:
        super().__init__(
            model=model,
            device=device,
            steps=steps,
            img_size=img_size,
            channels=channels,
            clip_denoised=clip_denoised,
        )
        self.lambda_ = float(lambda_)
        self.noise_level_img = float(noise_level_img)
        self.zeta = float(zeta)

    def _rho(self, t: float) -> float:
        # Noiseless measurements: the prox is the exact projection onto {A x = y} (rho = 0).
        if self.noise_level_img <= 0.0:
            return 0.0
        sigma_t = (1.0 - t) / max(t, 1e-8)
        return self.lambda_ * (self.noise_level_img**2) / max(sigma_t**2, 1e-8)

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

        with torch.no_grad():
            if velocity is None:
                velocity = self._velocity(x_t, t)
            z = self._predict_x1(x_t, t, velocity).detach()

            rho_t = self._rho(t)
            # A A^T = I  =>  (A^T A + rho I)^{-1}(A^T y + rho z) = z + A^T (y - A z) / (1 + rho)
            x1 = z + H.transpose_pass(y - H.forward_pass(z)) / (1.0 + rho_t)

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
