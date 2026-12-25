from __future__ import annotations

from typing import Callable

import torch
from tqdm import tqdm


class PnPFlow:
    """Plug-and-play flow-matching sampler (DiffPIR ported to flow matching).

    At each forward step t -> t + dt:
        z        = x_t + (1 - t) v_theta(x_t, t)                       (x1_hat)
        x1_prox  = argmin_x ||y - A x||^2 + rho_t ||x - z||^2
                 = z + A^T (y - A z) / (1 + rho_t)                     (closed form: A A^T = I)
        x_{t+dt} = (1 - (t+dt)) x0_mix + (t+dt) x1_prox               (re-interpolation)

    rho_t = lambda * sigma_n^2 / sigma_t^2 with sigma_t = (1 - t) / t. ``noise_level_img`` is the
    standard deviation sigma_n of the measurement noise already present in ``y`` (this sampler
    does not add noise). With sigma_n = 0 the prox is the exact projection onto {A x = y}.
    """

    def __init__(
        self,
        *,
        noise_steps: int = 100,
        img_size: int = 32,
        channels: int = 1,
        lambda_: float = 1.0,
        noise_level_img: float | None = None,
        clip_denoised: bool = False,
        device: str | torch.device = "cuda",
        zeta: float = 0.3,
    ) -> None:
        self.device = torch.device(device)
        self.noise_steps = int(noise_steps)
        self.dt = 1.0 / self.noise_steps
        self.zeta = float(zeta)

        self.noise_level_img = 0.0 if noise_level_img is None else float(noise_level_img)
        self.lambda_ = float(lambda_)

        self.clip_denoised = clip_denoised
        self.img_size = img_size
        self.channels = channels

    # ----------------------- helpers -----------------------
    def process_x1(self, x):
        if self.clip_denoised:
            x = x.clamp(-1, 1)
        return x

    def rho(self, t_value: float) -> float:
        if self.noise_level_img <= 0.0:
            return 0.0
        sigma_t = (1.0 - t_value) / max(t_value, 1e-8)
        return self.lambda_ * (self.noise_level_img**2) / max(sigma_t**2, 1e-8)

    def sample(
        self,
        model: torch.nn.Module,
        y: torch.Tensor,
        forward_pass: Callable[[torch.Tensor], torch.Tensor],
        transpose_pass: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        x = torch.randn(transpose_pass(y).shape, device=self.device)

        model.eval()

        pbar = tqdm(range(self.noise_steps))
        for i in pbar:
            t_value = i * self.dt
            t_next = (i + 1) * self.dt
            vec_t = torch.full((x.shape[0],), t_value, device=x.device)

            # ---- prior ----
            with torch.no_grad():
                velocity = model(x, vec_t)
            z = self.process_x1(x + (1.0 - t_value) * velocity).detach()

            # ---- data fidelity ----
            rho_t = self.rho(t_value)
            x1 = z + transpose_pass(y - forward_pass(z)) / (1.0 + rho_t)

            if i == self.noise_steps - 1:
                x = x1
            else:
                x0_t = x - t_value * velocity
                x0_mix = (
                    max(0.0, 1.0 - self.zeta) ** 0.5 * x0_t
                    + max(0.0, self.zeta) ** 0.5 * torch.randn_like(x)
                )
                x = (1.0 - t_next) * x0_mix + t_next * x1

            norm = torch.linalg.norm(y - forward_pass(x1))
            pbar.set_description(
                f"Sampling - Step {i} - t: {t_value:.4f} - rho: {rho_t:.2e} - Distance: {norm.item():.4f}"
            )

        return x
