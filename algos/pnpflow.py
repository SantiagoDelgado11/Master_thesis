from __future__ import annotations

from typing import Callable

import torch
from tqdm import tqdm

# -----------------------------------------------------------------------------
#  Conjugate Gradient                                                          #
# -----------------------------------------------------------------------------


def conjugate_gradient(
    apply_A: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    x0: torch.Tensor | None = None,
    n_iter: int = 5,
    tol: float = 1e-7,
) -> torch.Tensor:
    """Early‑stopping batch CG that keeps autograd enabled for ``apply_A``."""

    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - apply_A(x)
    p = r.clone()
    rs_old = torch.sum(r * r, dim=list(range(1, r.ndim)), keepdim=True)

    for _ in range(n_iter):
        Ap = apply_A(p)
        alpha = rs_old / (torch.sum(p * Ap, dim=list(range(1, r.ndim)), keepdim=True) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r * r, dim=list(range(1, r.ndim)), keepdim=True)
        if torch.sqrt(rs_new.mean()) < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


# -----------------------------------------------------------------------------
#  PnP-Flow Sampler                                                            #
# -----------------------------------------------------------------------------
class PnPFlow:
    """Plug‑and‑Play flow-matching sampler (Flow Matching counterpart of DiffPIR).

    At each forward step t -> t + dt:
        z        = x_t + (1 - t) v_theta(x_t, t)                       (x1_hat)
        x1_prox  = argmin_x ||y - A x||^2 + rho_t ||x - z||^2          (CG, same prox as DiffPIR)
        x_{t+dt} = (1 - (t+dt)) x0_mix + (t+dt) x1_prox               (re-interpolation)
    """

    def __init__(
        self,
        *,
        noise_steps: int = 1000,
        cg_iters: int = 40,
        img_size: int = 32,
        channels: int = 1,
        lambda_: float = 1.0,
        noise_level_img: float = None,
        clip_denoised: bool = False,
        device: str | torch.device = "cuda",
        zeta: float = 1.0,
    ) -> None:
        self.device = torch.device(device)
        self.noise_steps = int(noise_steps)
        self.dt = 1.0 / self.noise_steps
        self.zeta = float(zeta)

        # ---- ρ_t schedule (σ_t = (1 - t) / t is the noise-to-signal ratio of x_t) ----
        self.noise_level_img = 0.0 if noise_level_img is None else float(noise_level_img)
        self.sigma = max(0.001, self.noise_level_img)
        self.lambda_ = float(lambda_)

        # ---- misc ----
        self.cg_iters = cg_iters
        self.clip_denoised = clip_denoised
        self.img_size = img_size
        self.channels = channels

    # ----------------------- helpers -----------------------
    def process_x1(self, x):
        if self.clip_denoised:
            x = x.clamp(-1, 1)
        return x

    def rho(self, t_value: float) -> float:
        sigma_t = (1.0 - t_value) / max(t_value, 1e-8)
        return self.lambda_ * (self.sigma**2) / max(sigma_t**2, 1e-8)

    def sample(
        self,
        model: torch.nn.Module,
        y: torch.Tensor,
        forward_pass: Callable[[torch.Tensor], torch.Tensor],
        transpose_pass: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:

        y = y + torch.randn_like(y) * self.noise_level_img * 2

        ############################

        x_shape = transpose_pass(y).shape
        x = torch.randn(x_shape, device=self.device)

        ############################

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
            b = transpose_pass(y) + rho_t * z

            def A_fn(v):
                return transpose_pass(forward_pass(v)) + rho_t * v

            x1 = conjugate_gradient(A_fn, b, x0=z, n_iter=self.cg_iters).detach()

            ################################
            if i == self.noise_steps - 1:
                x = x1
            else:
                x0_t = x - t_value * velocity
                x0_mix = (
                    max(0.0, 1.0 - self.zeta) ** 0.5 * x0_t
                    + max(0.0, self.zeta) ** 0.5 * torch.randn_like(x)
                )
                x = (1.0 - t_next) * x0_mix + t_next * x1
            ############ METRICS ############
            difference = y - forward_pass(x1)
            norm = torch.linalg.norm(difference)
            pbar.set_description(
                f"Sampling - Step {i} - t: {t_value:.4f} - rho: {rho_t:.2e} - Distance: {norm.item():.4f}"
            )
            ############ METRICS ############

        return x
