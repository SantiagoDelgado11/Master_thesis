from __future__ import annotations

import math

import torch
from torchmetrics.functional.image import structural_similarity_index_measure


def _to_unit_interval(x: torch.Tensor) -> torch.Tensor:
    """Images live in [-1, 1] everywhere in this project."""
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def psnr_db(x_hat: torch.Tensor, x_true: torch.Tensor) -> float:
    mse = torch.mean((_to_unit_interval(x_hat) - _to_unit_interval(x_true)) ** 2).item()
    return float(10.0 * math.log10(1.0 / (mse + 1e-10)))


def ssim_value(x_hat: torch.Tensor, x_true: torch.Tensor) -> float:
    """Standard windowed SSIM (11x11 Gaussian window)."""
    return float(
        structural_similarity_index_measure(_to_unit_interval(x_hat), _to_unit_interval(x_true), data_range=1.0)
    )


def batch_metrics(x_hat: torch.Tensor, x_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PSNR (dB) and SSIM of every image of a batch, with the definitions of ``psnr_db`` and ``ssim_value``."""
    a, b = _to_unit_interval(x_hat), _to_unit_interval(x_true)
    mse = (a - b).square().flatten(1).mean(dim=1)
    psnr = 10.0 * torch.log10(1.0 / (mse + 1e-10))
    ssim = structural_similarity_index_measure(a, b, data_range=1.0, reduction="none")
    return psnr.cpu(), ssim.reshape(-1).cpu()


def quality_potential(
    x_hat: torch.Tensor,
    x_true: torch.Tensor,
    psnr_weight: float = 1.0,
    ssim_weight: float = 0.0,
    psnr_scale_db: float = 10.0,
) -> tuple[float, float, float]:
    """Phi(x_hat) = w_p * PSNR / psnr_scale_db + w_s * SSIM  (linear in dB: no saturation)."""
    psnr = psnr_db(x_hat, x_true)
    ssim = ssim_value(x_hat, x_true) if ssim_weight > 0.0 else 0.0
    total = max(psnr_weight + ssim_weight, 1e-8)
    return (psnr_weight * psnr / psnr_scale_db + ssim_weight * ssim) / total, psnr, ssim
