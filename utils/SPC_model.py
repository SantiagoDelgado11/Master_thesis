import math

import numpy as np
import torch
import torch.nn as nn

from utils.hadamard import hadamard_matrix, hadamard_row_order


def forward_spc(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    r"""

    Forward propagation through the Single Pixel Camera (SPC) model.

    For more information refer to: Optimized Sensing Matrix for Single Pixel Multi-Resolution Compressive Spectral Imaging 10.1109/TIP.2020.2971150

    Args:
        x (torch.Tensor): Input image tensor of size (B, L, M, N).
        H (torch.Tensor): Measurement matrix of size (S, M*N).

    Returns:
        torch.Tensor: Output measurement tensor of size (B, S, L).
    """
    B, L, M, N = x.shape
    # y[b, :, l] = H x[b, l]: one matrix product for the whole batch, without copying H per image.
    return torch.matmul(x.reshape(B, L, M * N), H.t()).transpose(1, 2)


def backward_spc(y: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    r"""

    Adjoint operation: back-projection of the measurements with H^T.

    For more information refer to: Optimized Sensing Matrix for Single Pixel Multi-Resolution Compressive Spectral Imaging  10.1109/TIP.2020.2971150

    Args:
        y (torch.Tensor): Measurement tensor of size (B, S, L).
        H (torch.Tensor): Measurement matrix of size (S, M*N).
    Returns:
        torch.Tensor: Image tensor of size (B, L, M, N).
    """
    x = torch.matmul(y.transpose(1, 2), H)  # x[b, l] = H^T y[b, :, l]
    b, c, hw = x.shape
    h = math.isqrt(hw)
    return x.reshape(b, c, h, h)


class SPCModel(nn.Module):
    """SPC forward and adjoint operator using Hadamard patterns.

    The rows of H are orthonormal (H H^T = I_m), so H^T is also the pseudo-inverse.
    """

    def __init__(
        self,
        im_size: int,
        compression_ratio: float,
        ordering: str = "lowfreq",
    ) -> None:
        super().__init__()

        self.im_size = im_size
        self.n = im_size * im_size

        self.compression_ratio = compression_ratio
        self.m = int(self.n * compression_ratio)

        order = hadamard_row_order(im_size, ordering)[: self.m]
        H = hadamard_matrix(self.n)[order, :] / np.sqrt(self.n)
        self.register_buffer("H", torch.tensor(H, dtype=torch.float32))

    def forward_pass(self, x: torch.Tensor) -> torch.Tensor:
        return forward_spc(x, self.H.to(x.device))

    def transpose_pass(self, y: torch.Tensor) -> torch.Tensor:
        return backward_spc(y, self.H.to(y.device))


class FastSPCModel(nn.Module):
    """The same operator as ``SPCModel`` without storing H (m x n), for large images.

    H_n = H_side (x) H_side for Sylvester matrices, so the n Hadamard coefficients of an image X
    are H_side X H_side / side: two products with a side x side matrix. Row a * side + b of H is
    coefficient (a, b); keeping the first m rows of the ordering selects m coefficients.
    """

    def __init__(self, im_size: int, compression_ratio: float, ordering: str = "lowfreq") -> None:
        super().__init__()
        if im_size < 1 or im_size & (im_size - 1):
            raise ValueError(f"Hadamard patterns need a power-of-two image side, got {im_size}.")

        self.im_size = im_size
        self.n = im_size * im_size
        self.compression_ratio = compression_ratio
        self.m = int(self.n * compression_ratio)

        order = hadamard_row_order(im_size, ordering)[: self.m]
        self.register_buffer("order", torch.as_tensor(order, dtype=torch.long))
        # Orthonormal and symmetric: h = h^T = h^-1.
        self.register_buffer("h", torch.tensor(hadamard_matrix(im_size) / np.sqrt(im_size), dtype=torch.float32))

    def forward_pass(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, side, side) -> (B, m, L)."""
        h = self.h.to(device=x.device, dtype=x.dtype)
        coefficients = torch.matmul(torch.matmul(h, x), h).flatten(2)
        return coefficients.index_select(2, self.order.to(x.device)).transpose(1, 2)

    def transpose_pass(self, y: torch.Tensor) -> torch.Tensor:
        """(B, m, L) -> (B, L, side, side): the measured coefficients back in place, zeros elsewhere."""
        h = self.h.to(device=y.device, dtype=y.dtype)
        batch, _, channels = y.shape
        coefficients = y.new_zeros(batch, channels, self.n)
        coefficients.index_copy_(2, self.order.to(y.device), y.transpose(1, 2))
        return torch.matmul(torch.matmul(h, coefficients.view(batch, channels, self.im_size, self.im_size)), h)


# Largest side for which the dense matrix is kept (64 x 64: 4096 x 4096 entries to build it).
DENSE_SPC_MAX_SIDE = 64


def build_spc_operator(im_size: int, compression_ratio: float, ordering: str = "lowfreq") -> nn.Module:
    """SPC operator for any image size: dense up to 64 x 64 (as always), matrix-free above."""
    if im_size <= DENSE_SPC_MAX_SIDE:
        return SPCModel(im_size, compression_ratio, ordering=ordering)
    return FastSPCModel(im_size, compression_ratio, ordering=ordering)
