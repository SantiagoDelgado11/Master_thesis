"""FIG, action 3 of the bank (docs/solvers_matematica.md, section 6).

Yan et al., "FIG: Flow with Interpolant Guidance for Linear Inverse Problems", ICLR 2025.
Implemented as in the code published by the authors (riccizz/FIG), which differs from the
Algorithm 1 of the paper: say so when citing it.

    from solvers.fig_solver import FIG
    x = FIG(model, steps=50, c=1.0, K=2).reconstruct(y, operator, sigma_n=0.1)
"""

from __future__ import annotations

import torch

from solvers.base_flow_solver import FlowSolver, Velocity


class FIG(FlowSolver):
    """FIG as in the code published by its authors (section 6), with w = 0:

        x' = x + dt v;   K times:  x' <- x' + c ((1 - t) / t) A^T (t' y - A x') / ||t' y - A x'||.

    The norm is taken per image over all its measurements. Steps k = 0, k = 1 and the last one
    are plain Euler steps. Deterministic; does not use sigma_n.
    """

    name = "FIG"
    letter = "G"
    param_names = ("c", "K")

    def __init__(self, velocity: Velocity, steps: int, *, c: float, K: int) -> None:
        super().__init__(velocity, steps)
        if float(c) <= 0.0:
            raise ValueError("FIG: c must be > 0.")
        if int(K) != K or int(K) < 1:
            raise ValueError("FIG: K must be an integer >= 1.")
        self.c = float(c)
        self.K = int(K)

    def step(self, x, k, problem, v=None, generator=None):
        self._check_step(k)
        t, t_next = self.time(k), self.next_time(k)
        with torch.no_grad():
            if v is None:
                v = self.velocity(x, t)
            x_next = x + self.dt * v
            if k in (0, 1) or self.is_last(k):
                return x_next
            weight = self.c * (1.0 - t) / t
            target = t_next * problem.y
            image_dims = tuple(range(1, target.ndim))
            for _ in range(self.K):
                residual = target - problem.A(x_next)
                norm = torch.linalg.vector_norm(residual, dim=image_dims, keepdim=True)
                x_next = x_next + weight * problem.At(residual / norm)
            return x_next
