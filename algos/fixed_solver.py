from __future__ import annotations

import torch

from solvers.solver_library import build_solver


class FixedSolver:
    """Full reconstruction with one solver of the bank, used alone as published.

    There is no second implementation of the solvers here: ``FlowSolver.reconstruct`` only loops
    over ``FlowSolver.step``.
    """

    def __init__(self, model: torch.nn.Module, solver_name: str, solver_params: dict, noise_steps: int) -> None:
        self.solver = build_solver(solver_name, model, noise_steps, solver_params)

    def sample(
        self,
        y: torch.Tensor,
        operator,
        sigma_n: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``generator=None`` draws x_0 and the solver noise from the global RNG (``set_seed``)."""
        return self.solver.reconstruct(y, operator, sigma_n, generator=generator)
