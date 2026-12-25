"""PnP-Flow, action 0 of the bank (docs/solvers_matematica.md, section 3).

Martin et al., "PnP-Flow: Plug-and-Play Image Restoration with Flow Matching", ICLR 2025
(arXiv:2410.02423); step size as in the authors' code (annegnx/PnP-Flow).

    from solvers.pnpflow_solver import PnPFlow
    x = PnPFlow(model, steps=50, alpha=0.3).reconstruct(y, operator, sigma_n=0.1)
"""

from __future__ import annotations

import torch

from solvers.base_flow_solver import FlowSolver, Velocity, predict_x1, randn_like


class PnPFlow(FlowSolver):
    """PnP-Flow (section 3), with the state reordered to x_t:

        x_{t'} = t' [x1h + (1 - t')^alpha A^T (y - A x1h)] + (1 - t') eps.

    The step size is the one of the authors' code: sigma_n cancels, so the solver does not use it.
    One noise realisation per step (the authors average 5). Last step: returns x1h.
    """

    name = "PnPFlow"
    letter = "P"
    param_names = ("alpha",)
    stochastic = True

    def __init__(self, velocity: Velocity, steps: int, *, alpha: float) -> None:
        super().__init__(velocity, steps)
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError("PnPFlow: alpha must be in (0, 1].")
        self.alpha = float(alpha)

    def step(self, x, k, problem, v=None, generator=None):
        self._check_step(k)
        t, t_next = self.time(k), self.next_time(k)
        with torch.no_grad():
            if v is None:
                v = self.velocity(x, t)
            x1 = predict_x1(x, t, v)
            if self.is_last(k):
                return x1
            z = x1 + (1.0 - t_next) ** self.alpha * problem.At(problem.y - problem.A(x1))
            return t_next * z + (1.0 - t_next) * randn_like(x, generator)
