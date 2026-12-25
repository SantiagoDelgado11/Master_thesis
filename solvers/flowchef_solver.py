"""FlowChef, action 4 of the bank (docs/solvers_matematica.md, section 7).

Patel et al., ICCV 2025 (arXiv:2412.00100); pixel-space code of the authors (FlowChef/flowchef).

    from solvers.flowchef_solver import FlowChef
    x = FlowChef(model, steps=50, s=200.0).reconstruct(y, operator, sigma_n=0.1)
"""

from __future__ import annotations

import torch

from solvers.base_flow_solver import FlowSolver, Velocity, predict_x1


class FlowChef(FlowSolver):
    """FlowChef, pixel-space code of the authors (section 7):

        x_{t'} = x + dt v + (2 s / M) A^T (y - A x1h),

    M = measurements per image (all channels). Last step: plain Euler step. Deterministic; does
    not use sigma_n. What matters is beta = 2 s / M: s has to be re-tuned if M changes.
    """

    name = "FlowChef"
    letter = "C"
    param_names = ("s",)

    def __init__(self, velocity: Velocity, steps: int, *, s: float) -> None:
        super().__init__(velocity, steps)
        if float(s) <= 0.0:
            raise ValueError("FlowChef: s must be > 0.")
        self.s = float(s)

    def step(self, x, k, problem, v=None, generator=None):
        self._check_step(k)
        t = self.time(k)
        with torch.no_grad():
            if v is None:
                v = self.velocity(x, t)
            x_next = x + self.dt * v
            if self.is_last(k):
                return x_next
            x1 = predict_x1(x, t, v)
            measurements = problem.y[0].numel()
            return x_next + (2.0 * self.s / measurements) * problem.At(problem.y - problem.A(x1))
