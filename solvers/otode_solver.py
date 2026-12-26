"""OT-ODE, action 2 of the bank (docs/solvers_matematica.md, section 5).

Pokle et al., "Training-free Linear Image Inverses via Flows", TMLR 2024 (arXiv:2310.04432).

    from solvers.otode_solver import OTODE
    x = OTODE(model, steps=50, t0=0.2).reconstruct(y, operator, sigma_n=0.1)
"""

from __future__ import annotations

import math

import torch

from solvers.base_flow_solver import FlowSolver, Velocity, posterior_variance, predict_x1


class OTODE(FlowSolver):
    """OT-ODE (section 5), closed form for A A^T = I:

        x_{t'} = x + dt [v + ((1 - t) / t) J_t^T A^T (y - A x1h) / (nu_t^2 + sigma_n^2)],

    with J_t = d x1h / d x applied as a vector-Jacobian product (nu_t^2 and the residual are not
    differentiated). The weight diverges at t = 0, so the solver is only available for t >= t0;
    alone it starts from x_{t0} = t0 A^T y + (1 - t0) x0. Deterministic. ``v`` is ignored on
    purpose: the velocity is needed with its autograd graph.
    """

    name = "OTODE"
    letter = "O"
    param_names = ("t0",)
    reuses_velocity = False  # needs its own evaluation, with the autograd graph, and starts at t0

    def __init__(self, velocity: Velocity, steps: int, *, t0: float) -> None:
        super().__init__(velocity, steps)
        if not 0.0 < float(t0) < 1.0:
            raise ValueError("OTODE: t0 must be in (0, 1).")
        self.t0 = float(t0)

    @property
    def first_step(self) -> int:
        """First grid index with t_k >= t0."""
        return math.ceil(self.t0 * self.steps - 1e-9)

    def available(self, t: float) -> bool:
        return t >= self.t0 - 1e-9

    def initial_state(self, x0, problem):
        k = self.first_step
        t = self.time(k)
        return t * problem.At(problem.y) + (1.0 - t) * x0, k

    def step(self, x, k, problem, v=None, generator=None):
        self._check_step(k)
        t = self.time(k)
        if not self.available(t):
            raise ValueError(f"OTODE is not available at t = {t:.4f} < t0 = {self.t0}.")
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            v = self.velocity(x_in, t)
            x1 = predict_x1(x_in, t, v)
            residual = problem.y - problem.A(x1.detach())
            vec = (problem.At(residual) / (posterior_variance(t) + float(problem.sigma_n) ** 2)).detach()
            guidance = torch.autograd.grad(x1, x_in, grad_outputs=vec)[0]
        return (x + self.dt * (v.detach() + (1.0 - t) / t * guidance)).detach()
