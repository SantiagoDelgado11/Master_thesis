"""Flower, action 1 of the bank (docs/solvers_matematica.md, section 4).

Pourya et al., ICLR 2026 (arXiv:2509.26287); authors' code: mehrsapo/flower.

    from solvers.flower_solver import Flower
    x = Flower(model, steps=50, gamma=0).reconstruct(y, operator, sigma_n=0.1)
"""

from __future__ import annotations

import math

import torch

from solvers.base_flow_solver import FlowSolver, Velocity, posterior_variance, predict_x1, randn_like


class Flower(FlowSolver):
    """Flower (section 4), closed form for A A^T = I:

        mu     = x1h + w_t A^T (y - A x1h),      w_t = nu_t^2 / (nu_t^2 + sigma_n^2)
        x1~    = mu + gamma kappa,               kappa ~ N(0, Sigma_t)
        x_{t'} = t' x1~ + (1 - t') eps.

    gamma = 0 is what the authors use in their comparisons; gamma = 1 samples the posterior.
    Last step: returns x1~.
    """

    name = "Flower"
    letter = "F"
    param_names = ("gamma",)
    stochastic = True

    def __init__(self, velocity: Velocity, steps: int, *, gamma: int) -> None:
        super().__init__(velocity, steps)
        if gamma not in (0, 1):
            raise ValueError("Flower: gamma must be 0 or 1.")
        self.gamma = int(gamma)

    def step(self, x, k, problem, v=None, generator=None):
        self._check_step(k)
        t, t_next = self.time(k), self.next_time(k)
        sigma_n = float(problem.sigma_n)
        nu2 = posterior_variance(t)
        w = nu2 / (nu2 + sigma_n**2)
        with torch.no_grad():
            if v is None:
                v = self.velocity(x, t)
            x1 = predict_x1(x, t, v)
            x1 = x1 + w * problem.At(problem.y - problem.A(x1))
            if self.gamma == 1:
                eps_1 = randn_like(x, generator)
                eps_2 = randn_like(problem.y, generator)
                # kappa = Sigma_t (eps_1 / nu_t + A^T eps_2 / sigma_n), written without 1 / sigma_n
                x1 = x1 + (
                    math.sqrt(nu2) * (eps_1 - w * problem.At(problem.A(eps_1)))
                    + w * sigma_n * problem.At(eps_2)
                )
            if self.is_last(k):
                return x1
            return t_next * x1 + (1.0 - t_next) * randn_like(x, generator)
