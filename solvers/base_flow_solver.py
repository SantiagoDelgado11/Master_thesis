"""What the five solvers of the bank share: problem, estimators, operator check, base class.

Math, notation and sources: ``docs/solvers_matematica.md``. The formulas are the published ones
(papers and the authors' code); adapt the interface, never the math.

Conventions (docs/solvers_matematica.md, section 1)
    t = 0 noise, t = 1 data, x_t = (1 - t) x_0 + t x_1, uniform grid t_k = k / N.
    ``velocity(x, t)`` takes t in [0, 1]. Rescaling t for the network (x 1000) is done once, by
    the object passed in (``utils.flow_matching.VelocityField`` already does it).
    Images are in [-1, 1] and sigma_n is expressed in that scale.

Every closed form of the solvers needs an operator with orthonormal rows (A A^T = I): run
``check_operator`` once per operator. This module only depends on torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

Tensor = torch.Tensor
Velocity = Callable[[Tensor, float], Tensor]
LinearMap = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class LinearProblem:
    """y = A x_1 + n, n ~ N(0, sigma_n^2 I), with A A^T = I."""

    A: LinearMap
    At: LinearMap
    y: Tensor
    sigma_n: float


# ---------------------------------------------------------------------------- shared results
def predict_x1(x: Tensor, t: float, v: Tensor) -> Tensor:
    """E[x_1 | x_t = x] = x + (1 - t) v(x, t)   (section 2.1)."""
    return x + (1.0 - t) * v


def predict_x0(x: Tensor, t: float, v: Tensor) -> Tensor:
    """E[x_0 | x_t = x] = x - t v(x, t)   (section 2.1)."""
    return x - t * v


def posterior_variance(t: float) -> float:
    """nu_t^2 = (1 - t)^2 / (t^2 + (1 - t)^2)   (eq. 3; r_t^2 in the OT-ODE paper)."""
    return (1.0 - t) ** 2 / (t**2 + (1.0 - t) ** 2)


def randn_like(x: Tensor, generator: torch.Generator | Sequence[torch.Generator] | None) -> Tensor:
    """Standard normal with the shape, dtype and device of ``x``, drawn from ``generator``.

    ``generator`` may be a list with one generator per image of the batch: image i is then drawn
    from its own stream, so a batch of episodes sees the noise each episode would see alone.
    """
    if isinstance(generator, (list, tuple)):
        if len(generator) != x.shape[0]:
            raise ValueError(f"{len(generator)} generators for a batch of {x.shape[0]} images.")
        return torch.cat(
            [torch.randn((1, *x.shape[1:]), generator=g, device=x.device, dtype=x.dtype) for g in generator]
        )
    return torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)


def check_operator(
    A: LinearMap,
    At: LinearMap,
    x_shape: Sequence[int],
    *,
    tol: float = 1e-4,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> int:
    """Check that ``At`` is the adjoint of ``A`` and that A A^T = I (section 2.4).

    Raises ValueError otherwise: with any other operator the closed forms of this module are
    wrong and the general formulas of the papers have to be used. Returns M, the number of
    measurements per image (all channels).
    """
    x = torch.randn(tuple(x_shape), generator=generator, device=device, dtype=dtype)
    y = A(x)
    r = torch.randn(y.shape, generator=generator, device=device, dtype=dtype)
    back = At(r)
    if back.shape != x.shape:
        raise ValueError(f"At returns shape {tuple(back.shape)}, expected {tuple(x.shape)}.")

    lhs = (y.double() * r.double()).sum()
    rhs = (x.double() * back.double()).sum()
    scale = torch.linalg.vector_norm(y.double()) * torch.linalg.vector_norm(r.double())
    adjoint_error = float((lhs - rhs).abs() / scale)
    if not adjoint_error <= tol:
        raise ValueError(f"At is not the adjoint of A: relative error {adjoint_error:.2e} > {tol:.0e}.")

    rows_error = float(
        torch.linalg.vector_norm((A(back) - r).double()) / torch.linalg.vector_norm(r.double())
    )
    if not rows_error <= tol:
        raise ValueError(
            f"A A^T != I (relative error {rows_error:.2e} > {tol:.0e}): the closed forms of "
            "literature_solvers.py do not hold for this operator."
        )
    return int(y[0].numel())


# ---------------------------------------------------------------------------- base class
class FlowSolver:
    """One solver of the bank. ``step`` maps x_{t_k} to x_{t_{k+1}}, k in {0, ..., N - 1}."""

    name = "FlowSolver"
    letter = "?"
    param_names: tuple[str, ...] = ()
    stochastic = False  # draws fresh noise from ``generator``
    # True if ``step`` starts at k = 0 from x_0 and uses the ``v`` it is given: the trajectory can
    # then share its network evaluations with another one (FlowSolverEnv batches the two).
    reuses_velocity = True

    def __init__(self, velocity: Velocity, steps: int) -> None:
        if int(steps) < 1:
            raise ValueError("steps must be >= 1.")
        self.velocity = velocity
        self.steps = int(steps)
        self.dt = 1.0 / self.steps

    # -- time grid
    def time(self, k: int) -> float:
        return k / self.steps

    def next_time(self, k: int) -> float:
        return (k + 1) / self.steps

    def is_last(self, k: int) -> bool:
        return k == self.steps - 1

    def _check_step(self, k: int) -> None:
        if not 0 <= k < self.steps:
            raise ValueError(f"{self.name}: step index {k} outside [0, {self.steps - 1}].")

    # -- description (stored in checkpoints)
    @property
    def params(self) -> dict:
        return {key: getattr(self, key) for key in self.param_names}

    def describe(self) -> dict:
        return {"name": self.name, "params": self.params}

    # -- availability and stand-alone start
    def available(self, t: float) -> bool:
        """Whether the solver may be applied at time t (see ``action_mask``)."""
        return True

    def initial_state(self, x0: Tensor, problem: LinearProblem) -> tuple[Tensor, int]:
        """(state, first step index) when the solver is used alone, from the noise sample x0."""
        return x0, 0

    def step(
        self,
        x: Tensor,
        k: int,
        problem: LinearProblem,
        v: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """``v`` is v(x, t_k) if the caller already has it (it saves one network evaluation)."""
        raise NotImplementedError

    def reconstruct(
        self,
        y: Tensor,
        operator,
        sigma_n: float,
        x0: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Full reconstruction with this solver alone, as published.

        ``operator`` exposes ``forward_pass`` (A) and ``transpose_pass`` (A^T), like
        ``utils.SPC_model.SPCModel``; it is checked with ``check_operator``. ``x0`` is the noise
        sample the trajectory starts from (drawn from ``generator`` if not given).
        """
        problem = LinearProblem(A=operator.forward_pass, At=operator.transpose_pass, y=y, sigma_n=float(sigma_n))
        back_projection = problem.At(y)
        check_operator(problem.A, problem.At, back_projection.shape, device=y.device, dtype=y.dtype)
        if x0 is None:
            x0 = randn_like(back_projection, generator)
        return run_fixed(self, problem, x0, generator=generator)


# ---------------------------------------------------------------------------- bank helpers
def action_mask(solvers: Sequence[FlowSolver], t: float) -> Tensor:
    """Boolean mask over the bank: True where the solver may be applied at time t."""
    return torch.tensor([solver.available(t) for solver in solvers], dtype=torch.bool)


def run_steps(
    solver: FlowSolver,
    problem: LinearProblem,
    x: Tensor,
    first_step: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Apply ``solver`` from step ``first_step`` to the end of the grid."""
    for k in range(first_step, solver.steps):
        x = solver.step(x, k, problem, generator=generator)
    return x


def run_fixed(
    solver: FlowSolver,
    problem: LinearProblem,
    x0: Tensor,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Full reconstruction with one solver, as published, from the noise sample x0."""
    x, first_step = solver.initial_state(x0, problem)
    return run_steps(solver, problem, x, first_step, generator=generator)
