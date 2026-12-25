"""Tests of solvers/literature_solvers.py (math in docs/solvers_matematica.md).

Every closed form of the module is compared, in double precision, with the general formula of
the paper written independently with dense matrices and autograd.

    python -m pytest tests/test_literature_solvers.py

If a test fails, do not change the formula or the tolerance: report the failure.
"""

from __future__ import annotations

import math

import pytest
import torch

from solvers.literature_solvers import (
    FIG,
    OTODE,
    Flower,
    FlowChef,
    LinearProblem,
    PnPFlow,
    action_mask,
    check_operator,
    posterior_variance,
    predict_x0,
    predict_x1,
    run_fixed,
    run_steps,
)
from utils.SPC_model import SPCModel, backward_spc, forward_spc

DTYPE = torch.float64
SIDE, CHANNELS, PATTERNS = 4, 3, 7  # images 3 x 4 x 4, 7 patterns per channel -> M = 21
STEPS = 10
SIGMA_N = 0.1
TOL = 1e-10


# ---------------------------------------------------------------------------- fixtures
class TinyVelocity(torch.nn.Module):
    """Small random smooth network v(x, t); stands in for the U-Net."""

    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.w1 = torch.nn.Parameter(torch.randn(dim + 1, 32, generator=generator, dtype=DTYPE) / math.sqrt(dim))
        self.w2 = torch.nn.Parameter(torch.randn(32, dim, generator=generator, dtype=DTYPE) / math.sqrt(32))

    def forward(self, x: torch.Tensor, t: float) -> torch.Tensor:
        flat = x.flatten(1)
        time = torch.full((flat.shape[0], 1), float(t), dtype=flat.dtype)
        return (torch.tanh(torch.cat([flat, time], dim=1) @ self.w1) @ self.w2).view_as(x)


class GaussianVelocity:
    """Exact velocity when x_1 ~ N(0, I): v = (2 t - 1) x / (t^2 + (1 - t)^2)."""

    def __call__(self, x: torch.Tensor, t: float) -> torch.Tensor:
        return (2.0 * t - 1.0) * x / (t**2 + (1.0 - t) ** 2)


@pytest.fixture()
def setup():
    generator = torch.Generator().manual_seed(123)
    n = SIDE * SIDE
    # Orthonormal rows, applied per channel by the repository's own SPC code.
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=DTYPE))
    H = q[:PATTERNS, :]
    A = lambda x: forward_spc(x, H)  # noqa: E731
    At = lambda y: backward_spc(y, H)  # noqa: E731

    shape = (1, CHANNELS, SIDE, SIDE)
    x_true = torch.randn(shape, generator=generator, dtype=DTYPE)
    y = A(x_true)
    y = y + SIGMA_N * torch.randn(y.shape, generator=generator, dtype=DTYPE)
    x = torch.randn(shape, generator=generator, dtype=DTYPE)

    # Dense matrix of the whole operator on flattened images: A_full[:, j] = A(e_j).
    dim = CHANNELS * n
    basis = torch.eye(dim, dtype=DTYPE).view(dim, CHANNELS, SIDE, SIDE)
    A_full = A(basis).reshape(dim, -1).T.contiguous()

    return {
        "A": A,
        "At": At,
        "A_full": A_full,
        "problem": LinearProblem(A=A, At=At, y=y, sigma_n=SIGMA_N),
        "y": y,
        "x": x,
        "shape": shape,
        "velocity": TinyVelocity(dim),
        "dim": dim,
    }


def make_generator(seed: int = 7) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def all_solvers(velocity, steps: int = STEPS):
    return [
        PnPFlow(velocity, steps, alpha=0.5),
        Flower(velocity, steps, gamma=0),
        OTODE(velocity, steps, t0=0.2),
        FIG(velocity, steps, c=0.3, K=2),
        FlowChef(velocity, steps, s=5.0),
    ]


# ---------------------------------------------------------------------------- operator
def test_dense_matrix_matches_operator(setup):
    x = setup["x"]
    assert torch.allclose(setup["A"](x).flatten(), setup["A_full"] @ x.flatten(), atol=1e-13)
    r = setup["y"]
    assert torch.allclose(setup["At"](r).flatten(), setup["A_full"].T @ r.flatten(), atol=1e-13)


def test_check_operator_accepts_orthonormal_rows(setup):
    measurements = check_operator(setup["A"], setup["At"], setup["shape"], dtype=DTYPE, tol=1e-10)
    assert measurements == CHANNELS * PATTERNS


def test_check_operator_rejects_wrong_adjoint(setup):
    with pytest.raises(ValueError, match="adjoint"):
        check_operator(setup["A"], lambda r: 2.0 * setup["At"](r), setup["shape"], dtype=DTYPE)


def test_check_operator_rejects_non_orthonormal_rows(setup):
    # Consistent adjoint pair (2A, 2A^T), but (2A)(2A)^T = 4 I.
    with pytest.raises(ValueError, match="A A\\^T != I"):
        check_operator(
            lambda x: 2.0 * setup["A"](x), lambda r: 2.0 * setup["At"](r), setup["shape"], dtype=DTYPE
        )


@pytest.mark.parametrize("ratio", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
@pytest.mark.parametrize("ordering", ["lowfreq", "natural"])
def test_check_operator_real_spc(ratio, ordering):
    operator = SPCModel(im_size=32, compression_ratio=ratio, ordering=ordering)
    measurements = check_operator(operator.forward_pass, operator.transpose_pass, (2, 3, 32, 32))
    assert measurements == 3 * int(1024 * ratio)


# ---------------------------------------------------------------------------- section 2
def test_estimates_and_euler_identity(setup):
    x, velocity = setup["x"], setup["velocity"]
    t, dt = 0.3, 0.1
    v = velocity(x, t)
    x1, x0 = predict_x1(x, t, v), predict_x0(x, t, v)
    assert torch.allclose(t * x1 + (1 - t) * x0, x, atol=1e-13)
    assert torch.allclose(x + dt * v, (t + dt) * x1 + (1 - t - dt) * x0, atol=1e-13)  # eq. (1)


def test_posterior_variance_is_exact_for_gaussian_prior():
    for t in (0.0, 0.1, 0.5, 0.9, 0.98):
        precision = 1.0 + t**2 / (1.0 - t) ** 2
        assert posterior_variance(t) == pytest.approx(1.0 / precision, rel=1e-13)


def test_flower_weights_of_the_document():
    # Table of section 4: w_t with sigma_n = 0.1.
    for t, expected in ((0.10, 0.990), (0.50, 0.980), (0.90, 0.549), (0.98, 0.040)):
        nu2 = posterior_variance(t)
        assert nu2 / (nu2 + 0.1**2) == pytest.approx(expected, abs=5e-4)


def test_inverse_identity_eq4(setup):
    A_full = setup["A_full"]
    rows = A_full.shape[0]
    a, b = 0.37, 0.05
    inverse = torch.linalg.inv(a * A_full @ A_full.T + b * torch.eye(rows, dtype=DTYPE))
    assert torch.allclose(inverse, torch.eye(rows, dtype=DTYPE) / (a + b), atol=1e-12)


def test_prox_closed_form_eq5(setup):
    A_full, y, x = setup["A_full"], setup["y"].flatten(), setup["x"].flatten()
    dim = setup["dim"]
    nu2 = 0.23
    lhs = torch.eye(dim, dtype=DTYPE) / nu2 + A_full.T @ A_full / SIGMA_N**2
    z = torch.linalg.solve(lhs, x / nu2 + A_full.T @ y / SIGMA_N**2)
    closed = x + nu2 / (nu2 + SIGMA_N**2) * A_full.T @ (y - A_full @ x)
    assert torch.allclose(z, closed, atol=1e-12)


# ---------------------------------------------------------------------------- PnP-Flow
def test_pnpflow_step_formula(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    solver = PnPFlow(velocity, STEPS, alpha=0.5)
    k = 3
    t, t_next = k / STEPS, (k + 1) / STEPS
    x1 = x + (1 - t) * velocity(x, t)
    eps = torch.randn(x.shape, generator=make_generator(), dtype=DTYPE)
    expected = t_next * (x1 + (1 - t_next) ** 0.5 * problem.At(problem.y - problem.A(x1))) + (1 - t_next) * eps
    assert torch.allclose(solver.step(x, k, problem, generator=make_generator()), expected, atol=TOL)


def test_pnpflow_equals_algorithm_3_of_the_paper(setup):
    """Paper ordering (state = clean image u_n) vs. the reordered step (state = x_t)."""
    x0, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    alpha = 0.3
    denoiser = lambda z, t: z + (1 - t) * velocity(z, t)  # noqa: E731

    generator = make_generator()
    u = torch.zeros_like(x0)  # u_0 is irrelevant: t_0 = 0
    for n in range(STEPS):
        t = n / STEPS
        z = u - (1 - t) ** alpha * problem.At(problem.A(u) - problem.y)  # gamma_n grad F, authors' code
        noise = x0 if n == 0 else torch.randn(x0.shape, generator=generator, dtype=DTYPE)
        u = denoiser((1 - t) * noise + t * z, t)

    result = run_fixed(PnPFlow(velocity, STEPS, alpha=alpha), problem, x0, generator=make_generator())
    assert torch.allclose(result, u.detach(), atol=TOL)


def test_pnpflow_does_not_use_sigma_n(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    other = LinearProblem(A=problem.A, At=problem.At, y=problem.y, sigma_n=0.7)
    solver = PnPFlow(velocity, STEPS, alpha=0.5)
    assert torch.equal(
        solver.step(x, 4, problem, generator=make_generator()),
        solver.step(x, 4, other, generator=make_generator()),
    )


# ---------------------------------------------------------------------------- Flower
def flower_general(setup, t: float):
    """mu_t and Sigma_t from eq. 10-13 of the paper, with dense matrices."""
    A_full, y, x = setup["A_full"], setup["y"].flatten(), setup["x"]
    dim = setup["dim"]
    nu2 = posterior_variance(t)
    x1 = (x + (1 - t) * setup["velocity"](x, t)).flatten()
    precision = torch.eye(dim, dtype=DTYPE) / nu2 + A_full.T @ A_full / SIGMA_N**2
    sigma = torch.linalg.inv(precision)
    mu = sigma @ (x1 / nu2 + A_full.T @ y / SIGMA_N**2)
    return mu, sigma, nu2


def test_flower_gamma0_equals_general_prox(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    k = 6
    t, t_next = k / STEPS, (k + 1) / STEPS
    mu, _, _ = flower_general(setup, t)
    eps = torch.randn(x.shape, generator=make_generator(), dtype=DTYPE)
    expected = t_next * mu.view_as(x) + (1 - t_next) * eps
    result = Flower(velocity, STEPS, gamma=0).step(x, k, problem, generator=make_generator())
    assert torch.allclose(result, expected, atol=TOL)


def test_flower_gamma1_equals_general_sampling(setup):
    x, problem, velocity, A_full = setup["x"], setup["problem"], setup["velocity"], setup["A_full"]
    k = 6
    t, t_next = k / STEPS, (k + 1) / STEPS
    mu, sigma, nu2 = flower_general(setup, t)
    generator = make_generator()
    eps_1 = torch.randn(x.shape, generator=generator, dtype=DTYPE)
    eps_2 = torch.randn(problem.y.shape, generator=generator, dtype=DTYPE)
    eps = torch.randn(x.shape, generator=generator, dtype=DTYPE)
    kappa = sigma @ (eps_1.flatten() / math.sqrt(nu2) + A_full.T @ eps_2.flatten() / SIGMA_N)
    expected = t_next * (mu + kappa).view_as(x) + (1 - t_next) * eps
    result = Flower(velocity, STEPS, gamma=1).step(x, k, problem, generator=make_generator())
    assert torch.allclose(result, expected, atol=TOL)


def test_flower_covariance_closed_form(setup):
    A_full, dim = setup["A_full"], setup["dim"]
    _, sigma, nu2 = flower_general(setup, 0.6)
    w = nu2 / (nu2 + SIGMA_N**2)
    assert torch.allclose(sigma, nu2 * (torch.eye(dim, dtype=DTYPE) - w * A_full.T @ A_full), atol=1e-12)


def test_flower_gamma1_works_without_measurement_noise(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    noiseless = LinearProblem(A=problem.A, At=problem.At, y=problem.y, sigma_n=0.0)
    result = Flower(velocity, STEPS, gamma=1).step(x, STEPS - 1, noiseless, generator=make_generator())
    assert torch.isfinite(result).all()
    # sigma_n = 0: the sample satisfies the measurements exactly.
    assert torch.allclose(problem.A(result), problem.y, atol=1e-12)


def test_flower_mean_is_exact_posterior_mean_for_gaussian_prior(setup):
    """x_1 ~ N(0, I): E[x_1 | x_t, y] from the joint Gaussian of (x_1, x_t, y)."""
    A_full, y, x, dim = setup["A_full"], setup["y"].flatten(), setup["x"], setup["dim"]
    rows = A_full.shape[0]
    eye = torch.eye(dim, dtype=DTYPE)

    solver = Flower(GaussianVelocity(), STEPS, gamma=0)
    result = solver.step(x, STEPS - 1, setup["problem"])  # the last step returns mu_t, t = 0.9
    t = (STEPS - 1) / STEPS
    # Observations o = (x_t, y) = G x_1 + noise, noise ~ N(0, R).
    G = torch.cat([t * eye, A_full])
    R = torch.block_diag((1 - t) ** 2 * eye, SIGMA_N**2 * torch.eye(rows, dtype=DTYPE))
    exact_mean = G.T @ torch.linalg.inv(G @ G.T + R) @ torch.cat([x.flatten(), y])
    assert torch.allclose(result.flatten(), exact_mean, atol=TOL)


# ---------------------------------------------------------------------------- OT-ODE
def test_otode_equals_general_formula_with_full_jacobian(setup):
    x, problem, velocity, A_full = setup["x"], setup["problem"], setup["velocity"], setup["A_full"]
    rows = A_full.shape[0]
    k = 4
    t, dt = k / STEPS, 1.0 / STEPS
    nu2 = posterior_variance(t)

    x1_of = lambda flat: (flat.view_as(x) + (1 - t) * velocity(flat.view_as(x), t)).flatten()  # noqa: E731
    jacobian = torch.autograd.functional.jacobian(x1_of, x.flatten())
    v = velocity(x, t).flatten()
    x1 = x1_of(x.flatten())
    covariance = nu2 * A_full @ A_full.T + SIGMA_N**2 * torch.eye(rows, dtype=DTYPE)
    guidance = jacobian.T @ A_full.T @ torch.linalg.solve(covariance, problem.y.flatten() - A_full @ x1)
    expected = x.flatten() + dt * (v + (1 - t) / t * guidance)

    result = OTODE(velocity, STEPS, t0=0.2).step(x, k, problem)
    assert not result.requires_grad
    assert torch.allclose(result.flatten(), expected.detach(), atol=TOL)


def test_otode_velocity_is_exact_posterior_velocity_for_gaussian_prior(setup):
    """x_1 ~ N(0, I): v(x, t | y) = (E[x_1 | x_t, y] - x) / (1 - t)."""
    A_full, y, x, dim = setup["A_full"], setup["y"].flatten(), setup["x"], setup["dim"]
    rows = A_full.shape[0]
    k = 5
    t, dt = k / STEPS, 1.0 / STEPS
    eye = torch.eye(dim, dtype=DTYPE)
    G = torch.cat([t * eye, A_full])
    R = torch.block_diag((1 - t) ** 2 * eye, SIGMA_N**2 * torch.eye(rows, dtype=DTYPE))
    posterior_mean = G.T @ torch.linalg.inv(G @ G.T + R) @ torch.cat([x.flatten(), y])
    exact_velocity = (posterior_mean - x.flatten()) / (1 - t)

    result = OTODE(GaussianVelocity(), STEPS, t0=0.2).step(x, k, setup["problem"])
    assert torch.allclose(result.flatten(), x.flatten() + dt * exact_velocity, atol=TOL)


def test_otode_is_masked_before_t0_and_starts_alone_at_t0(setup):
    x0, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    solver = OTODE(velocity, STEPS, t0=0.3)
    assert solver.first_step == 3
    assert [solver.available(k / STEPS) for k in range(5)] == [False, False, False, True, True]
    with pytest.raises(ValueError, match="not available"):
        solver.step(x0, 2, problem)

    start, first_step = solver.initial_state(x0, problem)
    assert first_step == 3
    assert torch.allclose(start, 0.3 * problem.At(problem.y) + 0.7 * x0, atol=1e-13)
    assert torch.equal(run_fixed(solver, problem, x0), run_steps(solver, problem, start, 3))


def test_otode_first_step_when_t0_is_off_the_grid(setup):
    solver = OTODE(setup["velocity"], 50, t0=0.25)
    assert solver.first_step == 13
    assert not solver.available(12 / 50) and solver.available(13 / 50)
    for t0, expected in ((0.1, 5), (0.2, 10), (0.3, 15), (0.4, 20)):
        assert OTODE(setup["velocity"], 50, t0=t0).first_step == expected


# ---------------------------------------------------------------------------- FIG
def test_fig_equals_official_code_with_autograd(setup):
    """Authors' code: K gradient steps on the (non-squared) norm, weight c (1 - t) / t, w = 0."""
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    c, K, k = 0.3, 3, 4
    t, t_next, dt = k / STEPS, (k + 1) / STEPS, 1.0 / STEPS

    x_next = (x + dt * velocity(x, t)).detach()
    for _ in range(K):
        x_next.requires_grad_(True)
        norm = torch.linalg.norm(t_next * problem.y - problem.A(x_next))
        gradient = torch.autograd.grad(norm, x_next)[0]
        x_next = (x_next - c * (1 - t) / t * gradient).detach()

    assert torch.allclose(FIG(velocity, STEPS, c=c, K=K).step(x, k, problem), x_next, atol=TOL)


def test_fig_plain_euler_on_first_two_and_last_steps(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    solver = FIG(velocity, STEPS, c=0.3, K=2)
    for k in (0, 1, STEPS - 1):
        euler = x + velocity(x, k / STEPS) / STEPS
        assert torch.allclose(solver.step(x, k, problem), euler.detach(), atol=1e-13)
    assert not torch.allclose(solver.step(x, 2, problem), (x + velocity(x, 0.2) / STEPS).detach(), atol=1e-6)


def test_fig_norm_is_per_image(setup):
    problem, velocity = setup["problem"], setup["velocity"]
    generator = make_generator(11)
    x_a = torch.randn(setup["shape"], generator=generator, dtype=DTYPE)
    x_b = 5.0 * torch.randn(setup["shape"], generator=generator, dtype=DTYPE)
    y_b = 3.0 * problem.y
    solver = FIG(velocity, STEPS, c=0.3, K=2)

    single_a = solver.step(x_a, 4, problem)
    single_b = solver.step(x_b, 4, LinearProblem(problem.A, problem.At, y_b, SIGMA_N))
    batch_problem = LinearProblem(problem.A, problem.At, torch.cat([problem.y, y_b]), SIGMA_N)
    batch = solver.step(torch.cat([x_a, x_b]), 4, batch_problem)
    assert torch.allclose(batch, torch.cat([single_a, single_b]), atol=1e-12)


def test_fig_each_repetition_shortens_the_residual_by_delta(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    c, k = 0.05, 4
    t, t_next = k / STEPS, (k + 1) / STEPS
    delta = c * (1 - t) / t
    residual = lambda z: float(torch.linalg.norm(t_next * problem.y - problem.A(z)))  # noqa: E731
    one = FIG(velocity, STEPS, c=c, K=1).step(x, k, problem)
    two = FIG(velocity, STEPS, c=c, K=2).step(x, k, problem)
    euler = (x + velocity(x, t) / STEPS).detach()
    assert residual(euler) > 2 * delta
    assert residual(one) == pytest.approx(residual(euler) - delta, abs=1e-10)
    assert residual(two) == pytest.approx(residual(euler) - 2 * delta, abs=1e-10)


# ---------------------------------------------------------------------------- FlowChef
def test_flowchef_equals_official_code_with_autograd(setup):
    """Authors' pixel code: gradient of the MSE over the M measurements w.r.t. x1h, no Jacobian."""
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    s, k = 5.0, 4
    t, dt = k / STEPS, 1.0 / STEPS
    v = velocity(x, t).detach()
    x1 = (x + (1 - t) * v).requires_grad_(True)
    loss = torch.mean((problem.A(x1) - problem.y) ** 2)
    gradient = torch.autograd.grad(loss, x1)[0]
    expected = x + dt * v - s * gradient
    assert torch.allclose(FlowChef(velocity, STEPS, s=s).step(x, k, problem), expected, atol=TOL)


def test_flowchef_last_step_is_plain_euler(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    k = STEPS - 1
    euler = (x + velocity(x, k / STEPS) / STEPS).detach()
    assert torch.allclose(FlowChef(velocity, STEPS, s=5.0).step(x, k, problem), euler, atol=1e-13)


# ---------------------------------------------------------------------------- section 8 table
def test_comparison_table_forms(setup):
    """Every step written as t' (corrected clean image) + (1 - t') (noise component)."""
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    k = 4
    t, t_next = k / STEPS, (k + 1) / STEPS
    v = velocity(x, t).detach()
    x1, x0 = x + (1 - t) * v, x - t * v
    back = problem.At(problem.y - problem.A(x1))
    measurements = problem.y[0].numel()
    s = 5.0
    expected = t_next * (x1 + 2 * s / (measurements * t_next) * back) + (1 - t_next) * x0
    assert torch.allclose(FlowChef(velocity, STEPS, s=s).step(x, k, problem), expected, atol=TOL)


# ---------------------------------------------------------------------------- common behaviour
def test_step_is_the_same_with_and_without_precomputed_velocity(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        for k in (3, STEPS - 1):
            v = velocity(x, k / STEPS).detach()
            with_v = solver.step(x, k, problem, v=v, generator=make_generator())
            without_v = solver.step(x, k, problem, generator=make_generator())
            assert torch.allclose(with_v, without_v, atol=1e-13), solver.name


def test_outputs_are_detached_and_do_not_modify_the_input(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        before = x.clone()
        result = solver.step(x, 4, problem, generator=make_generator())
        assert not result.requires_grad, solver.name
        assert torch.equal(x, before) and not x.requires_grad, solver.name


def test_only_stochastic_solvers_consume_the_generator(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        generator = make_generator()
        state_before = generator.get_state().clone()
        first = solver.step(x, 4, problem, generator=generator)
        consumed = not torch.equal(generator.get_state(), state_before)
        assert consumed == solver.stochastic, solver.name
        second = solver.step(x, 4, problem, generator=make_generator())
        assert torch.equal(first, second), solver.name  # same generator state -> same result


def test_step_index_is_validated(setup):
    x, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        for k in (-1, STEPS):
            with pytest.raises(ValueError):
                solver.step(x, k, problem)


def test_batched_run_equals_single_image_runs_for_deterministic_solvers(setup):
    problem, velocity = setup["problem"], setup["velocity"]
    generator = make_generator(5)
    x0 = torch.randn((3, CHANNELS, SIDE, SIDE), generator=generator, dtype=DTYPE)
    y = problem.A(torch.randn(x0.shape, generator=generator, dtype=DTYPE))
    for solver in all_solvers(velocity):
        if solver.stochastic:
            continue
        batch = run_fixed(solver, LinearProblem(problem.A, problem.At, y, SIGMA_N), x0)
        for i in range(x0.shape[0]):
            single = run_fixed(solver, LinearProblem(problem.A, problem.At, y[i : i + 1], SIGMA_N), x0[i : i + 1])
            assert torch.allclose(batch[i : i + 1], single, atol=1e-11), solver.name


def test_action_mask(setup):
    solvers = all_solvers(setup["velocity"])  # OTODE with t0 = 0.2
    assert action_mask(solvers, 0.0).tolist() == [True, True, False, True, True]
    assert action_mask(solvers, 0.1).tolist() == [True, True, False, True, True]
    assert action_mask(solvers, 0.2).tolist() == [True, True, True, True, True]
    assert action_mask(solvers, 0.9).tolist() == [True, True, True, True, True]
    assert action_mask(solvers, 0.5).dtype == torch.bool


def test_parameters_are_required_and_validated(setup):
    velocity = setup["velocity"]
    for cls in (PnPFlow, Flower, OTODE, FIG, FlowChef):
        with pytest.raises(TypeError):
            cls(velocity, STEPS)  # no hidden defaults
    with pytest.raises(ValueError):
        PnPFlow(velocity, STEPS, alpha=0.0)
    with pytest.raises(ValueError):
        PnPFlow(velocity, STEPS, alpha=1.5)
    with pytest.raises(ValueError):
        Flower(velocity, STEPS, gamma=0.5)
    with pytest.raises(ValueError):
        OTODE(velocity, STEPS, t0=0.0)
    with pytest.raises(ValueError):
        FIG(velocity, STEPS, c=1.0, K=0)
    with pytest.raises(ValueError):
        FlowChef(velocity, STEPS, s=-1.0)


def test_full_runs_are_finite(setup):
    x0, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        result = run_fixed(solver, problem, x0, generator=make_generator())
        assert result.shape == x0.shape and torch.isfinite(result).all(), solver.name


# ---------------------------------------------------------------------------- one module per solver
def test_each_solver_has_its_own_module():
    import solvers
    from solvers import fig_solver, flowchef_solver, flower_solver, otode_solver, pnpflow_solver

    modules = {
        "PnPFlow": (pnpflow_solver, PnPFlow),
        "Flower": (flower_solver, Flower),
        "OTODE": (otode_solver, OTODE),
        "FIG": (fig_solver, FIG),
        "FlowChef": (flowchef_solver, FlowChef),
    }
    assert list(modules) == solvers.SOLVER_NAMES
    for name, (module, cls) in modules.items():
        assert getattr(module, name) is cls is getattr(solvers, name)
        assert cls.__module__ == module.__name__


def test_reconstruct_is_run_fixed_with_the_operator_object(setup):
    """``solver.reconstruct(y, operator, sigma_n)`` is the easy way to call a solver alone."""

    class Operator:
        forward_pass = staticmethod(setup["A"])
        transpose_pass = staticmethod(setup["At"])

    x0, problem, velocity = setup["x"], setup["problem"], setup["velocity"]
    for solver in all_solvers(velocity):
        expected = run_fixed(solver, problem, x0, generator=make_generator())
        result = solver.reconstruct(problem.y, Operator, SIGMA_N, x0=x0, generator=make_generator())
        assert torch.equal(result, expected), solver.name

        # Without x0 the noise comes from the generator: reproducible, and of the image shape.
        first = solver.reconstruct(problem.y, Operator, SIGMA_N, generator=make_generator())
        second = solver.reconstruct(problem.y, Operator, SIGMA_N, generator=make_generator())
        assert first.shape == x0.shape and torch.equal(first, second), solver.name


def test_build_solver_by_name(setup):
    from solvers import build_solver

    params = {"PnPFlow": {"alpha": 0.5}, "FIG": {"c": 0.3, "K": 2}}
    solver = build_solver("FIG", setup["velocity"], STEPS, params)
    assert isinstance(solver, FIG) and solver.params == {"c": 0.3, "K": 2}
    assert build_solver("Flower", setup["velocity"], STEPS).params == {"gamma": 0}  # from configs/solvers.json
    with pytest.raises(ValueError):
        build_solver("FlowDPS", setup["velocity"], STEPS, params)
    with pytest.raises(ValueError):
        build_solver("PnPFlow", setup["velocity"], STEPS, {"PnPFlow": {}})  # no hidden defaults
