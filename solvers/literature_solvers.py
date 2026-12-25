"""The five published solvers of the bank, in one import (docs/solvers_matematica.md).

Each solver lives in its own module; this one only gathers them.

    action  solver    module                      source
    0       PnPFlow   solvers/pnpflow_solver.py   Martin et al., ICLR 2025 (arXiv:2410.02423)
    1       Flower    solvers/flower_solver.py    Pourya et al., ICLR 2026 (arXiv:2509.26287)
    2       OTODE     solvers/otode_solver.py     Pokle et al., TMLR 2024 (arXiv:2310.04432)
    3       FIG       solvers/fig_solver.py       Yan et al., ICLR 2025, authors' code
    4       FlowChef  solvers/flowchef_solver.py  Patel et al., ICCV 2025 (arXiv:2412.00100)

Shared pieces (problem, estimators, ``check_operator``, base class, ``action_mask``, ``run_fixed``):
solvers/base_flow_solver.py.
"""

from solvers.base_flow_solver import (
    FlowSolver,
    LinearMap,
    LinearProblem,
    Tensor,
    Velocity,
    action_mask,
    check_operator,
    posterior_variance,
    predict_x0,
    predict_x1,
    randn_like,
    run_fixed,
    run_steps,
)
from solvers.fig_solver import FIG
from solvers.flowchef_solver import FlowChef
from solvers.flower_solver import Flower
from solvers.otode_solver import OTODE
from solvers.pnpflow_solver import PnPFlow

__all__ = [
    "FIG",
    "OTODE",
    "Flower",
    "FlowChef",
    "FlowSolver",
    "LinearMap",
    "LinearProblem",
    "PnPFlow",
    "Tensor",
    "Velocity",
    "action_mask",
    "check_operator",
    "posterior_variance",
    "predict_x0",
    "predict_x1",
    "randn_like",
    "run_fixed",
    "run_steps",
]
