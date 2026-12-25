"""Bank of flow-matching solvers (the agent's actions), one module per solver.

    from solvers import Flower
    x = Flower(model, steps=50, gamma=0).reconstruct(y, operator, sigma_n=0.1)

Math and sources: docs/solvers_matematica.md. Action order and parameters: solvers/solver_library.py
and configs/solvers.json.
"""

from solvers.base_flow_solver import FlowSolver, LinearProblem, action_mask, check_operator, run_fixed, run_steps
from solvers.fig_solver import FIG
from solvers.flowchef_solver import FlowChef
from solvers.flower_solver import Flower
from solvers.otode_solver import OTODE
from solvers.pnpflow_solver import PnPFlow
from solvers.solver_library import (
    DEFAULT_SOLVER_CONFIG,
    SOLVER_CLASSES,
    SOLVER_NAMES,
    SolverLibrary,
    build_solver,
    build_solver_library,
    load_solver_config,
)

__all__ = [
    "DEFAULT_SOLVER_CONFIG",
    "FIG",
    "OTODE",
    "SOLVER_CLASSES",
    "SOLVER_NAMES",
    "Flower",
    "FlowChef",
    "FlowSolver",
    "LinearProblem",
    "PnPFlow",
    "SolverLibrary",
    "action_mask",
    "build_solver",
    "build_solver_library",
    "check_operator",
    "load_solver_config",
    "run_fixed",
    "run_steps",
]
