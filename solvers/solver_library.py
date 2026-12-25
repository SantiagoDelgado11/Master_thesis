"""Single registry of the agent's actions and of their parameters.

The action order is the one of ``docs/solvers_matematica.md``. Parameters come from a
configuration file (``configs/solvers.json``): the solvers have no default values.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from solvers.base_flow_solver import FlowSolver, LinearProblem, action_mask
from solvers.fig_solver import FIG
from solvers.flowchef_solver import FlowChef
from solvers.flower_solver import Flower
from solvers.otode_solver import OTODE
from solvers.pnpflow_solver import PnPFlow

# Action index -> solver. Do not reorder: agent checkpoints depend on it.
SOLVER_CLASSES: tuple[type[FlowSolver], ...] = (PnPFlow, Flower, OTODE, FIG, FlowChef)
SOLVER_NAMES: list[str] = [cls.name for cls in SOLVER_CLASSES]
SOLVER_LETTERS: dict[str, int] = {cls.letter: action for action, cls in enumerate(SOLVER_CLASSES)}

DEFAULT_SOLVER_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "solvers.json")


def validate_solver_params(solver_params: dict) -> None:
    """Every solver of the bank must be listed with exactly its own parameters."""
    if list(solver_params) != SOLVER_NAMES:
        raise ValueError(f"Solver config must list {SOLVER_NAMES} in this order, got {list(solver_params)}.")
    for cls in SOLVER_CLASSES:
        given = solver_params[cls.name]
        if sorted(given) != sorted(cls.param_names):
            raise ValueError(
                f"{cls.name}: expected parameters {list(cls.param_names)}, got {sorted(given)}."
            )


def load_solver_config(path: str | Path = DEFAULT_SOLVER_CONFIG) -> dict:
    """Read ``{"tuned_for": {...} | null, "solvers": {name: {param: value}}}``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Solver configuration not found: {path}. Run tune_solvers.py --write_config to create it."
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_solver_params(config["solvers"])
    return config


def tuning_mismatches(config: dict, **settings) -> list[str]:
    """Settings (flow_steps, sampling_ratio, ...) that differ from the ones the parameters were tuned for.

    A configuration without ``tuned_for`` holds initial values that were never tuned: that is reported too.
    """
    tuned_for = config.get("tuned_for")
    if not tuned_for:
        return ["initial values, never tuned on validation"]
    return [
        f"{key}: tuned for {tuned_for[key]!r}, running with {value!r}"
        for key, value in settings.items()
        if key in tuned_for and tuned_for[key] != value
    ]


class SolverLibrary:
    """The bank of solvers = the discrete action space of the agent."""

    def __init__(self, solvers: list[FlowSolver], model: torch.nn.Module) -> None:
        names = [solver.name for solver in solvers]
        if names != SOLVER_NAMES:
            raise ValueError(f"Expected solvers {SOLVER_NAMES} in this order, got {names}.")
        if len({solver.steps for solver in solvers}) != 1:
            raise ValueError("All solvers must share the same time grid.")
        self.solvers = list(solvers)
        self.model = model
        self.steps = solvers[0].steps

    @property
    def action_dim(self) -> int:
        return len(self.solvers)

    @property
    def solver_names(self) -> list[str]:
        return [solver.name for solver in self.solvers]

    def get_solver(self, action: int) -> FlowSolver:
        if not 0 <= int(action) < self.action_dim:
            raise ValueError(f"Invalid action {action}. Expected 0..{self.action_dim - 1}.")
        return self.solvers[int(action)]

    def action_mask(self, t: float) -> torch.Tensor:
        return action_mask(self.solvers, t)

    def step(
        self,
        action: int,
        x: torch.Tensor,
        k: int,
        problem: LinearProblem,
        v: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.get_solver(action).step(x, k, problem, v=v, generator=generator)

    def describe(self) -> dict:
        """What an agent checkpoint needs to know about its action space."""
        return {"flow_steps": self.steps, "solvers": [solver.describe() for solver in self.solvers]}


def build_solver_library(model: torch.nn.Module, flow_steps: int, solver_params: dict) -> SolverLibrary:
    """``solver_params``: {solver name: {parameter: value}}, e.g. ``load_solver_config(...)["solvers"]``."""
    validate_solver_params(solver_params)
    solvers = [cls(model, flow_steps, **solver_params[cls.name]) for cls in SOLVER_CLASSES]
    return SolverLibrary(solvers, model)


def build_solver(
    name: str,
    model: torch.nn.Module,
    flow_steps: int,
    solver_params: dict | None = None,
) -> FlowSolver:
    """One solver of the bank by name. Without ``solver_params`` its parameters are read from
    configs/solvers.json; with it, ``solver_params[name]`` is used."""
    if name not in SOLVER_NAMES:
        raise ValueError(f"Unknown solver '{name}'. Expected one of {SOLVER_NAMES}.")
    if solver_params is None:
        solver_params = load_solver_config()["solvers"]
    cls = SOLVER_CLASSES[SOLVER_NAMES.index(name)]
    given = solver_params[name]
    if sorted(given) != sorted(cls.param_names):
        raise ValueError(f"{name}: expected parameters {list(cls.param_names)}, got {sorted(given)}.")
    return cls(model, flow_steps, **given)


def check_agent_solvers(checkpoint: dict, library: SolverLibrary, path: str | Path) -> None:
    """Refuse to use an agent with a bank of solvers different from the one it was trained with."""
    saved = checkpoint.get("solver_bank") if isinstance(checkpoint, dict) else None
    if saved is None:
        raise RuntimeError(
            f"{path} does not record its bank of solvers: it was written for the previous 3-solver "
            "bank and is not compatible with this one. Train a new agent in a new folder."
        )
    if saved != library.describe():
        raise RuntimeError(
            f"{path} was trained with a different bank of solvers.\n  checkpoint: {saved}\n"
            f"  current   : {library.describe()}"
        )
