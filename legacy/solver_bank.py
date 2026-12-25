"""Previous 3-solver bank (FlowerNullSpace, FlowDPS, PnPFlow) with the parameters it was used with.

Kept only to reproduce earlier results; see legacy/README.md.
"""

from __future__ import annotations

import torch

from legacy.solvers.flowdps_solver import FlowDPSSolver
from legacy.solvers.flower_nullspace_solver import FlowerNullSpaceSolver
from legacy.solvers.pnpflow_solver import PnPFlowSolver
from legacy.solvers.solver_library import SolverLibrary

LEGACY_SOLVER_NAMES = ["FlowerNullSpace", "FlowDPS", "PnPFlow"]
LEGACY_FLOW_STEPS = 100
LEGACY_FLOWER_ETA = 1.0
# Guidance *rate*: the per-step size is zeta / N. 6.0 was the best of {3, 6, 12.5, 25, 50}
# with N = 100, gamma = 0.5.
LEGACY_FLOWDPS_ZETA = 6.0
LEGACY_PNPFLOW_LAMBDA = 1.0
LEGACY_PNPFLOW_NOISE_LEVEL = 0.0
LEGACY_PNPFLOW_ZETA = 0.3


def build_legacy_solver_library(
    model: torch.nn.Module,
    device: str | torch.device,
    image_size: int,
    channels: int,
    flow_steps: int = LEGACY_FLOW_STEPS,
    flower_eta: float = LEGACY_FLOWER_ETA,
    flowdps_zeta: float = LEGACY_FLOWDPS_ZETA,
    pnpflow_lambda: float = LEGACY_PNPFLOW_LAMBDA,
    pnpflow_noise_level_img: float = LEGACY_PNPFLOW_NOISE_LEVEL,
    pnpflow_zeta: float = LEGACY_PNPFLOW_ZETA,
) -> SolverLibrary:
    return SolverLibrary(
        pnpflow_solver=PnPFlowSolver(
            model=model,
            device=device,
            img_size=image_size,
            channels=channels,
            steps=flow_steps,
            lambda_=pnpflow_lambda,
            noise_level_img=pnpflow_noise_level_img,
            zeta=pnpflow_zeta,
        ),
        flowdps_solver=FlowDPSSolver(
            model=model,
            device=device,
            img_size=image_size,
            channels=channels,
            steps=flow_steps,
            zeta=flowdps_zeta,
            clip_denoised=False,
        ),
        flower_solver=FlowerNullSpaceSolver(
            model=model,
            device=device,
            img_size=image_size,
            channels=channels,
            steps=flow_steps,
            eta=flower_eta,
        ),
    )
