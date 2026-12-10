from __future__ import annotations

from pathlib import Path

import torch

from solvers.flowdps_solver import FlowDPSSolver
from solvers.flower_nullspace_solver import FlowerNullSpaceSolver
from solvers.pnpflow_solver import PnPFlowSolver
from solvers.solver_library import SolverLibrary


DEFAULT_FM_METHOD = "cfm"
DEFAULT_FLOW_WEIGHTS = (
    f"weights/fm_{DEFAULT_FM_METHOD}_e_1000_bs_64_lr_0.0003_seed_2_img_32_gpu_0_c_3_si_100/"
    "checkpoints/latest.pth.tar"
)
DEFAULT_PPO_CHECKPOINT_DIR = "weights/ppo_flow_solver_selector"
DEFAULT_PPO_AGENT_WEIGHTS = f"{DEFAULT_PPO_CHECKPOINT_DIR}/best_agent.pt"
DEFAULT_PPO_ALGO = "PPO"
# One agent decision per step: 100 steps keep PPO episodes short (and each one also runs the
# fixed-solver baseline). Standalone solvers can still be run with more steps.
DEFAULT_FLOW_STEPS = 100
DEFAULT_POLICY_HIDDEN_DIM = 256

DEFAULT_FLOWER_ETA = 1.0
# Guidance *rate*: the per-step size is zeta / N, so the total guidance does not depend on N.
# 6.0 was the best of {3, 6, 12.5, 25, 50} with N = 100, gamma = 0.5 (re-tune if those change).
DEFAULT_FLOWDPS_ZETA = 6.0
DEFAULT_PNPFLOW_LAMBDA = 1.0
DEFAULT_PNPFLOW_NOISE_LEVEL = 0.0
# With noiseless measurements the PnPFlow prox is the same projection FlowerNullSpace uses, so the
# two actions differ only in how much fresh noise is injected: zeta = 0.3 here vs eta^2 = 1 there.
DEFAULT_PNPFLOW_ZETA = 0.3

SOLVER_NAMES = ["FlowerNullSpace", "FlowDPS", "PnPFlow"]


def freeze_module(module: torch.nn.Module) -> torch.nn.Module:
    module.eval()
    return module


def resolve_agent_checkpoint(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate

    search_dir = candidate.parent if str(candidate.parent) not in {"", "."} else Path(DEFAULT_PPO_CHECKPOINT_DIR)
    fallback_names = [
        candidate.name,
        "best_agent.pt",
        "latest_agent.pt",
        "best.pt",
        "latest.pt",
    ]
    for name in fallback_names:
        fallback = search_dir / name
        if fallback.exists():
            return fallback

    raise FileNotFoundError(
        f"PPO agent checkpoint not found at '{candidate}'. "
        f"Expected one of: {', '.join(str(search_dir / name) for name in fallback_names)}"
    )


def load_agent_checkpoint(
    agent: torch.nn.Module,
    checkpoint_path: str | Path,
    device: str | torch.device,
) -> dict:
    resolved = resolve_agent_checkpoint(checkpoint_path)
    checkpoint = torch.load(resolved, map_location=device, weights_only=True)
    state_dict = checkpoint["agent_state"] if isinstance(checkpoint, dict) and "agent_state" in checkpoint else checkpoint
    agent.load_state_dict(state_dict)
    return checkpoint if isinstance(checkpoint, dict) else {"agent_state": state_dict, "path": str(resolved)}


def build_solver_library(
    model: torch.nn.Module,
    device: str | torch.device,
    image_size: int,
    channels: int,
    flow_steps: int = DEFAULT_FLOW_STEPS,
    flower_eta: float = DEFAULT_FLOWER_ETA,
    flowdps_zeta: float = DEFAULT_FLOWDPS_ZETA,
    pnpflow_lambda: float = DEFAULT_PNPFLOW_LAMBDA,
    pnpflow_noise_level_img: float = DEFAULT_PNPFLOW_NOISE_LEVEL,
    pnpflow_zeta: float = DEFAULT_PNPFLOW_ZETA,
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
