from __future__ import annotations

from pathlib import Path

import torch

from solvers.solver_library import check_agent_solvers

DEFAULT_FM_METHOD = "cfm"
DEFAULT_FLOW_WEIGHTS = (
    f"weights/fm_{DEFAULT_FM_METHOD}_e_1000_bs_64_lr_0.0003_seed_2_img_32_gpu_0_c_3_si_100_nc_128_rb_2/"
    "checkpoints/latest.pth.tar"
)
# Agents trained with the previous 3-solver bank are not compatible: this is a new folder.
DEFAULT_PPO_CHECKPOINT_DIR = "weights/ppo_literature_solvers"
DEFAULT_PPO_AGENT_WEIGHTS = f"{DEFAULT_PPO_CHECKPOINT_DIR}/best_agent.pt"
DEFAULT_PPO_ALGO = "PPO"
DEFAULT_POLICY_HIDDEN_DIM = 256

# Problem the agent is trained for (docs/solvers_matematica.md, section 9). The solver parameters
# in configs/solvers.json are tuned for exactly these values: re-run tune_solvers.py if they change.
DEFAULT_FLOW_STEPS = 50
DEFAULT_SAMPLING_RATIO = 0.5
DEFAULT_MEASUREMENT_NOISE_STD = 0.1

# Validation images (solver tuning, choice of best_agent.pt): CIFAR-10 test split from this index
# on. Test results must use indices below it.
DEFAULT_VAL_START_IDX = 9000


def freeze_module(module: torch.nn.Module) -> torch.nn.Module:
    """Evaluation mode. The parameters keep ``requires_grad``: the attention blocks of the U-Net
    (guided_diffusion ``checkpoint``) differentiate with respect to them inside OT-ODE's
    back-propagation and fail if they are frozen."""
    return module.eval()


def resolve_agent_checkpoint(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate

    search_dir = candidate.parent if str(candidate.parent) not in {"", "."} else Path(DEFAULT_PPO_CHECKPOINT_DIR)
    fallback_names = [
        candidate.name,
        "best_agent.pt",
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
    solver_library,
) -> dict:
    """Load an agent, after checking that it was trained with the bank of solvers ``solver_library``."""
    resolved = resolve_agent_checkpoint(checkpoint_path)
    checkpoint = torch.load(resolved, map_location=device, weights_only=True)
    check_agent_solvers(checkpoint, solver_library, resolved)
    agent.load_agent_state(checkpoint["agent_state"])
    return checkpoint
