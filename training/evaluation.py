from __future__ import annotations

from typing import Callable, Sequence

import torch
from tqdm import tqdm

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db, ssim_value
from solvers.solver_library import SOLVER_LETTERS

# One letter per solver, in action order: P PnPFlow, F Flower, O OTODE, G FIG, C FlowChef.
POLICY_LETTERS = SOLVER_LETTERS

# (state, action mask, step index) -> action
ActionFn = Callable[[torch.Tensor, torch.Tensor, int], int]


def episode_seed(seed: int, image_index: int) -> int:
    """Seed of the episode of image ``image_index`` in repetition ``seed`` (same for every policy)."""
    return 1000 * int(seed) + int(image_index)


def fixed_policy(spec: str, steps: int) -> ActionFn:
    """Parse a fixed policy: one letter (always that solver) or 'F>O@0.5' (Flower for the first
    50% of the steps, OT-ODE afterwards). The policy fails if it asks for a masked action."""
    if ">" in spec:
        solvers, fraction = spec.split("@")
        first, second = (POLICY_LETTERS[name] for name in solvers.split(">"))
        cut = int(round(float(fraction) * steps))
        return lambda state, mask, k: first if k < cut else second
    action = POLICY_LETTERS[spec]
    return lambda state, mask, k: action


def compress_actions(actions: Sequence[int]) -> str:
    """Run-length summary of an episode, e.g. [1, 1, 1, 2, 2] -> 'F3 O2'."""
    letters = {index: letter for letter, index in POLICY_LETTERS.items()}
    runs: list[list] = []
    for action in actions:
        if runs and runs[-1][0] == action:
            runs[-1][1] += 1
        else:
            runs.append([action, 1])
    return " ".join(f"{letters[action]}{count}" for action, count in runs)


def agent_policy(agent: PPOAgent) -> ActionFn:
    """Deterministic policy of a trained agent: argmax over the allowed actions."""

    def act(state: torch.Tensor, mask: torch.Tensor, k: int) -> int:
        with torch.no_grad():
            return agent.select_action(state.unsqueeze(0), mask.unsqueeze(0), deterministic=True).action

    return act


def _summary(psnr: torch.Tensor, ssim: torch.Tensor) -> dict:
    return {
        "psnr": float(psnr.mean()),
        "ssim": float(ssim.mean()),
        "psnr_std_images": float(psnr.mean(dim=1).std(unbiased=False)),
        "psnr_std_seeds": float(psnr.std(dim=1, unbiased=False).mean()),
    }


def evaluate_policy(
    env: FlowSolverEnv,
    act: ActionFn,
    samples: Sequence[EpisodeSample],
    seeds: Sequence[int] = (0,),
    progress: str | None = None,
) -> dict:
    """Run ``act`` on every sample with every seed and score the returned image x_N.

    Episode (i, seed) always has the same measurements, the same x_0 and the same noise stream
    (``episode_seed``), whatever the policy, so policies are compared on paired episodes. The
    environment draws from its own generators: the global RNG is not touched.
    ``progress`` is the label of an optional (transient) tqdm bar.
    """
    psnr = torch.zeros(len(samples), len(seeds))
    ssim = torch.zeros(len(samples), len(seeds))
    actions: list[list[int]] = []
    bar = tqdm(
        total=len(samples) * len(seeds),
        desc=progress or "",
        unit="ep",
        leave=False,
        dynamic_ncols=True,
        disable=progress is None,
    )
    try:
        for i, sample in enumerate(samples):
            for j, seed in enumerate(seeds):
                state, mask = env.reset(sample, seed=episode_seed(seed, i))
                done, episode_actions = False, []
                while not done:
                    action = int(act(state, mask, len(episode_actions)))
                    state, mask, _, done, _ = env.step(action)
                    episode_actions.append(action)
                psnr[i, j] = psnr_db(env.x_current, env.x_true)
                ssim[i, j] = ssim_value(env.x_current, env.x_true)
                actions.append(episode_actions)
                bar.update(1)
    finally:
        bar.close()

    return {**_summary(psnr, ssim), "actions": actions}


def evaluate_fixed_solver(
    env: FlowSolverEnv,
    action: int,
    samples: Sequence[EpisodeSample],
    seeds: Sequence[int] = (0,),
    progress: str | None = None,
) -> dict:
    """Score one solver used alone, as published, on the same episodes as ``evaluate_policy``.

    For the solvers that are available from t = 0 this is the episode in which the agent always
    picks that action. OT-ODE is masked before t0, so alone it starts from
    x_{t0} = t0 A^T y + (1 - t0) x_0 (``FlowSolver.initial_state``).
    """
    psnr = torch.zeros(len(samples), len(seeds))
    ssim = torch.zeros(len(samples), len(seeds))
    bar = tqdm(
        total=len(samples) * len(seeds),
        desc=progress or "",
        unit="ep",
        leave=False,
        dynamic_ncols=True,
        disable=progress is None,
    )
    try:
        for i, sample in enumerate(samples):
            for j, seed in enumerate(seeds):
                env.begin_episode(sample, seed=episode_seed(seed, i))
                x = env.run_fixed(action)
                psnr[i, j] = psnr_db(x, env.x_true)
                ssim[i, j] = ssim_value(x, env.x_true)
                bar.update(1)
    finally:
        bar.close()

    return _summary(psnr, ssim)
