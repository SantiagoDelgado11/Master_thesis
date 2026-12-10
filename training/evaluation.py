from __future__ import annotations

from typing import Callable, Sequence

import torch
from tqdm import tqdm

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db, ssim_value

# One letter per solver, in action order (see solvers.solver_library.SolverLibrary).
POLICY_LETTERS = {"F": 0, "D": 1, "P": 2}

ActionFn = Callable[[torch.Tensor, int], int]


def fixed_policy(spec: str, steps: int) -> ActionFn:
    """Parse a fixed policy: 'F', 'D' or 'P' (always that solver), or 'D>F@0.5'
    (FlowDPS for the first 50% of the steps, FlowerNullSpace afterwards)."""
    if ">" in spec:
        solvers, fraction = spec.split("@")
        first, second = (POLICY_LETTERS[name] for name in solvers.split(">"))
        cut = int(round(float(fraction) * steps))
        return lambda state, k: first if k < cut else second
    action = POLICY_LETTERS[spec]
    return lambda state, k: action


def compress_actions(actions: Sequence[int]) -> str:
    """Run-length summary of an episode, e.g. [0, 0, 0, 1, 1] -> 'F3 D2'."""
    letters = {index: letter for letter, index in POLICY_LETTERS.items()}
    runs: list[list] = []
    for action in actions:
        if runs and runs[-1][0] == action:
            runs[-1][1] += 1
        else:
            runs.append([action, 1])
    return " ".join(f"{letters[action]}{count}" for action, count in runs)


def agent_policy(agent: PPOAgent) -> ActionFn:
    """Deterministic (argmax) policy of a trained agent."""

    def act(state: torch.Tensor, k: int) -> int:
        with torch.no_grad():
            return agent.select_action(state.unsqueeze(0), deterministic=True).action

    return act


def evaluate_policy(
    env: FlowSolverEnv,
    act: ActionFn,
    samples: Sequence[EpisodeSample],
    seeds: Sequence[int] = (0,),
    progress: str | None = None,
) -> dict:
    """Run ``act`` on every sample with every seed and score the returned image x_N.

    The global RNG state is restored afterwards, so calling this during training does not change
    the training trajectory. ``progress`` is the label of an optional (transient) tqdm bar.
    Different policies consume the random stream differently, so compare
    them over several seeds: a single seed moves the PSNR of one image by a few tenths of a dB.
    """
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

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
                torch.manual_seed(1000 * int(seed) + i)
                state = env.reset(sample)
                done, episode_actions = False, []
                while not done:
                    action = int(act(state, len(episode_actions)))
                    state, _, done, _ = env.step(action)
                    episode_actions.append(action)
                psnr[i, j] = psnr_db(env.x_current, env.x_true)
                ssim[i, j] = ssim_value(env.x_current, env.x_true)
                actions.append(episode_actions)
                bar.update(1)
    finally:
        bar.close()
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

    return {
        "psnr": float(psnr.mean()),
        "ssim": float(ssim.mean()),
        "psnr_std_images": float(psnr.mean(dim=1).std(unbiased=False)),
        "psnr_std_seeds": float(psnr.std(dim=1, unbiased=False).mean()),
        "actions": actions,
    }
