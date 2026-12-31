from __future__ import annotations

from itertools import groupby
from typing import Callable, Sequence

import torch
from tqdm import tqdm

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import batch_metrics, psnr_db, ssim_value
from solvers.base_flow_solver import FlowSolver, LinearProblem, run_fixed
from solvers.solver_library import SOLVER_CLASSES, SOLVER_LETTERS

# (state, action mask, step index) -> action
ActionFn = Callable[[torch.Tensor, torch.Tensor, int], int]


def episode_seed(seed: int, image_index: int) -> int:
    """Seed of the episode of image ``image_index`` in repetition ``seed`` (same for every policy)."""
    return 1000 * int(seed) + int(image_index)


def parse_schedule(spec: str, steps: int) -> list[int]:
    """Action of every step of a fixed policy (P PnPFlow, F Flower, O OTODE, G FIG, C FlowChef):

        'G'            that solver at every step
        'F>O@0.5'      Flower for the first 50% of the steps, OT-ODE afterwards
        'G45 F4 G1'    run lengths, as ``compress_actions`` writes them (they must add up to ``steps``)
    """
    spec = spec.strip()
    try:
        if ">" in spec:
            solvers, fraction = spec.split("@")
            first, second = (SOLVER_LETTERS[name.strip()] for name in solvers.split(">"))
            cut = int(round(float(fraction) * steps))
            schedule = [first] * cut + [second] * (steps - cut)
        elif spec in SOLVER_LETTERS:
            schedule = [SOLVER_LETTERS[spec]] * steps
        else:
            schedule = [SOLVER_LETTERS[run[0]] for run in spec.split() for _ in range(int(run[1:]))]
    except (KeyError, ValueError, IndexError):
        raise ValueError(f"Cannot read the policy '{spec}'. Examples: 'G', 'F>O@0.5', 'G45 F4 G1'.") from None
    if len(schedule) != steps:
        raise ValueError(f"The policy '{spec}' covers {len(schedule)} steps and the flow has {steps}.")
    return schedule


def fixed_policy(spec: str, steps: int) -> ActionFn:
    """Policy that follows ``parse_schedule(spec, steps)``. It fails if it asks for a masked action."""
    schedule = parse_schedule(spec, steps)
    return lambda state, mask, k: schedule[k]


def compress_actions(actions: Sequence[int]) -> str:
    """Run-length summary of an episode, e.g. [1, 1, 1, 2, 2] -> 'F3 O2'."""
    return " ".join(f"{SOLVER_CLASSES[action].letter}{len(list(run))}" for action, run in groupby(actions))


def agent_policy(agent: PPOAgent) -> ActionFn:
    """Deterministic policy of a trained agent: argmax over the allowed actions."""

    def act(state: torch.Tensor, mask: torch.Tensor, k: int) -> int:
        with torch.no_grad():
            return agent.select_action(state.unsqueeze(0), mask.unsqueeze(0), deterministic=True).action

    return act


def _evaluate(
    episode: Callable[[EpisodeSample, int], torch.Tensor],
    env: FlowSolverEnv,
    samples: Sequence[EpisodeSample],
    seeds: Sequence[int],
    progress: str | None,
) -> dict:
    """Score the image returned by ``episode(sample, episode seed)`` for every sample and seed."""
    psnr = torch.zeros(len(samples), len(seeds))
    ssim = torch.zeros(len(samples), len(seeds))
    with tqdm(
        total=len(samples) * len(seeds),
        desc=progress or "",
        unit="ep",
        leave=False,
        dynamic_ncols=True,
        disable=progress is None,
    ) as bar:
        for i, sample in enumerate(samples):
            for j, seed in enumerate(seeds):
                x = episode(sample, episode_seed(seed, i))
                psnr[i, j] = psnr_db(x, env.x_true)
                ssim[i, j] = ssim_value(x, env.x_true)
                bar.update(1)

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
    actions: list[list[int]] = []

    def episode(sample: EpisodeSample, seed: int) -> torch.Tensor:
        state, mask = env.reset(sample, seed=seed)
        done, episode_actions = False, []
        while not done:
            action = int(act(state, mask, len(episode_actions)))
            state, mask, _, done, _ = env.step(action)
            episode_actions.append(action)
        actions.append(episode_actions)
        return env.x_current

    return {**_evaluate(episode, env, samples, seeds, progress), "actions": actions}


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

    def episode(sample: EpisodeSample, seed: int) -> torch.Tensor:
        env.begin_episode(sample, seed=seed)
        return env.run_fixed(action)

    return _evaluate(episode, env, samples, seeds, progress)


class EpisodeBatch:
    """The episodes of ``evaluate_policy`` for ``samples``, stacked in one batch, for policies that
    do not look at the state (a fixed list of actions).

    Episode i has the measurements, the x_0 and the noise stream of
    ``env.reset(samples[i], seed=episode_seed(seed, first_index + i))``, so the images are the ones
    ``evaluate_policy`` and ``evaluate_fixed_solver`` return, up to floating point. The network is
    evaluated once per step for the whole batch instead of once per image, which is what makes it
    affordable to try hundreds of schedules.
    """

    def __init__(self, env: FlowSolverEnv, samples: Sequence[EpisodeSample], seed: int = 0, first_index: int = 0) -> None:
        if len({sample.noise_std for sample in samples}) != 1:
            raise ValueError("EpisodeBatch needs samples with the same noise level.")
        self.env = env
        self.seeds = [episode_seed(seed, first_index + i) for i in range(len(samples))]
        measurements, sources = [], []
        for sample, sample_seed in zip(samples, self.seeds):
            env.begin_episode(sample, seed=sample_seed)  # the environment draws y and x_0: no second recipe here
            measurements.append(env.problem.y)
            sources.append(env.x0)
        self.x_true = torch.cat([sample.x_true.to(env.device) for sample in samples])
        self.x0 = torch.cat(sources)
        self.problem = LinearProblem(
            A=env.operator.forward_pass,
            At=env.operator.transpose_pass,
            y=torch.cat(measurements),
            sigma_n=samples[0].noise_std,
        )

    def _generators(self) -> list[torch.Generator]:
        """One noise stream per episode, the one ``FlowSolverEnv`` gives it (episode seed + 1)."""
        return [torch.Generator(device=self.env.device).manual_seed(seed + 1) for seed in self.seeds]

    def _solver(self, entry: int | FlowSolver) -> FlowSolver:
        return entry if isinstance(entry, FlowSolver) else self.env.solver_library.get_solver(entry)

    def run(self, schedule: Sequence[int | FlowSolver]) -> torch.Tensor:
        """Images returned when ``schedule[k]`` (an action of the bank, or any solver) is applied at step k."""
        if len(schedule) != self.env.max_steps:
            raise ValueError(f"The schedule has {len(schedule)} steps and the flow has {self.env.max_steps}.")
        generators = self._generators()
        x = self.x0
        for k, entry in enumerate(schedule):
            solver = self._solver(entry)
            if not solver.available(solver.time(k)):
                raise ValueError(f"{solver.name} is masked at step {k} (t = {solver.time(k):.3f}).")
            x = solver.step(x, k, self.problem, generator=generators).detach()
        return x

    def run_alone(self, entry: int | FlowSolver) -> torch.Tensor:
        """One solver alone, as published (``run_fixed``): OT-ODE then starts at t0."""
        return run_fixed(self._solver(entry), self.problem, self.x0, generator=self._generators())

    def metrics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-image PSNR (dB) and SSIM of the images ``x``."""
        return batch_metrics(x, self.x_true)
