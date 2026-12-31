"""Fixed mixes of solvers, without an agent: how much a schedule can gain over the best solver alone.

Everything here runs open-loop schedules (the action of each step is decided beforehand) on the
episodes of ``FlowSolverEnv``, in batches (``EpisodeBatch``). Two policies are always compared on
the same episodes, so the difference per image is free of the image difficulty and of the noise
draw, and gains of a few hundredths of dB can be told apart from zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from environment.flow_env import EpisodeSample, FlowSolverEnv
from solvers.base_flow_solver import FlowSolver
from training.evaluation import EpisodeBatch


@dataclass(frozen=True)
class Entry:
    """A solver a schedule may use: one of the bank (``action`` is its index) or a variant of one
    of them with other parameters (``action`` is None: the agent cannot pick it)."""

    label: str
    solver: FlowSolver
    action: int | None = None


class ScheduleBench:
    """Per-image PSNR and SSIM of schedules on a fixed set of episodes. Results are cached."""

    def __init__(
        self,
        env: FlowSolverEnv,
        samples: Sequence[EpisodeSample],
        entries: Sequence[Entry],
        seed: int = 0,
        batch_size: int = 64,
    ) -> None:
        self.entries = list(entries)
        self.steps = env.max_steps
        self.batches = [
            EpisodeBatch(env, samples[start : start + batch_size], seed=seed, first_index=start)
            for start in range(0, len(samples), batch_size)
        ]
        self.cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.runs = 0

    def _score(self, key: tuple, reconstruct: Callable[[EpisodeBatch], torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if key not in self.cache:
            metrics = [batch.metrics(reconstruct(batch)) for batch in self.batches]
            self.cache[key] = (torch.cat([m[0] for m in metrics]), torch.cat([m[1] for m in metrics]))
            self.runs += 1
        return self.cache[key]

    def alone(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Entry ``index`` used alone, as published (OT-ODE starts at t0)."""
        solver = self.entries[index].solver
        if solver.reuses_velocity:  # it starts at k = 0 from x_0: the same as the constant schedule
            return self.run([index] * self.steps)
        return self._score(("alone", index), lambda batch: batch.run_alone(solver))

    def run(self, schedule: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """``schedule[k]`` is the entry applied at step k."""
        solvers = [self.entries[index].solver for index in schedule]
        return self._score(tuple(schedule), lambda batch: batch.run(solvers))


def paired_gain(candidate: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Mean and standard error of the per-image difference between two policies on the same episodes."""
    difference = (candidate - reference).double()
    n = difference.numel()
    stderr = float(difference.std(unbiased=True) / math.sqrt(n)) if n > 1 else float("inf")
    return float(difference.mean()), stderr


def is_clear_gain(mean: float, stderr: float, min_gain: float) -> bool:
    """A gain counts only if it is above two standard errors and above ``min_gain``."""
    return mean > max(2.0 * stderr, min_gain)


def describe(schedule: Sequence[int], entries: Sequence[Entry]) -> str:
    """Run lengths, e.g. 'G45 F4 G1' (what ``parse_schedule`` reads when only the bank is used)."""
    runs, start = [], 0
    for k in range(1, len(schedule) + 1):
        if k == len(schedule) or schedule[k] != schedule[start]:
            runs.append(f"{entries[schedule[start]].label}{k - start}")
            start = k
    return " ".join(runs)


def allowed(entry: Entry, first_step: int, last_step: int) -> bool:
    """Whether the entry may be applied at every step of [first_step, last_step)."""
    return all(entry.solver.available(entry.solver.time(k)) for k in range(first_step, last_step))


def two_phase_policies(
    bench: ScheduleBench,
    candidates: Sequence[int],
    cuts: Sequence[int],
    reference: torch.Tensor,
) -> list[dict]:
    """Every policy 'X for the first ``cut`` steps, Y afterwards', with its paired gain over ``reference``."""
    rows = []
    for first in candidates:
        for second in candidates:
            if first == second:
                continue
            for cut in cuts:
                if not (allowed(bench.entries[first], 0, cut) and allowed(bench.entries[second], cut, bench.steps)):
                    continue
                schedule = [first] * cut + [second] * (bench.steps - cut)
                psnr, _ = bench.run(schedule)
                gain, stderr = paired_gain(psnr, reference)
                rows.append({"first": first, "second": second, "cut": cut, "schedule": schedule, "gain": gain, "stderr": stderr})
    return rows


def coordinate_search(
    bench: ScheduleBench,
    start: Sequence[int],
    bounds: Sequence[int],
    candidates: Sequence[int],
    min_gain: float = 0.005,
    sweeps: int = 3,
    log: Callable[[str], None] | None = None,
) -> list[int]:
    """Improve a schedule one segment at a time.

    ``bounds`` cuts the flow into segments [bounds[i], bounds[i + 1]). For each segment every
    entry of ``candidates`` is tried in place of the current one, the rest of the schedule
    unchanged, and the best one is kept if its gain is clear (``is_clear_gain``). The sweeps stop
    when a whole pass changes nothing.
    """
    schedule = list(start)
    current, _ = bench.run(schedule)
    for sweep in range(1, sweeps + 1):
        changed = False
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            best_gain, best_entry = 0.0, None
            for index in candidates:
                if all(action == index for action in schedule[lo:hi]) or not allowed(bench.entries[index], lo, hi):
                    continue
                psnr, _ = bench.run(schedule[:lo] + [index] * (hi - lo) + schedule[hi:])
                gain, stderr = paired_gain(psnr, current)
                if gain > best_gain and is_clear_gain(gain, stderr, min_gain):
                    best_gain, best_entry = gain, index
            if best_entry is not None:
                schedule = schedule[:lo] + [best_entry] * (hi - lo) + schedule[hi:]
                current, _ = bench.run(schedule)
                changed = True
                if log is not None:
                    log(
                        f"  sweep {sweep}, steps {lo}-{hi - 1} -> {bench.entries[best_entry].label}: "
                        f"{best_gain:+.3f} dB, now {describe(schedule, bench.entries)} ({float(current.mean()):.3f} dB)"
                    )
        if not changed:
            break
    return schedule
