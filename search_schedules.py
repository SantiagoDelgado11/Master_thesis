"""Does any fixed mix of the solvers beat the best solver alone? Measure it before training the agent.

    python search_schedules.py --weights <ckpt>

The agent can only beat the best fixed solver if some sequence of solvers does. This script looks
for one directly, without an agent, on paired episodes (same measurements, same x_0 and same noise
for every policy, as in ``FlowSolverEnv``):

    1. each solver alone, as published;
    2. every two-phase policy "X for the first steps, Y afterwards";
    3. a search segment by segment from the best policy so far: a segment changes solver only if
       the gain over the same episodes is clear (above two standard errors and above --min_gain);
    4. the mix that comes out is scored against the best fixed solver on images the search did
       not see. If it does not hold there, the answer is the best fixed solver.

Written to --output_dir (default results/schedule_search):

    search.json   everything above; ``best_policy`` is the policy to start the agent from:
                  python run_training.py --weights <ckpt> --init_policy results/schedule_search/search.json

``--extra`` adds variants of the solvers with other parameters (e.g. "FIG:c=1.5,K=1"
"FIG:c=6,K=1") to a second search. The agent cannot pick them: the result says how much room there
would be if its actions also set the strength of the solver.

Images: validation images only (CIFAR-10: test split from index 9000; the search uses the ones
from --search_start_idx and the check the first --confirm_images, which are the ones
run_training.py validates on). Policy syntax: see evaluate_fixed_policies.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()  # before anything imports torchvision (torchmetrics does)

from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.state_builder import StateBuilder
from solvers.solver_library import (
    DEFAULT_SOLVER_CONFIG,
    SOLVER_CLASSES,
    SOLVER_NAMES,
    build_solver_library,
    load_solver_config,
    tuning_mismatches,
)
from training.schedule_search import (
    Entry,
    ScheduleBench,
    coordinate_search,
    describe,
    is_clear_gain,
    paired_gain,
    two_phase_policies,
)
from utils.datasets import add_dataset_arguments, load_split, validation_start
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_MEASUREMENT_NOISE_STD,
    DEFAULT_SAMPLING_RATIO,
    freeze_module,
)
from utils.SPC_model import build_spc_operator

# Where a policy may change solver, as fractions of the flow (steps 1, 2, 5, ... of 50): finer at
# both ends, where a single step can matter.
CUT_FRACTIONS = [0.02, 0.04, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.96, 0.98]
SEGMENT_FRACTIONS = [0.04, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96, 0.98]


def step_grid(fractions: list[float], steps: int) -> list[int]:
    return sorted({round(fraction * steps) for fraction in fractions} - {0, steps})


def parse_extra(spec: str, model, steps: int) -> Entry:
    """'FIG:c=1.5,K=1' -> that solver with those parameters, labelled 'G[c=1.5,K=1]'."""
    try:
        name, assignments = spec.split(":")
        cls = SOLVER_CLASSES[SOLVER_NAMES.index(name)]
        params = {}
        for assignment in assignments.split(","):
            key, value = assignment.split("=")
            params[key.strip()] = float(value) if "." in value or "e" in value.lower() else int(value)
        return Entry(f"{cls.letter}[{assignments.replace(' ', '')}]", cls(model, steps, **params))
    except (ValueError, TypeError) as error:
        raise SystemExit(f"--extra '{spec}': {error}. Expected e.g. 'FIG:c=1.5,K=1' with solvers {SOLVER_NAMES}.")


def load_samples(dataset, first: int, count: int, device, noise_std: float, what: str) -> list[EpisodeSample]:
    if first + count > len(dataset):
        raise SystemExit(
            f"The {what} images [{first}, {first + count}) do not fit in the split ({len(dataset)} images): "
            "change --search_start_idx, --num_images or --confirm_images."
        )
    return [EpisodeSample((dataset[i][0][None] * 2 - 1).to(device), noise_std=noise_std) for i in range(first, first + count)]


def main(opt) -> None:
    use_cuda = torch.cuda.is_available() and str(opt.device).startswith("cuda")
    device = torch.device(f"cuda:{opt.gpu_id}" if use_cuda else "cpu")
    say = lambda message="": print(message, flush=True)  # noqa: E731

    model = freeze_module(load_velocity_model(opt.weights, image_size=opt.image_size, device=device))
    dataset = load_split(opt.dataset, opt.data_dir, "val", opt.image_size)
    if opt.val_start_idx is None:
        opt.val_start_idx = validation_start(opt.dataset)
    if opt.search_start_idx is None:
        opt.search_start_idx = opt.val_start_idx + 500
    operator = build_spc_operator(opt.image_size, opt.sampling_ratio, ordering=opt.hadamard_ordering).to(device)

    solver_config = load_solver_config(opt.solver_config)
    library = build_solver_library(model, opt.flow_steps, solver_config["solvers"])
    steps = library.steps
    env = FlowSolverEnv(
        library,
        StateBuilder(action_count=library.action_dim),
        operator,
        image_shape=(3, opt.image_size, opt.image_size),
        device=device,
        baseline_action=None,
    )
    entries = [Entry(solver.letter, solver, action) for action, solver in enumerate(library.solvers)]
    bank = list(range(len(entries)))
    entries += [parse_extra(spec, model, steps) for spec in opt.extra]
    everything = list(range(len(entries)))

    search_samples = load_samples(dataset, opt.search_start_idx, opt.num_images, device, opt.measurement_noise_std, "search")
    confirm_samples = load_samples(dataset, opt.val_start_idx, opt.confirm_images, device, opt.measurement_noise_std, "confirmation")
    if opt.search_start_idx < opt.val_start_idx + opt.confirm_images and opt.val_start_idx < opt.search_start_idx + opt.num_images:
        raise SystemExit("The search images and the confirmation images overlap: change --search_start_idx.")
    search = ScheduleBench(env, search_samples, entries, seed=opt.seed, batch_size=opt.batch_size)
    confirm = ScheduleBench(env, confirm_samples, entries, seed=opt.seed, batch_size=opt.batch_size)

    say(
        f"N={steps} ordering={opt.hadamard_ordering} gamma={opt.sampling_ratio} noise={opt.measurement_noise_std} | "
        f"search: {opt.num_images} images from {opt.search_start_idx} | check: {opt.confirm_images} images from "
        f"{opt.val_start_idx} | device {device}"
    )
    for entry in entries:
        say(f"  {entry.label:14s} {entry.solver.name:9s} {entry.solver.params}" + ("" if entry.action is not None else "   (variant)"))
    for mismatch in tuning_mismatches(
        solver_config,
        flow_steps=steps,
        sampling_ratio=opt.sampling_ratio,
        measurement_noise_std=opt.measurement_noise_std,
        hadamard_ordering=opt.hadamard_ordering,
        image_size=opt.image_size,
    ):
        say(f"WARNING: solver parameters not tuned for this problem ({mismatch}). Run tune_solvers.py --write_config.")

    # ---------------------------------------------------------------- 1. each solver alone
    started = time.time()
    say("\n1. Each solver alone (search images)")
    alone = {}
    for index in bank:
        psnr, ssim = search.alone(index)
        alone[entries[index].solver.name] = {"psnr": float(psnr.mean()), "ssim": float(ssim.mean())}
        if index == 0:
            say(f"   (one policy on {opt.num_images} images takes {time.time() - started:.1f} s)")
        say(f"   {entries[index].label}  {entries[index].solver.name:9s} {psnr.mean():6.3f} dB   SSIM {ssim.mean():.4f}")
    best_fixed = max(bank, key=lambda index: alone[entries[index].solver.name]["psnr"])
    best_name = entries[best_fixed].solver.name
    reference, _ = search.alone(best_fixed)
    oracle = torch.stack([search.alone(index)[0] for index in bank]).max(dim=0).values
    say(
        f"   best fixed solver: {best_name}. Picking the best solver for each image would give "
        f"{float((oracle - reference).mean()):+.3f} dB over it."
    )

    # The search needs a schedule to start from: the best solver that starts at x_0 (OT-ODE alone does not).
    startable = [index for index in bank if entries[index].solver.reuses_velocity]
    start = [max(startable, key=lambda index: float(search.alone(index)[0].mean()))] * steps
    fixed_policy = describe(start, entries)

    # ---------------------------------------------------------------- 2. two-phase policies
    cuts = step_grid(CUT_FRACTIONS, steps)
    two_phase = []
    if not opt.skip_two_phase:
        say(f"\n2. Two-phase policies X>Y: gain in dB over always {best_name} (columns: steps given to X)")
        rows = two_phase_policies(search, bank, cuts, reference)
        say("        " + " ".join(f"{cut:>6d}" for cut in cuts))
        for first in bank:
            for second in bank:
                line = {row["cut"]: row["gain"] for row in rows if row["first"] == first and row["second"] == second}
                if line:
                    say(
                        f"   {entries[first].label}>{entries[second].label}  "
                        + " ".join(f"{line[cut]:+6.2f}" if cut in line else "     ." for cut in cuts)
                    )
        rows.sort(key=lambda row: row["gain"], reverse=True)
        two_phase = [
            {"policy": describe(row["schedule"], entries), "gain": row["gain"], "stderr": row["stderr"]} for row in rows
        ]
        top = rows[0]
        say(f"   best: {describe(top['schedule'], entries)}  {top['gain']:+.3f} +- {top['stderr']:.3f} dB")
        if is_clear_gain(top["gain"], top["stderr"], opt.min_gain) and top["gain"] > paired_gain(search.run(start)[0], reference)[0]:
            start = top["schedule"]

    # ---------------------------------------------------------------- 3. search by segments
    bounds = [0] + step_grid(SEGMENT_FRACTIONS, steps) + [steps]

    def searched(candidates: list[int], first: list[int], title: str) -> list[int]:
        say(f"\n{title}\n  start: {describe(first, entries)} ({float(search.run(first)[0].mean()):.3f} dB)")
        found = coordinate_search(search, first, bounds, candidates, min_gain=opt.min_gain, sweeps=opt.sweeps, log=say)
        gain, stderr = paired_gain(search.run(found)[0], reference)
        say(f"  result: {describe(found, entries)}  {gain:+.3f} +- {stderr:.3f} dB over always {best_name} (search images)")
        return found

    def confirmed(schedule: list[int]) -> dict:
        """The schedule against the best fixed solver on the images the search did not see."""
        fixed_psnr, fixed_ssim = confirm.alone(best_fixed)
        psnr, ssim = confirm.run(schedule)
        gain, stderr = paired_gain(psnr, fixed_psnr)
        ssim_gain, ssim_stderr = paired_gain(ssim, fixed_ssim)
        return {
            "policy": describe(schedule, entries),
            "psnr": float(psnr.mean()),
            "ssim": float(ssim.mean()),
            "fixed_psnr": float(fixed_psnr.mean()),
            "fixed_ssim": float(fixed_ssim.mean()),
            "gain": gain,
            "stderr": stderr,
            "ssim_gain": ssim_gain,
            "ssim_stderr": ssim_stderr,
            "better_on": int((psnr > fixed_psnr).sum()),
            "images": int(psnr.numel()),
            "holds": is_clear_gain(gain, stderr, opt.min_gain),
        }

    def report(result: dict) -> None:
        say(
            f"  on {result['images']} new images: {result['policy']}  {result['psnr']:.3f} dB vs always {best_name} "
            f"{result['fixed_psnr']:.3f} dB: {result['gain']:+.3f} +- {result['stderr']:.3f} dB, SSIM "
            f"{result['ssim_gain']:+.4f} +- {result['ssim_stderr']:.4f}, better on {result['better_on']}/{result['images']} images"
        )

    best = searched(bank, start, "3. Search by segments, with the five solvers as tuned")
    bank_result = confirmed(best)
    say("\n4. Check on images the search did not see")
    report(bank_result)
    # What the agent should start from: the mix if it holds on new images, the best fixed solver otherwise.
    best_policy = bank_result["policy"] if bank_result["holds"] else fixed_policy

    extra_result = None
    if opt.extra:
        with_extras = searched(everything, best, "5. Search by segments, also with the variants of --extra")
        extra_result = confirmed(with_extras)
        report(extra_result)

    out_dir = Path(opt.output_dir)
    out_path = out_dir / "search.json"
    say("\n" + "=" * 78)
    if bank_result["holds"]:
        say(
            f"A mix of the five solvers beats always {best_name} on new images: {bank_result['policy']} "
            f"({bank_result['gain']:+.3f} +- {bank_result['stderr']:.3f} dB). Start the agent from it:\n"
            f"  python run_training.py --weights {opt.weights} --init_policy {out_path.as_posix()}"
        )
    else:
        say(
            f"No mix of the five solvers beats always {best_name} on new images (best candidate: "
            f"{bank_result['gain']:+.3f} +- {bank_result['stderr']:.3f} dB). With this bank the agent can tie "
            f"{best_name}; it has nothing above it to find. Its default start is already that solver:\n"
            f"  python run_training.py --weights {opt.weights}"
        )
    if extra_result is not None:
        verdict = "holds" if extra_result["holds"] else "does not hold"
        say(
            f"With the variants of --extra: {extra_result['policy']} ({extra_result['gain']:+.3f} +- "
            f"{extra_result['stderr']:.3f} dB; {verdict} on new images). The agent cannot pick these variants yet."
        )
    say(f"{search.runs + confirm.runs} policies evaluated in {time.time() - started:.0f} s")
    say("=" * 78)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "settings": {
                    key: getattr(opt, key)
                    for key in (
                        "weights", "dataset", "image_size", "sampling_ratio", "hadamard_ordering",
                        "measurement_noise_std", "seed", "search_start_idx", "num_images", "val_start_idx",
                        "confirm_images", "min_gain", "extra",
                    )
                },
                "solver_bank": library.describe(),
                "alone": alone,
                "best_fixed": best_name,
                "best_policy": best_policy,
                "searched_policy": bank_result,
                "searched_policy_with_extras": extra_result,
                "two_phase": two_phase,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    say(f"Written: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search for a fixed mix of solvers that beats the best solver alone.")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS)
    add_dataset_arguments(parser)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/schedule_search")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the episodes (0: the ones of run_training.py)")
    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--num_images", type=int, default=64, help="Images the search runs on")
    parser.add_argument("--search_start_idx", type=int, default=None, help="Default: 500 after the first validation image")
    parser.add_argument("--confirm_images", type=int, default=128, help="Images the result is checked on")
    parser.add_argument("--val_start_idx", type=int, default=None, help="Default: first validation image")
    parser.add_argument("--min_gain", type=float, default=0.005, help="Smallest gain (dB) that counts as one")
    parser.add_argument("--sweeps", type=int, default=3, help="Passes of the search by segments")
    parser.add_argument("--skip_two_phase", action="store_true", help="Skip the table of two-phase policies")
    parser.add_argument(
        "--extra", type=str, nargs="*", default=[], help="Solver variants for a second search, e.g. 'FIG:c=1.5,K=1'"
    )

    parser.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument("--measurement_noise_std", type=float, default=DEFAULT_MEASUREMENT_NOISE_STD)
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS)
    parser.add_argument("--solver_config", type=str, default=DEFAULT_SOLVER_CONFIG)

    main(parser.parse_args())
