"""Seed-controlled comparison of fixed solver policies (no agent).

Run this before training the agent: it tells which fixed solver is the baseline to beat and how
much the result moves with the random seed. Solver parameters are read from configs/solvers.json
(tune them with tune_solvers.py).

    python evaluate_fixed_policies.py --weights <ckpt> --policies P F O G C "F>O@0.5"

Policy syntax: P = PnPFlow, F = Flower, O = OTODE, G = FIG, C = FlowChef. A single letter is that
solver alone, as published (OT-ODE then starts at t0 from t0 A^T y + (1 - t0) x_0). "A>B@p" applies
A during the first fraction p of the steps and B afterwards, inside the agent's environment; it
fails if it asks for a masked action (OT-ODE before t0). "G45 F4 G1" gives the number of steps of
each run, as the logs print the policy of the agent. search_schedules.py looks for good mixes.

By default the images are validation images (CIFAR-10: test split from index 9000, pass
--start_idx below it for test numbers; other datasets: their validation split).
"""

from __future__ import annotations

import argparse

import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()  # before anything imports torchvision (torchmetrics does)

from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db
from environment.state_builder import StateBuilder
from solvers.solver_library import (
    DEFAULT_SOLVER_CONFIG,
    SOLVER_LETTERS,
    build_solver_library,
    load_solver_config,
    tuning_mismatches,
)
from training.evaluation import evaluate_fixed_solver, evaluate_policy, fixed_policy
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


def main(opt) -> None:
    use_cuda = torch.cuda.is_available() and str(opt.device).startswith("cuda")
    device = torch.device(f"cuda:{opt.gpu_id}" if use_cuda else "cpu")

    model = freeze_module(load_velocity_model(opt.weights, image_size=opt.image_size, device=device))
    dataset = load_split(opt.dataset, opt.data_dir, "val", opt.image_size)
    if opt.start_idx is None:
        opt.start_idx = validation_start(opt.dataset)
    operator = build_spc_operator(opt.image_size, opt.sampling_ratio, ordering=opt.hadamard_ordering).to(device)

    solver_config = load_solver_config(opt.solver_config)
    library = build_solver_library(model, opt.flow_steps, solver_config["solvers"])
    env = FlowSolverEnv(
        library,
        StateBuilder(action_count=library.action_dim),
        operator,
        image_shape=(3, opt.image_size, opt.image_size),
        device=device,
        baseline_action=None,
    )

    samples = [
        EpisodeSample((dataset[i][0][None] * 2 - 1).to(device), noise_std=opt.measurement_noise_std)
        for i in range(opt.start_idx, opt.start_idx + opt.num_images)
    ]
    back_projection = []
    for i, sample in enumerate(samples):
        env.begin_episode(sample, seed=i)
        back_projection.append(psnr_db(operator.transpose_pass(env.problem.y), sample.x_true))
    print(
        f"N={opt.flow_steps} ordering={opt.hadamard_ordering} gamma={opt.sampling_ratio} "
        f"noise={opt.measurement_noise_std} images=[{opt.start_idx}, {opt.start_idx + opt.num_images}) "
        f"seeds={opt.num_seeds} | A^T y: {sum(back_projection) / len(back_projection):.2f} dB"
    )
    for solver in library.solvers:
        print(f"  {solver.letter} = {solver.name:9s} {solver.params}")
    for mismatch in tuning_mismatches(
        solver_config,
        flow_steps=opt.flow_steps,
        sampling_ratio=opt.sampling_ratio,
        measurement_noise_std=opt.measurement_noise_std,
        hadamard_ordering=opt.hadamard_ordering,
        image_size=opt.image_size,
    ):
        print(f"WARNING: solver parameters not tuned for this problem ({mismatch}). Run tune_solvers.py --write_config.")

    seeds = range(opt.num_seeds)
    for spec in opt.policies:
        if spec in SOLVER_LETTERS:
            result = evaluate_fixed_solver(env, SOLVER_LETTERS[spec], samples, seeds=seeds)
        else:
            result = evaluate_policy(env, fixed_policy(spec, opt.flow_steps), samples, seeds=seeds)
        print(
            f"{spec:10s} PSNR {result['psnr']:6.2f} dB | SSIM {result['ssim']:.4f} | "
            f"std across images {result['psnr_std_images']:.2f} dB | "
            f"std across seeds {result['psnr_std_seeds']:.2f} dB",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare fixed solver policies with several seeds per image.")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS)
    add_dataset_arguments(parser)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--num_images", type=int, default=8)
    parser.add_argument("--start_idx", type=int, default=None, help="Default: first validation image")
    parser.add_argument("--num_seeds", type=int, default=3)
    parser.add_argument("--policies", type=str, nargs="+", default=["P", "F", "O", "G", "C", "F>O@0.5", "F>G@0.5"])

    parser.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument("--measurement_noise_std", type=float, default=DEFAULT_MEASUREMENT_NOISE_STD)
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS)
    parser.add_argument("--solver_config", type=str, default=DEFAULT_SOLVER_CONFIG)

    main(parser.parse_args())
