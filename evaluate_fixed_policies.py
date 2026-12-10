"""Seed-controlled comparison of fixed solver policies (no agent).

Run this before training the agent: it tells which fixed solver is the baseline to beat, how much
the result moves with the random seed, and it is the tool to tune --flowdps_zeta.

    python evaluate_fixed_policies.py --weights <ckpt> --policies F D P "D>F@0.5" "F>D@0.9"

Policy syntax: F = FlowerNullSpace, D = FlowDPS, P = PnPFlow; "A>B@p" applies A during the first
fraction p of the steps and B afterwards.
"""

from __future__ import annotations

import argparse

import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

from torchvision import transforms
from torchvision.datasets import CIFAR10

from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db
from environment.state_builder import StateBuilder
from training.evaluation import evaluate_policy, fixed_policy
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_FLOWDPS_ZETA,
    DEFAULT_FLOWER_ETA,
    DEFAULT_PNPFLOW_LAMBDA,
    DEFAULT_PNPFLOW_ZETA,
    build_solver_library,
)
from utils.SPC_model import SPCModel


def main(opt) -> None:
    use_cuda = torch.cuda.is_available() and str(opt.device).startswith("cuda")
    device = torch.device(f"cuda:{opt.gpu_id}" if use_cuda else "cpu")

    model = load_velocity_model(opt.weights, image_size=opt.image_size, device=device)
    dataset = CIFAR10(root=opt.data_dir, train=False, download=True, transform=transforms.ToTensor())
    operator = SPCModel(opt.image_size, opt.sampling_ratio, ordering=opt.hadamard_ordering).to(device)

    samples = [
        EpisodeSample((dataset[i][0][None] * 2 - 1).to(device), operator, noise_std=opt.measurement_noise_std)
        for i in range(opt.start_idx, opt.start_idx + opt.num_images)
    ]
    back_projection = []
    for sample in samples:
        y = operator.forward_pass(sample.x_true)
        y = y + opt.measurement_noise_std * torch.randn_like(y)
        back_projection.append(psnr_db(operator.transpose_pass(y), sample.x_true))
    print(
        f"N={opt.flow_steps} ordering={opt.hadamard_ordering} gamma={opt.sampling_ratio} "
        f"noise={opt.measurement_noise_std} images={opt.num_images} seeds={opt.num_seeds} | "
        f"A^T y: {sum(back_projection) / len(back_projection):.2f} dB"
    )

    for zeta in opt.flowdps_zeta:
        library = build_solver_library(
            model=model,
            device=device,
            image_size=opt.image_size,
            channels=3,
            flow_steps=opt.flow_steps,
            flower_eta=opt.flower_eta,
            flowdps_zeta=zeta,
            pnpflow_lambda=opt.pnpflow_lambda,
            pnpflow_noise_level_img=opt.measurement_noise_std,
            pnpflow_zeta=opt.pnpflow_zeta,
        )
        env = FlowSolverEnv(
            library, StateBuilder(), max_steps=opt.flow_steps, device=device, baseline_action=None
        )
        print(f"--- flowdps_zeta = {zeta} (per-step size {library.flowdps_solver.step_size:.4f}) ---")
        for spec in opt.policies:
            if len(opt.flowdps_zeta) > 1 and "D" not in spec and zeta != opt.flowdps_zeta[0]:
                continue  # policies without FlowDPS do not depend on zeta
            result = evaluate_policy(env, fixed_policy(spec, opt.flow_steps), samples, seeds=range(opt.num_seeds))
            print(
                f"{spec:10s} PSNR {result['psnr']:6.2f} dB | SSIM {result['ssim']:.4f} | "
                f"std across images {result['psnr_std_images']:.2f} dB | "
                f"std across seeds {result['psnr_std_seeds']:.2f} dB",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare fixed solver policies with several seeds per image.")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--num_images", type=int, default=8)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_seeds", type=int, default=3)
    parser.add_argument("--policies", type=str, nargs="+", default=["F", "D", "P", "D>F@0.5", "F>D@0.9", "F>P@0.9"])

    parser.add_argument("--sampling_ratio", type=float, default=0.5)
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument("--measurement_noise_std", type=float, default=0.0)
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS)
    parser.add_argument("--flower_eta", type=float, default=DEFAULT_FLOWER_ETA)
    parser.add_argument(
        "--flowdps_zeta", type=float, nargs="+", default=[DEFAULT_FLOWDPS_ZETA], help="One or more rates to sweep"
    )
    parser.add_argument("--pnpflow_lambda", type=float, default=DEFAULT_PNPFLOW_LAMBDA)
    parser.add_argument("--pnpflow_zeta", type=float, default=DEFAULT_PNPFLOW_ZETA)

    main(parser.parse_args())
