import argparse
import os

import matplotlib.pyplot as plt
import torch
import wandb

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchvision import transforms
from torchvision.datasets import CIFAR10

from algos.fixed_solver import FixedSolver
from algos.ppo import PPO
from solvers.solver_library import DEFAULT_SOLVER_CONFIG, SOLVER_NAMES, load_solver_config, tuning_mismatches
from utils.SPC_model import SPCModel
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_MEASUREMENT_NOISE_STD,
    DEFAULT_POLICY_HIDDEN_DIM,
    DEFAULT_PPO_AGENT_WEIGHTS,
    DEFAULT_PPO_ALGO,
    DEFAULT_SAMPLING_RATIO,
    freeze_module,
)
from utils.utils import set_seed


def build_backbone(weights_path: str, image_size: int, device: torch.device) -> torch.nn.Module:
    model = load_velocity_model(
        weights_path,
        image_size=image_size,
        device=device,
        num_channels=64,
        num_res_blocks=3,
        input_channels=3,
    )
    return freeze_module(model)


def main(opt):
    print("Options:")
    for key, value in vars(opt).items():
        print(f"{key}: {value}")

    device = torch.device(f"cuda:{opt.gpu_id}" if torch.cuda.is_available() and opt.device.startswith("cuda") else "cpu")
    set_seed(opt.seed)

    ckpt = build_backbone(opt.weights, opt.image_size, device)

    dataset = CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=transforms.Compose([transforms.ToTensor()]),
    )

    GT = dataset[opt.idx][0].unsqueeze(0).to(device)
    GT = GT * 2 - 1

    inverse_model = SPCModel(
        im_size=opt.image_size,
        compression_ratio=opt.sampling_ratio,
        ordering=opt.hadamard_ordering,
    ).to(device)

    # Every method sees the same (optionally noisy) measurements.
    y = inverse_model.forward_pass(GT)
    if opt.measurement_noise_std > 0.0:
        y = y + opt.measurement_noise_std * torch.randn_like(y)
    x_estimate = inverse_model.transpose_pass(y)

    action_summary = None

    solver_config = load_solver_config(opt.solver_config)
    for mismatch in tuning_mismatches(
        solver_config,
        flow_steps=opt.flow_steps,
        sampling_ratio=opt.sampling_ratio,
        measurement_noise_std=opt.measurement_noise_std,
        hadamard_ordering=opt.hadamard_ordering,
        image_size=opt.image_size,
    ):
        print(f"WARNING: solver parameters not tuned for this problem ({mismatch}). Run tune_solvers.py --write_config.")

    if opt.algo in SOLVER_NAMES:
        diff = FixedSolver(ckpt, opt.algo, solver_config["solvers"], noise_steps=opt.flow_steps)
        reconstruction = diff.sample(y=y, operator=inverse_model, sigma_n=opt.measurement_noise_std)
    elif opt.algo == DEFAULT_PPO_ALGO:
        diff = PPO(
            model=ckpt,
            agent_weights=opt.agent_weights,
            device=device,
            solver_params=solver_config["solvers"],
            noise_steps=opt.flow_steps,
            hidden_dim=opt.policy_hidden_dim,
        )
        reconstruction, action_summary = diff.sample(
            y=y, operator=inverse_model, sigma_n=opt.measurement_noise_std
        )
    else:
        raise ValueError(f"Invalid algorithm. Choose from {SOLVER_NAMES + [DEFAULT_PPO_ALGO]}.")

    SSIM = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    PSNR = PeakSignalNoiseRatio(data_range=1.0).to(device)

    reconstruction_model_domain = reconstruction.detach()
    reconstruction = (reconstruction_model_domain + 1) / 2
    GT = (GT + 1) / 2
    x_estimate_vis = ((x_estimate + 1) / 2).clamp(0, 1)

    reconstruction = reconstruction.clamp(0, 1)
    GT = GT.clamp(0, 1)

    error_map = (reconstruction - GT).abs().mean(dim=1, keepdim=True)

    ssim_pred = SSIM(reconstruction, GT)
    psnr_pred = PSNR(reconstruction, GT)
    consistency = torch.linalg.norm(inverse_model.forward_pass(reconstruction_model_domain) - y).item()
    error = torch.linalg.norm(reconstruction - GT).item()

    fig, ax = plt.subplots(1, 4, figsize=(25, 5))
    ax[0].imshow(GT[0].permute(1, 2, 0).cpu().detach().numpy())
    ax[0].axis("off")
    ax[0].set_title("Ground Truth")

    ax[1].imshow(x_estimate_vis[0].permute(1, 2, 0).cpu().detach().numpy())
    ax[1].axis("off")
    ax[1].set_title("A^T y")

    ax[2].imshow(reconstruction[0].permute(1, 2, 0).cpu().detach().numpy())
    ax[2].axis("off")
    title = f"{opt.algo} Predicted\nSSIM: {ssim_pred:.4f}, PSNR: {psnr_pred:.2f}"
    if action_summary:
        counts_text = ", ".join(f"{name}:{count}" for name, count in sorted(action_summary["counts"].items()))
        title = f"{title}\n{counts_text}"
    ax[2].set_title(title)

    ax[3].imshow(error_map[0, 0].cpu().detach().numpy(), cmap="jet")
    ax[3].axis("off")
    ax[3].set_title(f"Error Map ({opt.algo} - GT)")
    plt.colorbar(ax[3].images[0], ax=ax[3])
    plt.suptitle(f"SPC Reconstruction with {opt.algo} Algorithm (Flow Matching)", fontsize=16)
    plt.tight_layout()

    if opt.save_image == "True":
        save_dir = f"results/SPC/{opt.algo}/{opt.sampling_method}/{opt.sampling_ratio:.2f}/{opt.idx}"
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(
            f"{save_dir}/reconstruction_idx_{opt.idx}_{psnr_pred:.2f}_{ssim_pred:.3f}.pdf",
            bbox_inches="tight",
        )

    if opt.plot == "True":
        plt.show()
    else:
        plt.close()

    if opt.use_wandb == "True":
        # Authenticate beforehand with `wandb login` or the WANDB_API_KEY environment variable.
        wandb.init(
            project=opt.project_name,
            name=opt.name,
            config=vars(opt),
        )
        payload = {
            "SSIM": ssim_pred.item(),
            "PSNR": psnr_pred.item(),
            "Consistency": consistency,
            "Error": error,
        }
        if action_summary:
            for solver_name, count in action_summary["counts"].items():
                payload[f"solver_count/{solver_name}"] = count
        wandb.log(payload)

    print(
        f"SSIM ({opt.algo}): {ssim_pred:.3f}, "
        f"PSNR ({opt.algo}): {psnr_pred:.2f}, "
        f"Consistency: {consistency:.2f}, "
        f"Error: {error:.2f}"
    )
    if action_summary:
        print(f"PPO solver counts: {action_summary['counts']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--idx", type=int, default=10)
    p.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS)
    p.add_argument("--agent_weights", type=str, default=DEFAULT_PPO_AGENT_WEIGHTS)
    p.add_argument("--batch_size", type=int, default=1, help="Unused for one-image inference")
    p.add_argument("--image_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--save_image", type=str, default="False", choices=["True", "False"])
    p.add_argument("--plot", type=str, default="True", choices=["True", "False"])

    p.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    p.add_argument("--sampling_method", type=str, default="hadamard")
    p.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    p.add_argument(
        "--measurement_noise_std",
        type=float,
        default=DEFAULT_MEASUREMENT_NOISE_STD,
        help="Std sigma_n of the Gaussian noise added to y (images in [-1, 1]); Flower and OT-ODE use it",
    )
    p.add_argument(
        "--algo",
        type=str,
        default=DEFAULT_PPO_ALGO,
        choices=SOLVER_NAMES + [DEFAULT_PPO_ALGO],
    )
    p.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS, help="N, with dt = 1/N")

    p.add_argument(
        "--solver_config",
        type=str,
        default=DEFAULT_SOLVER_CONFIG,
        help="JSON file with the parameters of the five solvers (written by tune_solvers.py)",
    )
    p.add_argument("--policy_hidden_dim", type=int, default=DEFAULT_POLICY_HIDDEN_DIM)

    p.add_argument(
        "--use_wandb",
        type=str,
        default="False",
        choices=["True", "False"],
        help="Use Weights & Biases for logging",
    )
    p.add_argument("--project_name", type=str, default="MASTER_TESIS_FLOW")
    p.add_argument("--name", type=str, default="run_one_img")

    main(p.parse_args())
