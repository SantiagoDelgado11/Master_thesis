import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

import matplotlib.pyplot as plt
import torch
import wandb

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchvision import transforms
from torchvision.datasets import CIFAR10

from algos.flowdps import FlowDPS
from algos.flower_nullspace import FlowerNullSpace
from algos.pnpflow import PnPFlow
from algos.ppo import PPO
from utils.SPC_model import SPCModel
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_FLOWDPS_ZETA,
    DEFAULT_POLICY_HIDDEN_DIM,
    DEFAULT_PPO_AGENT_WEIGHTS,
    DEFAULT_PPO_ALGO,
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

    if opt.algo == "FlowDPS":
        diff = FlowDPS(
            device=device,
            img_size=opt.image_size,
            noise_steps=opt.flow_steps,
            channels=3,
            zeta=opt.flowdps_zeta,
            clip_denoised=False,
        )
        reconstruction = diff.sample(
            model=ckpt,
            y=y,
            forward_pass=inverse_model.forward_pass,
        )
    elif opt.algo == "FlowerNullSpace":
        diff = FlowerNullSpace(
            device=device,
            img_size=opt.image_size,
            noise_steps=opt.flow_steps,
            channels=3,
            eta=opt.flower_eta,
        )
        reconstruction = diff.sample(
            model=ckpt,
            y=y,
            forward_pass=inverse_model.forward_pass,
            pseudo_inverse=inverse_model.pseudo_inverse,
            ground_truth=GT,
            track_metrics=opt.plot_metrics == "True",
        )
    elif opt.algo == "PnPFlow":
        diff = PnPFlow(
            device=device,
            img_size=opt.image_size,
            noise_steps=opt.flow_steps,
            channels=3,
            noise_level_img=opt.measurement_noise_std,
            zeta=opt.pnpflow_zeta,
            lambda_=opt.pnpflow_lambda,
        )
        reconstruction = diff.sample(
            model=ckpt,
            y=y,
            forward_pass=inverse_model.forward_pass,
            transpose_pass=inverse_model.transpose_pass,
        )
    elif opt.algo == DEFAULT_PPO_ALGO:
        diff = PPO(
            model=ckpt,
            agent_weights=opt.agent_weights,
            device=device,
            img_size=opt.image_size,
            noise_steps=opt.flow_steps,
            channels=3,
            hidden_dim=opt.policy_hidden_dim,
            flower_eta=opt.flower_eta,
            flowdps_zeta=opt.flowdps_zeta,
            pnpflow_lambda=opt.pnpflow_lambda,
            noise_level_img=opt.measurement_noise_std,
            pnpflow_zeta=opt.pnpflow_zeta,
        )
        reconstruction, action_summary = diff.sample(
            y=y,
            operator=inverse_model,
        )
    else:
        raise ValueError("Invalid algorithm specified. Choose from 'FlowDPS', 'FlowerNullSpace', 'PnPFlow', or 'PPO'.")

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
    p.add_argument(
        "--plot_metrics",
        type=str,
        default="False",
        choices=["True", "False"],
        help="Track PSNR/SSIM diagnostics during FlowerNullSpace sampling",
    )

    p.add_argument("--sampling_ratio", type=float, default=0.5)
    p.add_argument("--sampling_method", type=str, default="hadamard")
    p.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    p.add_argument(
        "--measurement_noise_std",
        type=float,
        default=0.0,
        help="Std of the Gaussian noise added to y; also the sigma_n used by the PnPFlow prox",
    )
    p.add_argument(
        "--algo",
        type=str,
        default=DEFAULT_PPO_ALGO,
        choices=["FlowDPS", "FlowerNullSpace", "PnPFlow", DEFAULT_PPO_ALGO],
    )
    p.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS, help="N, with dt = 1/N")

    p.add_argument("--flower_eta", type=float, default=1.0)
    p.add_argument("--flowdps_zeta", type=float, default=DEFAULT_FLOWDPS_ZETA, help="Guidance rate (step = zeta / N)")
    p.add_argument("--pnpflow_lambda", type=float, default=1.0)
    p.add_argument("--pnpflow_zeta", type=float, default=0.3)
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
