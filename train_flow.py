from utils.utils import save_images, save_metrics, AverageMeter, set_seed
import wandb
from torchvision import transforms
import os
import torch
from tqdm import tqdm
from torch import optim
import logging
from utils.flow_matching import (
    DEFAULT_UNET,
    FM_METHODS,
    FlowMatching,
    build_velocity_unet,
    checkpoint_unet_config,
    load_velocity_model,
)
from utils.utils import save_checkpoint
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, TensorDataset


def build_path_name(args) -> str:
    return (
        f"fm_{args.fm_method}_e_{args.epochs}_bs_{args.batch_size}_lr_{args.lr}_seed_{args.seed}"
        f"_img_{args.image_size}_gpu_{args.gpu_id}_c_{args.channels}_si_{args.save_img}"
        # U-Net size, so that a different size never overwrites an existing run.
        f"_nc_{getattr(args, 'num_channels', DEFAULT_UNET['num_channels'])}"
        f"_rb_{getattr(args, 'num_res_blocks', DEFAULT_UNET['num_res_blocks'])}"
    )


@torch.no_grad()
def update_ema(ema_state: dict, net: torch.nn.Module, decay: float) -> None:
    for name, value in net.state_dict().items():
        if value.dtype.is_floating_point:
            ema_state[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            ema_state[name].copy_(value)


def train(args):
    set_seed(args.seed)

    checkpoint = None
    if args.resume:
        # A resumed run keeps the U-Net size it was trained with and keeps writing next to its checkpoint.
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        unet_config = checkpoint_unet_config(checkpoint.get("args", {}), args.num_channels, args.num_res_blocks)
        for key, value in unet_config.items():
            setattr(args, key, value)
        args.save_path = os.path.dirname(os.path.dirname(os.path.abspath(args.resume)))
        path_name = os.path.basename(args.save_path)
    else:
        path_name = build_path_name(args)
        args.save_path = os.path.join(args.save_path, path_name)
    images_path, metrics_path = save_metrics(args.save_path)

    # Create checkpoint directory
    checkpoint_dir = os.path.join(args.save_path, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    logging.basicConfig(
        filename=f"{metrics_path}/training.log",
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
    )

    logging.info(f"Starting flow matching training with parameters: {args}")

    if args.use_wandb:
        # Authenticate beforehand with `wandb login` or the WANDB_API_KEY environment variable.
        wandb.init(project=args.project_name, name=path_name, config=vars(args))

    device = args.device

    if args.reflow_pairs:
        # k-Rectified Flow on fixed couplings (x_0, ODE_teacher(x_0)) written by generate_reflow_pairs.py.
        pairs = torch.load(args.reflow_pairs, map_location="cpu")
        train_dataset = TensorDataset(pairs["x1"], pairs["x0"])
        logging.info(f"Loaded {len(train_dataset)} reflow pairs from {args.reflow_pairs}")
    else:
        train_dataset = CIFAR10(root=args.data_dir, train=True, download=True, transform=transforms.ToTensor())

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = build_velocity_unet(
        image_size=args.image_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        input_channels=args.channels,
        time_scale=args.time_scale,
        num_heads=args.num_heads,
        num_head_channels=args.num_head_channels,
        dropout=args.dropout,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    flow = FlowMatching(
        method=args.fm_method,
        sigma=args.sigma,
        sample_steps=args.sample_steps,
        device=device,
        img_size=args.image_size,
        channels=args.channels,
        time_sampling=args.time_sampling,
    )

    teacher = None
    if args.fm_method == "rf" and args.reflow_teacher:
        # k-Rectified Flow: train on couplings (x_0, ODE_teacher(x_0)) instead of independent pairs.
        teacher = load_velocity_model(
            args.reflow_teacher,
            image_size=args.image_size,
            device=device,
            num_channels=args.num_channels,
            num_res_blocks=args.num_res_blocks,
            input_channels=args.channels,
        )
        teacher.requires_grad_(False)

    # Exponential moving average of the U-Net weights; this is the copy used for sampling / solvers.
    ema_state = {k: v.detach().clone() for k, v in model.net.state_dict().items()}

    start_epoch = 0
    if checkpoint is not None:
        model.net.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        # Checkpoints written before EMA existed start the average from the current weights.
        ema_source = checkpoint.get("ema_state", checkpoint["model_state"])
        ema_state = {k: v.detach().clone().to(device) for k, v in ema_source.items()}
        start_epoch = int(checkpoint["epoch"]) + 1
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"].to("cpu"))
        logging.info(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = AverageMeter()
        # disable=None hides the bar when the output is redirected to a file (e.g. run_pipeline.py logs).
        data_loop_train = tqdm(enumerate(train_loader), total=len(train_loader), colour="red", disable=None)

        for _, train_data in data_loop_train:
            images = train_data[0]
            images = images.to(device)

            x0 = None
            if args.reflow_pairs:
                # Pairs are already in the model range [-1, 1].
                x0 = train_data[1].to(device)
            else:
                images = images * 2 - 1

            if teacher is not None:
                x0, images = flow.reflow_pairs(teacher, n=images.shape[0], steps=args.reflow_steps)

            loss = flow.loss(model, images, x0=x0)

            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            update_ema(ema_state, model.net, args.ema_decay)

            train_loss.update(loss.item())
            data_loop_train.set_postfix(loss=train_loss.avg)

        logging.info(f"Epoch {epoch} loss: {train_loss.avg}")

        checkpoint_state = {
            "epoch": epoch,
            "model_state": model.net.state_dict(),
            "ema_state": ema_state,
            "optimizer_state": optimizer.state_dict(),
            "rng_state": torch.get_rng_state(),
            "args": vars(args),
        }
        latest_checkpoint = os.path.join(checkpoint_dir, "latest.pth.tar")
        save_checkpoint(checkpoint_state, latest_checkpoint)

        sampled_image_for_log = None
        if (epoch) % args.save_img == 0:
            # Preview with the EMA weights, then restore the training weights.
            train_state = {k: v.clone() for k, v in model.net.state_dict().items()}
            model.net.load_state_dict(ema_state)
            sampled_images = flow.sample(model, n=1)
            model.net.load_state_dict(train_state)
            sampled_images = ((sampled_images.clamp(-1, 1) + 1) / 2)
            sampled_grid = save_images(sampled_images, f"{images_path}/epoch_{epoch}_sampled.png")
            sampled_image_for_log = wandb.Image(sampled_grid) if args.use_wandb else None

        if args.use_wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    "sampled_images": sampled_image_for_log,
                    "train_loss": train_loss.avg,
                }
            )


def launch():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--save_path", type=str, default="weights/")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_img", type=int, default=100, help="Save images every N epochs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--project_name", type=str, default="MASTER_TESIS_FLOW")
    parser.add_argument(
        "--use_wandb",
        type=lambda x: str(x).lower() in ["1", "true", "yes", "y"],
        default=False,
    )
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint file to resume training (e.g., 'latest.pth.tar')",
    )
    parser.add_argument("--image_size", type=int, default=32)
    # ---- U-Net size (ignored with --resume: the checkpoint's size is used) ----
    parser.add_argument("--num_channels", type=int, default=DEFAULT_UNET["num_channels"])
    parser.add_argument("--num_res_blocks", type=int, default=DEFAULT_UNET["num_res_blocks"])
    parser.add_argument("--num_heads", type=int, default=DEFAULT_UNET["num_heads"])
    parser.add_argument(
        "--num_head_channels",
        type=int,
        default=DEFAULT_UNET["num_head_channels"],
        help="Channels per attention head; -1 uses --num_heads heads instead",
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_UNET["dropout"])

    # ---- Flow matching ----
    parser.add_argument(
        "--fm_method",
        type=str,
        default="cfm",
        choices=list(FM_METHODS),
        help="cfm: vanilla CFM, otcfm: mini-batch OT-CFM, rf: Rectified Flow",
    )
    parser.add_argument("--sigma", type=float, default=0.0, help="Gaussian probability-path width (ignored for rf)")
    parser.add_argument("--time_sampling", type=str, default="uniform", choices=["uniform", "logit_normal"])
    parser.add_argument("--time_scale", type=float, default=1000.0, help="t in [0,1] is multiplied by this before the U-Net")
    parser.add_argument("--sample_steps", type=int, default=100, help="Euler steps used for preview samples")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay of the weights used for sampling")
    parser.add_argument("--reflow_teacher", type=str, default=None, help="Teacher v_theta checkpoint for rf reflow")
    parser.add_argument("--reflow_steps", type=int, default=100, help="Teacher ODE steps used to build reflow couplings")
    parser.add_argument(
        "--reflow_pairs",
        type=str,
        default=None,
        help="Pre-generated reflow couplings (generate_reflow_pairs.py); replaces CIFAR-10 and --reflow_teacher",
    )

    parser.add_argument("--gpu_id", type=str, default="0")

    args = parser.parse_args()
    if str(args.device).startswith("cuda"):
        args.device = f"cuda:{args.gpu_id}"
    train(args)


if __name__ == "__main__":
    launch()
