import argparse
import os

import torch
from tqdm import tqdm

from utils.flow_matching import FlowMatching, load_velocity_model
from utils.utils import set_seed


def generate(args):
    set_seed(args.seed)

    teacher = load_velocity_model(
        args.teacher,
        image_size=args.image_size,
        device=args.device,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        input_channels=args.channels,
    )
    teacher.requires_grad_(False)  # only used under no_grad; load_velocity_model already set eval()

    flow = FlowMatching(method="rf", device=args.device, img_size=args.image_size, channels=args.channels)

    x0_all, x1_all = [], []
    remaining = args.num_pairs
    with tqdm(total=args.num_pairs, colour="red") as progress:
        while remaining > 0:
            n = min(args.batch_size, remaining)
            # Couplings (x_0, ODE_teacher(x_0)) for k-Rectified Flow (Liu et al. 2023).
            x0, x1 = flow.reflow_pairs(teacher, n=n, steps=args.steps)
            x0_all.append(x0.cpu())
            x1_all.append(x1.cpu())
            remaining -= n
            progress.update(n)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"x0": torch.cat(x0_all), "x1": torch.cat(x1_all), "args": vars(args)}, args.out)
    print(f"Saved {args.num_pairs} reflow pairs to {args.out}")


def launch():
    parser = argparse.ArgumentParser(description="Generate (x_0, ODE_teacher(x_0)) couplings for reflow training.")
    parser.add_argument("--teacher", type=str, required=True, help="Teacher v_theta checkpoint (train_flow.py)")
    parser.add_argument("--out", type=str, required=True, help="Output .pt file with tensors x0 and x1")
    parser.add_argument("--num_pairs", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--steps", type=int, default=100, help="Euler steps of the teacher ODE")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--num_channels", type=int, default=64)
    parser.add_argument("--num_res_blocks", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpu_id", type=str, default="0")

    args = parser.parse_args()
    if str(args.device).startswith("cuda"):
        args.device = f"cuda:{args.gpu_id}"
    generate(args)


if __name__ == "__main__":
    launch()
