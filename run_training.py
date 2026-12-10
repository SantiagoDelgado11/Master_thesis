from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import wandb

from utils.torchvision_compat import patch_torchvision_fake_registration

os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

patch_torchvision_fake_registration()

from torchvision import transforms
from torchvision.datasets import CIFAR10

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.state_builder import StateBuilder
from training.evaluation import agent_policy, compress_actions, evaluate_policy, fixed_policy
from training.reinforce_trainer import PPOTrainer, PPOTrainerConfig
from utils.SPC_model import SPCModel
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_FLOWDPS_ZETA,
    DEFAULT_FLOWER_ETA,
    DEFAULT_PNPFLOW_LAMBDA,
    DEFAULT_PNPFLOW_ZETA,
    DEFAULT_POLICY_HIDDEN_DIM,
    DEFAULT_PPO_CHECKPOINT_DIR,
    SOLVER_NAMES,
    build_solver_library,
    freeze_module,
)

FIXED_POLICIES = {"FlowerNullSpace": "F", "FlowDPS": "D", "PnPFlow": "P"}


def str2bool(value) -> bool:
    return str(value).lower() in ["1", "true", "yes", "y"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_wandb(args):
    if not args.use_wandb:
        return None

    # Authenticate beforehand with `wandb login` or the WANDB_API_KEY environment variable.
    return wandb.init(project=args.project_name, name=args.name, config=vars(args))


def build_backbone(args, device: torch.device) -> torch.nn.Module:
    model = load_velocity_model(
        args.weights,
        image_size=args.image_size,
        device=device,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        input_channels=args.input_channels,
    )
    return freeze_module(model)


def train(args) -> None:
    set_seed(args.seed)

    wandb_run = setup_wandb(args)

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir = str(checkpoint_dir)

    use_cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    device = torch.device(f"cuda:{args.gpu_id}" if use_cuda else "cpu")

    model = build_backbone(args=args, device=device)

    if str(args.sampling_method).lower() != "hadamard":
        raise ValueError(f"Unsupported sampling_method='{args.sampling_method}'. Only 'hadamard' is supported.")

    train_dataset = CIFAR10(root=args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    val_dataset = CIFAR10(root=args.data_dir, train=False, download=True, transform=transforms.ToTensor())

    # The operator does not change between episodes: build it once.
    operator = SPCModel(
        im_size=args.image_size,
        compression_ratio=args.sampling_ratio,
        ordering=args.hadamard_ordering,
    ).to(device)

    solver_library = build_solver_library(
        model=model,
        device=device,
        image_size=args.image_size,
        channels=args.input_channels,
        flow_steps=args.flow_steps,
        flower_eta=args.flower_eta,
        flowdps_zeta=args.flowdps_zeta,
        pnpflow_lambda=args.pnpflow_lambda,
        pnpflow_noise_level_img=args.measurement_noise_std,
        pnpflow_zeta=args.pnpflow_zeta,
    )

    state_builder = StateBuilder(action_count=solver_library.action_dim)
    baseline_action = None if args.baseline_solver == "none" else SOLVER_NAMES.index(args.baseline_solver)
    env = FlowSolverEnv(
        solver_library=solver_library,
        state_builder=state_builder,
        max_steps=args.flow_steps,
        device=device,
        psnr_reward_weight=args.reward_psnr_weight,
        ssim_reward_weight=args.reward_ssim_weight,
        reward_mode=args.reward_mode,
        baseline_action=baseline_action,
    )
    # Validation only needs the final image, so it skips the baseline rollout.
    eval_env = FlowSolverEnv(
        solver_library=solver_library,
        state_builder=state_builder,
        max_steps=args.flow_steps,
        device=device,
        baseline_action=None,
    )

    agent = PPOAgent(
        state_dim=state_builder.state_dim,
        action_dim=solver_library.action_dim,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        logit_temperature=args.logit_temperature,
        hidden_dim=args.policy_hidden_dim,
    ).to(device)

    trainer = PPOTrainer(
        agent=agent,
        env=env,
        config=PPOTrainerConfig(
            num_updates=args.num_updates,
            episodes_per_update=args.episodes_per_update,
            minibatch_size=args.minibatch_size,
            eval_every=args.eval_every,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_every=args.checkpoint_every,
            returns_norm_momentum=args.returns_norm_momentum,
            huber_beta=args.huber_beta,
            ppo_clip_eps=args.ppo_clip_eps,
            ppo_update_epochs=args.ppo_update_epochs,
            ppo_value_clip_eps=args.ppo_value_clip_eps,
            target_kl=args.target_kl,
        ),
        device=device,
    )

    if args.resume:
        trainer.resume()

    # ---------------------------------------------------------------- data
    index_rng = np.random.default_rng(args.seed)

    def sample_episode() -> EpisodeSample:
        index = int(index_rng.integers(len(train_dataset)))
        x_true = train_dataset[index][0][None].to(device) * 2.0 - 1.0
        return EpisodeSample(x_true=x_true, H=operator, noise_std=args.measurement_noise_std)

    val_samples = [
        EpisodeSample(
            x_true=val_dataset[i][0][None].to(device) * 2.0 - 1.0,
            H=operator,
            noise_std=args.measurement_noise_std,
        )
        for i in range(args.val_images)
    ]
    val_seeds = range(args.val_seeds)

    show_progress = {"auto": sys.stderr.isatty(), "on": True, "off": False}[args.progress]
    say = tqdm.write if show_progress else (lambda message: print(message, flush=True))

    steps_per_update = args.episodes_per_update * args.flow_steps
    say("=" * 78)
    say("PPO solver selector")
    say(f"  v_theta       : {args.weights}")
    say(
        f"  problem       : SPC {args.image_size}x{args.image_size}, gamma = {args.sampling_ratio}, "
        f"Hadamard '{args.hadamard_ordering}', measurement noise std = {args.measurement_noise_std}"
    )
    say(
        f"  episode       : {args.flow_steps} flow steps, reward '{args.reward_mode}' "
        f"relative to '{args.baseline_solver}'"
    )
    say(
        f"  training      : {args.num_updates} updates x {args.episodes_per_update} episodes "
        f"({steps_per_update} decisions per update), device {device}"
    )
    say(
        f"  validation    : every {args.eval_every} updates on {args.val_images} test images "
        f"x {args.val_seeds} seed(s)"
    )
    say(
        f"  checkpoints   : {args.checkpoint_dir}  (latest.pt every update, numbered every "
        f"{args.checkpoint_every} updates = {args.checkpoint_every * args.episodes_per_update} episodes, "
        "best_agent.pt on validation)"
    )
    say("=" * 78)

    # ---------------------------------------------------------------- fixed-solver references
    # Cached next to the checkpoints; recomputed if the problem or the solvers changed.
    baseline_settings = {
        key: getattr(args, key)
        for key in (
            "weights", "flow_steps", "sampling_ratio", "hadamard_ordering", "measurement_noise_std",
            "val_images", "val_seeds", "flower_eta", "flowdps_zeta", "pnpflow_lambda", "pnpflow_zeta",
        )
    }
    baselines_path = checkpoint_dir / "fixed_policy_baselines.json"
    baselines = None
    if baselines_path.exists():
        cached = json.loads(baselines_path.read_text(encoding="utf-8"))
        if cached.get("settings") == baseline_settings:
            baselines = cached["results"]
    if baselines is None:
        baselines = {}
        for name, spec in FIXED_POLICIES.items():
            result = evaluate_policy(
                eval_env,
                fixed_policy(spec, args.flow_steps),
                val_samples,
                seeds=val_seeds,
                progress=f"  baseline: always {name}" if show_progress else None,
            )
            baselines[name] = {"psnr": result["psnr"], "ssim": result["ssim"]}
        baselines_path.write_text(
            json.dumps({"settings": baseline_settings, "results": baselines}, indent=2), encoding="utf-8"
        )
    best_fixed = max(baselines, key=lambda name: baselines[name]["psnr"])
    say("Fixed solvers on the validation set (the agent has to beat the best one):")
    for name, result in baselines.items():
        marker = "  << best fixed" if name == best_fixed else ""
        say(f"  always {name:16s} {result['psnr']:6.2f} dB   SSIM {result['ssim']:.4f}{marker}")
    say("")

    def evaluator(current_agent: PPOAgent) -> tuple[float, str]:
        result = evaluate_policy(
            eval_env,
            agent_policy(current_agent),
            val_samples,
            seeds=val_seeds,
            progress="  validating" if show_progress else None,
        )
        difference = result["psnr"] - baselines[best_fixed]["psnr"]
        description = (
            f"{difference:+.2f} dB vs always {best_fixed} | policy on image 0: "
            f"{compress_actions(result['actions'][0])}"
        )
        return result["psnr"], description

    logs = trainer.train(sample_episode, evaluator=evaluator, progress=show_progress)

    if wandb_run is not None:
        for update_log in logs:
            wandb.log(
                {key: value for key, value in update_log.items() if not math.isnan(value)},
                step=int(update_log["update"]),
            )
        wandb.log({f"baseline/{name}_psnr": result["psnr"] for name, result in baselines.items()})
        wandb_run.finish()

    say("=" * 78)
    say(f"Training finished ({len(logs)} updates in this session).")
    say(f"  best agent (validation) : {trainer._best_score:6.2f} dB")
    say(f"  best fixed solver       : {baselines[best_fixed]['psnr']:6.2f} dB  (always {best_fixed})")
    say(f"  difference              : {trainer._best_score - baselines[best_fixed]['psnr']:+6.2f} dB")
    say(f"  best agent checkpoint   : {Path(args.checkpoint_dir) / 'best_agent.pt'}")
    say(f"  per-update metrics      : {Path(args.checkpoint_dir) / 'training_log.csv'}")
    say("=" * 78)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a PPO-based flow-matching solver selector.")

    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS, help="v_theta checkpoint (train_flow.py)")

    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--input_channels", type=int, default=3)
    parser.add_argument("--num_channels", type=int, default=64)
    parser.add_argument("--num_res_blocks", type=int, default=3)
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS, help="N, with dt = 1/N")

    # ---- PPO ----
    parser.add_argument("--num_updates", type=int, default=100, help="Number of PPO updates")
    parser.add_argument("--episodes_per_update", type=int, default=8, help="Episodes (images) per PPO update")
    parser.add_argument("--minibatch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae_lambda", type=float, default=1.0)
    parser.add_argument("--value_coef", type=float, default=0.5)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--logit_temperature", type=float, default=1.0)
    parser.add_argument("--policy_hidden_dim", type=int, default=DEFAULT_POLICY_HIDDEN_DIM)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--returns_norm_momentum", type=float, default=0.99)
    parser.add_argument("--huber_beta", type=float, default=0.5)
    parser.add_argument("--ppo_clip_eps", type=float, default=0.2)
    parser.add_argument("--ppo_value_clip_eps", type=float, default=0.2)
    parser.add_argument("--ppo_update_epochs", type=int, default=4)
    parser.add_argument("--target_kl", type=float, default=0.03)
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_PPO_CHECKPOINT_DIR)
    parser.add_argument(
        "--checkpoint_every", type=int, default=10, help="Numbered snapshot every this many updates"
    )
    parser.add_argument(
        "--progress",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="tqdm progress bars (auto: only when running in a terminal)",
    )
    parser.add_argument(
        "--resume", type=str2bool, default=True, help="Continue from <checkpoint_dir>/latest.pt if it exists"
    )

    # ---- validation (decides best_agent.pt) ----
    parser.add_argument("--eval_every", type=int, default=5, help="Validate every this many updates")
    parser.add_argument("--val_images", type=int, default=16, help="First images of the CIFAR-10 test split")
    parser.add_argument("--val_seeds", type=int, default=1, help="Noise seeds per validation image")

    parser.add_argument("--use_wandb", type=str2bool, default=False)
    parser.add_argument("--project_name", type=str, default="MASTER_TESIS_FLOW")
    parser.add_argument("--name", type=str, default="run_training")

    # ---- inverse problem ----
    parser.add_argument("--sampling_ratio", type=float, default=0.5)
    parser.add_argument("--sampling_method", type=str, default="hadamard")
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument(
        "--measurement_noise_std",
        type=float,
        default=0.0,
        help="Std of the Gaussian noise added to y; also the sigma_n used by the PnPFlow prox",
    )

    # ---- reward ----
    parser.add_argument("--reward_mode", type=str, default="terminal", choices=["terminal", "dense"])
    parser.add_argument(
        "--baseline_solver",
        type=str,
        default="FlowerNullSpace",
        choices=SOLVER_NAMES + ["none"],
        help="Fixed solver whose result is subtracted from the terminal reward",
    )
    parser.add_argument("--reward_psnr_weight", type=float, default=1.0)
    parser.add_argument("--reward_ssim_weight", type=float, default=0.0)

    # ---- solvers ----
    parser.add_argument("--flower_eta", type=float, default=DEFAULT_FLOWER_ETA)
    parser.add_argument(
        "--flowdps_zeta", type=float, default=DEFAULT_FLOWDPS_ZETA, help="Guidance rate (per-step size = zeta / N)"
    )
    parser.add_argument("--pnpflow_lambda", type=float, default=DEFAULT_PNPFLOW_LAMBDA)
    parser.add_argument("--pnpflow_zeta", type=float, default=DEFAULT_PNPFLOW_ZETA)

    return parser.parse_args()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
