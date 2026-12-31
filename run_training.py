from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()  # before anything imports torchvision (torchmetrics does)

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.state_builder import StateBuilder
from solvers.solver_library import (
    DEFAULT_SOLVER_CONFIG,
    SOLVER_NAMES,
    SolverLibrary,
    build_solver_library,
    load_solver_config,
    tuning_mismatches,
)
from training.evaluation import (
    agent_policy,
    compress_actions,
    evaluate_fixed_solver,
    evaluate_policy,
    parse_schedule,
)
from training.reinforce_trainer import PPOTrainer, PPOTrainerConfig, check_run_settings
from utils.datasets import add_dataset_arguments, load_split, validation_start
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_MEASUREMENT_NOISE_STD,
    DEFAULT_POLICY_HIDDEN_DIM,
    DEFAULT_PPO_CHECKPOINT_DIR,
    DEFAULT_SAMPLING_RATIO,
    DEFAULT_VAL_START_IDX,
    freeze_module,
)
from utils.SPC_model import build_spc_operator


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

    import wandb  # only when asked for: importing it takes seconds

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


def read_initial_policy(spec: str, library: SolverLibrary) -> list[int]:
    """--init_policy: a schedule such as 'G45 F4 G1', or the JSON written by search_schedules.py."""
    if spec.lower().endswith(".json"):
        found = json.loads(Path(spec).read_text(encoding="utf-8"))
        if found.get("solver_bank") != library.describe():
            raise ValueError(
                f"{spec} was searched with another bank of solvers (other parameters or flow steps): "
                "run search_schedules.py again for this one."
            )
        spec = found["best_policy"]
    schedule = parse_schedule(spec, library.steps)
    for k, action in enumerate(schedule):
        solver = library.get_solver(action)
        if not solver.available(solver.time(k)):
            raise ValueError(f"--init_policy asks for {solver.name} at step {k}, where it is masked.")
    return schedule


def train(args) -> None:
    set_seed(args.seed)

    wandb_run = setup_wandb(args)

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir = str(checkpoint_dir)

    use_cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    device = torch.device(f"cuda:{args.gpu_id}" if use_cuda else "cpu")
    if args.val_start_idx is None:
        args.val_start_idx = validation_start(args.dataset)

    # A checkpoint only makes sense for the run it comes from. These settings are stored in it and
    # a run with other settings is not resumed: its policy, its critic and its best score belong
    # to another problem. The reward reference and the starting policy are added below, once the
    # fixed solvers are scored; what is already known is checked now, before anything slow runs.
    run_settings = {
        **{
            key: getattr(args, key)
            for key in (
                "dataset", "image_size", "sampling_ratio", "hadamard_ordering", "measurement_noise_std",
                "reward_mode", "reward_psnr_weight", "reward_ssim_weight", "init_prob",
                "val_start_idx", "val_images", "val_seeds",
            )
        },
        "weights": Path(args.weights).as_posix(),
    }
    latest = checkpoint_dir / "latest.pt"
    if args.resume and latest.exists():
        check_run_settings(torch.load(latest, map_location="cpu", weights_only=False), run_settings, latest)

    model = build_backbone(args=args, device=device)

    if str(args.sampling_method).lower() != "hadamard":
        raise ValueError(f"Unsupported sampling_method='{args.sampling_method}'. Only 'hadamard' is supported.")

    train_dataset = load_split(args.dataset, args.data_dir, "train", args.image_size)
    val_dataset = load_split(args.dataset, args.data_dir, "val", args.image_size)

    # The operator does not change between episodes: build it once.
    operator = build_spc_operator(args.image_size, args.sampling_ratio, ordering=args.hadamard_ordering).to(device)

    # Solver parameters come from the configuration file only (no defaults in the code).
    solver_config = load_solver_config(args.solver_config)
    solver_library = build_solver_library(model, args.flow_steps, solver_config["solvers"])
    image_shape = (args.input_channels, args.image_size, args.image_size)

    state_builder = StateBuilder(action_count=solver_library.action_dim)
    # "best" is resolved below, once the fixed solvers have been scored on the validation set.
    baseline_action = SOLVER_NAMES.index(args.baseline_solver) if args.baseline_solver in SOLVER_NAMES else None
    # Creating the environment checks that the operator has orthonormal rows (check_operator).
    env = FlowSolverEnv(
        solver_library=solver_library,
        state_builder=state_builder,
        operator=operator,
        image_shape=image_shape,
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
        operator=operator,
        image_shape=image_shape,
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
        flow_steps=solver_library.steps,
        time_feature=StateBuilder.TIME_FEATURE,
    ).to(device)

    # ---------------------------------------------------------------- data
    index_rng = np.random.default_rng(args.seed)

    def sample_episode() -> EpisodeSample:
        index = int(index_rng.integers(len(train_dataset)))
        x_true = train_dataset[index][0][None].to(device) * 2.0 - 1.0
        return EpisodeSample(x_true=x_true, noise_std=args.measurement_noise_std)

    val_samples = [
        EpisodeSample(
            x_true=val_dataset[i][0][None].to(device) * 2.0 - 1.0,
            noise_std=args.measurement_noise_std,
        )
        for i in range(args.val_start_idx, args.val_start_idx + args.val_images)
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
    say(f"  solvers       : {args.solver_config}")
    for action, solver in enumerate(solver_library.solvers):
        say(f"                  {action} {solver.name:9s} {solver.params}")
    say(
        f"  training      : {args.num_updates} updates x {args.episodes_per_update} episodes "
        f"({steps_per_update} decisions per update), device {device}"
    )
    say(
        f"  data          : {args.dataset} ({args.data_dir}), {len(train_dataset)} training images\n"
        f"  validation    : every {args.eval_every} updates on {args.val_images} images "
        f"(validation images from index {args.val_start_idx}) x {args.val_seeds} seed(s)"
    )
    say(
        f"  checkpoints   : {args.checkpoint_dir}  (latest.pt every update, numbered every "
        f"{args.checkpoint_every} updates = {args.checkpoint_every * args.episodes_per_update} episodes, "
        "best_agent.pt on validation, training_log.csv)"
    )
    say("=" * 78)
    for mismatch in tuning_mismatches(
        solver_config,
        flow_steps=args.flow_steps,
        sampling_ratio=args.sampling_ratio,
        measurement_noise_std=args.measurement_noise_std,
        hadamard_ordering=args.hadamard_ordering,
        image_size=args.image_size,
    ):
        say(f"WARNING: solver parameters not tuned for this problem ({mismatch}). Run tune_solvers.py --write_config.")

    # ---------------------------------------------------------------- fixed-solver references
    # Cached next to the checkpoints; recomputed if the problem or the solvers changed.
    baseline_settings = {
        key: getattr(args, key)
        for key in (
            "weights", "dataset", "image_size", "sampling_ratio", "hadamard_ordering", "measurement_noise_std",
            "val_start_idx", "val_images", "val_seeds",
        )
    }
    baseline_settings["solver_bank"] = solver_library.describe()
    baselines_path = checkpoint_dir / "fixed_policy_baselines.json"
    baselines = None
    if baselines_path.exists():
        cached = json.loads(baselines_path.read_text(encoding="utf-8"))
        if cached.get("settings") == baseline_settings:
            baselines = cached["results"]
    if baselines is None:
        baselines = {}
        for action, name in enumerate(SOLVER_NAMES):
            # Each solver alone, as published, on the same episodes the agent is validated on.
            result = evaluate_fixed_solver(
                eval_env,
                action,
                val_samples,
                seeds=val_seeds,
                progress=f"  baseline: always {name}" if show_progress else None,
            )
            baselines[name] = {"psnr": result["psnr"], "ssim": result["ssim"]}
        baselines_path.write_text(
            json.dumps({"settings": baseline_settings, "results": baselines}, indent=2), encoding="utf-8"
        )
    best_fixed = max(
        baselines,
        key=lambda name: baselines[name]["psnr"] if math.isfinite(baselines[name]["psnr"]) else float("-inf"),
    )
    say("Fixed solvers on the validation set (the agent has to beat the best one):")
    for name, result in baselines.items():
        marker = "  << best fixed" if name == best_fixed else ""
        say(f"  always {name:9s} {result['psnr']:6.2f} dB   SSIM {result['ssim']:.4f}{marker}")

    # The reward reference and the starting policy follow the best fixed solver unless a solver
    # is named: copying the reference is worth exactly 0, so if the reference is not the best
    # solver the agent can settle on a policy that loses to it.
    if args.baseline_solver == "best":
        env.set_baseline(SOLVER_NAMES.index(best_fixed))
    reference = best_fixed if args.baseline_solver == "best" else args.baseline_solver
    say(f"Reward: PSNR gained over always {reference}." if reference != "none" else "Reward: PSNR, no reference.")
    init_solver = best_fixed if args.init_solver == "best" else args.init_solver
    initial_schedule = read_initial_policy(args.init_policy, solver_library) if args.init_policy else None
    initial_policy = compress_actions(initial_schedule) if initial_schedule is not None else init_solver

    run_settings.update({"reward_reference": reference, "initial_policy": initial_policy})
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
        run_settings=run_settings,
    )

    resumed = bool(args.resume) and trainer.resume()
    if resumed and trainer.start_update > args.num_updates:
        say(
            f"This run already finished its {args.num_updates} updates: nothing to train. Pass a larger "
            "--num_updates to continue it, or --resume false to train again from the start (the "
            "checkpoints and the log of this folder are overwritten)."
        )
        if wandb_run is not None:
            wandb_run.finish()
        return
    if resumed:
        say("Resumed run: the policy continues from the checkpoint of this same run.")
    elif initial_schedule is not None:
        agent.favor_schedule(initial_schedule, args.init_prob)
        say(
            f"Initial policy: the schedule {initial_policy} with probability {args.init_prob:.2f} at every "
            "step (the agent starts at that mix of solvers and learns where leaving it pays off)."
        )
    elif init_solver != "none":
        agent.favor_action(SOLVER_NAMES.index(init_solver), args.init_prob)
        say(
            f"Initial policy: {init_solver} with probability {args.init_prob:.2f} at every step "
            "(the agent starts at that solver and learns where leaving it pays off)."
        )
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
            wandb_run.log(
                {key: value for key, value in update_log.items() if not math.isnan(value)},
                step=int(update_log["update"]),
            )
        wandb_run.log({f"baseline/{name}_psnr": result["psnr"] for name, result in baselines.items()})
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
    add_dataset_arguments(parser)
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_FLOW_WEIGHTS,
        help="v_theta checkpoint: train_flow.py or a published one (download_pretrained.py)",
    )

    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--input_channels", type=int, default=3)
    # Only for v_theta checkpoints that did not store their U-Net size (the checkpoint's size wins).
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
        "--resume",
        type=str2bool,
        default=True,
        help="Continue from <checkpoint_dir>/latest.pt if it exists (refused if that run had other "
        "settings); false: start a new run in the folder",
    )

    # ---- validation (decides best_agent.pt) ----
    parser.add_argument("--eval_every", type=int, default=5, help="Validate every this many updates")
    parser.add_argument("--val_images", type=int, default=16, help="Number of validation images")
    parser.add_argument(
        "--val_start_idx",
        type=int,
        default=None,
        help=f"First validation image (default: {DEFAULT_VAL_START_IDX} in the CIFAR-10 test split, whose "
        "lower indices are the test images; 0 in the validation split of the other datasets)",
    )
    parser.add_argument("--val_seeds", type=int, default=1, help="Noise seeds per validation image")

    parser.add_argument("--use_wandb", type=str2bool, default=False)
    parser.add_argument("--project_name", type=str, default="MASTER_TESIS_FLOW")
    parser.add_argument("--name", type=str, default="run_training")

    # ---- inverse problem ----
    parser.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    parser.add_argument("--sampling_method", type=str, default="hadamard")
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument(
        "--measurement_noise_std",
        type=float,
        default=DEFAULT_MEASUREMENT_NOISE_STD,
        help="Std sigma_n of the Gaussian noise added to y (images in [-1, 1]); Flower and OT-ODE use it",
    )

    # ---- reward ----
    parser.add_argument("--reward_mode", type=str, default="terminal", choices=["terminal", "dense"])
    parser.add_argument(
        "--baseline_solver",
        type=str,
        default="best",
        choices=SOLVER_NAMES + ["best", "none"],
        help="Fixed solver whose result is subtracted from the terminal reward "
        "(best: the best fixed solver on the validation set)",
    )
    parser.add_argument(
        "--init_solver",
        type=str,
        default="best",
        choices=SOLVER_NAMES + ["best", "none"],
        help="Solver the initial policy picks with probability --init_prob "
        "(best: the best fixed solver on validation; none: uniform start)",
    )
    parser.add_argument(
        "--init_policy",
        type=str,
        default=None,
        help="Start from a mix of solvers instead of one: a schedule such as 'G45 F4 G1' or the JSON "
        "written by search_schedules.py (overrides --init_solver)",
    )
    parser.add_argument("--init_prob", type=float, default=0.95)
    parser.add_argument("--reward_psnr_weight", type=float, default=1.0)
    parser.add_argument("--reward_ssim_weight", type=float, default=0.0)

    # ---- solvers ----
    parser.add_argument(
        "--solver_config",
        type=str,
        default=DEFAULT_SOLVER_CONFIG,
        help="JSON file with the parameters of the five solvers (written by tune_solvers.py)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
