"""Visual comparison: ground truth, the five solvers used alone and the PPO agent.

    python compare_methods.py --weights <v_theta ckpt> --agent_weights <folder>/best_agent.pt \
        --solver_config <configs/solvers*.json>

Every method reconstructs the same episodes: same measurements, same x_0 and same noise seed
(``FlowSolverEnv``), so the differences between columns come from the method only.

Written to --output_dir (default results/comparison):

    comparison.png       one row per image: ground truth, A^T y, each solver alone, the agent,
                         with PSNR / SSIM under every reconstruction (best PSNR of the row in bold)
    agent_actions.png    solver chosen by the agent at each flow step, one row per image
    training_curve.png   validation PSNR of the agent during training against the fixed solvers
                         (only if training_log.csv and fixed_policy_baselines.json are next to
                         --agent_weights)
    metrics.csv          PSNR and SSIM of every method on every image

By default the images are test images (CIFAR-10: test split from index 0; the validation images
used to choose best_agent.pt start at index 9000).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # writes files: works over SSH, without a display
import matplotlib.pyplot as plt
import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()  # before anything imports torchvision (torchmetrics does)

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db, ssim_value
from environment.state_builder import StateBuilder
from solvers.solver_library import DEFAULT_SOLVER_CONFIG, build_solver_library, load_solver_config, tuning_mismatches
from training.evaluation import agent_policy, compress_actions, episode_seed
from utils.datasets import SPLITS, add_dataset_arguments, load_split
from utils.flow_matching import load_velocity_model
from utils.ppo_utils import (
    DEFAULT_FLOW_STEPS,
    DEFAULT_FLOW_WEIGHTS,
    DEFAULT_MEASUREMENT_NOISE_STD,
    DEFAULT_POLICY_HIDDEN_DIM,
    DEFAULT_PPO_AGENT_WEIGHTS,
    DEFAULT_SAMPLING_RATIO,
    freeze_module,
    load_agent_checkpoint,
    resolve_agent_checkpoint,
)
from utils.SPC_model import build_spc_operator

AGENT = "PPO agent"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
# One colour per solver, in the order of the bank (action 0, 1, ...): it follows the solver in every figure.
SOLVER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def to_image(x: torch.Tensor):
    """(1, C, H, W) in [-1, 1] -> (H, W, C) in [0, 1]."""
    return ((x.detach() + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


def reconstruct_all(env: FlowSolverEnv, agent: PPOAgent, samples, seeds) -> list[dict]:
    """Each solver alone and the agent on every sample. One dict per image: the images to show,
    PSNR and SSIM of every method and the actions of the agent."""
    names = env.solver_library.solver_names
    act = agent_policy(agent)
    rows = []
    for sample, seed in zip(samples, seeds):
        env.begin_episode(sample, seed=seed)
        final = {name: env.run_fixed(action) for action, name in enumerate(names)}

        state, mask = env.reset(sample, seed=seed)  # same seed: same measurements, x_0 and noise
        back_projection = env.operator.transpose_pass(env.problem.y)
        actions, done = [], False
        while not done:
            action = int(act(state, mask, len(actions)))
            state, mask, _, done, _ = env.step(action)
            actions.append(action)
        final[AGENT] = env.x_current

        rows.append(
            {
                "ground_truth": to_image(sample.x_true),
                "back_projection": to_image(back_projection),
                "back_projection_psnr": psnr_db(back_projection, sample.x_true),
                "images": {name: to_image(x) for name, x in final.items()},
                "psnr": {name: psnr_db(x, sample.x_true) for name, x in final.items()},
                "ssim": {name: ssim_value(x, sample.x_true) for name, x in final.items()},
                "actions": actions,
            }
        )
    return rows


def mean(values) -> float:
    values = [v for v in values if math.isfinite(v)]
    return sum(values) / len(values) if values else float("nan")


def plot_comparison(rows: list[dict], labels: list[str], path: Path) -> None:
    methods = list(rows[0]["images"])
    columns = ["Ground truth", "A^T y"] + methods
    fig, axes = plt.subplots(
        len(rows), len(columns), figsize=(1.55 * len(columns), 1.85 * len(rows) + 0.5), squeeze=False
    )
    for r, row in enumerate(rows):
        best = max(methods, key=lambda name: row["psnr"][name] if math.isfinite(row["psnr"][name]) else -math.inf)
        for c, column in enumerate(columns):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if column == "Ground truth":
                ax.imshow(row["ground_truth"], interpolation="nearest")
                ax.set_ylabel(labels[r], fontsize=8, color=MUTED)
                caption, weight = "", "normal"
            elif column == "A^T y":
                ax.imshow(row["back_projection"], interpolation="nearest")
                caption, weight = f"{row['back_projection_psnr']:.2f} dB", "normal"
            else:
                ax.imshow(row["images"][column], interpolation="nearest")
                caption = f"{row['psnr'][column]:.2f} dB\nSSIM {row['ssim'][column]:.3f}"
                weight = "bold" if column == best else "normal"
            ax.set_xlabel(caption, fontsize=8, color=INK, fontweight=weight)
            if r == 0:
                title = column
                if column in methods:
                    title += f"\nmean {mean(row_['psnr'][column] for row_ in rows):.2f} dB"
                ax.set_title(title, fontsize=9, color=INK, fontweight="bold" if column == AGENT else "normal")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_actions(rows: list[dict], labels: list[str], solvers, path: Path) -> None:
    """One horizontal strip per image: the solver the agent applied at each step."""
    steps = len(rows[0]["actions"])
    fixed = [solver.name for solver in solvers]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(rows) + 1.6))
    for r, row in enumerate(rows):
        start = 0
        for action, run in groupby(row["actions"]):
            length = len(list(run))
            ax.barh(r, length, left=start, height=0.72, color=SOLVER_COLORS[action], edgecolor="white", linewidth=1.5)
            if length >= 3:  # the letter keeps the solver readable without relying on colour
                ax.text(start + length / 2, r, solvers[action].letter, ha="center", va="center", fontsize=8, color=INK)
            start += length
        best_fixed = max(fixed, key=lambda name: row["psnr"][name] if math.isfinite(row["psnr"][name]) else -math.inf)
        gain = row["psnr"][AGENT] - row["psnr"][best_fixed]
        ax.text(
            steps + 0.8, r, f"{row['psnr'][AGENT]:.2f} dB  ({gain:+.2f} vs {best_fixed})",
            ha="left", va="center", fontsize=8, color=INK,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8, color=MUTED)
    ax.invert_yaxis()
    ax.set_xlim(0, steps)
    ax.set_xlabel(f"Flow step k  (t = k / {steps}: noise on the left, image on the right)", fontsize=9, color=INK)
    ax.tick_params(axis="both", length=0, labelsize=8, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SOLVER_COLORS[action]) for action in range(len(solvers))
    ]
    ax.legend(
        handles, [f"{solver.letter} = {solver.name}" for solver in solvers],
        loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(solvers), frameon=False, fontsize=8, handlelength=1.2,
    )
    ax.set_title(
        "Solver chosen by the agent at each step  (right: agent PSNR and gain over the best single solver)",
        fontsize=9, color=INK, loc="left", pad=26,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_training(folder: Path, solver_names: list[str], path: Path) -> bool:
    """Validation PSNR of the agent along training, against each solver alone on the same images."""
    log_path, baselines_path = folder / "training_log.csv", folder / "fixed_policy_baselines.json"
    if not (log_path.exists() and baselines_path.exists()):
        return False
    with open(log_path, newline="", encoding="utf-8") as handle:
        log = [row for row in csv.DictReader(handle) if row.get("val_score") not in (None, "", "nan")]
    points = [(float(row["update"]), float(row["val_score"])) for row in log]
    points = [(update, score) for update, score in points if math.isfinite(score)]
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))["results"]
    if not points:
        return False

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for action, name in enumerate(solver_names):
        if name in baselines and math.isfinite(baselines[name]["psnr"]):
            value = baselines[name]["psnr"]
            ax.axhline(value, color=SOLVER_COLORS[action], linewidth=2, label=f"always {name}: {value:.2f} dB")
    updates, scores = zip(*points)
    best = max(scores)
    ax.plot(updates, scores, color=INK, linewidth=2, marker="o", markersize=4, label=f"{AGENT} (best: {best:.2f} dB)")
    ax.set_xlabel("PPO update", fontsize=9, color=INK)
    ax.set_ylabel("Validation PSNR (dB)", fontsize=9, color=INK)
    ax.set_title("Agent on the validation images during training vs. each solver alone", fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8, colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def write_metrics(rows: list[dict], indices: list[int], path: Path) -> None:
    methods = list(rows[0]["images"])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "agent_policy"] + [f"psnr_{m}" for m in methods] + [f"ssim_{m}" for m in methods])
        for index, row in zip(indices, rows):
            writer.writerow(
                [index, compress_actions(row["actions"])]
                + [f"{row['psnr'][m]:.4f}" for m in methods]
                + [f"{row['ssim'][m]:.4f}" for m in methods]
            )


def main(opt) -> None:
    use_cuda = torch.cuda.is_available() and str(opt.device).startswith("cuda")
    device = torch.device(f"cuda:{opt.gpu_id}" if use_cuda else "cpu")

    model = freeze_module(load_velocity_model(opt.weights, image_size=opt.image_size, device=device))
    operator = build_spc_operator(opt.image_size, opt.sampling_ratio, ordering=opt.hadamard_ordering).to(device)
    solver_config = load_solver_config(opt.solver_config)
    library = build_solver_library(model, opt.flow_steps, solver_config["solvers"])
    for mismatch in tuning_mismatches(
        solver_config,
        flow_steps=opt.flow_steps,
        sampling_ratio=opt.sampling_ratio,
        measurement_noise_std=opt.measurement_noise_std,
        hadamard_ordering=opt.hadamard_ordering,
        image_size=opt.image_size,
    ):
        print(f"WARNING: solver parameters not tuned for this problem ({mismatch}).")

    state_builder = StateBuilder(action_count=library.action_dim)
    env = FlowSolverEnv(
        library,
        state_builder,
        operator,
        image_shape=(3, opt.image_size, opt.image_size),
        device=device,
        baseline_action=None,
    )
    agent = PPOAgent(
        state_dim=state_builder.state_dim,
        action_dim=library.action_dim,
        hidden_dim=opt.policy_hidden_dim,
        flow_steps=library.steps,
        time_feature=StateBuilder.TIME_FEATURE,
    ).to(device)
    agent_path = resolve_agent_checkpoint(opt.agent_weights)
    # Fails if the agent was trained with other solvers or other solver parameters.
    load_agent_checkpoint(agent, agent_path, device, library)
    agent.eval()

    dataset = load_split(opt.dataset, opt.data_dir, opt.split, opt.image_size)
    indices = opt.indices if opt.indices else list(range(opt.start_idx, opt.start_idx + opt.num_images))
    samples = [
        EpisodeSample((dataset[i][0][None] * 2 - 1).to(device), noise_std=opt.measurement_noise_std) for i in indices
    ]
    rows = reconstruct_all(env, agent, samples, [episode_seed(opt.seed, i) for i in indices])
    labels = [f"{opt.split} #{i}" for i in indices]

    out_dir = Path(opt.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_comparison(rows, labels, out_dir / "comparison.png")
    plot_actions(rows, labels, library.solvers, out_dir / "agent_actions.png")
    write_metrics(rows, indices, out_dir / "metrics.csv")
    has_curve = plot_training(Path(agent_path).parent, library.solver_names, out_dir / "training_curve.png")

    methods = list(rows[0]["images"])
    print(f"\n{len(rows)} images of the {opt.split} split, agent: {agent_path}")
    print(f"  {'A^T y':10s} PSNR {mean(row['back_projection_psnr'] for row in rows):6.2f} dB")
    # An image counts for every method that reaches its best PSNR, to the 4 decimals of metrics.csv:
    # an agent that reproduces a fixed solver ties with it instead of losing every image to it.
    top = [max(round(row["psnr"][m], 4) for m in methods) for row in rows]
    for method in methods:
        wins = sum(round(row["psnr"][method], 4) == best for row, best in zip(rows, top))
        print(
            f"  {method:10s} PSNR {mean(row['psnr'][method] for row in rows):6.2f} dB | "
            f"SSIM {mean(row['ssim'][method] for row in rows):.4f} | best or tied on {wins}/{len(rows)} images"
        )
    print("\nPolicy of the agent (letter = solver, number = consecutive steps):")
    for label, row in zip(labels, rows):
        print(f"  {label:12s} {compress_actions(row['actions'])}")
    written = ["comparison.png", "agent_actions.png", "metrics.csv"] + (["training_curve.png"] if has_curve else [])
    print(f"\nWritten to {out_dir}: {', '.join(written)}")
    if not has_curve:
        print("training_curve.png skipped: no training_log.csv / fixed_policy_baselines.json next to the agent.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures comparing the solvers alone, the PPO agent and the ground truth.")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS, help="v_theta checkpoint")
    parser.add_argument("--agent_weights", type=str, default=DEFAULT_PPO_AGENT_WEIGHTS)
    parser.add_argument("--solver_config", type=str, default=DEFAULT_SOLVER_CONFIG)
    add_dataset_arguments(parser)
    parser.add_argument("--split", type=str, default="test", choices=SPLITS)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_images", type=int, default=6)
    parser.add_argument("--indices", type=int, nargs="+", default=None, help="Explicit images (overrides --start_idx)")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the measurement noise and of x_0")
    parser.add_argument("--output_dir", type=str, default="results/comparison")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--policy_hidden_dim", type=int, default=DEFAULT_POLICY_HIDDEN_DIM)

    parser.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument("--measurement_noise_std", type=float, default=DEFAULT_MEASUREMENT_NOISE_STD)
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS)

    main(parser.parse_args())
