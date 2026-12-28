"""Tune the parameters of the five solvers on validation images, before training the agent.

Each configuration is run alone, as published (``run_fixed``), with the exact problem of the
agent (N, gamma, sigma_n). Every configuration sees the same measurements, the same x_0 and the
same noise stream, so the comparison is paired.

    python tune_solvers.py --weights <ckpt> --write_config

writes the sweep to ``results/solver_tuning/`` and the selected parameters to
``configs/solvers.json``, the only place the rest of the code reads them from.

The default grids are the ones of docs/solvers_matematica.md (section 9, 32 configurations). If
the best value falls at the end of a grid that can be extended, extend it (``--flowchef_s`` ...).
A low PSNR is a result, not a reason to drop a solver; NaNs or values that blow up are reported
and never selected.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()  # before anything imports torchvision (torchmetrics does)

from torchmetrics.functional.image import structural_similarity_index_measure

from solvers.base_flow_solver import LinearProblem, check_operator, randn_like, run_fixed
from solvers.solver_library import DEFAULT_SOLVER_CONFIG, SOLVER_CLASSES, SOLVER_NAMES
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

# An image in [-1, 1] whose reconstruction leaves this range has blown up.
DIVERGENCE_THRESHOLD = 10.0

# FlowChef grid of docs/solvers_matematica.md, written for M = 1536 measurements per image
# (32 x 32, gamma = 0.5). FlowChef's step is beta = 2 s / M, so for another M the same grid of
# beta is s * M / 1536.
FLOWCHEF_S = [30.0, 60.0, 100.0, 200.0, 350.0, 500.0]
FLOWCHEF_S_MEASUREMENTS = 1536


def build_grids(opt) -> dict[str, list[dict]]:
    return {
        "PnPFlow": [{"alpha": alpha} for alpha in opt.pnpflow_alpha],
        "Flower": [{"gamma": 0}],  # the authors' setting in their comparisons; nothing to tune
        "OTODE": [{"t0": t0} for t0 in opt.otode_t0],
        "FIG": [{"c": c, "K": K} for K in opt.fig_K for c in opt.fig_c],
        "FlowChef": [{"s": s} for s in opt.flowchef_s],
    }


def to_unit(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def image_metrics(x: torch.Tensor, x_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image PSNR (dB) and SSIM, same definitions as environment/reward.py."""
    a, b = to_unit(x), to_unit(x_true)
    mse = (a - b).square().flatten(1).mean(dim=1)
    psnr = 10.0 * torch.log10(1.0 / (mse + 1e-10))
    ssim = structural_similarity_index_measure(a, b, data_range=1.0, reduction="none")
    return psnr.cpu(), ssim.cpu()


def make_episodes(images: torch.Tensor, operator, opt, device) -> list[dict]:
    """Measurements, x_0 and noise seed of every (batch, seed): shared by all configurations."""
    episodes = []
    for seed in range(opt.num_seeds):
        for start in range(0, images.shape[0], opt.batch_size):
            x_true = images[start : start + opt.batch_size].to(device)
            episode_seed = 100_000 * seed + start
            generator = torch.Generator(device=device).manual_seed(episode_seed)
            y = operator.forward_pass(x_true)
            if opt.measurement_noise_std > 0.0:
                y = y + opt.measurement_noise_std * randn_like(y, generator)
            episodes.append(
                {"x_true": x_true, "y": y, "x0": randn_like(x_true, generator), "noise_seed": episode_seed + 1}
            )
    return episodes


def evaluate_config(solver, episodes: list[dict], operator, opt, device) -> dict:
    psnr, ssim, peak = [], [], 0.0
    for episode in episodes:
        problem = LinearProblem(
            A=operator.forward_pass,
            At=operator.transpose_pass,
            y=episode["y"],
            sigma_n=opt.measurement_noise_std,
        )
        generator = torch.Generator(device=device).manual_seed(episode["noise_seed"])
        x = run_fixed(solver, problem, episode["x0"], generator=generator)
        if not bool(torch.isfinite(x).all()):
            # One NaN is enough to discard the configuration: do not run the other batches.
            nan = float("nan")
            return {"psnr": nan, "ssim": nan, "psnr_std": nan, "max_abs": nan, "diverged": True}
        peak = max(peak, float(x.abs().max()))
        batch_psnr, batch_ssim = image_metrics(x, episode["x_true"])
        psnr.append(batch_psnr)
        ssim.append(batch_ssim)

    psnr, ssim = torch.cat(psnr), torch.cat(ssim)
    return {
        "psnr": float(psnr.mean()),
        "ssim": float(ssim.mean()),
        "psnr_std": float(psnr.std(unbiased=False)),
        "max_abs": peak,
        "diverged": peak > DIVERGENCE_THRESHOLD,
    }


def at_grid_edge(params: dict, grid: list[dict]) -> list[str]:
    """Parameters whose selected value is the smallest or largest one that was tried."""
    edges = []
    for key, value in params.items():
        values = sorted({config[key] for config in grid})
        if len(values) > 1 and value in (values[0], values[-1]):
            edges.append(f"{key} = {value:g} is the {'smallest' if value == values[0] else 'largest'} value tried")
    return edges


def main(opt) -> None:
    use_cuda = torch.cuda.is_available() and str(opt.device).startswith("cuda")
    device = torch.device(f"cuda:{opt.gpu_id}" if use_cuda else "cpu")

    model = freeze_module(load_velocity_model(opt.weights, image_size=opt.image_size, device=device))
    operator = build_spc_operator(opt.image_size, opt.sampling_ratio, ordering=opt.hadamard_ordering).to(device)
    measurements = check_operator(
        operator.forward_pass, operator.transpose_pass, (1, 3, opt.image_size, opt.image_size), device=device
    )

    dataset = load_split(opt.dataset, opt.data_dir, "val", opt.image_size)
    if opt.val_start_idx is None:
        opt.val_start_idx = validation_start(opt.dataset)
    split_name = "CIFAR-10 test" if opt.dataset == "cifar10" else f"{opt.dataset} val"
    indices = range(opt.val_start_idx, opt.val_start_idx + opt.num_images)
    images = torch.stack([dataset[i][0] for i in indices]) * 2.0 - 1.0
    episodes = make_episodes(images, operator, opt, device)

    back_projection = torch.cat(
        [image_metrics(operator.transpose_pass(e["y"]), e["x_true"])[0] for e in episodes]
    ).mean()
    print(
        f"N={opt.flow_steps} gamma={opt.sampling_ratio} (M={measurements}) sigma_n={opt.measurement_noise_std} "
        f"ordering={opt.hadamard_ordering} | validation: {split_name} [{indices.start}, {indices.stop}) "
        f"x {opt.num_seeds} seed(s) | A^T y: {back_projection:.2f} dB",
        flush=True,
    )

    if opt.flowchef_s is None:
        scale = measurements / FLOWCHEF_S_MEASUREMENTS
        opt.flowchef_s = [s * scale for s in FLOWCHEF_S]
        if scale != 1.0:
            print(f"FlowChef: default grid of s scaled by M / {FLOWCHEF_S_MEASUREMENTS} = {scale:g} (same 2 s / M)")
    grids = build_grids(opt)
    rows = []
    for cls in SOLVER_CLASSES:
        if cls.name not in opt.solvers:
            continue
        for params in grids[cls.name]:
            started = time.time()
            result = evaluate_config(cls(model, opt.flow_steps, **params), episodes, operator, opt, device)
            rows.append({"solver": cls.name, "params": params, **result, "seconds": time.time() - started})
            flag = "   << DIVERGED" if result["diverged"] else ""
            print(
                f"{cls.name:9s} {json.dumps(params):28s} PSNR {result['psnr']:6.2f} dB  SSIM {result['ssim']:.4f}  "
                f"max|x| {result['max_abs']:7.2f}  ({rows[-1]['seconds']:.0f} s){flag}",
                flush=True,
            )

    # ---------------------------------------------------------------- selection
    best: dict[str, dict] = {}
    notes: list[str] = []
    for name in SOLVER_NAMES:
        candidates = [row for row in rows if row["solver"] == name and not row["diverged"]]
        if not candidates:
            if name in opt.solvers:
                notes.append(f"{name}: every configuration diverged; nothing was selected.")
            continue
        best[name] = max(candidates, key=lambda row: row["psnr"])
        for edge in at_grid_edge(best[name]["params"], grids[name]):
            notes.append(f"{name}: {edge}; extend the grid if it can be extended.")
    for row in rows:
        if row["diverged"]:
            notes.append(f"{row['solver']} {json.dumps(row['params'])}: NaN or values out of control (not selectable).")

    # ---------------------------------------------------------------- outputs
    out_dir = Path(opt.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["solver", "params", "psnr", "ssim", "psnr_std_images", "max_abs", "diverged", "selected"])
        for row in rows:
            selected = best.get(row["solver"]) is row
            writer.writerow(
                [row["solver"], json.dumps(row["params"]), f"{row['psnr']:.4f}", f"{row['ssim']:.4f}",
                 f"{row['psnr_std']:.4f}", f"{row['max_abs']:.3f}", row["diverged"], selected]
            )

    settings = {
        "weights": opt.weights,
        "flow_steps": opt.flow_steps,
        "sampling_ratio": opt.sampling_ratio,
        "measurement_noise_std": opt.measurement_noise_std,
        "hadamard_ordering": opt.hadamard_ordering,
        "image_size": opt.image_size,
        "measurements_per_image": measurements,
        "validation": {
            "split": split_name,
            "start_idx": opt.val_start_idx,
            "num_images": opt.num_images,
            "num_seeds": opt.num_seeds,
        },
    }
    lines = [
        "# Solver tuning on validation",
        "",
        f"`{json.dumps(settings)}`",
        "",
        f"Back-projection $A^\\top y$: {back_projection:.2f} dB.",
        "",
        "## Selected configuration of each solver",
        "",
        "| Solver | Parameters | PSNR (dB) | SSIM |",
        "|---|---|---:|---:|",
    ]
    for name, row in best.items():
        lines.append(f"| {name} | `{json.dumps(row['params'])}` | {row['psnr']:.2f} | {row['ssim']:.4f} |")
    lines += ["", "## All configurations", "", "| Solver | Parameters | PSNR (dB) | SSIM | max abs | Status |",
              "|---|---|---:|---:|---:|---|"]
    for row in rows:
        status = "diverged" if row["diverged"] else ("selected" if best.get(row["solver"]) is row else "")
        lines.append(
            f"| {row['solver']} | `{json.dumps(row['params'])}` | {row['psnr']:.2f} | {row['ssim']:.4f} | "
            f"{row['max_abs']:.2f} | {status} |"
        )
    if notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in notes]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nSelected (highest validation PSNR among the configurations that did not diverge):")
    for name, row in best.items():
        print(f"  {name:9s} {json.dumps(row['params']):28s} {row['psnr']:6.2f} dB  SSIM {row['ssim']:.4f}")
    for note in notes:
        print(f"  NOTE {note}")
    print(f"Sweep: {out_dir / 'sweep.csv'}\nTable: {out_dir / 'summary.md'}")

    if opt.write_config:
        config_path = Path(opt.solver_config)
        solvers, psnr = {}, {}
        if set(opt.solvers) != set(SOLVER_NAMES):
            # Partial sweep: the other solvers keep their values, which must be tuned for this same problem.
            previous = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
            keys = ("weights", "flow_steps", "sampling_ratio", "measurement_noise_std", "hadamard_ordering", "image_size")
            tuned_for = previous.get("tuned_for") or {}
            if any(tuned_for.get(key) != settings[key] for key in keys):
                raise SystemExit(
                    "Config not written: a partial sweep (--solvers) can only update a config already tuned "
                    "for this same problem. Run the full sweep first."
                )
            solvers, psnr = previous["solvers"], previous.get("validation_psnr_db", {})
        solvers.update({name: row["params"] for name, row in best.items()})
        psnr.update({name: round(row["psnr"], 4) for name, row in best.items()})
        missing = [name for name in SOLVER_NAMES if name not in solvers]
        if missing:
            raise SystemExit(f"Config not written: no parameters for {missing}.")
        config = {
            "comment": "Written by tune_solvers.py. Parameters of the bank of solvers; the code has no defaults.",
            "tuned_for": settings,
            "validation_psnr_db": psnr,
            "solvers": {name: solvers[name] for name in SOLVER_NAMES},
        }
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Config written: {config_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep the solver parameters on validation images.")
    parser.add_argument("--weights", type=str, default=DEFAULT_FLOW_WEIGHTS)
    add_dataset_arguments(parser)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/solver_tuning")
    parser.add_argument("--solver_config", type=str, default=DEFAULT_SOLVER_CONFIG)
    parser.add_argument("--write_config", action="store_true", help="Write the selected parameters to --solver_config")
    parser.add_argument("--solvers", type=str, nargs="+", default=SOLVER_NAMES, choices=SOLVER_NAMES)

    # ---- problem: must be the exact configuration of the agent ----
    parser.add_argument("--flow_steps", type=int, default=DEFAULT_FLOW_STEPS)
    parser.add_argument("--sampling_ratio", type=float, default=DEFAULT_SAMPLING_RATIO)
    parser.add_argument("--hadamard_ordering", type=str, default="lowfreq", choices=["lowfreq", "natural"])
    parser.add_argument("--measurement_noise_std", type=float, default=DEFAULT_MEASUREMENT_NOISE_STD)

    # ---- validation images (never the test images) ----
    parser.add_argument("--val_start_idx", type=int, default=None, help="Default: see utils.datasets.validation_start")
    parser.add_argument("--num_images", type=int, default=128)
    parser.add_argument("--num_seeds", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)

    # ---- grids (docs/solvers_matematica.md, section 9) ----
    parser.add_argument("--pnpflow_alpha", type=float, nargs="+", default=[0.01, 0.1, 0.3, 0.5, 0.8, 1.0])
    parser.add_argument("--otode_t0", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    parser.add_argument("--fig_K", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--fig_c", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    parser.add_argument(
        "--flowchef_s",
        type=float,
        nargs="+",
        default=None,
        help=f"Default: {FLOWCHEF_S} for M = {FLOWCHEF_S_MEASUREMENTS}, scaled by M / {FLOWCHEF_S_MEASUREMENTS} otherwise",
    )

    main(parser.parse_args())
