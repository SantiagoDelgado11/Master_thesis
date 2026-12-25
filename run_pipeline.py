"""Pre-train v_theta with every flow matching method and then a PPO agent on top of each checkpoint.

Two lanes run concurrently on the same GPU:
    flow lane : cfm -> otcfm -> reflow pairs (teacher = cfm) -> rf (2-Rectified Flow)
    agent lane: PPO agent for each v_theta as soon as its checkpoint is complete

Every stage is skipped if already finished, and flow trainings resume from latest.pth.tar,
so the script can simply be relaunched after an interruption.
"""

import argparse
import subprocess
import sys
import threading
from pathlib import Path

import torch

from train_flow import build_path_name


FM_ORDER = ["cfm", "otcfm", "rf"]


def run_stage(name: str, command: list[str], log_dir: Path) -> None:
    log_path = log_dir / f"{name}.log"
    print(f"[pipeline] start {name} (log: {log_path})", flush=True)
    with open(log_path, "a", encoding="utf-8") as log_file:
        subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, check=True)
    print(f"[pipeline] done  {name}", flush=True)


def flow_checkpoint(args, method: str) -> Path:
    run_args = argparse.Namespace(
        fm_method=method,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        image_size=32,
        gpu_id=args.gpu_id,
        channels=3,
        save_img=args.save_img,
    )
    return Path(args.weights_dir) / build_path_name(run_args) / "checkpoints" / "latest.pth.tar"


def flow_finished(checkpoint: Path, epochs: int) -> bool:
    if not checkpoint.exists():
        return False
    return int(torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"]) >= epochs - 1


def flow_lane(args, ready: dict[str, threading.Event], log_dir: Path) -> None:
    try:
        for method in FM_ORDER:
            checkpoint = flow_checkpoint(args, method)
            if not flow_finished(checkpoint, args.epochs):
                command = [
                    sys.executable, "train_flow.py",
                    "--fm_method", method,
                    "--epochs", str(args.epochs),
                    "--batch_size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--seed", str(args.seed),
                    "--save_img", str(args.save_img),
                    "--gpu_id", args.gpu_id,
                    "--save_path", args.weights_dir,
                ]
                if method == "rf":
                    pairs = Path(args.weights_dir) / "reflow_pairs_cfm.pt"
                    if not pairs.exists():
                        run_stage("reflow_pairs", [
                            sys.executable, "generate_reflow_pairs.py",
                            "--teacher", str(flow_checkpoint(args, "cfm")),
                            "--out", str(pairs),
                            "--num_pairs", str(args.reflow_num_pairs),
                            "--steps", str(args.reflow_steps),
                            "--gpu_id", args.gpu_id,
                        ], log_dir)
                    command += ["--reflow_pairs", str(pairs)]
                if checkpoint.exists():
                    command += ["--resume", str(checkpoint)]
                run_stage(f"flow_{method}", command, log_dir)
            ready[method].set()
    finally:
        # Unblock the agent lane even if a flow stage failed; it skips unfinished checkpoints.
        for event in ready.values():
            event.set()


def agent_lane(args, ready: dict[str, threading.Event], log_dir: Path) -> None:
    for method in FM_ORDER:
        ready[method].wait()
        checkpoint = flow_checkpoint(args, method)
        if not flow_finished(checkpoint, args.epochs):
            print(f"[pipeline] skip ppo_{method}: v_theta not finished", flush=True)
            continue
        # New folder name: agents of the previous 3-solver bank are not compatible.
        agent_dir = Path(args.weights_dir) / f"ppo_literature_solvers_{method}"
        done_marker = agent_dir / "DONE"
        if done_marker.exists():
            continue
        run_stage(f"ppo_{method}", [
            sys.executable, "run_training.py",
            "--weights", str(checkpoint),
            "--num_updates", str(args.num_updates),
            "--checkpoint_dir", str(agent_dir),
            "--gpu_id", args.gpu_id,
            "--name", f"ppo_{method}",
        ], log_dir)
        done_marker.touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--save_img", type=int, default=20)
    parser.add_argument("--num_updates", type=int, default=100, help="PPO updates per agent")
    parser.add_argument("--reflow_num_pairs", type=int, default=50000)
    parser.add_argument("--reflow_steps", type=int, default=100)
    parser.add_argument("--weights_dir", type=str, default="weights")
    parser.add_argument("--gpu_id", type=str, default="0")
    args = parser.parse_args()

    log_dir = Path("results") / "pipeline"
    log_dir.mkdir(parents=True, exist_ok=True)

    ready = {method: threading.Event() for method in FM_ORDER}
    flow_thread = threading.Thread(target=flow_lane, args=(args, ready, log_dir))
    flow_thread.start()
    agent_lane(args, ready, log_dir)
    flow_thread.join()
    print("[pipeline] finished", flush=True)


if __name__ == "__main__":
    main()
