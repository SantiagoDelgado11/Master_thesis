from __future__ import annotations

import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import ssim_value
from training.rollout import rollout_episode
from solvers.solver_library import check_agent_solvers
from utils.ppo_utils import DEFAULT_PPO_CHECKPOINT_DIR


@dataclass
class PPOTrainerConfig:
    """Configuration for PPO actor-critic training."""

    num_updates: int = 100
    episodes_per_update: int = 8
    minibatch_size: int = 256
    eval_every: int = 5
    gamma: float = 1.0
    # 1.0 = Monte Carlo advantages. With the terminal reward every step of an episode is credited
    # with the final quality, which is what the policy has to optimize.
    gae_lambda: float = 1.0
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    checkpoint_dir: str = DEFAULT_PPO_CHECKPOINT_DIR
    # Numbered snapshot every this many updates (latest.pt is refreshed after every update).
    checkpoint_every: int = 10
    normalize_returns: bool = True
    normalize_advantages: bool = True
    max_abs_advantage: float = 5.0
    returns_norm_momentum: float = 0.99
    huber_beta: float = 0.5
    ppo_clip_eps: float = 0.2
    ppo_update_epochs: int = 4
    ppo_value_clip_eps: float = 0.2
    target_kl: float = 0.03
    eps: float = 1e-8


class PPOTrainer:
    """PPO + GAE trainer. Each update uses a batch of `episodes_per_update` full episodes."""

    def __init__(
        self,
        agent: PPOAgent,
        env: FlowSolverEnv,
        config: PPOTrainerConfig,
        device: str | torch.device,
    ) -> None:
        self.agent = agent
        self.env = env
        self.config = config
        self.device = torch.device(device)
        self.solver_names = list(env.solver_library.solver_names)

        self.optimizer = optim.Adam(
            self.agent.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self._running_return_mean = 0.0
        self._running_return_var = 1.0
        self._return_stats_initialized = False
        self._best_score = float("-inf")
        self._start_update = 1
        self._logged_rows = 0
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ checkpoints / logs
    def _checkpoint_payload(self, update: int, update_log: dict[str, float]) -> dict:
        return {
            "update": update,
            "agent_state": self.agent.state_dict(),
            # Name and parameters of every solver: the actions only mean something with this bank.
            "solver_bank": self.env.solver_library.describe(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.config.__dict__,
            "metrics": update_log,
            "best_score": self._best_score,
            "running_return_mean": self._running_return_mean,
            "running_return_var": self._running_return_var,
            "return_stats_initialized": self._return_stats_initialized,
        }

    @staticmethod
    def _atomic_save(obj, path: Path) -> None:
        tmp_path = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)

    def resume(self, path: str | Path | None = None) -> bool:
        """Restore agent, optimizer and running statistics from ``latest.pt``. Returns True if resumed."""
        path = Path(path) if path is not None else Path(self.config.checkpoint_dir) / "latest.pt"
        if not path.exists():
            return False
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if "update" not in payload:
            raise RuntimeError(
                f"{path} was written by the previous trainer (different state and reward). "
                "Use a new --checkpoint_dir or pass --resume false."
            )
        check_agent_solvers(payload, self.env.solver_library, path)
        self.agent.load_state_dict(payload["agent_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self._best_score = float(payload.get("best_score", float("-inf")))
        self._running_return_mean = float(payload.get("running_return_mean", 0.0))
        self._running_return_var = float(payload.get("running_return_var", 1.0))
        self._return_stats_initialized = bool(payload.get("return_stats_initialized", False))
        self._start_update = int(payload["update"]) + 1
        print(f"Resumed PPO training from {path} (next update: {self._start_update})")
        return True

    def _append_log(self, update_log: dict[str, float]) -> None:
        """Append one row per update to training_log.csv so metrics survive an interruption."""
        log_path = Path(self.config.checkpoint_dir) / "training_log.csv"
        fresh = self._start_update == 1 and self._logged_rows == 0
        write_header = fresh or not log_path.exists()
        with open(log_path, "w" if fresh else "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(update_log))
            if write_header:
                writer.writeheader()
            writer.writerow(update_log)
        self._logged_rows += 1

    def _save_checkpoint(self, update: int, update_log: dict[str, float], is_best: bool) -> str | None:
        """Save latest / periodic / best checkpoints. Returns the name of the periodic snapshot, if any."""
        checkpoint_dir = Path(self.config.checkpoint_dir)
        payload = self._checkpoint_payload(update, update_log)

        # latest.pt is refreshed every update (it is what `resume` reads); numbered snapshots are periodic.
        self._atomic_save(payload, checkpoint_dir / "latest.pt")

        snapshot = None
        every = max(1, int(self.config.checkpoint_every))
        if update % every == 0 or update == self.config.num_updates:
            snapshot = f"update_{update:05d}.pt"
            self._atomic_save(payload, checkpoint_dir / snapshot)

        if is_best:
            best = {key: payload[key] for key in ("update", "agent_state", "solver_bank", "metrics")}
            self._atomic_save(best, checkpoint_dir / "best_agent.pt")
        return snapshot

    # ------------------------------------------------------------------ returns / advantages
    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        std = advantages.std(unbiased=False)
        centered = advantages - advantages.mean()
        if torch.isnan(std) or std.item() < self.config.eps:
            return centered
        normalized = centered / (std + self.config.eps)
        return torch.clamp(normalized, -self.config.max_abs_advantage, self.config.max_abs_advantage)

    def _normalize_returns_online(self, returns: torch.Tensor) -> torch.Tensor:
        mean = returns.mean().item()
        var = returns.var(unbiased=False).item() if returns.numel() > 1 else 0.0

        var = max(var, self.config.eps)
        if not self._return_stats_initialized:
            # Start from the first batch statistics instead of the arbitrary (0, 1) prior.
            self._running_return_mean = mean
            self._running_return_var = var
            self._return_stats_initialized = True
        else:
            m = self.config.returns_norm_momentum
            self._running_return_mean = m * self._running_return_mean + (1.0 - m) * mean
            self._running_return_var = m * self._running_return_var + (1.0 - m) * var

        denom = (self._running_return_var**0.5) + self.config.eps
        normalized = (returns - self._running_return_mean) / denom
        return torch.clamp(normalized, -self.config.max_abs_advantage, self.config.max_abs_advantage)

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GAE over one episode: delta_t = r_t + gamma V(s_{t+1}) - V(s_t), V(terminal) = 0."""
        advantages = torch.zeros_like(rewards)
        gae = torch.tensor(0.0, dtype=torch.float32, device=rewards.device)
        next_value = torch.tensor(0.0, dtype=torch.float32, device=rewards.device)

        for t in reversed(range(rewards.shape[0])):
            not_done = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * next_value * not_done - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * not_done * gae
            advantages[t] = gae
            next_value = values[t]

        returns = advantages + values
        return advantages, returns

    def _collect(self, episode_sampler: Callable[[], EpisodeSample], show_progress: bool) -> dict:
        """Roll out `episodes_per_update` episodes; GAE is computed separately for each one."""
        keys = ("states", "masks", "actions", "log_probs", "values", "advantages", "returns")
        batch: dict = {key: [] for key in keys}
        episode_returns, final_psnr, final_ssim, psnr_gain = [], [], [], []

        return_std = (self._running_return_var**0.5) + self.config.eps
        episodes = tqdm(
            range(max(1, int(self.config.episodes_per_update))),
            desc="  collecting episodes",
            unit="ep",
            leave=False,
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for _ in episodes:
            trajectory, info = rollout_episode(
                env=self.env, agent=self.agent, sample=episode_sampler(), device=self.device
            )
            rewards = torch.tensor(trajectory.rewards, dtype=torch.float32, device=self.device)
            dones = torch.tensor(trajectory.dones, dtype=torch.float32, device=self.device)
            values = torch.stack(trajectory.values).to(self.device).view(-1).detach()

            # The critic predicts returns in the normalized scale it is trained on, so its
            # values are mapped back to the raw reward scale before being mixed with rewards.
            values_for_gae = values
            if self.config.normalize_returns and self._return_stats_initialized:
                values_for_gae = values * return_std + self._running_return_mean
            advantages, returns = self._compute_gae(rewards=rewards, values=values_for_gae, dones=dones)

            batch["states"].append(torch.stack(trajectory.states).to(self.device))
            batch["masks"].append(torch.stack(trajectory.masks).to(self.device))
            batch["actions"].append(torch.tensor(trajectory.actions, dtype=torch.long, device=self.device))
            batch["log_probs"].append(torch.stack(trajectory.log_probs).to(self.device).view(-1).detach())
            batch["values"].append(values)
            batch["advantages"].append(advantages.detach())
            batch["returns"].append(returns.detach())
            episode_returns.append(float(rewards.sum().item()))
            final_psnr.append(float(info["psnr"]))
            final_ssim.append(ssim_value(self.env.x_current, self.env.x_true))
            psnr_gain.append(float(info["psnr_gain"]))
            episodes.set_postfix_str(f"last PSNR {final_psnr[-1]:.2f} dB")

        out = {key: torch.cat(value) for key, value in batch.items()}
        if not bool(out["masks"].gather(1, out["actions"].unsqueeze(1)).all()):
            raise RuntimeError("A masked action reached the rollout buffer.")
        out["episode_returns"] = episode_returns
        out["final_psnr"] = final_psnr
        out["final_ssim"] = final_ssim
        out["psnr_gain"] = psnr_gain
        return out

    # ------------------------------------------------------------------ training loop
    def train(
        self,
        episode_sampler: Callable[[], EpisodeSample],
        evaluator: Callable[[PPOAgent], float | tuple[float, str]] | None = None,
        progress: bool | None = None,
    ) -> list[dict[str, float]]:
        """Run PPO.

        ``evaluator(agent)`` scores the deterministic policy on a fixed validation set (higher is
        better) and decides which checkpoint is saved as ``best_agent.pt``; it may also return
        ``(score, text)`` with a short description that is shown next to the score.
        ``progress``: show tqdm bars (None = only when attached to a terminal). Without bars one
        plain line is printed per update, which is what a log file needs.
        """
        show = sys.stderr.isatty() if progress is None else bool(progress)
        say = tqdm.write if show else (lambda message: print(message, flush=True))
        mean = lambda values: float(sum(values) / max(len(values), 1))  # noqa: E731
        names = self.solver_names

        self.agent.train()
        logs: list[dict[str, float]] = []
        best_update = 0
        last_val = float("nan")

        bar = tqdm(
            total=self.config.num_updates,
            initial=self._start_update - 1,
            desc="PPO",
            unit="upd",
            dynamic_ncols=True,
            disable=not show,
        )
        for update in range(self._start_update, self.config.num_updates + 1):
            batch = self._collect(episode_sampler, show_progress=show)
            states, masks, actions = batch["states"], batch["masks"], batch["actions"]
            old_log_probs, old_values = batch["log_probs"], batch["values"]

            targets = batch["returns"]
            if self.config.normalize_returns:
                targets = self._normalize_returns_online(targets)
            advantages = batch["advantages"]
            if self.config.normalize_advantages:
                advantages = self._normalize_advantages(advantages)

            n = states.shape[0]
            minibatch = max(1, min(int(self.config.minibatch_size), n))
            approx_kl, grad_norm_value = 0.0, 0.0
            policy_loss = value_loss = entropy_bonus = torch.tensor(0.0, device=self.device)

            for _ in range(max(1, int(self.config.ppo_update_epochs))):
                for idx in torch.randperm(n, device=self.device).split(minibatch):
                    log_probs, entropies, values = self.agent.evaluate_actions(
                        states=states[idx], actions=actions[idx], masks=masks[idx]
                    )
                    values = values.view(-1)

                    ratios = torch.exp(log_probs - old_log_probs[idx])
                    clipped_ratios = torch.clamp(
                        ratios, 1.0 - self.config.ppo_clip_eps, 1.0 + self.config.ppo_clip_eps
                    )
                    policy_loss = -torch.min(ratios * advantages[idx], clipped_ratios * advantages[idx]).mean()

                    # Value clipping: element-wise max of the clipped / unclipped losses, then the mean.
                    values_clipped = old_values[idx] + torch.clamp(
                        values - old_values[idx], -self.config.ppo_value_clip_eps, self.config.ppo_value_clip_eps
                    )
                    loss_unclipped = F.smooth_l1_loss(
                        values, targets[idx], beta=self.config.huber_beta, reduction="none"
                    )
                    loss_clipped = F.smooth_l1_loss(
                        values_clipped, targets[idx], beta=self.config.huber_beta, reduction="none"
                    )
                    value_loss = torch.max(loss_unclipped, loss_clipped).mean()

                    entropy_bonus = entropies.mean()
                    loss = policy_loss + self.agent.value_coef * value_loss - self.agent.entropy_coef * entropy_bonus
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite PPO loss at update {update}.")

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm_value = float(
                        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.config.grad_clip_norm)
                    )
                    self.optimizer.step()

                # Early stop on the KL between the data-collecting policy and the current one.
                with torch.no_grad():
                    new_log_probs, _, _ = self.agent.evaluate_actions(states=states, actions=actions, masks=masks)
                    approx_kl = float((old_log_probs - new_log_probs).mean().item())
                if approx_kl > self.config.target_kl:
                    break

            action_fraction = torch.bincount(actions, minlength=len(names)).float() / n
            update_log = {
                "update": float(update),
                "episodes": float(update * self.config.episodes_per_update),
                "return": mean(batch["episode_returns"]),
                "psnr": mean(batch["final_psnr"]),
                "psnr_gain": mean(batch["psnr_gain"]),
                "ssim": mean(batch["final_ssim"]),
                "val_score": float("nan"),
                "loss_policy": float(policy_loss.item()),
                "loss_value": float(value_loss.item()),
                "entropy": float(entropy_bonus.item()),
                "approx_kl": approx_kl,
                "grad_norm": grad_norm_value,
                "running_return_mean": float(self._running_return_mean),
                "running_return_std": float(self._running_return_var**0.5),
                **{f"frac_{name}": float(action_fraction[i]) for i, name in enumerate(names)},
            }
            fractions = " ".join(f"{name} {float(action_fraction[i]):.2f}" for i, name in enumerate(names))
            gain = update_log["psnr_gain"]
            gain_text = f"gain {gain:+.2f} dB" if not math.isnan(gain) else f"return {update_log['return']:+.3f}"

            # "Best" is the deterministic policy on a fixed validation set: the training return of
            # a batch mostly reflects which images were drawn and the exploration noise.
            is_best = False
            validated = False
            description = ""
            last_update = update == self.config.num_updates
            if evaluator is not None and (update % self.config.eval_every == 0 or last_update):
                self.agent.eval()
                result = evaluator(self.agent)
                self.agent.train()
                score, description = result if isinstance(result, tuple) else (result, "")
                score = float(score)
                update_log["val_score"] = last_val = score
                validated = True
                is_best = score > self._best_score
            elif evaluator is None:
                score = update_log["return"]
                is_best = score > self._best_score
            if is_best:
                self._best_score = score
                best_update = update

            logs.append(update_log)
            self._append_log(update_log)
            snapshot = self._save_checkpoint(update, update_log, is_best=is_best)

            header = f"[update {update:4d}/{self.config.num_updates} | {int(update_log['episodes'])} episodes]"
            if validated:
                say(
                    f"{header} val {last_val:.2f} dB{'  << new best' if is_best else ''} | "
                    f"train {gain_text} | {fractions}" + (f" | {description}" if description else "")
                )
            elif not show:
                say(f"{header} train {gain_text} psnr {update_log['psnr']:.2f} dB | {fractions}")
            if snapshot is not None:
                say(f"{' ' * len(header)} checkpoint saved: {snapshot}")

            bar.update(1)
            val_text = f"val {last_val:.2f}, best {self._best_score:.2f}" if math.isfinite(last_val) else "val pending"
            bar.set_postfix_str(f"{gain_text}, {val_text}, {fractions}, entropy {update_log['entropy']:.2f}")

        bar.close()
        if best_update:
            say(f"Best agent: update {best_update} ({self._best_score:.2f}) -> best_agent.pt")
        return logs
