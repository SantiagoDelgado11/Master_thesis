from __future__ import annotations

import csv
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim

from agents.agent import PPOAgent, ReinforceAgent
from environment.flow_env import FlowSolverEnv, EpisodeSample
from training.rollout import rollout_episode
from utils.ppo_utils import DEFAULT_PPO_CHECKPOINT_DIR, SOLVER_NAMES


@dataclass
class ReinforceTrainerConfig:
    """Configuration for PPO actor-critic training."""

    num_episodes: int = 256
    gamma: float = 1.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    grad_explosion_threshold: float = 10.0
    checkpoint_dir: str = DEFAULT_PPO_CHECKPOINT_DIR
    checkpoint_every: int = 25
    normalize_returns: bool = True
    normalize_advantages: bool = True
    max_abs_advantage: float = 5.0
    returns_norm_momentum: float = 0.99
    psnr_norm_aux_weight: float = 0.0
    critic_loss_type: str = "smooth_l1"
    huber_beta: float = 0.5
    ppo_clip_eps: float = 0.2
    ppo_update_epochs: int = 4
    gae_lambda: float = 0.98
    ppo_value_clip_eps: float = 0.2
    target_kl: float = 0.03
    best_window: int = 20
    eps: float = 1e-8


class ReinforceTrainer:
    """Trainer that optimizes policy and value heads jointly with PPO + GAE."""

    def __init__(
        self,
        agent: PPOAgent,
        env: FlowSolverEnv,
        config: ReinforceTrainerConfig,
        device: str | torch.device,
    ) -> None:
        self.agent = agent
        self.env = env
        self.config = config
        self.device = torch.device(device)

        self.optimizer = optim.Adam(
            self.agent.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self._running_return_mean = 0.0
        self._running_return_var = 1.0
        self._return_stats_initialized = False
        # "Best" is judged on the mean reward of the last `best_window` episodes: a single
        # episode reward mostly reflects how easy that image was, not how good the policy is.
        self._reward_window: deque[float] = deque(maxlen=max(1, int(config.best_window)))
        self._best_reward = float("-inf")
        self._start_episode = 1
        self._logged_rows: list[int] = []
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def _checkpoint_payload(self, episode: int, episode_log: dict[str, float]) -> dict:
        return {
            "episode": episode,
            "agent_state": self.agent.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.config.__dict__,
            "metrics": episode_log,
            "best_reward": self._best_reward,
            "running_return_mean": self._running_return_mean,
            "running_return_var": self._running_return_var,
            "return_stats_initialized": self._return_stats_initialized,
            "reward_window": list(self._reward_window),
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
        self.agent.load_state_dict(payload["agent_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self._best_reward = float(payload.get("best_reward", float("-inf")))
        self._running_return_mean = float(payload.get("running_return_mean", 0.0))
        self._running_return_var = float(payload.get("running_return_var", 1.0))
        self._return_stats_initialized = bool(payload.get("return_stats_initialized", False))
        self._reward_window.clear()
        self._reward_window.extend(payload.get("reward_window", []))
        self._start_episode = int(payload["episode"]) + 1
        print(f"Resumed PPO training from {path} (next episode: {self._start_episode})")
        return True

    def _append_log(self, episode_log: dict[str, float]) -> None:
        """Append one row per episode to training_log.csv so metrics survive an interruption."""
        log_path = Path(self.config.checkpoint_dir) / "training_log.csv"
        fresh = self._start_episode == 1 and not self._logged_rows
        mode = "w" if fresh else "a"
        write_header = fresh or not log_path.exists()
        with open(log_path, mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(episode_log))
            if write_header:
                writer.writeheader()
            writer.writerow(episode_log)
        self._logged_rows.append(int(episode_log["episode"]))

    def _save_checkpoint(self, episode: int, episode_log: dict[str, float], is_best: bool) -> None:
        checkpoint_dir = Path(self.config.checkpoint_dir)
        payload = self._checkpoint_payload(episode, episode_log)

        # latest.pt is refreshed every episode (it is what `resume` reads); numbered snapshots are periodic.
        self._atomic_save(payload, checkpoint_dir / "latest.pt")
        self._atomic_save(self.agent.state_dict(), checkpoint_dir / "latest_agent.pt")

        if episode % self.config.checkpoint_every == 0 or episode == self.config.num_episodes:
            self._atomic_save(payload, checkpoint_dir / f"episode_{episode:05d}.pt")

        if is_best:
            self._atomic_save(payload, checkpoint_dir / "best.pt")
            self._atomic_save(self.agent.state_dict(), checkpoint_dir / "best_agent.pt")

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        std = tensor.std(unbiased=False)
        if torch.isnan(std) or std.item() < self.config.eps:
            return tensor - tensor.mean()
        return (tensor - tensor.mean()) / (std + self.config.eps)

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        normalized = self._normalize(advantages)
        return torch.clamp(normalized, -self.config.max_abs_advantage, self.config.max_abs_advantage)

    def _normalize_returns_online(self, returns: torch.Tensor) -> torch.Tensor:
        mean = returns.mean().item()
        var = returns.var(unbiased=False).item() if returns.numel() > 1 else 0.0

        var = max(var, self.config.eps)
        if not self._return_stats_initialized:
            # Start from the first episode's statistics instead of the arbitrary (0, 1) prior.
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

    def train(self, episode_sampler) -> list[dict[str, float]]:
        self.agent.train()
        logs: list[dict[str, float]] = []

        for episode in range(self._start_episode, self.config.num_episodes + 1):
            sample: EpisodeSample = episode_sampler()

            trajectory, _, info = rollout_episode(
                env=self.env,
                agent=self.agent,
                sample=sample,
                gamma=self.config.gamma,
                device=self.device,
            )

            states = torch.stack(trajectory.states).to(self.device)
            actions = torch.tensor(trajectory.actions, dtype=torch.long, device=self.device)
            old_log_probs = torch.stack(trajectory.log_probs).to(self.device).view(-1).detach()
            old_values = torch.stack(trajectory.values).to(self.device).view(-1).detach()
            rewards = torch.tensor(trajectory.rewards, dtype=torch.float32, device=self.device)
            dones = torch.tensor(trajectory.dones, dtype=torch.float32, device=self.device)

            # The critic predicts returns in the normalized scale it is trained on, so its
            # values are mapped back to the raw reward scale before being mixed with rewards.
            values_for_gae = old_values
            if self.config.normalize_returns and self._return_stats_initialized:
                return_std = (self._running_return_var**0.5) + self.config.eps
                values_for_gae = old_values * return_std + self._running_return_mean

            advantages, returns_gae = self._compute_gae(
                rewards=rewards,
                values=values_for_gae,
                dones=dones,
            )

            psnr_norm = float(info.get("psnr_component", 0.0))
            if self.config.psnr_norm_aux_weight > 0.0:
                advantages = advantages + (self.config.psnr_norm_aux_weight * psnr_norm)

            targets = returns_gae
            if self.config.normalize_returns:
                targets = self._normalize_returns_online(returns_gae)

            advantages = advantages.detach()
            if self.config.normalize_advantages:
                advantages = self._normalize_advantages(advantages)

            ratio_mean = 1.0
            approx_kl = 0.0
            grad_norm_value = 0.0
            grad_exploded = False
            loss = torch.tensor(0.0, device=self.device)
            policy_loss = torch.tensor(0.0, device=self.device)
            value_loss = torch.tensor(0.0, device=self.device)
            entropy_bonus = torch.tensor(0.0, device=self.device)

            for _ in range(max(1, int(self.config.ppo_update_epochs))):
                log_probs, entropies, values = self.agent.evaluate_actions(states=states, actions=actions)
                values = values.view(-1)

                ratios = torch.exp(log_probs - old_log_probs)
                approx_kl = float((old_log_probs - log_probs).mean().detach().item())
                clipped_ratios = torch.clamp(
                    ratios,
                    1.0 - self.config.ppo_clip_eps,
                    1.0 + self.config.ppo_clip_eps,
                )
                surrogate_1 = ratios * advantages
                surrogate_2 = clipped_ratios * advantages
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()

                values_clipped = old_values + torch.clamp(
                    values - old_values,
                    -self.config.ppo_value_clip_eps,
                    self.config.ppo_value_clip_eps,
                )
                if self.config.critic_loss_type == "smooth_l1":
                    value_loss_unclipped = F.smooth_l1_loss(values, targets.view(-1), beta=self.config.huber_beta)
                    value_loss_clipped = F.smooth_l1_loss(values_clipped, targets.view(-1), beta=self.config.huber_beta)
                else:
                    value_loss_unclipped = torch.mean((values - targets.view(-1)) ** 2)
                    value_loss_clipped = torch.mean((values_clipped - targets.view(-1)) ** 2)
                value_loss = torch.max(value_loss_unclipped, value_loss_clipped)

                entropy_bonus = entropies.mean()
                loss = policy_loss + self.agent.value_coef * value_loss - self.agent.entropy_coef * entropy_bonus

                if not torch.isfinite(loss) or approx_kl > self.config.target_kl:
                    break

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm_preclip = torch.nn.utils.clip_grad_norm_(
                    self.agent.parameters(),
                    self.config.grad_clip_norm,
                    error_if_nonfinite=False,
                )
                grad_norm_value = float(
                    grad_norm_preclip.item() if isinstance(grad_norm_preclip, torch.Tensor) else grad_norm_preclip
                )
                grad_exploded = grad_norm_value > self.config.grad_explosion_threshold
                self.optimizer.step()
                ratio_mean = float(ratios.mean().item())

            if not torch.isfinite(loss):
                continue

            episode_reward = float(sum(trajectory.rewards))
            self._reward_window.append(episode_reward)
            reward_avg = sum(self._reward_window) / len(self._reward_window)
            episode_log = {
                "episode": float(episode),
                "reward": episode_reward,
                "reward_avg": reward_avg,
                "selected_action": float(trajectory.actions[-1]),
                "selected_solver": float(SOLVER_NAMES.index(info["solver"])),
                "psnr_norm": float(psnr_norm),
                "ssim": float(info.get("ssim", 0.0)),
                "consistency": float(info.get("consistency", 0.0)),
                "loss_total": float(loss.item()),
                "loss_policy": float(policy_loss.item()),
                "loss_value": float(value_loss.item()),
                "entropy": float(entropy_bonus.item()),
                "advantage_mean": float(advantages.mean().item()),
                "returns_mean": float(targets.mean().item()),
                "returns_gae_mean": float(returns_gae.mean().item()),
                "ratio_mean": float(ratio_mean),
                "approx_kl": float(approx_kl),
                "grad_norm": grad_norm_value,
                "grad_clipped_to": float(self.config.grad_clip_norm),
                "grad_exploded": float(grad_exploded),
                "running_return_mean": float(self._running_return_mean),
                "running_return_std": float(self._running_return_var**0.5),
            }
            logs.append(episode_log)
            self._append_log(episode_log)

            window_ready = len(self._reward_window) >= min(self._reward_window.maxlen, self.config.num_episodes)
            is_best = window_ready and reward_avg >= self._best_reward
            if episode == self.config.num_episodes and self._best_reward == float("-inf"):
                is_best = True  # always leave a best_agent.pt behind
            if is_best:
                self._best_reward = reward_avg

            if episode % 5 == 0 or episode == 1:
                print(
                    f"[Episode {episode:04d}] "
                    f"reward={episode_log['reward']:.3f} "
                    f"reward_avg={episode_log['reward_avg']:.3f} "
                    f"solver={info['solver']} "
                    f"psnr_norm={episode_log['psnr_norm']:.3f} "
                    f"ssim={episode_log['ssim']:.3f} "
                    f"consistency={episode_log['consistency']:.6f} "
                    f"loss={episode_log['loss_total']:.4f}"
                )

            self._save_checkpoint(episode, episode_log, is_best=is_best)

        return logs


PPOTrainerConfig = ReinforceTrainerConfig
PPOTrainer = ReinforceTrainer
