from __future__ import annotations

from typing import Any

import torch

from environment.reward import quality_potential
from environment.state_builder import StateBuilder
from solvers.solver_library import SolverLibrary
from utils.flow_matching import flow_time


class EpisodeSample:
    """Single inverse-problem sample for one PPO episode."""

    def __init__(self, x_true: torch.Tensor, H: Any, noise_std: float = 0.0) -> None:
        self.x_true = x_true
        self.H = H
        self.noise_std = noise_std


class FlowSolverEnv:
    """Selects one solver at each forward flow step (t = 0 -> 1).

    State and quality use one estimator for every action:
        x1_hat_k = x_k + (1 - t_k) v_theta(x_k, t_k),      x1_hat_N = x_N.
    v_theta(x_k, t_k) is computed once per step and handed to the solver, so FlowerNullSpace and
    PnPFlow cost one network evaluation per step (FlowDPS re-evaluates it to get the gradient).

    Reward modes, with Phi the quality potential (PSNR / SSIM against the ground truth):
        terminal : r_k = 0 for k < N - 1 and r_{N-1} = Phi(x_N) - Phi(x_N^baseline), where the
                   baseline applies ``baseline_action`` at every step on the same measurements.
                   The return is the gain over the fixed solver, free of the image difficulty.
        dense    : r_k = Phi(x1_hat_{k+1}) - Phi(x1_hat_k). Same return up to a constant when
                   gamma = lambda = 1, but with a bootstrapped critic it rewards whatever improves
                   the estimate immediately (partial re-noising) over what gives the best final
                   image; kept only for ablations.
    """

    def __init__(
        self,
        solver_library: SolverLibrary,
        state_builder: StateBuilder,
        max_steps: int = 100,
        device: str | torch.device = "cuda",
        psnr_reward_weight: float = 1.0,
        ssim_reward_weight: float = 0.0,
        reward_mode: str = "terminal",
        baseline_action: int | None = 0,
    ) -> None:
        if reward_mode not in ("terminal", "dense"):
            raise ValueError(f"Unknown reward_mode '{reward_mode}'. Expected 'terminal' or 'dense'.")

        self.solver_library = solver_library
        self.state_builder = state_builder
        self.model = solver_library.flower_solver.model
        self.max_steps = max(1, int(max_steps))
        self.device = torch.device(device)
        self.psnr_reward_weight = float(psnr_reward_weight)
        self.ssim_reward_weight = float(ssim_reward_weight)
        self.reward_mode = reward_mode
        self.baseline_action = baseline_action
        self.baseline_potential = 0.0
        self.baseline_psnr: float | None = None
        self.x_current: torch.Tensor | None = None

    # ------------------------------------------------------------------ helpers
    def _estimate(self, x: torch.Tensor, timestep: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if timestep >= self.max_steps:
            return x, None  # t = 1: the latent is the image
        t = flow_time(timestep, self.max_steps)
        with torch.no_grad():
            velocity = self.model(x, t)
        return x + (1.0 - t) * velocity, velocity

    def _potential(self, x1_hat: torch.Tensor) -> tuple[float, float, float]:
        return quality_potential(
            x1_hat, self.x_true, psnr_weight=self.psnr_reward_weight, ssim_weight=self.ssim_reward_weight
        )

    def _run_baseline(self) -> tuple[float, float]:
        """(potential, PSNR) reached on these measurements by always applying ``baseline_action``."""
        x = torch.randn_like(self.x_true)
        for k in range(self.max_steps):
            x = self.solver_library.apply_solver_step(
                action=self.baseline_action, x_t=x, timestep=k, y=self.y, Phi=self.H
            ).x_next
        potential, psnr, _ = self._potential(x)
        return potential, psnr

    def _build_state(self) -> torch.Tensor:
        state, self.residual_ratio = self.state_builder.build(
            y=self.y,
            H=self.H,
            velocity=self.velocity,
            x1_hat=self.x1_hat,
            previous_x1_hat=self.previous_x1_hat,
            previous_residual_ratio=self.residual_ratio,
            flow_time=flow_time(self.timestep, self.max_steps),
            previous_action=self.previous_action,
        )
        return state

    # ------------------------------------------------------------------ API
    def reset(self, sample: EpisodeSample) -> torch.Tensor:
        self.H = sample.H
        self.x_true = sample.x_true.to(self.device)
        self.y = self.H.forward_pass(self.x_true)
        if sample.noise_std > 0.0:
            self.y = self.y + sample.noise_std * torch.randn_like(self.y)

        self.baseline_potential, self.baseline_psnr = 0.0, None
        if self.reward_mode == "terminal" and self.baseline_action is not None:
            self.baseline_potential, self.baseline_psnr = self._run_baseline()

        self.timestep = 0
        self.previous_action = None
        self.previous_x1_hat = None
        self.residual_ratio = None
        self.x_current = torch.randn_like(self.x_true)  # x at t = 0 is the Gaussian source
        self.x1_hat, self.velocity = self._estimate(self.x_current, 0)
        self.potential, self.psnr, self.ssim = self._potential(self.x1_hat)
        return self._build_state()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict[str, Any]]:
        if self.x_current is None:
            raise RuntimeError("Call reset() before step().")

        result = self.solver_library.apply_solver_step(
            action=action,
            x_t=self.x_current,
            timestep=self.timestep,
            y=self.y,
            Phi=self.H,
            velocity=self.velocity,
        )
        self.x_current = result.x_next.detach()
        self.timestep += 1
        done = self.timestep >= self.max_steps

        self.previous_x1_hat = self.x1_hat
        self.x1_hat, self.velocity = self._estimate(self.x_current, self.timestep)
        potential, self.psnr, self.ssim = self._potential(self.x1_hat)
        if self.reward_mode == "dense":
            reward = potential - self.potential
        else:
            reward = (potential - self.baseline_potential) if done else 0.0
        self.potential = potential
        self.previous_action = int(action)

        if done:
            next_state = torch.zeros(self.state_builder.state_dim, dtype=torch.float32, device=self.device)
        else:
            next_state = self._build_state()

        info = {
            "solver": self.solver_library.get_solver(action).name,
            "reward": reward,
            "psnr": self.psnr,
            "ssim": self.ssim,
            # dB gained over the fixed-solver baseline by the returned image (NaN without baseline)
            "psnr_gain": self.psnr - self.baseline_psnr if self.baseline_psnr is not None else float("nan"),
            "residual_ratio": self.residual_ratio,
            "flow_time": flow_time(self.timestep, self.max_steps),
            **result.info,
        }
        return next_state, float(reward), done, info
