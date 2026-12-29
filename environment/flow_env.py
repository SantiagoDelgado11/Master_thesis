from __future__ import annotations

from typing import Any

import torch

from environment.reward import quality_potential
from environment.state_builder import StateBuilder
from solvers.base_flow_solver import LinearProblem, check_operator, randn_like, run_fixed
from solvers.solver_library import SolverLibrary
from utils.flow_matching import flow_time


class EpisodeSample:
    """Clean image and measurement-noise level of one episode."""

    def __init__(self, x_true: torch.Tensor, noise_std: float = 0.0) -> None:
        self.x_true = x_true
        self.noise_std = float(noise_std)


class FlowSolverEnv:
    """Selects one solver of the bank at each forward flow step (t = 0 -> 1).

    State and quality use one estimator for every action:
        x1_hat_k = x_k + (1 - t_k) v_theta(x_k, t_k),      x1_hat_N = x_N.
    v_theta(x_k, t_k) is computed once per step and handed to the solver (``v=``); OT-ODE ignores
    it on purpose because it needs the autograd graph.

    Randomness. Each episode has its own seed: one ``torch.Generator`` draws the measurement
    noise and x_0, and a second one (seed + 1) feeds the solvers that inject noise. ``run_fixed``
    replays a single solver with the same measurements, the same x_0 and the same noise seed, so
    the reward reference and the agent only differ in the actions.

    Every state comes with the mask of the actions allowed at that time (``action_mask``).

    Reward modes, with Phi the quality potential (PSNR / SSIM against the ground truth):
        terminal : r_k = 0 for k < N - 1 and r_{N-1} = Phi(x_N) - Phi(x_N^baseline), where the
                   baseline applies ``baseline_action`` at every step (run_training.py uses the
                   best fixed solver on validation, so a positive return means beating it).
        dense    : r_k = Phi(x1_hat_{k+1}) - Phi(x1_hat_k); kept only for ablations.

    Cost. The reference trajectory needs v_theta at the same times as the agent's, so the two
    are evaluated in one batch of two images per step instead of two separate passes (solvers
    with ``reuses_velocity``; OT-ODE as reference is run apart, before the episode).
    """

    def __init__(
        self,
        solver_library: SolverLibrary,
        state_builder: StateBuilder,
        operator,
        image_shape: tuple[int, int, int],
        device: str | torch.device = "cuda",
        psnr_reward_weight: float = 1.0,
        ssim_reward_weight: float = 0.0,
        reward_mode: str = "terminal",
        baseline_action: int | None = None,
    ) -> None:
        if reward_mode not in ("terminal", "dense"):
            raise ValueError(f"Unknown reward_mode '{reward_mode}'. Expected 'terminal' or 'dense'.")
        if state_builder.action_count != solver_library.action_dim:
            raise ValueError("StateBuilder and SolverLibrary disagree on the number of actions.")

        self.solver_library = solver_library
        self.state_builder = state_builder
        self.operator = operator
        self.model = solver_library.model
        self.max_steps = solver_library.steps
        self.device = torch.device(device)
        self.psnr_reward_weight = float(psnr_reward_weight)
        self.ssim_reward_weight = float(ssim_reward_weight)
        self.reward_mode = reward_mode
        self.set_baseline(baseline_action)
        self.baseline_potential = 0.0
        self.baseline_psnr: float | None = None
        self.x_baseline: torch.Tensor | None = None
        self.x_current: torch.Tensor | None = None

        # The masks only depend on the step index: build them once, on the device.
        self.masks = torch.stack(
            [solver_library.action_mask(flow_time(k, self.max_steps)) for k in range(self.max_steps)]
        ).to(self.device)
        self.terminal_mask = torch.ones(solver_library.action_dim, dtype=torch.bool, device=self.device)
        self.terminal_state = torch.zeros(state_builder.state_dim, dtype=torch.float32, device=self.device)

        # The solvers' closed forms need A A^T = I: fail here, not in the middle of a run.
        check_operator(operator.forward_pass, operator.transpose_pass, (1, *image_shape), device=self.device)

    def set_baseline(self, baseline_action: int | None) -> None:
        """Fixed solver the terminal reward is measured against (None: no reference; ignored by
        the dense reward). Takes effect at the next ``reset``."""
        self.baseline_solver = (
            self.solver_library.get_solver(baseline_action)
            if self.reward_mode == "terminal" and baseline_action is not None
            else None
        )

    # ------------------------------------------------------------------ helpers
    def _estimate(self, x: torch.Tensor, timestep: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """x1_hat and v_theta of the agent's state at step ``timestep`` (called once per step).

        While a reference trajectory is running, the same network evaluation (a batch of two)
        also gives its velocity and the reference advances one step.
        """
        if timestep >= self.max_steps:
            return x, None  # t = 1: the latent is the image
        t = flow_time(timestep, self.max_steps)
        with torch.no_grad():
            if self.x_baseline is None:
                velocity = self.model(x, t)
            else:
                velocity, baseline_velocity = self.model(torch.cat([x, self.x_baseline]), t).chunk(2)
                self.x_baseline = self.baseline_solver.step(
                    self.x_baseline, timestep, self.problem, v=baseline_velocity, generator=self.baseline_generator
                )
        return x + (1.0 - t) * velocity, velocity

    def _potential(self, x1_hat: torch.Tensor) -> tuple[float, float, float]:
        return quality_potential(
            x1_hat, self.x_true, psnr_weight=self.psnr_reward_weight, ssim_weight=self.ssim_reward_weight
        )

    def _noise_generator(self) -> torch.Generator:
        return torch.Generator(device=self.device).manual_seed(self.episode_seed + 1)

    def _build_state(self) -> torch.Tensor:
        state, self.residual_ratio = self.state_builder.build(
            y=self.problem.y,
            H=self.operator,
            velocity=self.velocity,
            x1_hat=self.x1_hat,
            previous_x1_hat=self.previous_x1_hat,
            previous_residual_ratio=self.residual_ratio,
            flow_time=flow_time(self.timestep, self.max_steps),
            previous_action=self.previous_action,
        )
        return state

    # ------------------------------------------------------------------ API
    def begin_episode(self, sample: EpisodeSample, seed: int | None = None) -> None:
        """Draw the measurements and x_0 of an episode. ``seed=None`` takes one from the global RNG."""
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 2, (1,)).item())
        self.episode_seed = int(seed)
        generator = torch.Generator(device=self.device).manual_seed(self.episode_seed)

        self.x_true = sample.x_true.to(self.device)
        y = self.operator.forward_pass(self.x_true)
        if sample.noise_std > 0.0:
            y = y + sample.noise_std * randn_like(y, generator)
        self.problem = LinearProblem(
            A=self.operator.forward_pass, At=self.operator.transpose_pass, y=y, sigma_n=sample.noise_std
        )
        self.x0 = randn_like(self.x_true, generator)  # x at t = 0 is the Gaussian source
        self.x_current = None

    def run_fixed(self, action: int) -> torch.Tensor:
        """Reconstruction of the current episode with one solver alone, as published
        (same measurements, same x_0 and same noise seed as the agent's episode)."""
        solver = self.solver_library.get_solver(action)
        return run_fixed(solver, self.problem, self.x0, generator=self._noise_generator())

    def reset(self, sample: EpisodeSample, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Start an episode. Returns (state, action mask)."""
        self.begin_episode(sample, seed)

        self.baseline_potential, self.baseline_psnr, self.x_baseline = 0.0, None, None
        if self.baseline_solver is not None:
            if self.baseline_solver.reuses_velocity:
                # Advances inside ``_estimate``, with its own copy of the episode's noise stream.
                self.x_baseline = self.x0
                self.baseline_generator = self._noise_generator()
            else:
                reference = run_fixed(self.baseline_solver, self.problem, self.x0, generator=self._noise_generator())
                self.baseline_potential, self.baseline_psnr, _ = self._potential(reference)

        self.generator = self._noise_generator()
        self.timestep = 0
        self.previous_action = None
        self.previous_x1_hat = None
        self.residual_ratio = None
        self.x_current = self.x0
        self.x1_hat, self.velocity = self._estimate(self.x_current, 0)
        self.potential, self.psnr, self.ssim = self._potential(self.x1_hat)
        self.mask = self.masks[0]
        return self._build_state(), self.mask

    def step(self, action: int) -> tuple[torch.Tensor, torch.Tensor, float, bool, dict[str, Any]]:
        """Apply one solver. Returns (next state, next action mask, reward, done, info)."""
        if self.x_current is None:
            raise RuntimeError("Call reset() before step().")
        action = int(action)
        solver = self.solver_library.get_solver(action)
        if not solver.available(flow_time(self.timestep, self.max_steps)):
            raise ValueError(
                f"Action {action} ({solver.name}) is masked at "
                f"t = {flow_time(self.timestep, self.max_steps):.3f}."
            )

        self.x_current = solver.step(
            self.x_current, self.timestep, self.problem, v=self.velocity, generator=self.generator
        ).detach()
        self.timestep += 1
        done = self.timestep >= self.max_steps

        self.previous_x1_hat = self.x1_hat
        self.x1_hat, self.velocity = self._estimate(self.x_current, self.timestep)
        potential, self.psnr, self.ssim = self._potential(self.x1_hat)
        if done and self.x_baseline is not None:
            # The reference took its last step with the agent's last network evaluation.
            self.baseline_potential, self.baseline_psnr, _ = self._potential(self.x_baseline)
        if self.reward_mode == "dense":
            reward = potential - self.potential
        else:
            reward = (potential - self.baseline_potential) if done else 0.0
        self.potential = potential
        self.previous_action = action

        if done:
            next_state, self.mask = self.terminal_state, self.terminal_mask
        else:
            self.mask = self.masks[self.timestep]
            next_state = self._build_state()

        info = {
            "solver": solver.name,
            "reward": reward,
            "psnr": self.psnr,
            "ssim": self.ssim,
            # dB gained over the fixed-solver baseline by the returned image (NaN without baseline
            # and, when the baseline runs alongside the agent, before the last step)
            "psnr_gain": self.psnr - self.baseline_psnr if self.baseline_psnr is not None else float("nan"),
            "residual_ratio": self.residual_ratio,
            "flow_time": flow_time(self.timestep, self.max_steps),
        }
        return next_state, self.mask, float(reward), done, info
