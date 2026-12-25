from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from utils.flow_matching import flow_dt, flow_time, predict_x0, predict_x1


@dataclass
class FlowStepResult:
    x_next: torch.Tensor
    # Solver-specific clean estimate (projected for FlowerNullSpace / PnPFlow, raw x1_hat for
    # FlowDPS). It is not comparable across solvers: the environment scores x1_hat(x_next) instead.
    x1_estimate: torch.Tensor
    info: dict[str, Any] = field(default_factory=dict)
    velocity: torch.Tensor | None = None

    # Aliases that keep the DiffusionStepResult interface (x_prev / x0_estimate) working.
    @property
    def x_prev(self) -> torch.Tensor:
        return self.x_next

    @property
    def x0_estimate(self) -> torch.Tensor:
        return self.x1_estimate


class BaseFlowStepSolver:
    """Shared flow-matching utilities for step-wise inverse-problem solvers.

    The ODE is integrated forward, t = 0 (noise) -> t = 1 (data), with dt = 1 / steps.
    ``timestep`` is the integer step index k in {0, ..., steps - 1}, i.e. t_k = k / steps.
    """

    name = "BaseSolver"

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device,
        steps: int = 1000,
        img_size: int = 32,
        channels: int = 3,
        clip_denoised: bool = False,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.steps = int(steps)
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.clip_denoised = bool(clip_denoised)
        self.dt = flow_dt(self.steps)

    def _time(self, timestep: int) -> float:
        return flow_time(timestep, self.steps)

    def _next_time(self, timestep: int) -> float:
        return min(1.0, flow_time(int(timestep) + 1, self.steps))

    def _make_time_tensor(self, x: torch.Tensor, t: float) -> torch.Tensor:
        return torch.full((x.shape[0],), float(t), dtype=torch.float32, device=x.device)

    def _process_x1(self, x: torch.Tensor) -> torch.Tensor:
        if self.clip_denoised:
            return x.clamp(-1.0, 1.0)
        return x

    def _velocity(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        return self.model(x_t, self._make_time_tensor(x_t, t))

    def _predict_x1(self, x_t: torch.Tensor, t: float, velocity: torch.Tensor) -> torch.Tensor:
        return self._process_x1(predict_x1(x_t, t, velocity))

    def _predict_x0(self, x_t: torch.Tensor, t: float, velocity: torch.Tensor) -> torch.Tensor:
        return predict_x0(x_t, t, velocity)

    @staticmethod
    def _interpolate(x1: torch.Tensor, x0: torch.Tensor, t: float) -> torch.Tensor:
        """Re-interpolate onto the straight path: x_t = (1 - t) x_0 + t x_1."""
        return (1.0 - t) * x0 + t * x1

    @staticmethod
    def _clamp_estimate(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, -1.0, 1.0)
