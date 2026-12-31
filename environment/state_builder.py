from __future__ import annotations

import torch


class StateBuilder:
    """Bounded state vector for solver selection (10 scalar features + one-hot previous action).

    ``action_count`` is the size of the bank of solvers (``SolverLibrary.action_dim``): with the
    five solvers of docs/solvers_matematica.md the state has 10 + 5 = 15 components.

    Every feature is computed from the same estimator, whatever the previous action was:
        x1_hat = x_t + (1 - t) v_theta(x_t, t)      at the current (x_t, t).
    None of them needs the ground truth, so the same code runs at training and at inference.
    """

    # Component that holds the flow time, 2 t_k - 1 (the agent reads the step index from it).
    TIME_FEATURE = 9

    def __init__(self, action_count: int, eps: float = 1e-8) -> None:
        self.eps = float(eps)
        self.action_count = int(action_count)
        self.state_dim = 10 + self.action_count

    @staticmethod
    def _log_ratio(value: torch.Tensor, lo: float = -8.0, hi: float = 0.0) -> torch.Tensor:
        """log10(value) mapped linearly from [lo, hi] to [-1, 1]."""
        log = torch.log10(value.clamp_min(10.0**lo))
        return (2.0 * (log - lo) / (hi - lo) - 1.0).clamp(-1.0, 1.0)

    def build(
        self,
        y: torch.Tensor,
        H,
        velocity: torch.Tensor,
        x1_hat: torch.Tensor,
        previous_x1_hat: torch.Tensor | None,
        previous_residual_ratio: float | None,
        flow_time: float,
        previous_action: int | None,
    ) -> tuple[torch.Tensor, float]:
        """Return (state, residual_ratio); pass residual_ratio back as ``previous_residual_ratio``."""
        eps = self.eps
        device = x1_hat.device

        # Data residual of the estimate, relative to the measurement energy.
        measured = H.forward_pass(x1_hat)  # A x1_hat, used twice
        residual_ratio = (measured - y).square().sum() / (y.square().sum() + eps)
        if previous_residual_ratio is None:
            residual_trend = torch.tensor(0.0, device=device)
        else:
            residual_trend = torch.tanh(
                torch.log10((residual_ratio + 1e-12) / (previous_residual_ratio + 1e-12))
            )

        # A^T A x1_hat is the part of the estimate fixed by the data; the rest comes from the prior.
        range_part = H.transpose_pass(measured)
        null_fraction = (x1_hat - range_part).square().sum() / (x1_hat.square().sum() + eps)
        saturation = (x1_hat.abs() > 1.0).float().mean()

        if previous_x1_hat is None:
            change = torch.tensor(0.0, device=device)
            cosine = torch.tensor(1.0, device=device)
        else:
            change = torch.linalg.norm(x1_hat - previous_x1_hat) / (torch.linalg.norm(x1_hat) + eps)
            cosine = torch.nn.functional.cosine_similarity(
                x1_hat.reshape(1, -1), previous_x1_hat.reshape(1, -1), dim=1, eps=eps
            ).squeeze(0)

        clipped = x1_hat.clamp(-1.0, 1.0)
        features = torch.stack(
            [
                self._log_ratio(residual_ratio),  # 0 data residual of x1_hat (log scale)
                residual_trend,  # 1 residual growing (> 0) or shrinking (< 0)
                torch.tanh(torch.log(velocity.square().mean() + eps)),  # 2 velocity energy
                2.0 * clipped.square().mean() - 1.0,  # 3 energy of the estimate
                (4.0 * clipped.var(unbiased=False) - 1.0).clamp(-1.0, 1.0),  # 4 contrast of the estimate
                (2.0 * null_fraction - 1.0).clamp(-1.0, 1.0),  # 5 energy the prior had to invent
                2.0 * torch.sqrt(saturation) - 1.0,  # 6 pixels outside [-1, 1]
                2.0 * torch.tanh(change) - 1.0,  # 7 change with respect to the previous estimate
                cosine.clamp(-1.0, 1.0),  # 8 alignment with the previous estimate
                torch.tensor(2.0 * float(flow_time) - 1.0, device=device),  # 9 flow time
            ]
        ).float()

        # Previous action as +-1 one-hot; all zeros at the first step (no previous action).
        action_feature = torch.zeros(self.action_count, device=device)
        if previous_action is not None:
            action_feature.fill_(-1.0)
            action_feature[int(previous_action)] = 1.0

        return torch.cat([features, action_feature]), float(residual_ratio.item())
