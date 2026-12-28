"""
Flow Matching utilities (Flow Matching counterpart of utils/ddpm.py).

Convention used across the whole project:
    t = 0 -> x_0 ~ N(0, I)      (source / noise)
    t = 1 -> x_1 ~ p_data       (target / clean image in [-1, 1])
    x_t   = (1 - t) * x_0 + t * x_1
    u_t   = x_1 - x_0           (conditional velocity)

Clean-image estimator used by every solver:
    x1_hat = x_t + (1 - t) * v_theta(x_t, t)

Supported training objectives:
    cfm    : Vanilla / independent Conditional Flow Matching (Lipman et al. 2023, Tong et al. 2024).
    otcfm  : Mini-batch Optimal-Transport CFM (Tong et al. 2024). Re-couples (x_0, x_1) with exact OT.
    rf     : Rectified Flow (Liu et al. 2023). sigma = 0, optional reflow with a teacher velocity field.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from guided_diffusion.script_util import create_model

FM_METHODS = ("cfm", "otcfm", "rf")
DEFAULT_TIME_SCALE = 1000.0
# U-Net size: the usual CIFAR-10 configuration in the flow matching literature
# (torchcfm, examples/images/cifar10/train_cifar10.py).
DEFAULT_UNET = {"num_channels": 128, "num_res_blocks": 2, "num_heads": 4, "num_head_channels": 64, "dropout": 0.1}
# Checkpoints written before the full size was stored in them are this smaller model.
LEGACY_UNET = {"num_channels": 64, "num_res_blocks": 3, "num_heads": 1, "num_head_channels": -1, "dropout": 0.0}
# U-Net of the OT flow matching models published with PnP-Flow (annegnx/PnP-Flow, ``define_model``):
# CelebA 128x128 and AFHQ-Cat 256x256. Same convention as this project (t = 0 noise, t = 1 data,
# images in [-1, 1]); the network reads t in [0, 1] as it is, so its time scale is 1.
PNPFLOW_UNET = {"ch": 32, "ch_mult": (1, 2, 4, 8), "num_res_blocks": 6, "attn_resolutions": (16, 8)}


class VelocityField(nn.Module):
    """Wrap the guided-diffusion U-Net so it reads a continuous flow time t in [0, 1].

    The U-Net sinusoidal embedding was designed for integer timesteps in [0, 1000),
    so t is rescaled by ``time_scale`` before entering the network.
    """

    def __init__(self, net: nn.Module, time_scale: float = DEFAULT_TIME_SCALE) -> None:
        super().__init__()
        self.net = net
        self.time_scale = float(time_scale)

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        if torch.is_tensor(t):
            t = t.to(device=x.device, dtype=torch.float32).reshape(-1)
            if t.numel() == 1:
                t = t.expand(x.shape[0])
        else:
            t = torch.full((x.shape[0],), float(t), dtype=torch.float32, device=x.device)
        return self.net(x, t * self.time_scale)


def build_velocity_unet(
    image_size: int = 32,
    num_channels: int = DEFAULT_UNET["num_channels"],
    num_res_blocks: int = DEFAULT_UNET["num_res_blocks"],
    input_channels: int = 3,
    time_scale: float = DEFAULT_TIME_SCALE,
    num_heads: int = DEFAULT_UNET["num_heads"],
    num_head_channels: int = DEFAULT_UNET["num_head_channels"],
    dropout: float = DEFAULT_UNET["dropout"],
) -> VelocityField:
    """Same U-Net family used by the diffusion project, reinterpreted as v_theta(x_t, t)."""
    net = create_model(
        image_size=image_size,
        num_channels=num_channels,
        num_res_blocks=num_res_blocks,
        input_channels=input_channels,
        num_heads=num_heads,
        num_head_channels=num_head_channels,
        dropout=dropout,
    )
    return VelocityField(net, time_scale=time_scale)


def checkpoint_unet_config(
    ckpt_args: dict, num_channels: int | None = None, num_res_blocks: int | None = None
) -> dict:
    """U-Net size of a checkpoint, so that it is always rebuilt as it was trained.

    The size saved by ``train_flow.py`` wins. Older checkpoints only stored channels and residual
    blocks (the rest is ``LEGACY_UNET``); ``num_channels`` / ``num_res_blocks`` are only used for
    checkpoints that stored nothing.
    """
    if "num_heads" in ckpt_args:
        return {key: ckpt_args[key] for key in DEFAULT_UNET}
    config = dict(LEGACY_UNET)
    for key, fallback in (("num_channels", num_channels), ("num_res_blocks", num_res_blocks)):
        value = ckpt_args.get(key, fallback)
        if value is not None:
            config[key] = int(value)
    return config


def _load_pnpflow_model(state: dict, image_size: int, input_channels: int, path: str | Path) -> VelocityField:
    """Flow matching model published with PnP-Flow: a bare state dict of the sdeflow-light U-Net."""
    from external.sdeflow_light.unet import UNet

    net = UNet(input_channels=input_channels, input_height=image_size, resamp_with_conv=True, **PNPFLOW_UNET)
    try:
        net.load_state_dict(state)
    except RuntimeError as exc:
        # The attention blocks sit at the 16x16 and 8x8 levels, so the layers depend on the image size.
        raise ValueError(
            f"{path} does not match a {image_size}x{image_size} model. Pass the --image_size it was "
            "trained with (PnP-Flow models: CelebA 128, AFHQ-Cat 256)."
        ) from exc
    return VelocityField(net, time_scale=1.0)


def load_velocity_model(
    weights_path: str | Path,
    image_size: int,
    device: str | torch.device,
    num_channels: int | None = None,
    num_res_blocks: int | None = None,
    input_channels: int = 3,
) -> VelocityField:
    """Load v_theta, in evaluation mode, from either kind of checkpoint:

    * written by ``train_flow.py`` (key ``model_state`` = U-Net weights; the U-Net size is read
      from the checkpoint, see ``checkpoint_unet_config``);
    * published with PnP-Flow (``download_pretrained.py``), recognised by its layer names.

    Only tensors and plain Python types are unpickled (``weights_only=True``): a downloaded file
    cannot run code.
    """
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Flow matching checkpoint not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "begin_conv.weight" in checkpoint:
        return _load_pnpflow_model(checkpoint, image_size, input_channels, weights_path).to(device).eval()
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    time_scale = float(ckpt_args.get("time_scale", DEFAULT_TIME_SCALE))

    model = build_velocity_unet(
        image_size=image_size,
        input_channels=input_channels,
        time_scale=time_scale,
        **checkpoint_unet_config(ckpt_args, num_channels, num_res_blocks),
    ).to(device)
    # Prefer the EMA weights when the checkpoint has them (older checkpoints only have model_state).
    model.net.load_state_dict(checkpoint.get("ema_state", checkpoint["model_state"]))
    model.eval()
    return model


def predict_x1(x_t: torch.Tensor, t: torch.Tensor | float, velocity: torch.Tensor) -> torch.Tensor:
    """Conditional clean-image estimate at t = 1: x1_hat = x_t + (1 - t) v."""
    return x_t + (1.0 - t) * velocity


def predict_x0(x_t: torch.Tensor, t: torch.Tensor | float, velocity: torch.Tensor) -> torch.Tensor:
    """Source (noise) estimate at t = 0: x0_hat = x_t - t v."""
    return x_t - t * velocity


def _optimal_transport_permutation(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Exact mini-batch OT plan between uniform empirical measures (squared Euclidean cost).

    With equal batch sizes and uniform weights the exact OT plan is a permutation,
    so it is solved as a linear assignment problem.
    """
    cost = torch.cdist(x0.reshape(x0.shape[0], -1), x1.reshape(x1.shape[0], -1)).square()
    cost_np = cost.detach().cpu().double().numpy()

    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost_np)
    except ImportError:
        try:
            import ot  # POT
        except ImportError as exc:
            raise ImportError("OT-CFM requires `scipy` or `pot` (pip install scipy).") from exc
        n = cost_np.shape[0]
        plan = ot.emd(ot.unif(n), ot.unif(n), cost_np)
        rows, cols = range(n), plan.argmax(axis=1)

    # row_for_col[j] = index of the source x0 coupled with target x1[j]
    row_for_col = torch.empty(cost_np.shape[1], dtype=torch.long)
    row_for_col[torch.as_tensor(list(cols))] = torch.as_tensor(list(rows))
    return row_for_col.to(x0.device)


class FlowMatching:
    """Flow matching training/sampling helper (counterpart of ``utils.ddpm.Diffusion``)."""

    def __init__(
        self,
        method: str = "cfm",
        sigma: float = 0.0,
        sample_steps: int = 1000,
        img_size: int = 32,
        device: str | torch.device = "cuda",
        channels: int = 3,
        time_sampling: str = "uniform",
    ) -> None:
        if method not in FM_METHODS:
            raise ValueError(f"Unknown flow matching method '{method}'. Expected one of {FM_METHODS}.")
        if time_sampling not in ("uniform", "logit_normal"):
            raise ValueError(f"Unknown time_sampling '{time_sampling}'.")

        self.method = method
        # Rectified flow is the deterministic straight interpolant (no extra noise).
        self.sigma = 0.0 if method == "rf" else float(sigma)
        self.sample_steps = int(sample_steps)
        self.img_size = int(img_size)
        self.device = torch.device(device)
        self.channels = int(channels)
        self.time_sampling = time_sampling

    # ------------------------------------------------------------------ training
    def sample_time(self, n: int) -> torch.Tensor:
        if self.time_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=self.device))
        return torch.rand(n, device=self.device)

    def sample_source(self, x1: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(x1)

    def sample_location_and_conditional_flow(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x_t = (1 - t) x_0 + t x_1 + sigma * eps,  u_t = x_1 - x_0."""
        t_b = t.view(-1, *([1] * (x1.ndim - 1)))
        x_t = (1.0 - t_b) * x0 + t_b * x1
        if self.sigma > 0.0:
            x_t = x_t + self.sigma * torch.randn_like(x1)
        u_t = x1 - x0
        return x_t, u_t

    def couple(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.method == "otcfm":
            perm = _optimal_transport_permutation(x0, x1)
            x0 = x0[perm]
        return x0, x1

    def training_targets(
        self,
        x1: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (t, x_t, u_t) for a batch of clean images x1 (and optional coupled sources x0)."""
        if x0 is None:
            x0 = self.sample_source(x1)
            x0, x1 = self.couple(x0, x1)
        t = self.sample_time(x1.shape[0])
        x_t, u_t = self.sample_location_and_conditional_flow(x0, x1, t)
        return t, x_t, u_t

    def loss(self, model: nn.Module, x1: torch.Tensor, x0: torch.Tensor | None = None) -> torch.Tensor:
        t, x_t, u_t = self.training_targets(x1, x0)
        v = model(x_t, t)
        return torch.mean((v - u_t) ** 2)

    @torch.no_grad()
    def reflow_pairs(
        self,
        teacher: nn.Module,
        n: int,
        steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate (x_0, x_1 = ODE_teacher(x_0)) couplings for k-Rectified Flow (reflow)."""
        x0 = torch.randn((n, self.channels, self.img_size, self.img_size), device=self.device)
        x1 = self.integrate(teacher, x0, steps=steps, progress=False)
        return x0, x1

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def integrate(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        steps: int | None = None,
        progress: bool = True,
    ) -> torch.Tensor:
        """Forward Euler ODE integration from t = 0 to t = 1 with dt = 1/N."""
        steps = int(steps or self.sample_steps)
        dt = 1.0 / steps
        x = x0
        iterator = range(steps)
        if progress:
            iterator = tqdm(iterator, position=0, disable=None)
        for k in iterator:
            t = torch.full((x.shape[0],), k * dt, device=x.device)
            x = x + dt * model(x, t)
        return x

    def sample(self, model: nn.Module, n: int, steps: int | None = None) -> torch.Tensor:
        was_training = model.training
        model.eval()
        x0 = torch.randn((n, self.channels, self.img_size, self.img_size), device=self.device)
        x = self.integrate(model, x0, steps=steps)
        if was_training:
            model.train()
        return x


def flow_time(timestep: int, steps: int) -> float:
    """Discrete step index k in {0, ..., N-1} -> flow time t_k = k / N."""
    return float(timestep) / float(max(int(steps), 1))


def flow_dt(steps: int) -> float:
    return 1.0 / float(max(int(steps), 1))


__all__ = [
    "DEFAULT_TIME_SCALE",
    "FM_METHODS",
    "FlowMatching",
    "VelocityField",
    "build_velocity_unet",
    "flow_dt",
    "flow_time",
    "load_velocity_model",
    "predict_x0",
    "predict_x1",
]
