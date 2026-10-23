import torch
from tqdm import tqdm
from utils.torchvision_compat import patch_torchvision_fake_registration

patch_torchvision_fake_registration()

from torchmetrics.image import (
    StructuralSimilarityIndexMeasure,
    PeakSignalNoiseRatio,
)


class FlowerNullSpace:
    """Null-space projection sampler for flow matching (Flow Matching counterpart of DDNM)."""

    def __init__(
        self,
        noise_steps=1000,
        img_size=32,
        device="cuda",
        channels=1,
        eta=0.85,
    ):
        """Initialize the sampler.

        Parameters
        ----------
        noise_steps : int
            Number of forward Euler steps N (dt = 1 / N).
        img_size : int
            Spatial size of the image.
        device : str
            Device on which to run.
        channels : int
            Number of image channels.
        eta : float
            Fraction of fresh Gaussian noise used when re-interpolating to t + dt
            (1.0 = fresh noise, 0.0 = deterministic source estimate x0_hat).
        """
        self.noise_steps = noise_steps
        self.img_size = img_size
        self.device = device
        self.channels = channels
        self.eta = eta
        self.dt = 1.0 / noise_steps

    def sample(self, model, y, pseudo_inverse, forward_pass, ground_truth, track_metrics):

        x = torch.randn((1, self.channels, self.img_size, self.img_size)).to(self.device)

        pbar = tqdm(list(range(self.noise_steps)))

        A_psudo_inverse_y = pseudo_inverse(y)

        metrics = {
            "psnr": [],
            "ssim": [],
            "consistency": [],
            "error": [],
        }

        if track_metrics and ground_truth is not None:
            SSIM = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
            PSNR = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        for i in pbar:
            t_value = i * self.dt
            t_next = (i + 1) * self.dt
            t = torch.full((x.shape[0],), t_value, device=self.device)

            with torch.no_grad():
                velocity = model(x, t)

            x_1_t = x + (1.0 - t_value) * velocity
            X_hat_1_t = x_1_t - pseudo_inverse(forward_pass(x_1_t)) + A_psudo_inverse_y

            ############################################################

            if i == self.noise_steps - 1:
                x = X_hat_1_t
            else:
                x_0_t = x - t_value * velocity
                c1 = self.eta
                c2 = (1 - self.eta**2) ** 0.5
                x_0_mix = c1 * torch.randn_like(x) + c2 * x_0_t
                x = (1.0 - t_next) * x_0_mix + t_next * X_hat_1_t

            ############################################################

            difference = y - forward_pass(x)
            norm = torch.linalg.norm(difference)

            error_norm = torch.linalg.norm(x - ground_truth) if ground_truth is not None else torch.tensor(float("nan"))

            if track_metrics and ground_truth is not None:
                with torch.inference_mode():
                    x_eval = (X_hat_1_t + 1) / 2.0
                    gt_eval = (ground_truth + 1) / 2.0
                    x_eval = x_eval.clamp(0.0, 1.0)
                    gt_eval = gt_eval.clamp(0.0, 1.0)
                    psnr_val = PSNR(x_eval, gt_eval).item()
                    ssim_val = SSIM(x_eval, gt_eval).item()
                    metrics["psnr"].append(psnr_val)
                    metrics["ssim"].append(ssim_val)
                    metrics["consistency"].append(norm.item())
                    metrics["error"].append(error_norm.item())

            pbar.set_description(f"Sampling - Step {i} - Consistency: {norm.item():.4f} - Error: {error_norm.item():.4f}")

        return x
