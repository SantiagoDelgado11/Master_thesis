import torch
from tqdm import tqdm


class FlowDPS:
    """Posterior sampling with a flow-matching prior (DPS ported to flow matching).

    x_{t+dt} = x_t + dt * v_theta(x_t, t) - (zeta * dt) * grad_{x_t} ||y - A(x1_hat)||_2^2,
    x1_hat   = x_t + (1 - t) * v_theta(x_t, t).

    ``zeta`` is a guidance rate: the per-step size is zeta / N, so the total guidance does not
    depend on the number of steps (same convention as solvers.flowdps_solver.FlowDPSSolver).
    """

    def __init__(
        self,
        noise_steps=100,
        img_size=32,
        device="cuda",
        channels=1,
        # ------- FlowDPS ------
        clip_denoised=False,
        zeta=6.0,
        max_step=0.45,
    ):
        self.noise_steps = noise_steps
        self.img_size = img_size
        self.device = device
        self.channels = channels
        self.dt = 1.0 / noise_steps

        # ---- FlowDPS -----
        self.clip_denoised = clip_denoised
        self.zeta = zeta
        self.step_size = min(float(zeta) * self.dt, float(max_step))

    def sample(self, model, y, forward_pass):
        x_start = torch.randn((1, self.channels, self.img_size, self.img_size), device=self.device).requires_grad_()

        img = x_start

        pbar = tqdm(list(range(self.noise_steps)))
        for idx in pbar:
            t_value = idx * self.dt
            time = torch.full((img.shape[0],), t_value, device=self.device)

            img = img.requires_grad_()
            out = self.ode_step(x=img, t=time, t_value=t_value, model=model)

            img, distance = self.conditioning(
                x_ode=out["sample"],
                measurement=y,
                x_t=img,
                x_1_hat=out["pred_x1"],
                forward_pass=forward_pass,
            )
            img = img.detach_()

            pbar.set_postfix({"distance": distance.item()}, refresh=False)

        return img

    def ode_step(self, x, t, t_value, model):
        velocity = model(x, t)
        pred_x1 = self.process_x1(x + (1.0 - t_value) * velocity)
        sample = x + self.dt * velocity
        return {"sample": sample, "pred_x1": pred_x1, "velocity": velocity}

    def process_x1(self, x):
        if self.clip_denoised:
            x = x.clamp(-1, 1)
        return x

    def conditioning(self, x_t, x_ode, x_1_hat, measurement, forward_pass):
        loss_grad, norm = self.grad_and_value(x_t=x_t, x_1_hat=x_1_hat, measurement=measurement, forward_pass=forward_pass)
        x_ode = x_ode - loss_grad * self.step_size
        return x_ode, norm

    def grad_and_value(self, x_t, x_1_hat, measurement, forward_pass):
        difference = measurement - forward_pass(x_1_hat)
        loss = torch.sum(difference.square())
        loss_grad = torch.autograd.grad(outputs=loss, inputs=x_t)[0]

        return loss_grad, torch.sqrt(loss.detach())
