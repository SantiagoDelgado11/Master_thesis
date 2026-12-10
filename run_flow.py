import subprocess
import sys

from utils.ppo_utils import DEFAULT_FLOW_STEPS, DEFAULT_FLOW_WEIGHTS, DEFAULT_FLOWDPS_ZETA


image_size = 32
seed = 0
gpu_id = 0
save_image = "False"
plot = "False"
use_wandb = "False"
device = "cuda"
weights = DEFAULT_FLOW_WEIGHTS  # Flow matching weights (train_flow.py)

sampling_ratio = 0.5
sampling_method = "hadamard"
algo = "FlowerNullSpace"  # FlowerNullSpace | FlowDPS | PnPFlow | PPO
hadamard_ordering = "lowfreq"  # lowfreq | natural
measurement_noise_std = 0.0
flow_steps = DEFAULT_FLOW_STEPS


# FlowerNullSpace parameters
flower_eta = 1.0

# FlowDPS parameters (guidance rate: per-step size = zeta / flow_steps)
flowdps_zeta = DEFAULT_FLOWDPS_ZETA


project_name = "MASTER_TESIS_FLOW"

name = f"one_img_{algo}_{sampling_method}_{sampling_ratio:.2f}"

print(f"Iniciando reconstrucción SPC con {algo} (Flow Matching)...")

comando = [
    sys.executable,
    "run_one_img.py",
    "--weights", weights,
    "--image_size", str(image_size),
    "--seed", str(seed),
    "--device", device,
    "--gpu_id", str(gpu_id),
    "--save_image", save_image,
    "--plot", plot,
    "--sampling_ratio", str(sampling_ratio),
    "--sampling_method", sampling_method,
    "--algo", algo,
    "--flow_steps", str(flow_steps),
    "--flower_eta", str(flower_eta),
    "--flowdps_zeta", str(flowdps_zeta),
    "--hadamard_ordering", hadamard_ordering,
    "--measurement_noise_std", str(measurement_noise_std),
    "--use_wandb", use_wandb,
    "--project_name", project_name,
    "--name", name,
]

subprocess.run(comando, check=True)
print("¡Reconstrucción finalizada!")
