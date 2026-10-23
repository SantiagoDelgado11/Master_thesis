import subprocess
import sys

from utils.ppo_utils import DEFAULT_FLOW_WEIGHTS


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
flow_steps = 1000


# FlowerNullSpace parameters
flower_eta = 1.0

# FlowDPS parameters
flowdps_zeta = 0.0125

# PnPFlow parameters
CG_iters_pnpflow = 100
noise_level_img = 0.0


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
    "--CG_iters_pnpflow", str(CG_iters_pnpflow),
    "--noise_level_img", str(noise_level_img),
    "--use_wandb", use_wandb,
    "--project_name", project_name,
    "--name", name,
]

subprocess.run(comando, check=True)
print("¡Reconstrucción finalizada!")
