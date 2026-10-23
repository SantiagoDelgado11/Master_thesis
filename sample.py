import torch
from utils.flow_matching import FlowMatching, load_velocity_model
import matplotlib.pyplot as plt
from utils.utils import set_seed
from utils.ppo_utils import DEFAULT_FLOW_WEIGHTS

set_seed(0)

path = DEFAULT_FLOW_WEIGHTS


model = load_velocity_model(path, image_size=32, device="cuda", num_channels=64, num_res_blocks=3, input_channels=3)
flow = FlowMatching(device="cuda", img_size=32, sample_steps=100, channels=3)
model.eval()

x = flow.sample(model, n=1)

x = (x - x.min()) / (x.max() - x.min())

print(x.shape)

plt.figure(figsize=(6, 6))
plt.imshow(x[0].permute(1, 2, 0).cpu().detach().numpy())
plt.axis("off")
plt.colorbar()
plt.show()
