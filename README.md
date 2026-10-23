# Master_tesis — Selección de solvers con PPO sobre Flow Matching (SPC / Hadamard)

Versión Flow Matching de `STSIVA_2026_pruebas_de_codigo`. Misma organización, mismo operador
SPC (Hadamard), misma U-Net (`guided_diffusion`), mismo agente PPO y misma recompensa (PSNR/SSIM).

## Convención temporal

| | Difusión (STSIVA) | Flow Matching (este repo) |
|---|---|---|
| Integración | reversa, `t = T-1 → 0` | ODE hacia adelante, `t = 0 → 1`, `dt = 1/N` |
| Paso `k` | `timestep = T-1-k` | `timestep = k`, `t_k = k/N` |
| Red | `eps_theta(x_t, t)` | `v_theta(x_t, t)` |
| Estimador limpio | Tweedie `x0_hat` | `x1_hat = x_t + (1 - t) v_theta(x_t, t)` |
| Estimador de ruido | `eps_theta` | `x0_hat = x_t - t v_theta(x_t, t)` |

## Mapeo de módulos

| STSIVA_2026_pruebas_de_codigo | Master_tesis |
|---|---|
| `utils/ddpm.py` | `utils/flow_matching.py` (CFM, OT-CFM, Rectified Flow, `VelocityField`) |
| `train_diff.py` | `train_flow.py` |
| `solvers/base_diffusion_solver.py` | `solvers/base_flow_solver.py` |
| `solvers/ddnm_solver.py` (acción 0) | `solvers/flower_nullspace_solver.py` (acción 0) |
| `solvers/dps_solver.py` (acción 1) | `solvers/flowdps_solver.py` (acción 1) |
| `solvers/diffpir_solver.py` (acción 2) | `solvers/pnpflow_solver.py` (acción 2) |
| `algos/ddnm.py`, `dps.py`, `diffpir.py` | `algos/flower_nullspace.py`, `flowdps.py`, `pnpflow.py` |
| `environment/diffusion_env.py` | `environment/flow_env.py` |
| `utils/SPC_model.py`, `utils/hadamard.py`, `guided_diffusion/`, `agents/`, `environment/reward.py` | copiados sin cambios |

## Solvers (un paso `t → t + dt`)

- **FlowerNullSpace** (DDNM): `x1_proj = A⁺y + (I − A⁺A) x1_hat`; re-interpola
  `x_{t+dt} = (1 − t − dt)(η ε + √(1−η²) x0_hat) + (t + dt) x1_proj`.
- **FlowDPS** (DPS): `x_{t+dt} = x_t + dt·v − ζ ∇_{x_t} ||y − A x1_hat||²`.
- **PnPFlow** (DiffPIR): prox. de fidelidad por CG
  `argmin ||y − Ax||² + ρ_t ||x − x1_hat||²`, `ρ_t = λσ²/σ_t²`, `σ_t = (1−t)/t`; re-interpola
  `x_{t+dt} = (1 − t − dt)(√(1−ζ) x0_hat + √ζ ε) + (t + dt) x1_prox`.

## Estado del MDP (13 dims, misma estructura)

Solo cambian dos componentes: la energía del latente `x_t` se reemplaza por la energía del campo
de velocidad `mean(v_theta(x_t, t)²)` y el timestep de difusión normalizado por el tiempo de flujo `2t − 1`.

## Uso

```bash
# 1. Entrenar v_theta (cfm | otcfm | rf). Reflow: --fm_method rf --reflow_teacher <ckpt>
python train_flow.py --fm_method otcfm --epochs 1000 --batch_size 64
# 2. Entrenar el agente PPO
python run_training.py --weights weights/<run>/checkpoints/latest.pth.tar
# 3. Reconstruir una imagen / evaluar tasas de compresión
python run_one_img.py --algo PPO --weights ...
python evaluate_compression_ratios.py --weights ... --agent_weights ...
```

W&B: autenticarse con `wandb login` o la variable `WANDB_API_KEY` (no se guardan claves en el código).
