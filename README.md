# Master_tesis — Selección de solvers con PPO sobre Flow Matching (SPC / Hadamard)

Versión Flow Matching de `STSIVA_2026_pruebas_de_codigo`. Misma organización, mismo operador
SPC (Hadamard), misma U-Net (`guided_diffusion`), mismo agente PPO y misma recompensa (PSNR/SSIM).

## 1. Problema inverso

Single-Pixel Camera con $m = \lfloor \gamma n \rfloor$ patrones de Hadamard normalizados, $n = M \cdot N$:

```math
\mathbf{y} = \mathbf{A}\mathbf{x} + \boldsymbol{\nu}, \qquad
\mathbf{A} = \tfrac{1}{\sqrt{n}}\,\mathbf{H}_{1:m,:} \in \mathbb{R}^{m \times n}, \qquad
\boldsymbol{\nu} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I})
```

donde $\gamma$ es la tasa de compresión y $\mathbf{A}^{\dagger}$ su pseudo-inversa.

## 2. Flow Matching

Trayectoria recta entre ruido ($t=0$) y datos ($t=1$):

```math
\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad
\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \quad
\mathbf{x}_1 \sim p_{\text{data}}, \qquad
\mathbf{u}_t = \mathbf{x}_1 - \mathbf{x}_0
```

Pérdida de entrenamiento de $v_\theta$:

```math
\mathcal{L}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\,(\mathbf{x}_0,\mathbf{x}_1) \sim \pi}
\left\lVert v_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0) \right\rVert_2^2
```

| Método (`--fm_method`) | Acoplamiento $\pi(\mathbf{x}_0, \mathbf{x}_1)$ |
|---|---|
| `cfm` (Vanilla CFM) | Independiente: $p_0 \otimes p_{\text{data}}$ (opcionalmente $\mathbf{x}_t + \sigma\boldsymbol{\epsilon}$) |
| `otcfm` (OT-CFM) | Plan de transporte óptimo exacto por mini-batch con costo $\lVert \mathbf{x}_0 - \mathbf{x}_1 \rVert_2^2$ |
| `rf` (Rectified Flow) | Independiente con $\sigma = 0$; *reflow*: $\left(\mathbf{x}_0,\ \mathrm{ODE}_{\theta'}(\mathbf{x}_0)\right)$ |

Estimadores usados por todos los solvers:

```math
\hat{\mathbf{x}}_1 = \mathbf{x}_t + (1-t)\, v_\theta(\mathbf{x}_t, t), \qquad
\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, v_\theta(\mathbf{x}_t, t)
```

## 3. Difusión vs. Flow Matching

| | Difusión (STSIVA) | Flow Matching (este repo) |
|---|---|---|
| Integración | reversa, $t = T-1 \to 0$ | ODE hacia adelante, $t = 0 \to 1$, $\Delta t = 1/N$ |
| Paso $k$ | `timestep` $= T-1-k$ | `timestep` $= k$, $\ t_k = k/N$ |
| Red | $\epsilon_\theta(\mathbf{x}_t, t)$ | $v_\theta(\mathbf{x}_t, t)$ |
| Estimador limpio | Tweedie: $\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta}{\sqrt{\bar\alpha_t}}$ | $\hat{\mathbf{x}}_1 = \mathbf{x}_t + (1-t)\,v_\theta$ |
| Estimador de ruido | $\epsilon_\theta(\mathbf{x}_t, t)$ | $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\,v_\theta$ |

## 4. Solvers (un paso $t \to t + \Delta t$)

### Acción 0 — FlowerNullSpace (análogo de DDNM)

```math
\tilde{\mathbf{x}}_1 = \mathbf{A}^{\dagger}\mathbf{y} + \left(\mathbf{I} - \mathbf{A}^{\dagger}\mathbf{A}\right)\hat{\mathbf{x}}_1
```

```math
\mathbf{x}_{t+\Delta t} = \left(1 - t - \Delta t\right)\left(\eta\,\boldsymbol{\epsilon} + \sqrt{1-\eta^2}\,\hat{\mathbf{x}}_0\right) + \left(t + \Delta t\right)\tilde{\mathbf{x}}_1,
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
```

### Acción 1 — FlowDPS (análogo de DPS)

```math
\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \Delta t\, v_\theta(\mathbf{x}_t, t)
- \zeta\, \nabla_{\mathbf{x}_t} \left\lVert \mathbf{y} - \mathbf{A}\hat{\mathbf{x}}_1(\mathbf{x}_t) \right\rVert_2^2
```

### Acción 2 — PnPFlow (análogo de DiffPIR)

Paso proximal de fidelidad, resuelto con gradiente conjugado:

```math
\tilde{\mathbf{x}}_1 = \arg\min_{\mathbf{x}} \left\lVert \mathbf{y} - \mathbf{A}\mathbf{x} \right\rVert_2^2 + \rho_t \left\lVert \mathbf{x} - \hat{\mathbf{x}}_1 \right\rVert_2^2
\;\Longleftrightarrow\;
\left(\mathbf{A}^\top\mathbf{A} + \rho_t \mathbf{I}\right)\tilde{\mathbf{x}}_1 = \mathbf{A}^\top\mathbf{y} + \rho_t\,\hat{\mathbf{x}}_1
```

```math
\rho_t = \frac{\lambda\, \sigma^2}{\sigma_t^2}, \qquad \sigma_t = \frac{1-t}{t}, \qquad \sigma = \max(10^{-3}, \sigma_n)
```

```math
\mathbf{x}_{t+\Delta t} = \left(1 - t - \Delta t\right)\left(\sqrt{1-\zeta}\,\hat{\mathbf{x}}_0 + \sqrt{\zeta}\,\boldsymbol{\epsilon}\right) + \left(t + \Delta t\right)\tilde{\mathbf{x}}_1
```

## 5. MDP y agente PPO

En cada paso $k$ el agente elige $a_k \in \{0, 1, 2\}$ con la política $\pi_\phi(a_k \mid \mathbf{s}_k)$.
El estado $\mathbf{s}_k \in [-1, 1]^{13}$ mantiene la estructura original; solo cambian dos componentes:

| Componente | Difusión | Flow Matching |
|---|---|---|
| $s^{(5)}$ | $\operatorname{mean}(\mathbf{x}_t^2)$ | $\operatorname{mean}\left(v_\theta(\mathbf{x}_t, t)^2\right)$ |
| $s^{(10)}$ | $2\,\frac{t}{T-1} - 1$ | $2t - 1$ |

Recompensa (sin cambios), con $\widetilde{\mathrm{PSNR}} = \tanh\left(\frac{\mathrm{PSNR} - 10}{20}\right)$:

```math
r_k = \operatorname{clip}_{[-1,1]}\left(
\frac{w_p\,\Delta\widetilde{\mathrm{PSNR}}_k + w_s\,\Delta\mathrm{SSIM}_k}{w_p + w_s}
\right)
```

Optimización con PPO-clip y GAE:

```math
\mathcal{L}^{\text{CLIP}}(\phi) = -\,\mathbb{E}_k\left[\min\left(r_k(\phi)\hat{A}_k,\ \operatorname{clip}\left(r_k(\phi), 1-\epsilon, 1+\epsilon\right)\hat{A}_k\right)\right],
\qquad r_k(\phi) = \frac{\pi_\phi(a_k \mid \mathbf{s}_k)}{\pi_{\phi_{\text{old}}}(a_k \mid \mathbf{s}_k)}
```

```math
\hat{A}_k = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{k+l}, \qquad
\delta_k = r_k + \gamma V_\phi(\mathbf{s}_{k+1}) - V_\phi(\mathbf{s}_k)
```

## 6. Mapeo de módulos

| STSIVA_2026_pruebas_de_codigo | Master_tesis |
|---|---|
| `utils/ddpm.py` | `utils/flow_matching.py` |
| `train_diff.py` | `train_flow.py` |
| `solvers/base_diffusion_solver.py` | `solvers/base_flow_solver.py` |
| `solvers/ddnm_solver.py` | `solvers/flower_nullspace_solver.py` |
| `solvers/dps_solver.py` | `solvers/flowdps_solver.py` |
| `solvers/diffpir_solver.py` | `solvers/pnpflow_solver.py` |
| `algos/ddnm.py`, `dps.py`, `diffpir.py` | `algos/flower_nullspace.py`, `flowdps.py`, `pnpflow.py` |
| `environment/diffusion_env.py` | `environment/flow_env.py` |
| `utils/SPC_model.py`, `utils/hadamard.py`, `guided_diffusion/`, `agents/`, `environment/reward.py` | copiados sin cambios |

## 7. Uso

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
