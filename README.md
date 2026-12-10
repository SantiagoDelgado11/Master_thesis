# Master_tesis — Selección de solvers con PPO sobre Flow Matching (SPC / Hadamard)

Versión Flow Matching de `STSIVA_2026_pruebas_de_codigo`: mismo problema (SPC con Hadamard) y misma
U-Net (`guided_diffusion`). El operador, los solvers, el estado y la recompensa del agente están
reformulados para flow matching; las diferencias con la versión de difusión se indican en cada sección.

## 1. Problema inverso

Single-Pixel Camera con $m = \lfloor \gamma n \rfloor$ patrones de Hadamard normalizados, $n = M \cdot N$:

```math
\mathbf{y} = \mathbf{A}\mathbf{x} + \boldsymbol{\nu}, \qquad
\mathbf{A} = \tfrac{1}{\sqrt{n}}\,\mathbf{H}_{\mathcal{S},:} \in \mathbb{R}^{m \times n}, \qquad
\boldsymbol{\nu} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I})
```

donde $\gamma$ es la tasa de compresión y $\mathcal{S}$ son las $m$ filas que se conservan. Como las filas
son ortonormales, $\mathbf{A}\mathbf{A}^\top = \mathbf{I}_m$ y $\mathbf{A}^{\dagger} = \mathbf{A}^\top$.

Orden de las filas (`--hadamard_ordering`):

| Valor | Filas $\mathcal{S}$ | Efecto al truncar |
|---|---|---|
| `lowfreq` (por defecto) | las $m$ de menor secuencia 2D: $\mathbf{H}_n = \mathbf{H}_{\sqrt n} \otimes \mathbf{H}_{\sqrt n}$, fila $(a,b)$ ordenada por $\mathrm{seq}(a) + \mathrm{seq}(b)$ | se miden primero los patrones gruesos |
| `natural` | las primeras $m$ en orden de Sylvester | con $\gamma = 1/2$, $\mathbf{A}^\top\mathbf{A} = \tfrac12\begin{bmatrix}\mathbf{I} & \mathbf{I}\\ \mathbf{I} & \mathbf{I}\end{bmatrix}$: solo se mide la suma de la mitad superior e inferior de la imagen |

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

Estimadores usados por todos los solvers (exactos para cualquier acoplamiento cuando $\sigma = 0$):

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

Los tres son adaptaciones a flow matching de DDNM, DPS y DiffPIR; no son las implementaciones de los
artículos *Flower*, *FlowDPS* y *PnP-Flow*, aunque compartan nombre.

Los solvers que re-interpolan usan $\mathbf{x}_{t+\Delta t} = (1 - t - \Delta t)\,\tilde{\mathbf{x}}_0 + (t + \Delta t)\,\tilde{\mathbf{x}}_1$.
Con $\tilde{\mathbf{x}}_0 = \hat{\mathbf{x}}_0$ y $\tilde{\mathbf{x}}_1 = \hat{\mathbf{x}}_1$ esto es exactamente el paso de Euler
$\mathbf{x}_t + \Delta t\, v_\theta$; con $\tilde{\mathbf{x}}_0 = \boldsymbol{\epsilon}$ es un re-ruido completo.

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
- \zeta\,\Delta t\, \nabla_{\mathbf{x}_t} \left\lVert \mathbf{y} - \mathbf{A}\hat{\mathbf{x}}_1(\mathbf{x}_t) \right\rVert_2^2
```

$\zeta$ es una **tasa**: el tamaño por paso es $\zeta\,\Delta t$ (acotado a 0.45), de modo que la guía total no
depende de $N$. La velocidad posterior exacta es
$v(\mathbf{x},t \mid \mathbf{y}) = v(\mathbf{x},t) + \tfrac{1-t}{t}\nabla_{\mathbf{x}}\log p_t(\mathbf{y}\mid\mathbf{x})$;
usar una tasa constante es la heurística habitual de DPS y hay que ajustarla
(`evaluate_fixed_policies.py --flowdps_zeta 3 6 12.5`).

### Acción 2 — PnPFlow (análogo de DiffPIR)

Paso proximal de fidelidad, en forma cerrada porque $\mathbf{A}\mathbf{A}^\top = \mathbf{I}$:

```math
\tilde{\mathbf{x}}_1 = \arg\min_{\mathbf{x}} \left\lVert \mathbf{y} - \mathbf{A}\mathbf{x} \right\rVert_2^2 + \rho_t \left\lVert \mathbf{x} - \hat{\mathbf{x}}_1 \right\rVert_2^2
= \hat{\mathbf{x}}_1 + \frac{\mathbf{A}^\top\left(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}_1\right)}{1 + \rho_t}
```

```math
\rho_t = \frac{\lambda\, \sigma_n^2}{\sigma_t^2}, \qquad \sigma_t = \frac{1-t}{t}
```

```math
\mathbf{x}_{t+\Delta t} = \left(1 - t - \Delta t\right)\left(\sqrt{1-\zeta}\,\hat{\mathbf{x}}_0 + \sqrt{\zeta}\,\boldsymbol{\epsilon}\right) + \left(t + \Delta t\right)\tilde{\mathbf{x}}_1
```

Sin ruido de medición ($\sigma_n = 0$) se tiene $\rho_t = 0$ y el prox es la misma proyección de
FlowerNullSpace: las acciones 0 y 2 solo difieren en la fracción de ruido fresco ($\eta^2 = 1$ frente a
$\zeta = 0.3$). Con $\sigma_n > 0$ (`--measurement_noise_std`) el prox deja de imponer consistencia exacta.

## 5. MDP y agente PPO

En cada paso $k$ el agente elige $a_k \in \{0, 1, 2\}$ con la política $\pi_\phi(a_k \mid \mathbf{s}_k)$.

**Estimador común.** El estado y la calidad se calculan con el mismo estimador para las tres acciones:

```math
\hat{\mathbf{x}}_1^{(k)} = \mathbf{x}_k + (1 - t_k)\, v_\theta(\mathbf{x}_k, t_k), \qquad \hat{\mathbf{x}}_1^{(N)} = \mathbf{x}_N
```

$v_\theta(\mathbf{x}_k, t_k)$ se evalúa una vez y se entrega al solver elegido (FlowDPS la vuelve a evaluar para
obtener el gradiente).

**Estado** $\mathbf{s}_k \in [-1, 1]^{13}$, sin acceso a la imagen real:

| Componente | Definición |
|---|---|
| $s^{(0)}$ | $\log_{10}\left(\lVert \mathbf{A}\hat{\mathbf{x}}_1 - \mathbf{y}\rVert^2 / \lVert\mathbf{y}\rVert^2\right)$, de $[-8, 0]$ a $[-1, 1]$ |
| $s^{(1)}$ | $\tanh$ del cambio de ese residuo (en décadas) respecto al paso anterior |
| $s^{(2)}$ | $\tanh\left(\log \operatorname{mean}(v_\theta(\mathbf{x}_k, t_k)^2)\right)$ |
| $s^{(3)}, s^{(4)}$ | energía y varianza de $\hat{\mathbf{x}}_1$ recortado a $[-1, 1]$ |
| $s^{(5)}$ | fracción de energía de $\hat{\mathbf{x}}_1$ en el espacio nulo: $\lVert(\mathbf{I} - \mathbf{A}^\top\mathbf{A})\hat{\mathbf{x}}_1\rVert^2 / \lVert\hat{\mathbf{x}}_1\rVert^2$ |
| $s^{(6)}$ | fracción de píxeles de $\hat{\mathbf{x}}_1$ fuera de $[-1, 1]$ |
| $s^{(7)}, s^{(8)}$ | cambio relativo y coseno respecto a $\hat{\mathbf{x}}_1^{(k-1)}$ |
| $s^{(9)}$ | $2t_k - 1$ |
| $s^{(10)}$–$s^{(12)}$ | acción previa en *one-hot* ($\pm 1$; ceros en $k = 0$) |

**Recompensa** (`--reward_mode terminal`, por defecto). Con el potencial
$\Phi(\mathbf{x}) = \left(w_p\,\mathrm{PSNR}(\mathbf{x})/10 + w_s\,\mathrm{SSIM}(\mathbf{x})\right)/(w_p + w_s)$:

```math
r_k = 0 \ \ (k < N-1), \qquad r_{N-1} = \Phi(\mathbf{x}_N) - \Phi\left(\mathbf{x}_N^{\text{ref}}\right)
```

donde $\mathbf{x}_N^{\text{ref}}$ es el resultado de aplicar siempre el solver de referencia
(`--baseline_solver`, por defecto FlowerNullSpace) a las mismas mediciones. El retorno es la ganancia, en
decenas de dB, sobre el solver fijo y no depende de la dificultad de la imagen.

La variante `dense`, $r_k = \Phi(\hat{\mathbf{x}}_1^{(k+1)}) - \Phi(\hat{\mathbf{x}}_1^{(k)})$, telescopa al mismo
retorno, pero con un crítico que hace *bootstrapping* premia lo que mejora la estimación inmediata (re-ruido
parcial) sobre lo que da la mejor imagen final; se conserva solo para ablaciones.

**Optimización** con PPO-clip y GAE ($\gamma = 1$, $\lambda = 1$ por defecto), sobre lotes de
`--episodes_per_update` episodios completos:

```math
\mathcal{L}^{\text{CLIP}}(\phi) = -\,\mathbb{E}_k\left[\min\left(\rho_k(\phi)\hat{A}_k,\ \operatorname{clip}\left(\rho_k(\phi), 1-\epsilon, 1+\epsilon\right)\hat{A}_k\right)\right],
\qquad \rho_k(\phi) = \frac{\pi_\phi(a_k \mid \mathbf{s}_k)}{\pi_{\phi_{\text{old}}}(a_k \mid \mathbf{s}_k)}
```

```math
\hat{A}_k = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{k+l}, \qquad
\delta_k = r_k + \gamma V_\phi(\mathbf{s}_{k+1}) - V_\phi(\mathbf{s}_k)
```

`best_agent.pt` se elige por el PSNR de la política determinista en un conjunto fijo de validación, que
`run_training.py` compara contra los tres solvers fijos (`fixed_policy_baselines.json`).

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
| `guided_diffusion/`, `agents/` | copiados sin cambios |

Reformulados respecto a la versión de difusión: `environment/flow_env.py`, `environment/state_builder.py`,
`environment/reward.py` y `training/reinforce_trainer.py` (sección 5); `utils/SPC_model.py` y
`utils/hadamard.py` (orden de filas, sección 1). Nuevos: `training/evaluation.py` y
`evaluate_fixed_policies.py`.

## 7. Uso

```bash
# 1. Entrenar v_theta (cfm | otcfm | rf). Reflow: --fm_method rf --reflow_teacher <ckpt>
python train_flow.py --fm_method otcfm --epochs 1000 --batch_size 64

# 2. Medir los solvers fijos con varias semillas (referencia a superar) y ajustar zeta de FlowDPS
python evaluate_fixed_policies.py --weights weights/<run>/checkpoints/latest.pth.tar \
    --policies F D P "D>F@0.5" --flowdps_zeta 3 6 12.5

# 3. Entrenar el agente PPO
python run_training.py --weights weights/<run>/checkpoints/latest.pth.tar

# 4. Reconstruir una imagen / evaluar tasas de compresión
python run_one_img.py --algo PPO --weights ...
python evaluate_compression_ratios.py --weights ... --agent_weights ...
```

El agente se entrena para un número de pasos, una tasa de compresión y un orden de filas concretos
(`--flow_steps`, `--sampling_ratio`, `--hadamard_ordering`); úsalo en inferencia con los mismos valores.

W&B: autenticarse con `wandb login` o la variable `WANDB_API_KEY` (no se guardan claves en el código).
