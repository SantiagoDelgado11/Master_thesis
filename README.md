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

El banco de acciones son cinco solvers publicados, cada uno en su propio archivo de `solvers/`, tal como
aparecen en los artículos y en el código de sus autores. La matemática completa, las demostraciones
y las diferencias entre artículo y código están en [`docs/solvers_matematica.md`](docs/solvers_matematica.md);
aquí solo se resume el paso de cada uno, con $\mathbf{r} = \mathbf{y} - \mathbf{A}\hat{\mathbf{x}}_1$,
$t' = t + \Delta t$ y $\nu_t^2 = \frac{(1-t)^2}{t^2 + (1-t)^2}$.

| Acción | Solver | Paso | Parámetros |
|---|---|---|---|
| 0 | PnP-Flow (Martin et al., ICLR 2025) | $\mathbf{x}_{t'} = t'\left[\hat{\mathbf{x}}_1 + (1-t')^\alpha \mathbf{A}^\top\mathbf{r}\right] + (1-t')\,\boldsymbol{\epsilon}$ | $\alpha$ |
| 1 | Flower (Pourya et al., ICLR 2026) | $\mathbf{x}_{t'} = t'\left[\hat{\mathbf{x}}_1 + \frac{\nu_t^2}{\nu_t^2 + \sigma_n^2}\mathbf{A}^\top\mathbf{r}\right] + (1-t')\,\boldsymbol{\epsilon}$ | $\gamma = 0$ (fijo) |
| 2 | OT-ODE (Pokle et al., TMLR 2024) | $\mathbf{x}_{t'} = \mathbf{x} + \Delta t\left[v + \frac{1-t}{t}\,\mathbf{J}_t^\top \frac{\mathbf{A}^\top\mathbf{r}}{\nu_t^2 + \sigma_n^2}\right]$, $\ \mathbf{J}_t = \partial\hat{\mathbf{x}}_1/\partial\mathbf{x}$ | $t_0$ |
| 3 | FIG (Yan et al., ICLR 2025), según el código publicado | $\mathbf{x}' = \mathbf{x} + \Delta t\,v$; $K$ veces $\mathbf{x}' \leftarrow \mathbf{x}' + c\,\frac{1-t}{t}\,\mathbf{A}^\top\frac{t'\mathbf{y} - \mathbf{A}\mathbf{x}'}{\lVert t'\mathbf{y} - \mathbf{A}\mathbf{x}'\rVert}$ | $c$, $K$ |
| 4 | FlowChef (Patel et al., ICCV 2025) | $\mathbf{x}_{t'} = \mathbf{x} + \Delta t\,v + \frac{2s}{M}\,\mathbf{A}^\top\mathbf{r}$ | $s$ |

| Acción | Archivo | Clase |
|---|---|---|
| 0 | `solvers/pnpflow_solver.py` | `PnPFlow(model, steps, alpha=...)` |
| 1 | `solvers/flower_solver.py` | `Flower(model, steps, gamma=0)` |
| 2 | `solvers/otode_solver.py` | `OTODE(model, steps, t0=...)` |
| 3 | `solvers/fig_solver.py` | `FIG(model, steps, c=..., K=...)` |
| 4 | `solvers/flowchef_solver.py` | `FlowChef(model, steps, s=...)` |

Lo común (problema, estimadores, `check_operator`, clase base, `action_mask`, `run_fixed`) está en
`solvers/base_flow_solver.py`; `solvers/literature_solvers.py` solo los reúne en un import y
`solvers/solver_library.py` es el registro de acciones. Para usar un solver solo:

```python
from solvers import Flower, build_solver

x = Flower(model, steps=50, gamma=0).reconstruct(y, operator, sigma_n=0.1)   # parámetros a mano
x = build_solver("FIG", model, 50).reconstruct(y, operator, sigma_n=0.1)     # parámetros de configs/solvers.json
```

- PnP-Flow y Flower renuevan el ruido en cada paso; OT-ODE, FIG y FlowChef son deterministas.
- Solo Flower y OT-ODE usan $\sigma_n$ (`--measurement_noise_std`, en la escala $[-1, 1]$ de las imágenes).
- OT-ODE no existe antes de $t_0$ (su peso diverge en $t = 0$): la acción se **enmascara** para $t < t_0$.
  Usado solo, empieza en $\mathbf{x}_{t_0} = t_0\mathbf{A}^\top\mathbf{y} + (1-t_0)\,\mathbf{x}_0$.
- Todas las formas cerradas dependen de $\mathbf{A}\mathbf{A}^\top = \mathbf{I}$; `check_operator` lo comprueba al
  crear el entorno.
- Los parámetros **no tienen valores por defecto en el código**: se leen de `configs/solvers.json`, que
  escribe `tune_solvers.py` tras un barrido sobre imágenes de validación (sección 7). El archivo guarda
  también el problema para el que se ajustaron ($N$, $\gamma$, $\sigma_n$); los scripts avisan si se usan
  con otro. En particular $s$ de FlowChef depende de $M$, es decir, de $\gamma$.
- Alternar solvers no está cubierto por la teoría de ningún artículo: cada paso es un algoritmo publicado y
  la combinación es la aportación de la tesis.

El banco anterior (`FlowerNullSpace`, `FlowDPS`, `PnPFlow`: análogos de DDNM, DPS y DiffPIR) está en
`legacy/` solo para poder reproducir resultados previos.

## 5. MDP y agente PPO

En cada paso $k$ el agente elige $a_k \in \{0, \dots, 4\}$ con la política $\pi_\phi(a_k \mid \mathbf{s}_k)$.

**Estimador común.** El estado y la calidad se calculan con el mismo estimador para las cinco acciones:

```math
\hat{\mathbf{x}}_1^{(k)} = \mathbf{x}_k + (1 - t_k)\, v_\theta(\mathbf{x}_k, t_k), \qquad \hat{\mathbf{x}}_1^{(N)} = \mathbf{x}_N
```

$v_\theta(\mathbf{x}_k, t_k)$ se evalúa una vez y se entrega al solver elegido (OT-ODE la vuelve a evaluar
porque necesita el grafo para el producto vector-jacobiano).

**Máscara de acciones.** Junto con cada estado el entorno devuelve la máscara de las acciones permitidas
en ese tiempo (hoy, OT-ODE prohibida si $t_k < t_0$). Los logits prohibidos se ponen a $-\infty$ antes
de construir la distribución, y la misma máscara se usa al muestrear, al recalcular log-probabilidades y
entropía en PPO y en el argmax de evaluación; se guarda en el buffer con cada transición.

**Aleatoriedad.** Cada episodio tiene su propia semilla: un `torch.Generator` sortea el ruido de las
mediciones y $\mathbf{x}_0$, y otro alimenta a los solvers que inyectan ruido.

**Estado** $\mathbf{s}_k \in [-1, 1]^{15}$, sin acceso a la imagen real:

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
| $s^{(10)}$–$s^{(14)}$ | acción previa en *one-hot* ($\pm 1$; ceros en $k = 0$) |

**Recompensa** (`--reward_mode terminal`, por defecto). Con el potencial
$\Phi(\mathbf{x}) = \left(w_p\,\mathrm{PSNR}(\mathbf{x})/10 + w_s\,\mathrm{SSIM}(\mathbf{x})\right)/(w_p + w_s)$:

```math
r_k = 0 \ \ (k < N-1), \qquad r_{N-1} = \Phi(\mathbf{x}_N) - \Phi\left(\mathbf{x}_N^{\text{ref}}\right)
```

donde $\mathbf{x}_N^{\text{ref}}$ es el resultado del solver de referencia usado solo
(`--baseline_solver`, por defecto `best`: el mejor solver fijo en validación) con las mismas mediciones, el mismo
$\mathbf{x}_0$ y la misma semilla de ruido que el episodio del agente: un agente que elige siempre ese solver
obtiene exactamente recompensa 0. La política inicial también parte de ese solver (`--init_solver best`,
`--init_prob 0.95`): si la referencia no es el mejor solver fijo, copiarla es un óptimo local sin varianza
y el agente puede quedarse por debajo del mejor (`--baseline_solver Flower --init_solver none` reproduce el
esquema anterior). El retorno es la ganancia, en decenas de dB, sobre el solver fijo y no
depende de la dificultad de la imagen.

La trayectoria de referencia necesita $v_\theta$ en los mismos tiempos que la del agente, así que el
entorno evalúa las dos en un solo lote de dos imágenes por paso (`FlowSolverEnv._estimate`) en lugar de
hacer dos pasadas de la red: el resultado es el mismo y un episodio de entrenamiento cuesta $N$
evaluaciones en vez de $2N$. OT-ODE como referencia se ejecuta aparte, porque empieza en $t_0$ y
necesita su propio grafo de autograd.

La variante `dense`, $r_k = \Phi(\hat{\mathbf{x}}_1^{(k+1)}) - \Phi(\hat{\mathbf{x}}_1^{(k)})$, telescopa al mismo
retorno, pero con un crítico que hace *bootstrapping* premia lo que mejora la estimación inmediata (re-ruido
parcial) sobre lo que da la mejor imagen final; se conserva solo para ablaciones.

**Política.** Los logits son la salida de un MLP sobre el estado más un logit aprendible por paso y
acción, $b \in \mathbb{R}^{N \times 5}$ (`PPOAgent.step_logits`):

```math
\pi_\phi(a \mid \mathbf{s}_k) \propto \exp\left(f_\phi(\mathbf{s}_k)_a + b_{k,a}\right)
```

El término por paso deja preferir un solver en un paso exacto sin que la red tenga que tallarlo sobre la
componente de tiempo, y permite partir de una mezcla fija de solvers: `--init_policy "G45 F4 G1"` (o el
`search.json` de `search_schedules.py`) fija $b$ para que la política inicial siga esa mezcla con probabilidad
`--init_prob`. Los agentes guardados antes de que existiera $b$ se cargan con $b = 0$ (misma política).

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

`best_agent.pt` se elige por el PSNR de la política determinista en un conjunto fijo de validación
(imágenes del *split* de prueba de CIFAR-10 a partir del índice 9000; los resultados de prueba deben usar
índices menores), que `run_training.py` compara contra los cinco solvers fijos
(`fixed_policy_baselines.json`). La política inicial se valida y se guarda antes de la primera
actualización (fila `update = 0` de `training_log.csv`): `best_agent.pt` nunca es peor que el punto de
partida en validación.

Los checkpoints del agente guardan el nombre y los parámetros de cada solver (`solver_bank`). El código se
niega a reanudar o a usar en inferencia un agente entrenado con otro banco; los checkpoints del banco
anterior de tres acciones no son compatibles. También guardan la configuración de la corrida (problema,
referencia de la recompensa, política inicial y conjunto de validación): `--resume` (activo por defecto)
solo continúa una corrida con esa misma configuración; si no coincide, se detiene y lista las diferencias,
porque la política, el crítico y la mejor nota del checkpoint serían de otro problema. `--resume false`
empieza una corrida nueva en la carpeta.

**¿Hay algo por encima del mejor solver?** El agente solo puede superar al mejor solver fijo si alguna
secuencia de solvers lo hace. `search_schedules.py` lo mide sin agente: cada solver solo, todas las
políticas de dos fases y una búsqueda por segmentos del flujo, siempre sobre episodios pareados (mismas
mediciones, mismo $\mathbf{x}_0$ y mismo ruido), y comprueba el resultado en imágenes que la búsqueda no
vio. Si ninguna mezcla gana, el techo del agente con este banco es empatar con el mejor solver.

## 6. Mapeo de módulos

| STSIVA_2026_pruebas_de_codigo | Master_tesis |
|---|---|
| `utils/ddpm.py` | `utils/flow_matching.py` |
| `train_diff.py` | `train_flow.py` |
| `solvers/base_diffusion_solver.py` | `solvers/base_flow_solver.py` |
| `solvers/ddnm_solver.py`, `dps_solver.py`, `diffpir_solver.py` | `solvers/pnpflow_solver.py`, `flower_solver.py`, `otode_solver.py`, `fig_solver.py`, `flowchef_solver.py` (cinco solvers publicados; los análogos directos están en `legacy/solvers/`) |
| `solvers/solver_library.py` | `solvers/solver_library.py` (registro único de acciones) + `configs/solvers.json` |
| `algos/ddnm.py`, `dps.py`, `diffpir.py` | `algos/fixed_solver.py` (llama a `solver.step`; los anteriores están en `legacy/algos/`) |
| `environment/diffusion_env.py` | `environment/flow_env.py` |
| `guided_diffusion/`, `agents/` | copiados sin cambios |

Reformulados respecto a la versión de difusión: `environment/flow_env.py`, `environment/state_builder.py`,
`environment/reward.py` y `training/reinforce_trainer.py` (sección 5); `utils/SPC_model.py` y
`utils/hadamard.py` (orden de filas, sección 1). Nuevos: `training/evaluation.py`,
`training/schedule_search.py`, `evaluate_fixed_policies.py`, `search_schedules.py`, `tune_solvers.py`,
`docs/solvers_matematica.md` y `tests/`.

## 7. Uso

```bash
# 0. Pruebas (matemática de los solvers, entorno, máscara y buffer de PPO)
python -m pytest tests

# 1. Entrenar v_theta (cfm | otcfm | rf). Reflow: --fm_method rf --reflow_teacher <ckpt>
python train_flow.py --fm_method otcfm --epochs 1000 --batch_size 64

# 2. Ajustar los parámetros de los solvers sobre validación y escribir configs/solvers.json
#    (repetir si cambia v_theta, N, gamma o sigma_n)
python tune_solvers.py --weights weights/<run>/checkpoints/latest.pth.tar --write_config

# 3. Medir políticas fijas con varias semillas (P, F, O, G, C o mezclas "F>O@0.5", "G45 F4 G1")
python evaluate_fixed_policies.py --weights weights/<run>/checkpoints/latest.pth.tar

# 3b. Buscar una mezcla fija de solvers que supere al mejor solver solo (results/schedule_search/search.json)
python search_schedules.py --weights weights/<run>/checkpoints/latest.pth.tar

# 4. Entrenar el agente PPO (weights/ppo_literature_solvers). Parte del mejor solver fijo; con
#    --init_policy results/schedule_search/search.json parte de la mezcla encontrada en 3b
python run_training.py --weights weights/<run>/checkpoints/latest.pth.tar

# 5. Reconstruir una imagen / evaluar tasas de compresión
python run_one_img.py --algo PPO --weights ...
python evaluate_compression_ratios.py --weights ... --agent_weights ...

# 6. Figuras: imagen real, cada solver solo y el agente sobre los mismos episodios (results/comparison/)
python compare_methods.py --weights ... --agent_weights ... --solver_config ...
```

Toda la cadena de CIFAR-10 (pasos 1, 2 y 4) en un solo comando, que se puede relanzar tras una
interrupción porque salta lo que ya terminó:

```bash
python run_pipeline.py --fm_methods cfm     # sin --fm_methods: cfm, otcfm y rf, un agente sobre cada uno
```

Los parámetros de los solvers de cada modelo quedan en `configs/solvers_cifar10_<método>.json`, el agente
en `weights/ppo_literature_solvers_<método>/` y los registros en `results/pipeline/`.

Valores por defecto del problema: $N = 50$, $\gamma = 0.5$, $\sigma_n = 0.1$. El agente y los parámetros de
los solvers corresponden a un número de pasos, una tasa de compresión, un nivel de ruido y un orden de
filas concretos (`--flow_steps`, `--sampling_ratio`, `--measurement_noise_std`, `--hadamard_ordering`);
úsalos en inferencia con los mismos valores.

W&B: autenticarse con `wandb login` o la variable `WANDB_API_KEY` (no se guardan claves en el código).

## 8. Modelos preentrenados e imágenes más grandes

Los solvers no dependen del tamaño de la imagen ni de quién entrenó $v_\theta$: basta con que el modelo
siga la convención de la sección 2 ($t = 0$ ruido, $t = 1$ dato, imágenes en $[-1, 1]$). Los modelos de
flow matching publicados con PnP-Flow (Martin et al., ICLR 2025,
[annegnx/PnP-Flow](https://github.com/annegnx/PnP-Flow)) la cumplen y se usan tal cual:

| Nombre | Datos | Tamaño | Red |
|---|---|---|---|
| `pnpflow_celeba` | CelebA | 128 × 128 | U-Net, 34 M de parámetros |
| `pnpflow_afhq_cat` | AFHQ-Cat | 256 × 256 | U-Net, 31 M de parámetros |

```bash
# 1. Descargar el modelo (weights/pretrained/<nombre>/model_final.pt) y comprobar que carga
python download_pretrained.py pnpflow_celeba

# 2. Ajustar los solvers para ese modelo y ese tamaño, en un archivo de configuración propio
python tune_solvers.py --weights weights/pretrained/pnpflow_celeba/model_final.pt --image_size 128 \
    --dataset celeba --data_dir data/celeba --batch_size 8 \
    --solver_config configs/solvers_pnpflow_celeba.json --write_config

# 3. Entrenar el agente con esa configuración, en una carpeta nueva
python run_training.py --weights weights/pretrained/pnpflow_celeba/model_final.pt --image_size 128 \
    --dataset celeba --data_dir data/celeba \
    --solver_config configs/solvers_pnpflow_celeba.json --checkpoint_dir weights/ppo_pnpflow_celeba
```

`run_one_img.py` y `evaluate_fixed_policies.py` aceptan los mismos `--weights`, `--image_size`,
`--dataset`, `--data_dir` y `--solver_config`.

- **Modelo.** `load_velocity_model` reconoce el formato del checkpoint (el de `train_flow.py` o el de
  PnP-Flow). La U-Net de PnP-Flow es la de
  [CW-Huang/sdeflow-light](https://github.com/CW-Huang/sdeflow-light) (licencia MIT), copiada sin cambios en
  `external/sdeflow_light/`.
- **Datos.** `--dataset cifar10 | celeba | afhq_cat | folder`; la estructura de carpetas que espera cada
  uno está en `utils/datasets.py`. `folder` sirve para cualquier conjunto de imágenes con subcarpetas
  `train/`, `val/` y `test/`. Los conjuntos no se descargan solos, salvo CIFAR-10.
- **Operador.** Por encima de 64 × 64 la matriz de Hadamard no cabe en memoria: `build_spc_operator`
  devuelve entonces `FastSPCModel`, que aplica la transformada por filas y columnas sin guardar la matriz
  y da el mismo resultado que `SPCModel`. El lado de la imagen debe ser potencia de dos.
- **Parámetros.** Los de `configs/solvers.json` son del problema de CIFAR-10. Para otro modelo u otro
  tamaño hay que repetir `tune_solvers.py`; la rejilla por defecto de FlowChef se escala con el número
  de mediciones para conservar $\beta = 2s/M$.
