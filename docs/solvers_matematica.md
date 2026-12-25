# Solvers de flow matching: matemática revisada e instrucciones de implementación

Documento para incorporar al repositorio (`docs/solvers_matematica.md`). Va acompañado de:

- `literature_solvers.py`: implementación de referencia.
- `test_literature_solvers.py`: pruebas.

**Regla principal.** Las fórmulas de este documento salen de artículos publicados y del código de sus autores. No se cambian, combinan ni "mejoran". Si algo no encaja con el repositorio, se adapta la interfaz, no la matemática.

**Banco de solvers (acciones del agente)**

| Acción | Solver | Publicación | Código de los autores |
|---|---|---|---|
| 0 | PnP-Flow | Martin et al., ICLR 2025, [arXiv:2410.02423](https://arxiv.org/abs/2410.02423) | `annegnx/PnP-Flow` |
| 1 | Flower | Pourya et al., ICLR 2026, [arXiv:2509.26287](https://arxiv.org/abs/2509.26287) | `mehrsapo/flower` |
| 2 | OT-ODE | Pokle et al., TMLR 2024, [arXiv:2310.04432](https://arxiv.org/abs/2310.04432) | en `annegnx/PnP-Flow` |
| 3 | FIG | Yan et al., [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2ceda49041816da6d5a34eb3b612607f-Abstract-Conference.html) | `riccizz/FIG` |
| 4 | FlowChef | Patel et al., ICCV 2025, [arXiv:2412.00100](https://arxiv.org/abs/2412.00100) | `FlowChef/flowchef` |

FlowDPS y DPS están en el anexo A solo como información. **No se implementan** y no aparecen en `literature_solvers.py`.

---

## 1. Convenciones

| Símbolo | Significado |
|---|---|
| $t\in[0,1]$ | $t=0$ ruido, $t=1$ datos (la convención del repositorio) |
| $x_0\sim\mathcal N(0,I)$, $x_1\sim p_{\text{datos}}$ | extremos del camino, independientes |
| $x_t=(1-t)x_0+t\,x_1$ | camino lineal |
| $v(x,t)$ | velocidad de la red; aproxima $\mathbb E[x_1-x_0\mid x_t=x]$ |
| $N$, $\Delta t=1/N$, $t'=t+\Delta t$ | rejilla uniforme, $t=k/N$ con $k=0,\dots,N-1$ |
| $y=Ax_1+n$, $n\sim\mathcal N(0,\sigma_n^2I)$ | mediciones |
| $M$ | mediciones por imagen, sumando canales ($3\cdot512=1536$ con $\gamma=0{,}5$) |
| $\varepsilon\sim\mathcal N(0,I)$ | ruido nuevo en cada paso |

- La red recibe $1000\,t$, no $t$. Se envuelve una sola vez: `velocity = lambda x, t: net(x, 1000 * t)`.
- $\gamma$ tiene tres usos, heredados de las fuentes: razón de muestreo ($\gamma=0{,}5$), paso $\gamma_n$ de PnP-Flow (sección 3) e interruptor $\gamma\in\{0,1\}$ de Flower (sección 4).
- Las imágenes están en $[-1,1]$ y $\sigma_n$ está en esa misma escala.

**Cuidado con la convención de la propuesta de tesis**, que es la opuesta ($\bar t=0$ datos, $\bar t=1$ ruido). También la usan los artículos de FlowDPS y FlowChef.

| Aquí | Propuesta |
|---|---|
| $t$ | $1-\bar t$ |
| $v$ | $-u$ |
| $\hat x_1$ (imagen limpia) | $\hat x_{0\mid\bar t}$ |
| $\hat x_0$ (ruido) | $\hat z_{\bar t}$ |
| $+\frac{1-t}{t}$ en la velocidad a posteriori | $-\frac{\bar t}{1-\bar t}$ |

---

## 2. Resultados comunes

### 2.1 Las dos estimaciones que da la red

$$\hat x_1=x+(1-t)\,v(x,t)=\mathbb E[x_1\mid x_t=x],\qquad \hat x_0=x-t\,v(x,t)=\mathbb E[x_0\mid x_t=x].$$

*Demostración.* Se toma la esperanza condicional en $x_t=(1-t)x_0+tx_1$ y se usa $v=\mathbb E[x_1\mid x]-\mathbb E[x_0\mid x]$. Son dos ecuaciones lineales con dos incógnitas. $\square$

De ahí, $x=t\hat x_1+(1-t)\hat x_0$, y el paso de Euler se puede escribir

$$x+\Delta t\,v=t'\hat x_1+(1-t')\hat x_0.\tag{1}$$

### 2.2 Score y velocidad a posteriori

Como $x_t\mid x_1\sim\mathcal N(tx_1,(1-t)^2I)$, la fórmula de Tweedie da

$$\nabla\log p_t(x)=-\frac{\hat x_0}{1-t},\qquad \mathbb E[x_1\mid x]=\frac{x+(1-t)^2\nabla\log p_t(x)}{t}.$$

La misma igualdad vale condicionando a $y$. Se restan las dos, se usa $\nabla\log p_t(x\mid y)-\nabla\log p_t(x)=\nabla\log p_t(y\mid x)$ y $v=(\hat x_1-x)/(1-t)$:

$$\boxed{\,v(x,t\mid y)=v(x,t)+\frac{1-t}{t}\,\nabla_x\log p_t(y\mid x)\,}\tag{2}$$

Es exacta. Los solvers de guía difieren en cómo aproximan $\nabla_x\log p_t(y\mid x)$.

### 2.3 Aproximaciones de la verosimilitud

$p_t(y\mid x)=\int p(y\mid x_1)\,p(x_1\mid x_t=x)\,dx_1$ no se puede calcular. Se sustituye $p(x_1\mid x_t)$ por:

- **un punto**, $\delta_{\hat x_1}$ (DPS, FlowDPS, FlowChef);
- **una gaussiana**, $\mathcal N(\hat x_1,\nu_t^2I)$ (OT-ODE, Flower), con

$$\nu_t^2=\frac{(1-t)^2}{t^2+(1-t)^2}.\tag{3}$$

*De dónde sale $\nu_t^2$.* Es la varianza exacta cuando $x_1\sim\mathcal N(0,I)$: la precisión a posteriori es $1+t^2/(1-t)^2$ y su inverso es (3). Para imágenes reales es una aproximación. OT-ODE la llama $r_t^2$.

### 2.4 Simplificación por el operador

$A$ tiene filas ortonormales, $AA^\top=I$. Entonces $A^\dagger=A^\top$ y, para $a,b>0$:

$$(aAA^\top+bI)^{-1}=\frac1{a+b}I,\tag{4}$$

$$\arg\min_z\frac{\lVert Az-y\rVert^2}{2\sigma_n^2}+\frac{\lVert z-\hat x\rVert^2}{2\nu^2}=\hat x+\frac{\nu^2}{\nu^2+\sigma_n^2}A^\top(y-A\hat x).\tag{5}$$

*Demostración de (5).* La condición de optimalidad es $(\nu^{-2}I+\sigma_n^{-2}A^\top A)z=\nu^{-2}\hat x+\sigma_n^{-2}A^\top y$. Se sustituye $z=\hat x+wA^\top r$ con $r=y-A\hat x$ y $AA^\top=I$, y queda $w(\nu^{-2}+\sigma_n^{-2})=\sigma_n^{-2}$. $\square$

**Todas las formas cerradas de este documento dependen de $AA^\top=I$.** Con otro operador hay que volver a la fórmula general del artículo. `check_operator` lo comprueba y debe ejecutarse al crear el entorno.

---

## 3. PnP-Flow

**Idea.** Es *plug-and-play*: alterna un paso de gradiente sobre los datos con un denoiser construido con la red.

**Artículo (Algoritmo 3).** Itera sobre la imagen limpia $u_n$, con $t_n=n/N$:

$$z_n=u_n-\gamma_n\nabla F(u_n),\qquad \tilde z_n=(1-t_n)\varepsilon+t_nz_n,\qquad u_{n+1}=D_{t_n}(\tilde z_n),\qquad D_t(x)=x+(1-t)v(x,t).$$

El paso es $\gamma_n=(1-t_n)^\alpha$ con $\alpha\in(0,1]$.

**Diferencia entre el texto y el código.** El artículo define $F(x)=\frac1{2\sigma^2}\lVert Hx-y\rVert^2$. El código multiplica el paso por $\sigma^2$, así que en la práctica

$$\gamma_n\nabla F(u)=(1-t_n)^\alpha A^\top(Au-y).$$

Se implementa el código. Coincide con el propio artículo cuando dice que, en eliminación de ruido con $\gamma=1$, el resultado es $y$: eso solo ocurre si $\sigma^2$ se cancela. **Consecuencia: PnP-Flow no usa $\sigma_n$.** El único control del ruido es $\alpha$.

**Reordenación para que el estado sea $x_t$.** El agente necesita que todos los solvers compartan el estado $x_t$. Se toma $x_{t_n}=\tilde z_n$ y el ciclo empieza en el denoiser:

$$\boxed{\,x_{t'}=t'\big[\hat x_1+(1-t')^\alpha A^\top(y-A\hat x_1)\big]+(1-t')\,\varepsilon\,}$$

*Es el mismo algoritmo.* Con $t_0=0$, $\tilde z_0=\varepsilon$, que es el $x_0$ inicial. Al final, $t'=1$ anula el paso de datos y el ruido, y queda $x_1=\hat x_1=D_{t_{N-1}}(\tilde z_{N-1})$, la salida del artículo. $\square$

**Detalles**
- Último paso: devolver $\hat x_1$.
- Los autores promedian 5 realizaciones de $\varepsilon$; aquí se usa 1, porque el estado debe ser un solo $x_t$. Ellos indican que con 1 se pierde poco.
- Parámetro: $\alpha$. Los autores lo buscan en $\{0{,}01,\ 0{,}1,\ 0{,}3,\ 0{,}5,\ 0{,}8,\ 1\}$ y los valores que publican van de 0,01 a 0,8.
- Costo: 1 evaluación de la red.

---

## 4. Flower

**Idea.** Muestrea en cada paso $x_1$ dado $(x_t,y)$ y vuelve a interpolar con ruido nuevo.

**Artículo (ec. 10–13, 16–17)**

$$\mu_t=\operatorname{prox}_{\nu_t^2F_y}(\hat x_1),\quad F_y(x)=\frac{\lVert Ax-y\rVert^2}{2\sigma_n^2},\qquad \Sigma_t=(\nu_t^{-2}I+\sigma_n^{-2}A^\top A)^{-1},$$

$$\tilde x_1=\mu_t+\gamma\kappa_t,\quad \kappa_t\sim\mathcal N(0,\Sigma_t),\qquad x_{t'}=(1-t')\varepsilon+t'\tilde x_1.$$

**Forma para este operador**, por (5):

$$\boxed{\,x_{t'}=t'\big[\hat x_1+w_tA^\top(y-A\hat x_1)\big]+(1-t')\,\varepsilon,\qquad w_t=\frac{\nu_t^2}{\nu_t^2+\sigma_n^2}\,}$$

**Con incertidumbre ($\gamma=1$).** El artículo usa $\kappa_t=\Sigma_t(\nu_t^{-1}\varepsilon_1+\sigma_n^{-1}A^\top\varepsilon_2)$. Con $AA^\top=I$ se tiene $\Sigma_t=\nu_t^2(I-w_tA^\top A)$ y

$$\kappa_t=\nu_t(\varepsilon_1-w_tA^\top A\varepsilon_1)+w_t\sigma_nA^\top\varepsilon_2,$$

que no divide por $\sigma_n$ y sirve también con $\sigma_n=0$.

**Detalles**
- Usar $\gamma=0$, como los autores en sus comparaciones. $\gamma=1$ es lo que pide la teoría para muestrear la distribución a posteriori, pero da menos PSNR.
- Último paso: devolver $\tilde x_1$.
- Sin parámetros que ajustar. $\sigma_n$ entra solo por $w_t$.
- Costo: 1 evaluación de la red.

**Relación con el `FlowerNullSpace` actual.** Es el límite $\sigma_n\to0$, es decir, $w_t=1$ siempre. Eso copia el ruido de las mediciones a la imagen. El Flower publicado reduce el peso al final:

| $t$ | 0,10 | 0,50 | 0,90 | 0,98 |
|---|---|---|---|---|
| $w_t$ con $\sigma_n=0{,}1$ | 0,990 | 0,980 | 0,549 | 0,040 |

---

## 5. OT-ODE

**Idea.** Integra la velocidad a posteriori (2) con la aproximación gaussiana de la verosimilitud.

**Artículo (Teorema 1, ec. 11–13, Algoritmo 1).** Con $p(x_1\mid x_t)\approx\mathcal N(\hat x_1,\nu_t^2I)$ se obtiene $y\mid x_t\sim\mathcal N(A\hat x_1,\nu_t^2AA^\top+\sigma_n^2I)$, y

$$g=J_t^\top A^\top(\nu_t^2AA^\top+\sigma_n^2I)^{-1}(y-A\hat x_1),\qquad J_t=\frac{\partial\hat x_1}{\partial x}=I+(1-t)\frac{\partial v}{\partial x}.$$

El peso general $\sigma_t^2\,\frac{d}{dt}\ln(\alpha_t/\sigma_t)$, con $\alpha_t=t$ y $\sigma_t=1-t$, es $(1-t)^2\cdot\frac1{t(1-t)}=\frac{1-t}t$, igual que en (2).

**Forma para este operador**, por (4):

$$\boxed{\,x_{t'}=x+\Delta t\Big[v+\frac{1-t}{t}\,J_t^\top\,\frac{A^\top(y-A\hat x_1)}{\nu_t^2+\sigma_n^2}\Big]\,}$$

**Detalles**
- $J_t^\top(\cdot)$ es un producto vector-jacobiano: `autograd.grad(x1h, x, grad_outputs=vec)`, con `vec` separado del grafo. **No se deriva $\nu_t^2$ ni el residuo.**
- El peso diverge en $t=0$. Los autores empiezan en $t_0=0{,}2$. Antes de $t_0$ **la acción se enmascara**.
- Usado solo, empieza en $x_{t_0}=t_0A^\top y+(1-t_0)\varepsilon$. El artículo usa $y$ cuando tiene el tamaño de la imagen y prueba $A^\dagger y$ en una ablación; el código en píxeles usa $A^\top y$, que aquí es lo mismo que $A^\dagger y$.
- Usado por el agente después de $t_0$, continúa desde el $x_t$ que haya, sin reiniciar.
- Determinista: no usa $\varepsilon$.
- Parámetro: $t_0$. El artículo original usa 0,2 siempre. Los autores de PnP-Flow, al compararse con él, lo ajustaron entre 0,1 y 0,4.
- Costo: 1 evaluación y 1 retropropagación. Dentro del entorno son 2 evaluaciones, porque la velocidad que se usó para el estado no tiene grafo.

---

## 6. FIG

**Idea.** Lleva las mediciones al mismo tiempo $t$ que la imagen y corrige $x_t$ directamente, sin pasar por $\hat x_1$.

**Artículo.** Se define $y_t=t\,y+(1-t)Ax_0$ **con el mismo $x_0$ del que parte la muestra**. Entonces $y_t=Ax_t+t\,n$ y la verosimilitud es exacta: $y_t\mid x_t\sim\mathcal N(Ax_t,t^2\sigma_n^2I)$. Sustituida en (2), da un paso de Euler y $K$ repeticiones de

$$x'\leftarrow x'-\frac{c\,(1-t)\,\Delta t}{2\,t^3\sigma_n^2}\,\nabla\lVert y_{t'}-Ax'\rVert^2,\qquad y_{t'}=t'y+w(1-t')Ax_0.$$

**El código oficial no hace exactamente eso.** Diferencias comprobadas:

| | Artículo | Código oficial |
|---|---|---|
| Gradiente | norma al cuadrado | norma sin cuadrado |
| Peso | $\frac{c(1-t)\Delta t}{2t^3\sigma_n^2}$ | $c\,\frac{1-t}{t}$ |
| Ruido en $y_{t'}$ | $w(1-t')Ax_0$, el inicial | $w(1-t)A\varepsilon$, nuevo |
| Valor de $w$ | "óptimo" por tarea, sin indicarlo | $0$ en todas las tareas |
| Pasos sin corrección | no menciona ninguno | $k=0$, $k=1$ y el último |

**Se implementa el código oficial**, por dos razones:

1. La forma del artículo es inestable al principio. Con $AA^\top=I$, cada repetición multiplica el residuo por $1-\beta$, con $\beta=\frac{c(1-t)\Delta t}{t^3\sigma_n^2}$. Hace falta $\beta<2$, y con $N=50$, $\sigma_n=0{,}1$ y $t=0{,}04$ eso exige $c<6{,}7\cdot10^{-5}$.
2. El agente alterna con solvers que renuevan el ruido, y entonces el $x_0$ inicial deja de ser el ruido de $x_t$. Con $w=0$ no hace falta conocerlo.

**Fórmula a implementar** ($w=0$):

$$\boxed{\,x'\leftarrow x+\Delta t\,v;\qquad K\text{ veces: } x'\leftarrow x'+c\,\frac{1-t}{t}\,A^\top\frac{t'y-Ax'}{\lVert t'y-Ax'\rVert}\,}$$

**Detalles**
- En $k=0$, $k=1$ y el último paso, solo $x'=x+\Delta t\,v$.
- La norma se calcula **por imagen**, sobre todas sus mediciones. Los autores trabajan con lote 1; no se debe normalizar sobre el lote.
- Con $AA^\top=I$, cada repetición acorta el residuo en la longitud fija $\delta=c\frac{1-t}{t}$. Cuando el residuo es menor que $\delta$, oscila alrededor de cero sin divergir.
- Determinista con $w=0$.
- Parámetros: $c$ y $K$. Los publicados son para 256×256 y otros operadores ($K$ de 1 a 25, $c$ de 10 a 25), **no se trasladan**.
- Costo: 1 evaluación de la red.

En la tesis hay que decir que se usa FIG "según la implementación publicada por los autores", porque difiere de su Algoritmo 1.

---

## 7. FlowChef

**Idea.** Guía con el gradiente respecto a la imagen limpia estimada y omite la jacobiana de la red (*gradient skipping*).

**Artículo (Lema 4.2, Teorema 4.3).** Para un costo $L(\hat x_1)$, en nuestra convención,

$$\nabla_xL=\big(I+(1-t)J_v\big)^\top\nabla_{\hat x_1}L\;\approx\;\nabla_{\hat x_1}L,\qquad x_{t'}=x+\Delta t\,v-s\,\nabla_{\hat x_1}L.$$

Omitir la jacobiana supone que la velocidad es localmente lineal y que su jacobiana varía despacio. Es un supuesto de los autores, no un resultado exacto.

**Código oficial en píxeles.** $L$ es el error cuadrático **medio** sobre las $M$ mediciones de la imagen:

$$\boxed{\,x_{t'}=x+\Delta t\,v+\frac{2s}{M}\,A^\top(y-A\hat x_1)\,}$$

**Detalles**
- En el último paso, solo $x+\Delta t\,v$.
- Determinista. No usa $\sigma_n$.
- Parámetro: $s$. Los autores usan 500. Lo que importa es $\beta=2s/M$: **si cambia $\gamma$, cambia $M$ y hay que reajustar $s$.** Con $M=1536$, $s=500$ da $\beta=0{,}65$.
- **Puede divergir.** Una perturbación en un modo medido se multiplica en cada paso por cerca de $1-\beta J_t$, así que conviene $\beta\max_tJ_t<2$. En una prueba con un prior gaussiano sintético, $\max_tJ_t=4{,}6$, lo que da $s\lesssim340$. Con $s=500$ todavía funcionó y con $s=1000$ divergió.
- Costo: 1 evaluación de la red.

---

## 8. Comparación de los cinco pasos

Con $r=y-A\hat x_1$, todos parten de la forma (1):

| Solver | Imagen limpia corregida | Componente de ruido | ¿Usa $\sigma_n$? | ¿Retropropaga? |
|---|---|---|---|---|
| PnP-Flow | $\hat x_1+(1-t')^\alpha A^\top r$ | $\varepsilon$ nuevo | no | no |
| Flower | $\hat x_1+\frac{\nu_t^2}{\nu_t^2+\sigma_n^2}A^\top r$ | $\varepsilon$ nuevo | sí | no |
| FlowChef | $\hat x_1+\frac{2s}{Mt'}A^\top r$ | $\hat x_0$ | no | no |
| OT-ODE | $\hat x_1+\frac{\Delta t(1-t)}{t\,t'(\nu_t^2+\sigma_n^2)}J_t^\top A^\top r$ | $\hat x_0$ | sí | sí |
| FIG | corrige $x'$ hacia $Ax'=t'y$ | $\hat x_0$, también corregido | no | no |

- PnP-Flow y Flower **renuevan el ruido**; los otros tres conservan $\hat x_0$. Ahí está la diferencia principal entre las dos familias.
- PnP-Flow y Flower solo difieren en el peso. Es posible que el agente los use de forma intercambiable.
- **Alternar solvers no está cubierto por la teoría de ningún artículo.** Cada paso es un algoritmo publicado; la combinación es la aportación de la tesis y se justifica con experimentos.

---

## 9. Incorporación al repositorio

Las rutas vienen de una revisión previa del código. **Primero abre los archivos y comprueba las interfaces reales.**

1. **Copiar** `literature_solvers.py` a `solvers/` y las pruebas a `tests/`, ajustando el import. Ejecutar las pruebas antes de tocar nada más.
2. **Conectar el operador.** `A(x)` y `At(r)` deben llamar a las funciones directa y traspuesta de `utils/SPC_model.py`. Llamar a `check_operator` al crear el entorno.
3. **Retirar del banco** `FlowerNullSpace`, el `FlowDPS` actual y el `PnPFlow` actual. No borrarlos: moverlos a una carpeta `legacy/` para poder reproducir los resultados anteriores.
4. **Registro único de acciones**, en el orden de la tabla inicial, con los parámetros en un archivo de configuración. Sin valores por defecto ocultos.
5. **Entorno** (`environment/flow_env.py`):
   - pasar la velocidad ya calculada con `v=`; OT-ODE la ignora a propósito;
   - pasar un `torch.Generator` propio de cada episodio;
   - devolver la máscara de `action_mask(solvers, t)` junto con el estado.
6. **Estado** (`environment/state_builder.py`): la acción previa pasa de 3 a 5 componentes, así que el estado pasa de 13 a **15**. Buscar todos los 3 y 13 escritos a mano.
7. **Política** (`training/reinforce_trainer.py`): 5 logits. La máscara pone a $-\infty$ los logits prohibidos **antes** de crear la distribución y se aplica igual al muestrear, al recalcular log-probabilidades y entropía en PPO, y en el argmax de evaluación. Guardarla en el buffer con cada transición.
8. **Referencia de la recompensa:** Flower ($\gamma=0$), con el mismo $x_0$ y la misma semilla de ruido que el episodio del agente.
9. **Checkpoints:** los anteriores no son compatibles. Usar una carpeta nueva, no reanudar, y guardar en el checkpoint el nombre y los parámetros de cada solver.
10. **Duplicados:** si `algos/` reimplementa los solvers, que llame a `solver.step`.

### Ajuste de parámetros antes de entrenar al agente

Con la configuración exacta del agente ($N=50$, $\gamma=0{,}5$, $\sigma_n=0{,}1$), sobre imágenes de **validación** distintas de las de prueba:

| Solver | Rejilla inicial | Origen |
|---|---|---|
| PnP-Flow | $\alpha\in\{0{,}01,\ 0{,}1,\ 0{,}3,\ 0{,}5,\ 0{,}8,\ 1\}$ | artículo |
| Flower | ninguna | – |
| OT-ODE | $t_0\in\{0{,}1,\ 0{,}2,\ 0{,}3,\ 0{,}4\}$ | artículos de OT-ODE y PnP-Flow |
| FIG | $K\in\{1,2,5\}$, $c\in\{0{,}1,\ 0{,}3,\ 1,\ 3,\ 10\}$ | prueba sintética |
| FlowChef | $s\in\{30,\ 60,\ 100,\ 200,\ 350,\ 500\}$ | código oficial y prueba sintética |

Son 32 configuraciones. Si el mejor valor cae en un extremo de una rejilla que admite ampliarse, ampliarla. Las rejillas de "prueba sintética" salen de un prior gaussiano, no de CIFAR-10: orientan, no sustituyen el barrido.

### Criterios de aceptación

- [ ] `test_literature_solvers.py` pasa completo.
- [ ] `check_operator` pasa con el operador real y con cada $\gamma$ que se use.
- [ ] `solver.step` da el mismo resultado con y sin `v=` precalculada.
- [ ] Un episodio del entorno con acción fija coincide con `run_fixed` con el mismo $x_0$ y el mismo generador. En OT-ODE, comparar desde $t_0$ y con el mismo estado inicial.
- [ ] Ninguna acción enmascarada tiene probabilidad mayor que 0 ni aparece en el buffer.
- [ ] Ninguna configuración elegida produce `NaN` ni valores que crecen sin control.
- [ ] Hay una tabla con la PSNR y la SSIM de cada solver ajustado, sobre validación.

**Si una prueba falla, no cambies la fórmula ni la tolerancia: informa del fallo.** Tampoco descartes un solver porque dé poca PSNR; eso también es un resultado.

---

## Anexo A. Solvers que no están en el banco (no implementar)

### A.1 FlowDPS (Kim et al., ICCV 2025, [arXiv:2503.08136](https://arxiv.org/abs/2503.08136))

Se publicó sobre el espacio latente de Stable Diffusion 3. Usarlo en píxeles es una **adaptación**, y habría que decirlo así. En nuestra convención, con $s=1-t$ y $s'=1-t'$:

$$\tilde x_1=(1-s)\hat x_1+s\,\hat x_1(y),\qquad x_{t'}=(1-s')\tilde x_1+s'\big(\sqrt{s'}\,\hat x_0+\sqrt{1-s'}\,\varepsilon\big),$$

donde $\hat x_1(y)$ se obtiene con 3 pasos de gradiente sobre los datos, sin retropropagar por la red.

- El código oficial deriva la norma, no su cuadrado, y a través del decodificador, con paso 15. Ese paso no se traslada a píxeles.
- **Errata del artículo.** Las ecuaciones (19) y (21) escriben $\zeta_t=\dot a_tb_t-b_t^2\dot a_t/a_t$. Debe ser $\zeta_t=\dot b_tb_t-b_t^2\dot a_t/a_t$, como en su propia ecuación (17). Con el camino lineal, lo correcto es $\zeta=\frac{\bar t}{1-\bar t}$, positivo siempre; lo impreso da $\frac{\bar t(2\bar t-1)}{1-\bar t}$, que cambia de signo en $\bar t=\frac12$. El error se arrastra a sus ecuaciones (56) y (57). Se comprobó con un caso gaussiano exacto: la forma corregida reproduce la velocidad a posteriori con error de $10^{-14}$ y la impresa no. **No afecta al algoritmo que ejecutan**, porque ahí el peso es $s$, elegido a mano.

### A.2 DPS sobre flujo

Paso de Euler menos $c\,\nabla_x\lVert y-A\hat x_1(x)\rVert$, retropropagando por la red. Es una referencia en el código de FIG.

La acción que hoy se llama `FlowDPS` en el repositorio es de este tipo, no FlowDPS, y además usa el gradiente de la norma **al cuadrado** con paso constante. Las dos formas difieren en un factor $2\lVert y-A\hat x_1\rVert$, que cambia a lo largo de la trayectoria.

---

## Anexo B. Qué se comprobó y qué no

**Comprobado numéricamente, con doble precisión**

| Qué | Resultado |
|---|---|
| Ecuación (2) y Tweedie, con prior gaussiano exacto | error $<10^{-11}$ |
| Media y covarianza de Flower, y velocidad de OT-ODE, exactas si $x_1\sim\mathcal N(0,I)$ | error $<10^{-13}$ |
| Ecuación (5) y forma cerrada de $\kappa_t$ | error $<10^{-14}$ |
| Los cinco solvers contra el código de sus autores, con una red pequeña aleatoria | diferencia $<10^{-14}$ |

**Prueba sintética.** Operador reconstruido a partir de la descripción del repositorio, no con su código (Hadamard 32×32, baja frecuencia, $M=1536$), $\sigma_n=0{,}1$, $N=50$ y 32 imágenes de un prior gaussiano calibrado para que $A^\top y$ dé 26,21 dB, como en CIFAR-10. La media a posteriori exacta da 28,44 dB.

| Solver | Mejor PSNR (dB) | Con |
|---|---|---|
| PnP-Flow | 27,16 | $\alpha=0{,}3$ |
| Flower | 27,02 | – |
| FIG | 27,01 | $K=2$, $c=1$ |
| FlowerNullSpace (actual) | 26,88 | – |
| FlowChef | 25,82 | $s=500$, el mayor de la rejilla |
| OT-ODE | 25,04 | $t_0=0{,}4$ |

FlowChef subió a 26,23 dB con $s=800$, ya muy por encima del límite de la sección 7 y a poca distancia de divergir. Una política que elige acciones al azar dio 27,02 dB, así que alternar solvers es estable en este caso. **Estas cifras no predicen el orden en CIFAR-10 y no deben citarse como resultados de la tesis.**

**No comprobado**
- Nada se ha ejecutado con el modelo entrenado, con CIFAR-10 ni dentro del repositorio.
- Las secciones con los algoritmos de PnP-Flow, Flower, OT-ODE, FlowChef y FlowDPS se leyeron en los artículos. El artículo de FIG se leyó a través de un resumen automático; su código, directamente. Conviene revisar el Algoritmo 1 de FIG antes de citar la tabla de la sección 6.
