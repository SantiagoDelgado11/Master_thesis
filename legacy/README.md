# legacy/

Banco anterior de tres acciones, retirado al incorporar los solvers de la literatura
(`docs/solvers_matematica.md`). No se usa en el entrenamiento ni en la evaluación actuales.

| Archivo | Qué era |
|---|---|
| `solvers/flower_nullspace_solver.py`, `algos/flower_nullspace.py` | `FlowerNullSpace`: límite $\sigma_n \to 0$ de Flower ($w_t = 1$ siempre) |
| `solvers/flowdps_solver.py`, `algos/flowdps.py` | `FlowDPS`: en realidad DPS sobre flujo, con la norma al cuadrado y paso constante (anexo A.2) |
| `solvers/pnpflow_solver.py`, `algos/pnpflow.py` | `PnPFlow`: DiffPIR llevado a flow matching, no el PnP-Flow publicado |
| `solvers/solver_library.py`, `solver_bank.py` | registro de las tres acciones y sus parámetros por defecto |

Los módulos se importan como `legacy.solvers.*` y `legacy.algos.*`. El entorno, el estado (13
componentes) y el agente con los que se entrenaron los checkpoints anteriores
(`weights/ppo_poc_ruido01`, etc.) ya no están en la rama principal: para reproducir esos resultados
de extremo a extremo hay que usar el commit `9826a93`, el último con el banco de tres acciones. Esos
checkpoints no son compatibles con el banco actual y el código nuevo se niega a cargarlos.
