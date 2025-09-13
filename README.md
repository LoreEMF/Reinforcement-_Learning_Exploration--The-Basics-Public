¡Listo! Te dejo un README pulido (con título y todo) para tu repo de RL. Si te sirve, también te lo he generado como archivo para que lo descargues y subas tal cual:
[Descargar README.md](sandbox:/mnt/data/README.md)

---

# Exploración de Aprendizaje por Refuerzo: Q-Learning vs SARSA en FrozenLake (Gymnasium)

> **Propuesta de nombre del repo**: `rl-frozenlake-exploracion`
> **Trabajo original**: `reinforcement_learning_exploration` — *José Arbelaez Nieto* y *Lorena Mohanu*

Este repositorio documenta una **exploración práctica** de Aprendizaje por Refuerzo (RL) usando **Gymnasium**. Implementamos y comparamos **Q-learning** (off-policy) y **SARSA** (on-policy) en el entorno **FrozenLake-v1** en sus variantes **4×4 y 8×8**, **con** y **sin resbaladicidad** (*slippery*). Además, incluimos políticas **greedy** y **ε-greedy**, animaciones de episodios y métricas de convergencia.

---

## 🧭 Objetivo

* Entender las diferencias prácticas entre **Q-learning** y **SARSA**.
* Observar el efecto de la **estocasticidad** del entorno (*slippery*) sobre cada algoritmo.
* Medir **recompensa por episodio**, **longitud del episodio** y **TD-error** medio por episodio.
* Visualizar episodios con la política **greedy** aprendida.

---

## 🧱 Contenido principal

* **Notebook**: `reinforcement_learning_exploration`
  Guía paso a paso: Gymnasium ➜ políticas ➜ Q-learning ➜ SARSA ➜ comparación de métricas y visualizaciones.
* **Módulos auxiliares esperados** (usados por el notebook):

  * `reinforcement_learning.py` con:

    * `greedy_policy(Q, s)`, `epsilon_greedy_policy(Q, s, eps)`
    * `q_learning(...)`, `sarsa_learning(...)`
    * `q_learning_con_retornos(...)`, `sarsa_learning_con_retornos(...)` → devuelven **Q-table**, **recompensas**, **longitudes**, **TD-errors**
    * `block_average(arr, window)` → promedio por bloques para suavizar curvas
  * `rl_utils.py` con utilidades de visualización de episodios:

    * `generate_greedy_episode(env, Q)` y `show_episode(frames, interval=...)`

> ⚠️ **Nota**: No se cambia la estructura del repo. Este README describe lo que ya usa el notebook y cómo reproducirlo.

---

## 🧪 Entornos y políticas

* **FrozenLake-v1** (Gymnasium):

  * Tableros: **4×4** (no resbaladizo) y **8×8** (no resbaladizo y *slippery*).
  * Acciones: `Left (0)`, `Down (1)`, `Right (2)`, `Up (3)`.
* **Políticas**:

  * **Greedy**: elige `argmax_a Q(s,a)`.
  * **ε-greedy**: explora con prob. `ε` y explota con `1-ε` (decaimiento exponencial).

---

## ⚙️ Hiperparámetros (valores típicos usados en el notebook)

> Los valores pueden variar por bloque del notebook según el caso de estudio; aquí resumimos los más relevantes.

### Q-learning — 8×8 **no resbaladizo**

* `n_training_episodes = 10000`
* `max_steps = 200`
* `learning_rate = 0.7`
* `gamma = 0.99`
* `max_epsilon = 1.0`, `min_epsilon = 0.05`, `decay_rate = 0.00005`

### Q-learning — 8×8 **slippery**

* `n_training_episodes = 50000`
* `max_steps = 200`
* `learning_rate = 0.5`
* `gamma = 0.97`
* `max_epsilon = 1.0`, `min_epsilon = 0.03`, `decay_rate = 0.0001`

### SARSA — 8×8 **no resbaladizo**

* `n_training_episodes = 30000`
* `max_steps = 200`
* `learning_rate = 0.2`
* `gamma = 0.99`
* `max_epsilon = 1.0`, `min_epsilon = 0.01`, `decay_rate = 0.000001`

### SARSA — 8×8 **slippery**

* `n_training_episodes = 50000`
* `max_steps = 200`
* `learning_rate = 0.5`
* `gamma = 0.99`
* `max_epsilon = 1.0`, `min_epsilon = 0.0`, `decay_rate = 0.00008`

> También se trabaja **4×4 no resbaladizo** como caso base para comprender dinámica y visualización.

---

## 📈 Métricas y visualizaciones

* **Recompensa por episodio**: `R = Σ_t r_t`. Mide éxito por episodio.
* **Longitud de episodio**: nº de pasos hasta terminal o máximo.
* **TD-error medio por episodio**:
  $\frac{1}{T}\sum_{t=0}^{T-1} |\delta_t|$, con

  * **Q-learning**: $\delta_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)$
  * **SARSA**: $\delta_t = r_t + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)$
* **Suavizado por bloques**: `block_average` en ventanas (p. ej. `window=500`) para curvas más legibles.
* **Animaciones**: ejecución **greedy** con `rl_utils.generate_greedy_episode` + `show_episode(...)`.

---

## 🧪 Resultados (lectura guiada)

* En **entornos deterministas** (no resbaladizos), **Q-learning** suele **converger más rápido** y ser **más optimista** (usa `max` sobre acciones futuras).
* En **entornos estocásticos** (*slippery*), **SARSA** (on-policy) tiende a **políticas más seguras**, lo que puede traducirse en **mejor desempeño estable** cuando la dinámica introduce ruido.
* La **recompensa media por bloques** y el **TD-error** decreciente reflejan **mejora** y **convergencia**; la **longitud** ayuda a interpretar eficiencia (rutas más cortas a la meta vs. supervivencia, según la tarea).

> Consulta las **tres gráficas** del notebook (recompensa, longitud, TD-error por bloques) para comparar **Q-learning vs SARSA** en cada variante de FrozenLake.

---

## 🔁 Reproducibilidad

* Se fija `seed` para **NumPy** y espacios de Gymnasium (`env.reset(seed=...)`, `action_space.seed(...)`, `observation_space.seed(...)`).
* Al ser FrozenLake *slippery*, pequeñas diferencias pueden aparecer por la estocasticidad residual.

---

## 🛠️ Instalación y ejecución

**Requisitos** (versiones típicas usadas):

```bash
python>=3.10
pip install gymnasium numpy matplotlib tqdm imageio pandas
```

**Ejecutar notebook**:

1. Clona el repo y abre `reinforcement_learning_exploration` en Jupyter/Colab.
2. Asegura que `reinforcement_learning.py` y `rl_utils.py` están accesibles en la misma carpeta o en el `PYTHONPATH` del notebook.
3. Ejecuta todas las celdas en orden (Kernel ➜ Restart & Run All).

---

## 🧩 API breve (`reinforcement_learning.py`)

```python
greedy_policy(Q, s) -> a
epsilon_greedy_policy(Q, s, epsilon) -> a

q_learning(env, n_episodes, max_steps, lr, gamma, eps_min, eps_max, eps_decay, Q_init) -> Q
sarsa_learning(env, n_episodes, lr, gamma, eps_min, eps_max, eps_decay, max_steps, Q_init) -> Q

q_learning_con_retornos(...) -> (Q, rewards, lengths, td_errors)
sarsa_learning_con_retornos(...) -> (Q, rewards, lengths, td_errors)

block_average(arr, window) -> arr_suavizada
```

---

## 🧠 Aprendizajes clave

* **Off-policy vs On-policy**: el objetivo TD de Q-learning es optimista; SARSA sigue la política real (ε-greedy).
* **Exploración**: `ε` y su `decay` son críticos; mantener un `ε_min` > 0 ayuda a evitar sobreajuste a trayectorias locales.
* **Entorno estocástico**: puede requerir **más episodios**, **menor learning rate** y estrategias on-policy para estabilidad.
* **Métricas**: usar **recompensa**, **longitud** y **TD-error** ofrece una vista completa de rendimiento y convergencia.

---

## 👥 Autores

* **José Arbelaez Nieto**
* **Lorena Mohanu**

---

## 📚 Referencias sugeridas

* Sutton & Barto — *Reinforcement Learning: An Introduction* (2ª ed.).
* Documentación de **Gymnasium** y ejemplos de `FrozenLake-v1`.
* Apuntes de la asignatura (práctica de RL) y materiales docentes.

---

## 📄 Licencia

Uso académico/educativo. Ajusta la licencia según tus necesidades (p. ej. MIT) si decides publicarlo.

---

¿Quieres que te lo entregue también en **inglés** o con un **badge** de “Exploración” para el README? Te lo preparo al vuelo.
