# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A university Reinforcement Learning project: a DQN agent (PyTorch) that learns to play Snake. All code, identifiers, comments, CLI flags and output are in **Spanish**; keep new code consistent with that.

## Commands

There is no build step, linter or test suite. Scripts use paths relative to the current directory (`modelos/`, `resultados/`), so run them from the repo root.

```bash
pip install -r requirements.txt            # torch, numpy, pygame, matplotlib
python train.py                            # 600 episodes, headless (~16 min on CPU, see resultados_train.log)
python train.py --episodios 50             # short run for checking a change quickly
python train.py --ver-cada 10 --fps 30     # show 1 of every 10 episodes in a pygame window
python train.py --sin-double               # vanilla DQN instead of Double DQN
python play.py --modelo modelos/dqn_snake_final.pth --partidas 5
python evolucion.py                        # one game per checkpoint_epN.pth (plus an untrained net)
python evaluate.py --partidas 100          # DQN vs. random vs. heuristic baselines (headless)
```

`evaluate.py` is the closest thing to a regression check: it runs without a window and prints mean/std/max score per policy.

## Architecture

The flow is `snake_env.SnakeEnv` → `agent.AgenteDQN` (which owns two `model.QNetwork`s plus a `ReplayBuffer`) → the scripts `train.py`, `play.py`, `evolucion.py` and `evaluate.py`.

- **Environment interface** (`snake_env.py`): a Gym-like API, `reset() -> estado` and `step(a) -> (estado, recompensa, terminado, info)` where `info = {"puntaje", "pasos"}`. Actions are *relative* to the current heading (0 = straight, 1 = right, 2 = left). `DIRECCIONES` is ordered clockwise, so turning right is `dir_idx + 1`.
- **The 11-value state vector is a shared contract.** Its layout (danger ×3, heading ×4, food direction ×4) is hard-coded in `SnakeEnv.obtener_estado`, in `politica_heuristica` in `evaluate.py` (which reads it by index), and in the `QNetwork` input size (`n_estados=11`). If you change the state or the action count, update all three. Every `.pth` under `modelos/` then becomes incompatible and the agent has to be retrained.
- **Rendering** is pulled in by `step()` only when `render_activo` is true, and pygame is imported lazily, so headless runs never need a display. Closing the window raises `SystemExit` unless `salir_al_cerrar = False`. `train.py` sets that flag so closing the window just turns off rendering and training keeps going.
- **Episode termination:** the snake collides, *or* it goes more than `100 × len(cuerpo)` steps without eating (this counts as death, −10), *or* it fills the board. The reward constants are at the top of `snake_env.py`.
- **Agent** (`agent.py`): ε-greedy, decayed once per *episode* (`decaer_epsilon`) and not per step. `entrenar_paso()` runs after every environment step once the buffer holds at least `tam_lote` transitions. The target net is synced every 500 *gradient* steps. Double DQN is on by default, even though the module docstring shows the vanilla max-Q target. For inference, pass `explorar=False`.
- **Training outputs** (`train.py`): `modelos/dqn_snake.pth` is overwritten whenever an episode sets a new **record score** (it is the best single episode, not the final weights). `dqn_snake_final.pth` holds the last weights. `checkpoint_ep{N}.pth` is written every 100 episodes and is what `evolucion.py` loads. `resultados/historial.csv` and `entrenamiento.png` hold the per-episode scores and the learning curve. Seeds default to 42 (`--semilla`).
- Checkpoints store only the `state_dict` (no optimizer state or ε), so training cannot be resumed from one.
