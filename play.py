"""
Muestra al agente entrenado jugando Snake en una ventana.

Uso:
    python play.py
    python play.py --modelo modelos/dqn_snake_final.pth --fps 20 --partidas 5
"""
import argparse

from snake_env import SnakeEnv
from agent import AgenteDQN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="modelos/dqn_snake.pth")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--partidas", type=int, default=3)
    args = p.parse_args()

    agente = AgenteDQN()
    agente.red.cargar(args.modelo)

    env = SnakeEnv(render=True, fps=args.fps)
    for i in range(1, args.partidas + 1):
        estado = env.reset()
        env.render()
        terminado = False
        while not terminado:
            accion = agente.elegir_accion(estado, explorar=False)
            estado, _, terminado, info = env.step(accion)
        print(f"Partida {i}: puntaje {info['puntaje']}")
    env.cerrar()


if __name__ == "__main__":
    main()
