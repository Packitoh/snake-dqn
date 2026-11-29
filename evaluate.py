"""
Compara el agente DQN contra dos referencias (baselines):
  - Aleatorio: elige acciones al azar.
  - Heurístico: va hacia la comida evitando chocar en el siguiente paso.

Uso:
    python evaluate.py --partidas 100
"""
import argparse
import random

import numpy as np

from snake_env import SnakeEnv
from agent import AgenteDQN


def politica_aleatoria(estado):
    return random.randrange(3)


def politica_heuristica(estado):
    peligro = estado[0:3]            # recto, derecha, izquierda
    izq, der, arr, aba = estado[3:7]  # dirección actual
    c_izq, c_der, c_arr, c_aba = estado[7:11]

    # Dirección de la comida expresada como acción relativa
    # Para cada dirección actual: (comida a la derecha relativa, a la izquierda relativa, al frente)
    if der:
        frente, derecha, izquierda = c_der, c_aba, c_arr
    elif izq:
        frente, derecha, izquierda = c_izq, c_arr, c_aba
    elif arr:
        frente, derecha, izquierda = c_arr, c_der, c_izq
    else:
        frente, derecha, izquierda = c_aba, c_izq, c_der

    preferencias = [a for a, quiere in ((0, frente), (1, derecha), (2, izquierda)) if quiere]
    preferencias += [a for a in (0, 1, 2) if a not in preferencias]
    for a in preferencias:
        if not peligro[a]:
            return a
    return 0


def evaluar(politica, partidas, semilla):
    env = SnakeEnv(semilla=semilla)
    puntajes = []
    for _ in range(partidas):
        estado = env.reset()
        terminado = False
        while not terminado:
            estado, _, terminado, info = env.step(politica(estado))
        puntajes.append(info["puntaje"])
    return np.array(puntajes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="modelos/dqn_snake.pth")
    p.add_argument("--partidas", type=int, default=100)
    args = p.parse_args()

    agente = AgenteDQN()
    agente.red.cargar(args.modelo)

    politicas = {
        "Aleatorio": politica_aleatoria,
        "Heurístico": politica_heuristica,
        "DQN": lambda s: agente.elegir_accion(s, explorar=False),
    }

    print(f"{'Agente':<12}{'Media':>8}{'Desv.':>8}{'Máx':>6}")
    print("-" * 34)
    for nombre, pol in politicas.items():
        random.seed(0)
        r = evaluar(pol, args.partidas, semilla=123)
        print(f"{nombre:<12}{r.mean():>8.2f}{r.std():>8.2f}{r.max():>6d}")


if __name__ == "__main__":
    main()
