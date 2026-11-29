"""
Entrena al agente DQN para jugar Snake.

Uso:
    python train.py                     # 600 episodios, sin ventana
    python train.py --episodios 1000
    python train.py --ver               # muestra TODOS los episodios (lento)
    python train.py --ver-cada 10       # muestra 1 de cada 10 episodios (recomendado)
    python train.py --ver-cada 10 --fps 30
    python train.py --sin-double        # usa DQN clásico en vez de Double DQN

Genera:
    modelos/dqn_snake.pth       -> pesos del mejor modelo
    modelos/checkpoint_epN.pth  -> pesos cada 100 episodios (para mostrar la evolución)
    resultados/entrenamiento.png -> curva de aprendizaje
    resultados/historial.csv     -> puntaje por episodio
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snake_env import SnakeEnv
from agent import AgenteDQN


def graficar(puntajes, ruta, ventana=50):
    plt.figure(figsize=(10, 5))
    plt.plot(puntajes, alpha=0.35, label="Puntaje por episodio")
    if len(puntajes) >= ventana:
        media = np.convolve(puntajes, np.ones(ventana) / ventana, mode="valid")
        plt.plot(range(ventana - 1, len(puntajes)), media, linewidth=2,
                 label=f"Media móvil ({ventana})")
    plt.xlabel("Episodio")
    plt.ylabel("Puntaje (comidas)")
    plt.title("Aprendizaje del agente DQN en Snake")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodios", type=int, default=600)
    p.add_argument("--ver", action="store_true")
    p.add_argument("--ver-cada", type=int, default=0,
                   help="mostrar un episodio cada N (0 = nunca)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--sin-double", action="store_true")
    p.add_argument("--semilla", type=int, default=100)
    args = p.parse_args()

    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)

    os.makedirs("modelos", exist_ok=True)
    os.makedirs("resultados", exist_ok=True)

    env = SnakeEnv(fps=args.fps, semilla=args.semilla)
    env.salir_al_cerrar = False  # cerrar la ventana no detiene el entrenamiento
    agente = AgenteDQN(double_dqn=not args.sin_double)

    puntajes, record = [], 0
    inicio = time.time()
    ventana_cerrada = False

    for ep in range(1, args.episodios + 1):
        estado = env.reset()
        mostrar = not ventana_cerrada and (
            args.ver or (args.ver_cada > 0 and (ep == 1 or ep % args.ver_cada == 0)))
        env.render_activo = mostrar
        if mostrar:
            env.texto_extra = (f"Ep {ep}  eps {agente.epsilon:.2f}  "
                               f"Récord {record}")
            env.render()
        terminado = False
        while not terminado:
            accion = agente.elegir_accion(estado)
            sig_estado, recompensa, terminado, info = env.step(accion)
            agente.recordar(estado, accion, recompensa, sig_estado, terminado)
            agente.entrenar_paso()
            estado = sig_estado

        if mostrar and not env.render_activo:  # el usuario cerró la ventana
            ventana_cerrada = True
            print("Ventana cerrada: el entrenamiento sigue sin visualización.")

        agente.decaer_epsilon()
        puntaje = info["puntaje"]
        if ep % 100 == 0:
            agente.red.guardar(f"modelos/checkpoint_ep{ep}.pth")
        puntajes.append(puntaje)

        if puntaje > record:
            record = puntaje
            agente.red.guardar("modelos/dqn_snake.pth")

        if ep % 20 == 0:
            media = np.mean(puntajes[-50:])
            print(f"Ep {ep:4d} | puntaje {puntaje:3d} | media(50) {media:5.2f} "
                  f"| récord {record:3d} | eps {agente.epsilon:.3f} "
                  f"| {time.time() - inicio:5.0f}s")

    env.cerrar()

    # Guardamos también el modelo final
    agente.red.guardar("modelos/dqn_snake_final.pth")

    with open("resultados/historial.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episodio", "puntaje"])
        w.writerows(enumerate(puntajes, 1))
    graficar(puntajes, "resultados/entrenamiento.png")

    print(f"\nListo. Récord: {record} | Media últimos 50: {np.mean(puntajes[-50:]):.2f}")
    print("Modelo: modelos/dqn_snake.pth | Gráfica: resultados/entrenamiento.png")


if __name__ == "__main__":
    main()
