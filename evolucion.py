"""
Muestra cómo fue mejorando el agente: juega una partida con cada checkpoint
guardado durante el entrenamiento (episodio 0 = red sin entrenar).

Uso:
    python evolucion.py
    python evolucion.py --fps 25
"""
import argparse
import glob
import re

from snake_env import SnakeEnv
from agent import AgenteDQN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()

    rutas = sorted(glob.glob("modelos/checkpoint_ep*.pth"),
                   key=lambda r: int(re.search(r"ep(\d+)", r).group(1)))
    if not rutas:
        print("No hay checkpoints. Primero ejecuta: python train.py")
        return

    env = SnakeEnv(render=True, fps=args.fps, semilla=7)
    etapas = [(0, None)] + [(int(re.search(r"ep(\d+)", r).group(1)), r) for r in rutas]

    for ep, ruta in etapas:
        agente = AgenteDQN()
        if ruta:
            agente.red.cargar(ruta)
        env.texto_extra = f"Modelo del episodio {ep}" if ep else "Red SIN entrenar"
        estado = env.reset()
        env.render()
        terminado = False
        while not terminado:
            accion = agente.elegir_accion(estado, explorar=False)
            estado, _, terminado, info = env.step(accion)
        print(f"Episodio {ep:4d}: puntaje {info['puntaje']}")
    env.cerrar()


if __name__ == "__main__":
    main()
