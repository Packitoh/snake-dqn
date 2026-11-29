"""
Agente DQN (Deep Q-Network) con:
  - Experience Replay: guarda transiciones y entrena con lotes aleatorios.
  - Target Network: copia "congelada" de la red para calcular objetivos estables.
  - Política epsilon-greedy: explora al inicio y explota al final.
  - Double DQN (opcional): reduce la sobreestimación de los valores Q.

Ecuación de Bellman que se aprende:
    Q(s, a) <- r + gamma * max_a' Q_target(s', a')
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from model import QNetwork


class ReplayBuffer:
    def __init__(self, capacidad=100_000):
        self.memoria = deque(maxlen=capacidad)

    def agregar(self, s, a, r, s2, terminado):
        self.memoria.append((s, a, r, s2, terminado))

    def muestrear(self, tam_lote):
        lote = random.sample(self.memoria, tam_lote)
        s, a, r, s2, t = zip(*lote)
        return (torch.tensor(np.array(s), dtype=torch.float32),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.tensor(np.array(s2), dtype=torch.float32),
                torch.tensor(t, dtype=torch.float32))

    def __len__(self):
        return len(self.memoria)


class AgenteDQN:
    def __init__(self, n_estados=11, n_acciones=3, lr=1e-3, gamma=0.9,
                 eps_inicio=1.0, eps_fin=0.01, eps_decaimiento=0.99,
                 tam_lote=256, actualizar_target_cada=500, double_dqn=True):
        self.n_acciones = n_acciones
        self.gamma = gamma
        self.epsilon = eps_inicio
        self.eps_fin = eps_fin
        self.eps_decaimiento = eps_decaimiento
        self.tam_lote = tam_lote
        self.actualizar_target_cada = actualizar_target_cada
        self.double_dqn = double_dqn
        self.pasos_entrenamiento = 0

        self.red = QNetwork(n_estados, n_acciones)
        self.red_target = QNetwork(n_estados, n_acciones)
        self.red_target.load_state_dict(self.red.state_dict())
        self.red_target.eval()

        self.optimizador = torch.optim.Adam(self.red.parameters(), lr=lr)
        self.perdida_fn = nn.SmoothL1Loss()  # Huber: más estable que MSE
        self.memoria = ReplayBuffer()

    # ------------------------------------------------------------------ #
    def elegir_accion(self, estado, explorar=True):
        if explorar and random.random() < self.epsilon:
            return random.randrange(self.n_acciones)
        with torch.no_grad():
            q = self.red(torch.tensor(estado, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def recordar(self, s, a, r, s2, terminado):
        self.memoria.agregar(s, a, r, s2, terminado)

    def decaer_epsilon(self):
        self.epsilon = max(self.eps_fin, self.epsilon * self.eps_decaimiento)

    # ------------------------------------------------------------------ #
    def entrenar_paso(self):
        if len(self.memoria) < self.tam_lote:
            return None

        s, a, r, s2, t = self.memoria.muestrear(self.tam_lote)

        # Q(s, a) predicho por la red actual
        q_pred = self.red(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Objetivo: r + gamma * Q_target(s', a*)
        with torch.no_grad():
            if self.double_dqn:
                # La red actual elige la acción, la target la evalúa
                a_siguiente = self.red(s2).argmax(dim=1, keepdim=True)
                q_sig = self.red_target(s2).gather(1, a_siguiente).squeeze(1)
            else:
                q_sig = self.red_target(s2).max(dim=1).values
            q_objetivo = r + self.gamma * q_sig * (1 - t)

        perdida = self.perdida_fn(q_pred, q_objetivo)
        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red.parameters(), 10.0)
        self.optimizador.step()

        self.pasos_entrenamiento += 1
        if self.pasos_entrenamiento % self.actualizar_target_cada == 0:
            self.red_target.load_state_dict(self.red.state_dict())

        return perdida.item()
