"""
Red neuronal que aproxima la función Q(s, a).

Entrada: vector de estado (11 valores)
Salida:  un valor Q por cada acción (3 valores)
"""
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, n_estados=11, n_acciones=3, ocultas=256):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_estados, ocultas),
            nn.ReLU(),
            nn.Linear(ocultas, ocultas),
            nn.ReLU(),
            nn.Linear(ocultas, n_acciones),
        )

    def forward(self, x):
        return self.red(x)

    def guardar(self, ruta):
        torch.save(self.state_dict(), ruta)

    def cargar(self, ruta):
        self.load_state_dict(torch.load(ruta, map_location="cpu"))
