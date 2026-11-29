"""
Entorno del juego Snake para aprendizaje por refuerzo.

Interfaz similar a Gymnasium:
    estado = env.reset()
    estado, recompensa, terminado, info = env.step(accion)

Acciones (relativas a la dirección actual de la serpiente):
    0 = seguir recto
    1 = girar a la derecha
    2 = girar a la izquierda

Estado (vector de 11 valores binarios):
    [peligro_recto, peligro_derecha, peligro_izquierda,
     va_izquierda, va_derecha, va_arriba, va_abajo,
     comida_izquierda, comida_derecha, comida_arriba, comida_abajo]
"""
import random
import numpy as np

# Direcciones en sentido horario: derecha, abajo, izquierda, arriba
DIRECCIONES = [(1, 0), (0, 1), (-1, 0), (0, -1)]

# Recompensas
RECOMPENSA_COMIDA = 10.0
RECOMPENSA_MUERTE = -10.0
RECOMPENSA_PASO = 0.0


class SnakeEnv:
    def __init__(self, ancho=20, alto=20, render=False, fps=15, semilla=None):
        self.ancho = ancho
        self.alto = alto
        self.render_activo = render
        self.fps = fps
        self.rng = random.Random(semilla)
        self.pantalla = None
        self.texto_extra = ""        # texto que se muestra en la barra inferior
        self.salir_al_cerrar = True  # si es False, cerrar la ventana solo apaga el render
        self.n_acciones = 3
        self.n_estados = 11
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        cx, cy = self.ancho // 2, self.alto // 2
        self.dir_idx = 0  # empieza moviéndose a la derecha
        self.cuerpo = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.puntaje = 0
        self.pasos = 0
        self.pasos_sin_comer = 0
        self._colocar_comida()
        return self.obtener_estado()

    def _colocar_comida(self):
        libres = [(x, y) for x in range(self.ancho) for y in range(self.alto)
                  if (x, y) not in self.cuerpo]
        self.comida = self.rng.choice(libres) if libres else None

    def _choca(self, punto):
        x, y = punto
        if x < 0 or x >= self.ancho or y < 0 or y >= self.alto:
            return True
        # La cola se mueve en el siguiente paso, por eso se excluye
        return punto in self.cuerpo[:-1]

    # ------------------------------------------------------------------ #
    def obtener_estado(self):
        cabeza = self.cuerpo[0]
        d_recto = DIRECCIONES[self.dir_idx]
        d_der = DIRECCIONES[(self.dir_idx + 1) % 4]
        d_izq = DIRECCIONES[(self.dir_idx - 1) % 4]

        def sig(d):
            return (cabeza[0] + d[0], cabeza[1] + d[1])

        fx, fy = self.comida
        estado = [
            self._choca(sig(d_recto)),
            self._choca(sig(d_der)),
            self._choca(sig(d_izq)),
            self.dir_idx == 2,  # izquierda
            self.dir_idx == 0,  # derecha
            self.dir_idx == 3,  # arriba
            self.dir_idx == 1,  # abajo
            fx < cabeza[0],
            fx > cabeza[0],
            fy < cabeza[1],
            fy > cabeza[1],
        ]
        return np.array(estado, dtype=np.float32)

    # ------------------------------------------------------------------ #
    def step(self, accion):
        self.pasos += 1
        self.pasos_sin_comer += 1

        if accion == 1:
            self.dir_idx = (self.dir_idx + 1) % 4
        elif accion == 2:
            self.dir_idx = (self.dir_idx - 1) % 4

        dx, dy = DIRECCIONES[self.dir_idx]
        cabeza = self.cuerpo[0]
        nueva = (cabeza[0] + dx, cabeza[1] + dy)

        # Se termina si choca o si da vueltas sin comer demasiado tiempo
        limite = 100 * len(self.cuerpo)
        if self._choca(nueva) or self.pasos_sin_comer > limite:
            return self.obtener_estado(), RECOMPENSA_MUERTE, True, self._info()

        self.cuerpo.insert(0, nueva)
        if nueva == self.comida:
            self.puntaje += 1
            self.pasos_sin_comer = 0
            recompensa = RECOMPENSA_COMIDA
            self._colocar_comida()
            if self.comida is None:  # llenó el tablero: ¡ganó!
                return self.obtener_estado(), recompensa, True, self._info()
        else:
            self.cuerpo.pop()
            recompensa = RECOMPENSA_PASO

        if self.render_activo:
            self.render()
        return self.obtener_estado(), recompensa, False, self._info()

    def _info(self):
        return {"puntaje": self.puntaje, "pasos": self.pasos}

    # ------------------------------------------------------------------ #
    def render(self):
        import pygame  # solo se importa si se quiere ver el juego

        celda = 30
        if self.pantalla is None:
            pygame.init()
            self.pantalla = pygame.display.set_mode(
                (self.ancho * celda, self.alto * celda + 30))
            pygame.display.set_caption("Snake - DQN")
            self.reloj = pygame.time.Clock()
            self.fuente = pygame.font.SysFont("arial", 20)

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                self.cerrar()
                if self.salir_al_cerrar:
                    raise SystemExit
                self.render_activo = False
                return

        self.pantalla.fill((20, 20, 20))
        for i, (x, y) in enumerate(self.cuerpo):
            color = (0, 200, 80) if i else (255, 215, 0)  # cabeza amarilla
            pygame.draw.rect(self.pantalla, color,
                             (x * celda + 1, y * celda + 1, celda - 2, celda - 2))
        if self.comida:
            fx, fy = self.comida
            pygame.draw.rect(self.pantalla, (230, 50, 50),
                             (fx * celda + 3, fy * celda + 3, celda - 6, celda - 6))
        pygame.draw.rect(self.pantalla, (40, 40, 40),
                         (0, self.alto * celda, self.ancho * celda, 30))
        texto = self.fuente.render(f"Puntaje: {self.puntaje}   {self.texto_extra}",
                                   True, (255, 255, 255))
        self.pantalla.blit(texto, (8, self.alto * celda + 4))
        pygame.display.flip()
        self.reloj.tick(self.fps)

    def cerrar(self):
        if self.pantalla is not None:
            import pygame
            pygame.quit()
            self.pantalla = None
