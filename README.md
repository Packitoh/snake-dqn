# Snake con Deep Q-Learning (DQN)

Un agente aprende a jugar Snake usando una red neuronal y aprendizaje por refuerzo.

## Instalación
```bash
pip install -r requirements.txt
```

## Uso
```bash
python train.py              # entrena (unos minutos en CPU)
python train.py --ver-cada 10   # entrena mostrando 1 de cada 10 episodios en pantalla
python play.py               # ver al agente jugar
python evolucion.py          # ver una partida por cada checkpoint (ep 0, 100, 200, ...)
python evaluate.py           # comparar DQN vs. aleatorio vs. heurístico
```

## Archivos
| Archivo | Contenido |
|---|---|
| `snake_env.py` | Entorno del juego: estados, acciones, recompensas y dibujo con pygame |
| `model.py` | Red neuronal Q (MLP 11 → 256 → 256 → 3) |
| `agent.py` | Agente DQN: replay buffer, target network, ε-greedy y Double DQN |
| `train.py` | Ciclo de entrenamiento; guarda el modelo y la curva de aprendizaje |
| `play.py` | Muestra al agente entrenado jugando |
| `evaluate.py` | Compara el agente contra baselines |

## Formulación del problema (MDP)
- **Estado (11 valores):** peligro recto/derecha/izquierda, dirección actual (4), posición relativa de la comida (4).
- **Acciones (3):** seguir recto, girar a la derecha, girar a la izquierda.
- **Recompensas:** +10 al comer, −10 al morir, 0 en los demás pasos. El episodio también termina si pasa `100 × longitud` pasos sin comer, para evitar ciclos infinitos.

## Algoritmo
DQN aproxima `Q(s, a)` con una red neuronal y la entrena con la ecuación de Bellman:

```
Q(s, a) ← r + γ · Q_target(s', argmax_a' Q(s', a'))     (Double DQN)
```

- **Experience replay:** rompe la correlación entre muestras consecutivas.
- **Target network:** se sincroniza cada 500 pasos para que los objetivos sean estables.
- **ε-greedy:** ε va de 1.0 a 0.01 (factor 0.99 por episodio).
- **Pérdida Huber** y recorte de gradiente para mayor estabilidad.

## Hiperparámetros
| Parámetro | Valor |
|---|---|
| Tasa de aprendizaje | 1e-3 (Adam) |
| γ (descuento) | 0.9 |
| Tamaño de lote | 256 |
| Memoria de replay | 100,000 |
| Tablero | 20 × 20 |

## Ideas para extender el proyecto
- Comparar DQN contra Double DQN (`python train.py --sin-double`).
- Cambiar el estado por la imagen del tablero y usar una red convolucional (CNN).
- Probar otras funciones de recompensa, por ejemplo premiar acercarse a la comida.
- Añadir Dueling DQN o Prioritized Experience Replay.
