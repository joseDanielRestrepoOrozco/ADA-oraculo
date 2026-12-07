"""Heurísticas de la Parte 1 (sección 2.3.3 del enunciado).

- `busqueda_coordenadas` es el Algoritmo 2.3.2: mejora una configuración
  cambiando una categoría a la vez hasta que ya no mejora.
- `voraz` es la pasada única del Teorema 2.3.1: arranca sin ninguna opción
  elegida y va fijando una categoría tras otra. Es el algoritmo "localmente
  voraz" para un matroide de partición (Fisher, Nemhauser y Wolsey, 1978),
  que con una regla por instancia garantiza al menos la mitad del óptimo.

Son algoritmos distintos: el primero necesita una configuración completa de
partida y la recorre varias veces; el segundo construye una desde cero en
una sola pasada.
"""

from modelo import contar_resueltas


def busqueda_coordenadas(problema, inicial, max_pasadas=None):
    """Algoritmo 2.3.2. Devuelve (config, resueltas, historial).

    `historial` tiene una entrada por configuración evaluada (la inicial
    cuenta como la primera) con el mejor valor visto hasta ese momento.
    Cada pasada evalúa todas las opciones de cada categoría, incluida la
    actual, que es el sum(k_j) del análisis del enunciado.
    """
    actual = list(inicial)
    valor = problema.resueltas(actual)
    historial = [valor]
    pasadas = 0
    mejoro = True
    while mejoro and (max_pasadas is None or pasadas < max_pasadas):
        mejoro = False
        pasadas += 1
        for j in range(problema.m):
            mejor_opcion = actual[j]
            for opcion in range(problema.k[j]):
                actual[j] = opcion
                nuevo = problema.resueltas(actual)
                # Estricto: si empata, nos quedamos con la opción que ya estaba.
                if nuevo > valor:
                    valor, mejor_opcion = nuevo, opcion
                    mejoro = True
                historial.append(valor)
            actual[j] = mejor_opcion
    return tuple(actual), valor, historial


def voraz(problema):
    """Pasada voraz del Teorema 2.3.1. Devuelve (config, resueltas).

    En cada categoría se elige la opción con la que más instancias quedan
    cubiertas *por lo elegido hasta ahora*; las categorías que faltan no
    aportan nada todavía. A igual valor gana el índice más bajo.
    """
    elegidas = []
    cubiertas = 0
    for opciones in problema.cobertura:
        mejor_opcion, mejor_valor = 0, -1
        for opcion, reglas in enumerate(opciones):
            valor = contar_resueltas(problema.exigencias, cubiertas | reglas)
            if valor > mejor_valor:
                mejor_opcion, mejor_valor = opcion, valor
        elegidas.append(mejor_opcion)
        cubiertas |= opciones[mejor_opcion]
    config = tuple(elegidas)
    return config, problema.resueltas(config)
