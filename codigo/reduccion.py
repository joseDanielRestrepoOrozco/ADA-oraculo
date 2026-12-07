"""Reducción de 3-SAT a Prompt-Dec (sección 2.3.2 del enunciado).

Una fórmula se escribe como (num_variables, clausulas) al estilo DIMACS:
cada cláusula es una tupla de enteros distintos de cero, +j significa x_j y
-j significa NOT x_j. Las variables van de 1 a num_variables.

En la configuración que sale de la reducción, la opción 0 de la categoría
j-1 es "x_j falso" y la opción 1 es "x_j verdadero".
"""

import random
from itertools import product

from modelo import Problema


def desde_3sat(num_variables, clausulas):
    """Construye el Problema de la reducción. El umbral es t = len(clausulas).

    Una categoría por variable con dos opciones, una regla y una instancia
    por cláusula. La instancia i solo exige la regla i, así que se resuelve
    justo cuando algún literal de la cláusula i queda verdadero.
    """
    cobertura = [[0, 0] for _ in range(num_variables)]
    for i, clausula in enumerate(clausulas):
        for literal in clausula:
            opcion = 1 if literal > 0 else 0
            cobertura[abs(literal) - 1][opcion] |= 1 << i
    exigencias = [1 << i for i in range(len(clausulas))]
    return Problema(cobertura, exigencias, len(clausulas))


def asignacion_desde_config(config):
    """Configuración -> asignación: la posición j-1 es el valor de x_j."""
    return [opcion == 1 for opcion in config]


def config_desde_asignacion(asignacion):
    """Asignación -> configuración (la dirección contraria)."""
    return tuple(1 if valor else 0 for valor in asignacion)


def satisface(clausulas, asignacion):
    """True si cada cláusula tiene al menos un literal verdadero."""
    return all(
        any(asignacion[abs(literal) - 1] == (literal > 0) for literal in clausula)
        for clausula in clausulas
    )


def sat_fuerza_bruta(num_variables, clausulas):
    """Prueba las 2^m asignaciones. Devuelve una que sirva o None.

    No usa la reducción a propósito: es el juez independiente con el que
    comprobamos que la reducción dice lo mismo.
    """
    for asignacion in product((False, True), repeat=num_variables):
        if satisface(clausulas, asignacion):
            return list(asignacion)
    return None


def formula_aleatoria(num_variables, num_clausulas, semilla):
    """3-SAT al azar: cada cláusula toma 3 variables distintas con signo al azar."""
    rng = random.Random(semilla)
    clausulas = []
    for _ in range(num_clausulas):
        variables = rng.sample(range(1, num_variables + 1), 3)
        clausulas.append(tuple(v if rng.random() < 0.5 else -v for v in variables))
    return num_variables, clausulas
