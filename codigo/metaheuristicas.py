"""Metaheurísticas para la Parte 1 (variante 3 de la sección 2.5).

Operadores sobre la tupla de opciones:
- `mutar` cambia una categoría al azar por otra opción distinta.
- `cruzar` arma un hijo tomando cada categoría de uno de los dos padres.

Con ellos se arman el recocido simulado y un algoritmo genético. Los dos
reciben un presupuesto exacto de evaluaciones para poder compararlos de
igual a igual con la búsqueda local, y devuelven el mismo `historial` que
`busqueda_coordenadas`: el mejor valor visto tras cada evaluación.
"""

import math
import random


def mutar(config, k, rng):
    """Cambia UNA categoría al azar por una opción distinta de la actual."""
    # Una categoría con una sola opción no se puede cambiar; se salta.
    cambiables = [j for j, kj in enumerate(k) if kj > 1]
    if not cambiables:
        return tuple(config)
    j = rng.choice(cambiables)
    nueva = list(config)
    nueva[j] = rng.choice([o for o in range(k[j]) if o != config[j]])
    return tuple(nueva)


def cruzar(padre, madre, rng):
    """Cruce uniforme: cada categoría sale de un padre o de la madre, 50 y 50."""
    return tuple(p if rng.random() < 0.5 else q for p, q in zip(padre, madre))


def config_al_azar(problema, rng):
    return tuple(rng.randrange(kj) for kj in problema.k)


def recocido_simulado(problema, semilla, evaluaciones, temp_inicial=2.0, enfriamiento=0.995):
    """Recocido simulado con exactamente `evaluaciones` evaluaciones (>= 1).

    Siempre acepta un vecino igual o mejor. Uno peor lo acepta con
    probabilidad exp(delta / temperatura), con delta en instancias
    resueltas: al principio se permite empeorar para salir de trampas como
    la del Ejemplo 2.1, y a medida que enfría se vuelve búsqueda local.
    """
    rng = random.Random(semilla)
    actual = config_al_azar(problema, rng)
    valor = problema.resueltas(actual)
    mejor, mejor_valor = actual, valor
    historial = [mejor_valor]
    temperatura = temp_inicial
    while len(historial) < evaluaciones:
        vecino = mutar(actual, problema.k, rng)
        nuevo = problema.resueltas(vecino)
        delta = nuevo - valor
        # El exp solo se calcula si delta < 0; con delta > 0 podría desbordarse.
        if delta >= 0 or rng.random() < math.exp(delta / temperatura):
            actual, valor = vecino, nuevo
        if valor > mejor_valor:
            mejor, mejor_valor = actual, valor
        historial.append(mejor_valor)
        # El piso evita dividir por cero tras ~150 mil pasos; a esa
        # temperatura ya no se acepta ningún empeoramiento, así que no cambia nada.
        temperatura = max(temperatura * enfriamiento, 1e-12)
    return mejor, mejor_valor, historial


def torneo(individuos, rng):
    """Torneo de tamaño 2: el mejor de dos individuos al azar."""
    a, b = rng.choice(individuos), rng.choice(individuos)
    return a if a[0] >= b[0] else b


def genetico(problema, semilla, evaluaciones, poblacion=20, prob_mutacion=0.2):
    """Algoritmo genético con exactamente `evaluaciones` evaluaciones.

    Cada individuo es un par (valor, config). La población inicial es al
    azar y gasta presupuesto como cualquier otra evaluación. En cada
    generación el mejor pasa tal cual (elitismo de 1, sin volver a
    evaluarlo) y el resto son hijos de torneo + cruce + mutación ocasional.
    Necesita poblacion >= 2: con 1 solo cabría el élite y nunca se gastaría
    presupuesto.
    """
    rng = random.Random(semilla)
    mejor, mejor_valor = None, -1
    historial = []

    def evaluar(config):
        nonlocal mejor, mejor_valor
        valor = problema.resueltas(config)
        if valor > mejor_valor:
            mejor, mejor_valor = config, valor
        historial.append(mejor_valor)
        return valor, config

    iniciales = min(poblacion, evaluaciones)
    individuos = [evaluar(config_al_azar(problema, rng)) for _ in range(iniciales)]
    while len(historial) < evaluaciones:
        siguiente = [max(individuos, key=lambda ind: ind[0])]
        # La última generación puede quedar incompleta si se acaba el presupuesto.
        while len(siguiente) < poblacion and len(historial) < evaluaciones:
            hijo = cruzar(torneo(individuos, rng)[1], torneo(individuos, rng)[1], rng)
            if rng.random() < prob_mutacion:
                hijo = mutar(hijo, problema.k, rng)
            siguiente.append(evaluar(hijo))
        individuos = siguiente
    return mejor, mejor_valor, historial
