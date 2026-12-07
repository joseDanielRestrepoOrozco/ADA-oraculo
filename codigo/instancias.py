"""Generadores de instancias sintéticas.

El enunciado pide que las instancias las fabriquemos nosotros. Cada función
de este archivo arma una familia distinta, pensada para poner a prueba algo
concreto: el caso típico, el caso donde la heurística voraz tiene garantía,
el peor caso de la poda y la trampa de la búsqueda local.

Todas reciben una semilla y devuelven siempre lo mismo para esa semilla.
"""

import random

from modelo import Problema, mascara

# Instancia base del enunciado: Rol, Estrategia, Formato, Verificación, Recordatorio.
K_BASE = (4, 3, 3, 2, 2)
N_BASE = 150
RHO_BASE = 24


def aleatoria(k, n, rho, semilla, p_cubre=0.25, max_exigidas=3):
    """Instancia típica: coberturas al azar y de 1 a `max_exigidas` reglas por instancia.

    Cada opción satisface cada regla con probabilidad `p_cubre`. Con el valor
    por defecto ninguna opción lo cubre todo, así que para resolver muchas
    instancias hay que combinar bien las categorías.
    """
    rng = random.Random(semilla)
    cobertura = [
        [mascara(r for r in range(rho) if rng.random() < p_cubre) for _ in range(kj)]
        for kj in k
    ]
    exigencias = [
        mascara(rng.sample(range(rho), rng.randint(1, max_exigidas))) for _ in range(n)
    ]
    return Problema(cobertura, exigencias, rho)


def base(semilla=0):
    """La instancia base del enunciado: k = (4, 3, 3, 2, 2), n = 150, |C| = 144."""
    return aleatoria(K_BASE, N_BASE, RHO_BASE, semilla)


def con_temperatura(problema, semilla=0, p_cubre=0.25):
    """Variante: agrega la temperatura como una categoría más, con 3 niveles.

    Con la instancia base el espacio pasa de 144 a 432 configuraciones.
    Las instancias de prueba no cambian.
    """
    # Semilla propia: con la misma semilla de la instancia base, los tres
    # niveles saldrían idénticos a las tres primeras opciones de Rol.
    rng = random.Random(f"temperatura-{semilla}")
    niveles = [
        mascara(r for r in range(problema.rho) if rng.random() < p_cubre) for _ in range(3)
    ]
    return Problema(problema.cobertura + [niveles], problema.exigencias, problema.rho)


def una_regla(k, n, rho, semilla, p_cubre=0.25):
    """Cada instancia exige una sola regla (|R_i| = 1).

    Es el caso del Teorema 2.3.1: contar instancias resueltas es una función
    de cobertura y la pasada voraz garantiza al menos la mitad del óptimo.
    """
    return aleatoria(k, n, rho, semilla, p_cubre, max_exigidas=1)


def peor_caso_poda(m, K, n):
    """Familia donde la poda del backtracking nunca corta nada.

    Truco: las dos reglas que exige cada instancia solo las cubren dos
    opciones distintas de la última categoría, y nunca se pueden elegir las
    dos a la vez. Resultado: ninguna configuración resuelve nada (el mejor
    valor se queda en 0), pero la cota optimista de todo nodo interno vale n,
    porque "todas las opciones que faltan juntas" sí cubren las dos reglas.
    El algoritmo visita el árbol completo.
    """
    rho = 2
    cobertura = [[0] * K for _ in range(m - 1)]
    ultima = [0] * K
    ultima[0] = mascara([0])
    ultima[1] = mascara([1])
    cobertura.append(ultima)
    exigencias = [mascara([0, 1])] * n
    return Problema(cobertura, exigencias, rho)


def contraejemplo(q, m=2):
    """La trampa del Ejemplo 2.1, generalizada a m categorías.

    Cada categoría tiene dos opciones y cada opción cubre una regla propia.
    Una sola instancia exige las m reglas de las opciones "0" y otras q
    instancias exigen las m reglas de las opciones "1". Partiendo de
    (0, ..., 0) se resuelve 1 instancia, y cambiar una sola categoría deja
    en 0, así que la búsqueda local no se mueve. El óptimo (1, ..., 1) vale q.
    """
    rho = 2 * m
    cobertura = [[mascara([2 * j]), mascara([2 * j + 1])] for j in range(m)]
    trampa = mascara(2 * j for j in range(m))
    optimo = mascara(2 * j + 1 for j in range(m))
    exigencias = [trampa] + [optimo] * q
    return Problema(cobertura, exigencias, rho)
