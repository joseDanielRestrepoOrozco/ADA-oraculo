"""Modelo común del Proyecto Oráculo (sección 2.2 del enunciado).

Todo el proyecto gira alrededor de tres ideas:

- Hay m categorías y de cada una se elige exactamente una opción.
  Esa tupla de opciones es una configuración c = (o_1, ..., o_m).
- Cada opción o satisface un conjunto de reglas S_o. Una configuración
  satisface la unión de lo que satisfacen sus opciones: S(c).
- Cada instancia de prueba i exige un conjunto de reglas R_i y solo cuenta
  como resuelta si la configuración las satisface todas (todo o nada).

Los conjuntos de reglas se guardan como enteros usados como vectores de bits:
el bit r está encendido si la regla r está en el conjunto. Así la unión es
`a | b` y "R está contenido en S" es `R & ~S == 0`. Cada operación recorre
los rho bits, que es el costo O(rho) que usa el análisis del informe.
"""

from itertools import product


class Problema:
    """Los datos de entrada: qué cubre cada opción y qué exige cada instancia."""

    def __init__(self, cobertura, exigencias, rho):
        self.cobertura = cobertura    # cobertura[j][o] = S_o de la opción o de la categoría j
        self.exigencias = exigencias  # exigencias[i] = R_i de la instancia i
        self.rho = rho                # cuántas reglas hay en total

        self.m = len(cobertura)                      # número de categorías
        self.k = [len(ops) for ops in cobertura]     # opciones por categoría
        self.K = max(self.k)                         # máximo de opciones en una categoría
        self.n = len(exigencias)                     # número de instancias de prueba

    def tam_espacio(self):
        """|C|: cuántas configuraciones distintas existen (producto de los k_j)."""
        total = 1
        for kj in self.k:
            total *= kj
        return total

    def configuraciones(self):
        """Recorre todas las configuraciones. Ojo: son |C|, crece exponencial en m."""
        return product(*(range(kj) for kj in self.k))

    def reglas(self, config):
        """S(c): unión de las reglas que satisfacen las opciones elegidas."""
        satisfechas = 0
        for j, opcion in enumerate(config):
            satisfechas |= self.cobertura[j][opcion]
        return satisfechas

    def resueltas(self, config):
        """Cuántas instancias resuelve la configuración."""
        return contar_resueltas(self.exigencias, self.reglas(config))

    def precision(self, config):
        """Acc(c): fracción de instancias resueltas."""
        return self.resueltas(config) / self.n


def contar_resueltas(exigencias, satisfechas):
    """Cuántas instancias tienen todas sus reglas dentro de `satisfechas`.

    Es la operación básica de todo el proyecto: n comparaciones de vectores
    de bits, o sea O(n * rho). La usan la evaluación de una configuración y
    la cota superior del backtracking.
    """
    faltantes = ~satisfechas
    return sum(1 for exigidas in exigencias if exigidas & faltantes == 0)


def mascara(reglas):
    """Convierte una lista de números de regla en su vector de bits."""
    bits = 0
    for r in reglas:
        bits |= 1 << r
    return bits
