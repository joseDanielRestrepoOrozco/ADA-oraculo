"""Parte 2 del Proyecto Oráculo: oráculo ruidoso y presupuesto de consultas.

Implementa la sección 2.4 del enunciado (simulador ruidoso, reparto uniforme,
eliminación sucesiva y Sequential Halving con sus cotas) y la variante UCB1
de la sección 2.5. Aquí una configuración se nombra por su índice en la lista
explícita de configuraciones (los "brazos"), como pide la Definición 2.4.1.
"""

import math

import numpy as np


class OraculoRuidoso:
    """El modelo exacto de la Parte 1 más ruido de generación.

    Cada consulta elige una instancia al azar y responde 1 con probabilidad
    1 - epsilon si la configuración la resuelve, o delta si no la resuelve.
    """

    def __init__(self, problema, epsilon, delta, semilla):
        self.configs = list(problema.configuraciones())
        self.n = problema.n
        self.epsilon = epsilon
        self.delta = delta

        # Se precalcula quién resuelve qué para no rehacer las uniones de
        # reglas en cada consulta: los algoritmos consultan miles de veces.
        filas = []
        for config in self.configs:
            faltantes = ~problema.reglas(config)
            filas.append([exigidas & faltantes == 0 for exigidas in problema.exigencias])
        self.resuelve = np.array(filas, dtype=bool)

        # p sale de la misma matriz que usan las consultas, así la probabilidad
        # "teórica" y la que de verdad se simula no pueden contradecirse.
        acc = self.resuelve.mean(axis=1)
        self.p = (1 - epsilon) * acc + delta * (1 - acc)

        self.consultas = 0
        self.veces = np.zeros(len(self.configs), dtype=int)  # consultas gastadas en cada configuración
        self.rng = np.random.default_rng(semilla)

    def consultar(self, c, cuantas=1, distintas=False):
        """Hace `cuantas` consultas a la configuración c y devuelve cuántos 1 salieron."""
        if distintas:
            if cuantas > self.n:
                raise ValueError(f"no hay {cuantas} instancias distintas: solo existen {self.n}")
            instancias = self.rng.choice(self.n, size=cuantas, replace=False)
        else:
            instancias = self.rng.integers(0, self.n, size=cuantas)
        prob_uno = np.where(self.resuelve[c, instancias], 1 - self.epsilon, self.delta)
        self.consultas += cuantas
        self.veces[c] += cuantas
        return int((self.rng.random(cuantas) < prob_uno).sum())

    def mejores(self):
        """Índices de las configuraciones con el p más alto (puede haber empates)."""
        return set(np.flatnonzero(self.p == self.p.max()).tolist())

    def arrepentimiento(self, c):
        """Arrepentimiento simple de elegir c: p de la mejor menos p de c."""
        return float(self.p.max() - self.p[c])


def mejores_k(puntajes, k, rng):
    """Los índices de los k puntajes más altos, con los empates rotos al azar.

    Con pocas consultas muchas configuraciones empatan (por ejemplo, todas en
    0 aciertos). Si siempre ganara el índice más bajo, las primeras de la
    lista tendrían ventaja sin merecerla. lexsort ordena por la última clave
    primero: puntaje de mayor a menor y, dentro de un empate, un número al azar.
    """
    return np.lexsort((rng.random(len(puntajes)), -np.asarray(puntajes)))[:k]


def plan_eliminacion(tam_c, n0, n):
    """Rondas de la eliminación sucesiva sin consultar nada (Tabla 2.1).

    Devuelve tuplas (ronda, sobrevivientes, instancias_por_config, consultas).
    """
    plan = []
    vivos, ronda = tam_c, 0
    while vivos > 1:
        # No se pueden usar más instancias distintas de las que existen.
        n_r = min(n0 * 2**ronda, n)
        plan.append((ronda, vivos, n_r, vivos * n_r))
        # Como vivos >= 2, la mitad con piso nunca baja de 1, así que el
        # "mínimo de 1" del enunciado se cumple solo.
        vivos //= 2
        ronda += 1
    return plan


def reparto_uniforme(oraculo, presupuesto):
    """Algoritmo 2.4.1: las mismas consultas para todas y gana la de más aciertos."""
    antes = oraculo.consultas
    m = presupuesto // len(oraculo.configs)
    # Todas reciben las mismas m consultas, así que comparar aciertos es lo
    # mismo que comparar proporciones. Si m = 0 todas quedan en 0 aciertos y
    # el desempate al azar ya hace la elección uniforme que corresponde.
    aciertos = [oraculo.consultar(c, m) for c in range(len(oraculo.configs))]
    elegida = mejores_k(aciertos, 1, oraculo.rng)[0]
    return int(elegida), oraculo.consultas - antes


def eliminacion_sucesiva(oraculo, n0):
    """Algoritmo 2.4.2: en cada ronda se duplican las instancias y se queda la mejor mitad."""
    antes = oraculo.consultas
    vivos = np.arange(len(oraculo.configs))
    for _, _, n_r, _ in plan_eliminacion(len(vivos), n0, oraculo.n):
        # Instancias sin repetir: ver dos veces la misma instancia no enseña
        # nada nuevo, y con n_r = n la estimación ya es la precisión real
        # (salvo el ruido epsilon/delta).
        aciertos = [oraculo.consultar(c, n_r, distintas=True) for c in vivos]
        vivos = vivos[mejores_k(aciertos, len(vivos) // 2, oraculo.rng)]
    return int(vivos[0]), oraculo.consultas - antes


def sequential_halving(oraculo, presupuesto):
    """Sequential Halving de presupuesto fijo (Karnin, Koren y Somekh, 2013).

    Es la versión de la que habla el Teorema 2.4.1: el presupuesto se parte
    en partes iguales entre R = ceil(log2 |C|) rondas y en cada ronda se
    reparte entre las sobrevivientes.
    """
    antes = oraculo.consultas
    vivos = np.arange(len(oraculo.configs))
    # R se fija con el |C| inicial. Con mitades redondeadas hacia arriba,
    # después de R rondas quedan ceil(|C| / 2^R) = 1 configuraciones.
    rondas = math.ceil(math.log2(len(vivos)))
    for _ in range(rondas):
        t_r = presupuesto // (len(vivos) * rondas)
        # Como en el artículo, cada ronda empieza de cero: lo observado antes
        # ya sirvió para llegar hasta aquí. Si t_r = 0 todas quedan con 0
        # aciertos y la mitad se elige al azar.
        aciertos = [oraculo.consultar(c, t_r) for c in vivos]
        vivos = vivos[mejores_k(aciertos, math.ceil(len(vivos) / 2), oraculo.rng)]
    return int(vivos[0]), oraculo.consultas - antes


def ucb1(oraculo, presupuesto):
    """UCB1 (Auer, Cesa-Bianchi y Fischer, 2002) gastando el presupuesto completo."""
    antes = oraculo.consultas
    tam = len(oraculo.configs)
    veces = np.zeros(tam, dtype=int)
    aciertos = np.zeros(tam)

    # Primero una consulta a cada una, en orden aleatorio por si el presupuesto
    # no alcanza para todas: así ninguna queda favorecida por su posición.
    for c in oraculo.rng.permutation(tam)[:presupuesto]:
        aciertos[c] += oraculo.consultar(c)
        veces[c] = 1

    # t es el número de consultas hechas hasta ahora, como en el artículo.
    # Se recalcula el índice de todas en cada paso porque t cambia el bono de
    # todas a la vez: esa es la implementación directa O(B * |C|).
    for t in range(tam, presupuesto):
        indice = aciertos / veces + np.sqrt(2 * math.log(t) / veces)
        empatadas = np.flatnonzero(indice == indice.max())
        c = empatadas[oraculo.rng.integers(len(empatadas))]
        aciertos[c] += oraculo.consultar(c)
        veces[c] += 1

    # Se recomienda la más consultada y no la de mejor media: UCB1 solo
    # insiste con una configuración mientras sus resultados la sostienen, así
    # que el conteo resume toda la historia. La media premia a las que tuvieron
    # suerte con pocas consultas (una consultada una vez con acierto tiene
    # media 1.0). Bubeck, Munos y Stoltz (2011) la llaman "most played arm".
    medias = aciertos / np.maximum(veces, 1)
    orden = np.lexsort((oraculo.rng.random(tam), -medias, -veces))
    return int(orden[0]), oraculo.consultas - antes


def cota_uniforme(p, presupuesto):
    """Proposición 2.4.1: Pr[error] <= suma sobre c != c* de exp(-m * brecha_c^2)."""
    p = np.asarray(p)
    m = presupuesto // len(p)
    # Se quita una sola de las mejores. Si otra empata, su brecha es 0 y su
    # término vale 1: la cota no dice nada, que es la respuesta honesta.
    brechas = np.delete(p.max() - p, np.argmax(p))
    return min(1.0, float(np.exp(-m * brechas**2).sum()))


def h2(p):
    """Dificultad H2 de Karnin et al.: máximo de i / brecha_(i)^2 para i >= 2.

    Las brechas van ordenadas de menor a mayor y la mejor ocupa la posición 1
    con brecha 0. Si otra configuración empata con la mejor, H2 es infinito.
    """
    brechas = np.sort(np.max(p) - np.asarray(p))[1:]
    if (brechas == 0).any():
        return math.inf
    posiciones = np.arange(2, len(brechas) + 2)
    return float(np.max(posiciones / brechas**2))


def cota_sequential_halving(p, presupuesto):
    """Teorema 2.4.1: Pr[error] <= 3 log2|C| exp(-B / (8 H2 log2|C|))."""
    log_c = math.log2(len(p))
    # Con H2 infinito el exponente es 0 y la cota se queda en 1.
    return min(1.0, 3 * log_c * math.exp(-presupuesto / (8 * h2(p) * log_c)))
