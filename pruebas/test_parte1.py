"""Pruebas de la Parte 1: son las comprobaciones que pide el propio enunciado."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "codigo"))

import instancias
from exacto import backtracking, fuerza_bruta, nodos_maximos
from heuristicas import busqueda_coordenadas, voraz
from metaheuristicas import cruzar, genetico, mutar, recocido_simulado
from reduccion import (
    asignacion_desde_config,
    config_desde_asignacion,
    desde_3sat,
    formula_aleatoria,
    sat_fuerza_bruta,
    satisface,
)


def instancias_pequenas():
    """~30 instancias aleatorias chicas más las cinco instancias base."""
    problemas = []
    for semilla in range(30):
        rng = random.Random(semilla)
        k = [rng.randint(2, 3) for _ in range(rng.randint(2, 6))]
        problemas.append(instancias.aleatoria(k, n=30, rho=10, semilla=semilla))
    return problemas + [instancias.base(s) for s in range(5)]


def test_backtracking_coincide_con_fuerza_bruta():
    for problema in instancias_pequenas():
        _, optimo = fuerza_bruta(problema)
        for ordenar in (False, True):
            config, valor, nodos = backtracking(problema, ordenar)
            assert valor == optimo
            assert problema.resueltas(config) == valor
            assert 1 <= nodos <= nodos_maximos(problema)


def test_peor_caso_poda_visita_el_arbol_completo():
    for m, K in [(2, 2), (3, 3), (4, 2), (5, 3), (3, 5)]:
        problema = instancias.peor_caso_poda(m, K, n=5)
        assert nodos_maximos(problema) <= 2 * problema.tam_espacio()
        for ordenar in (False, True):
            _, valor, nodos = backtracking(problema, ordenar)
            assert valor == 0
            assert nodos == nodos_maximos(problema)


def test_nodos_en_un_caso_hecho_a_mano():
    # Contraejemplo con m = 2 y q = 10: los hijos de la raíz tienen cota 1
    # (opción 0) y 10 (opción 1). En orden se expanden los dos: 1 + 2 + 2 + 2 = 7.
    # Ordenando se baja primero por la opción 1, se encuentra el 10 y la
    # opción 0 (cota 1) se poda: 1 + 2 + 2 = 5.
    problema = instancias.contraejemplo(10, 2)
    assert backtracking(problema, ordenar=False)[2] == 7
    assert backtracking(problema, ordenar=True)[2] == 5
    # Con q = 1 los dos hijos tienen cota 1. Tras encontrar el 1 por la
    # opción 0, la opción 1 empata con el mejor y se poda (cota <= mejor).
    assert backtracking(instancias.contraejemplo(1, 2))[2] == 5


def test_reduccion_3sat():
    vistas = set()
    for semilla in range(200):
        # De 3 a 10 variables y unas 4.3 cláusulas por variable, la zona donde
        # salen tanto fórmulas satisfacibles como insatisfacibles.
        m = 3 + semilla % 8
        _, clausulas = formula_aleatoria(m, round(4.3 * m), semilla)
        problema = desde_3sat(m, clausulas)
        n = len(clausulas)
        assert (problema.m, problema.k, problema.n, problema.rho) == (m, [2] * m, n, n)

        asignacion = sat_fuerza_bruta(m, clausulas)
        config, valor, _ = backtracking(problema)
        assert (asignacion is not None) == (valor == n)
        if asignacion is not None:
            assert satisface(clausulas, asignacion_desde_config(config))
            assert problema.resueltas(config_desde_asignacion(asignacion)) == n
        vistas.add(asignacion is not None)
    assert vistas == {True, False}, "hacen falta fórmulas satisfacibles e insatisfacibles"


def test_voraz_garantiza_la_mitad_con_una_regla():
    for semilla in range(200):
        rng = random.Random(semilla)
        k = [rng.randint(2, 4) for _ in range(rng.randint(2, 5))]
        problema = instancias.una_regla(k, n=15, rho=12, semilla=semilla)
        _, optimo = fuerza_bruta(problema)
        config, valor = voraz(problema)
        assert valor == problema.resueltas(config)
        assert 2 * valor >= optimo


def test_optimo_local_garantiza_la_mitad_con_una_regla():
    # Proposición del informe: con una regla por instancia, cualquier punto
    # donde la búsqueda por coordenadas converge vale al menos medio óptimo.
    for semilla in range(200):
        rng = random.Random(semilla)
        k = [rng.randint(2, 4) for _ in range(rng.randint(2, 5))]
        problema = instancias.una_regla(k, n=15, rho=12, semilla=semilla)
        inicial = tuple(rng.randrange(kj) for kj in k)
        _, valor, _ = busqueda_coordenadas(problema, inicial)
        assert 2 * valor >= fuerza_bruta(problema)[1]


def test_la_mitad_se_alcanza():
    # La familia del informe: el voraz se queda en q + 1 y el óptimo vale 2q + 1.
    from modelo import Problema, mascara
    for q in (1, 5, 100):
        cobertura = [[mascara([0]), mascara([1])], [mascara([0]), 0]]
        problema = Problema(cobertura, [mascara([0])] * (q + 1) + [mascara([1])] * q, 2)
        assert voraz(problema)[1] == q + 1
        assert fuerza_bruta(problema)[1] == 2 * q + 1


def test_contraejemplo_atrapa_a_la_busqueda_local():
    for q in (2, 10, 100):
        for m in (2, 3, 4):
            problema = instancias.contraejemplo(q, m)
            _, valor, _ = busqueda_coordenadas(problema, (0,) * m)
            assert valor == 1
            assert fuerza_bruta(problema)[1] == q


def test_busqueda_coordenadas_llega_a_un_optimo_local():
    for semilla, problema in enumerate(instancias_pequenas()):
        rng = random.Random(semilla)
        inicial = tuple(rng.randrange(kj) for kj in problema.k)
        config, valor, historial = busqueda_coordenadas(problema, inicial)
        assert valor == problema.resueltas(config) == historial[-1]
        assert valor >= problema.resueltas(inicial)
        for j in range(problema.m):
            for opcion in range(problema.k[j]):
                vecina = config[:j] + (opcion,) + config[j + 1:]
                assert problema.resueltas(vecina) <= valor


def test_operadores_geneticos():
    rng = random.Random(0)
    k = [1, 3, 2, 4]
    for _ in range(100):
        config = tuple(rng.randrange(kj) for kj in k)
        mutada = mutar(config, k, rng)
        cambios = [j for j in range(len(k)) if mutada[j] != config[j]]
        assert len(cambios) == 1 and k[cambios[0]] > 1
        otra = tuple(rng.randrange(kj) for kj in k)
        hijo = cruzar(config, otra, rng)
        assert all(h in (a, b) for h, a, b in zip(hijo, config, otra))


def test_metaheuristicas():
    problemas = [instancias.base(0), instancias.contraejemplo(10, 4), instancias_pequenas()[7]]
    for problema in problemas:
        _, optimo = fuerza_bruta(problema)
        for metodo in (recocido_simulado, genetico):
            for evaluaciones in (7, 300, 3000):
                resultado = metodo(problema, 42, evaluaciones)
                assert resultado == metodo(problema, 42, evaluaciones)  # determinista
                config, valor, historial = resultado
                assert len(historial) == evaluaciones
                assert all(a <= b for a, b in zip(historial, historial[1:]))
                assert valor == historial[-1] == problema.resueltas(config) <= optimo
