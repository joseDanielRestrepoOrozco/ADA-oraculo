"""Pruebas de la Parte 2: oráculo ruidoso, eliminación sucesiva, bandidos y cotas."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "codigo"))

import instancias  # noqa: E402
from ruidoso import (  # noqa: E402
    OraculoRuidoso,
    cota_sequential_halving,
    cota_uniforme,
    eliminacion_sucesiva,
    h2,
    plan_eliminacion,
    reparto_uniforme,
    sequential_halving,
    ucb1,
)

BASE = instancias.base(0)


# --- Plan de la eliminación sucesiva -----------------------------------------


def test_plan_reproduce_la_tabla_del_enunciado():
    plan = plan_eliminacion(144, 1, 150)
    assert plan == [
        (0, 144, 1, 144),
        (1, 72, 2, 144),
        (2, 36, 4, 144),
        (3, 18, 8, 144),
        (4, 9, 16, 144),
        (5, 4, 32, 128),
        (6, 2, 64, 128),
    ]
    total = sum(consultas for *_, consultas in plan)
    assert total == 976
    assert total <= 144 * 1 * 7


def test_plan_con_temperatura():
    plan = plan_eliminacion(432, 1, 150)
    assert len(plan) == 8 == math.floor(math.log2(432))
    assert plan[-1][2] == 128 <= 150
    assert sum(consultas for *_, consultas in plan) <= 432 * 1 * 8


def test_numero_de_rondas_es_piso_de_log2():
    for tam_c in range(2, 1001):
        assert len(plan_eliminacion(tam_c, 1, 10**9)) == math.floor(math.log2(tam_c))


def test_plan_respeta_el_tope_de_instancias():
    # Con n0 = 2 la ronda 7 pediría 256 instancias y solo hay 150.
    plan = plan_eliminacion(432, 2, 150)
    assert all(n_r <= 150 for _, _, n_r, _ in plan)
    assert plan[-1][2] == 150


# --- Oráculo ruidoso ---------------------------------------------------------


def test_p_sigue_la_formula_del_enunciado():
    eps, delta = 0.1, 0.03
    oraculo = OraculoRuidoso(BASE, eps, delta, semilla=0)
    acc = np.array([BASE.precision(c) for c in oraculo.configs])
    assert np.allclose(oraculo.p, (1 - eps) * acc + delta * (1 - acc))


def test_sin_ruido_y_sin_repetir_se_recupera_el_modelo_exacto():
    oraculo = OraculoRuidoso(BASE, 0, 0, semilla=1)
    for c, config in enumerate(oraculo.configs):
        assert oraculo.consultar(c, BASE.n, distintas=True) == BASE.resueltas(config)


def test_la_media_empirica_se_acerca_a_p():
    oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla=2)
    for c in [0, 59, 100]:
        assert abs(oraculo.consultar(c, 20000) / 20000 - oraculo.p[c]) < 0.02


def test_cuenta_las_consultas_y_rechaza_pedir_de_mas():
    oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla=3)
    oraculo.consultar(0)
    oraculo.consultar(1, 10)
    oraculo.consultar(2, 150, distintas=True)
    assert oraculo.consultas == 161
    with pytest.raises(ValueError):
        oraculo.consultar(0, 151, distintas=True)


# --- Algoritmos --------------------------------------------------------------

CON_PRESUPUESTO = [reparto_uniforme, sequential_halving, ucb1]


@pytest.mark.parametrize("algoritmo", CON_PRESUPUESTO)
@pytest.mark.parametrize("presupuesto", [0, 50, 143, 144, 1000, 3000])
def test_respeta_el_presupuesto(algoritmo, presupuesto):
    oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla=4)
    oraculo.consultar(0, 7)  # gasto previo: lo usado se mide como diferencia
    elegida, usadas = algoritmo(oraculo, presupuesto)
    assert usadas == oraculo.consultas - 7
    assert usadas <= presupuesto
    assert 0 <= elegida < len(oraculo.configs)


def test_ucb1_gasta_el_presupuesto_completo():
    oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla=5)
    assert ucb1(oraculo, 500)[1] == 500


@pytest.mark.parametrize("problema", [BASE, instancias.con_temperatura(BASE)])
def test_eliminacion_gasta_lo_del_plan(problema):
    oraculo = OraculoRuidoso(problema, 0.05, 0.05, semilla=6)
    elegida, usadas = eliminacion_sucesiva(oraculo, 1)
    plan = plan_eliminacion(len(oraculo.configs), 1, problema.n)
    assert usadas == oraculo.consultas == sum(consultas for *_, consultas in plan)
    assert 0 <= elegida < len(oraculo.configs)


@pytest.mark.parametrize(
    "algoritmo",
    [
        lambda o: reparto_uniforme(o, 2000),
        lambda o: sequential_halving(o, 2000),
        lambda o: ucb1(o, 2000),
        lambda o: eliminacion_sucesiva(o, 1),
    ],
)
def test_misma_semilla_mismo_resultado(algoritmo):
    corridas = [algoritmo(OraculoRuidoso(BASE, 0.1, 0.1, semilla=7)) for _ in range(2)]
    assert corridas[0] == corridas[1]


# Presupuestos generosos para cada algoritmo, medidos con 20 semillas en la
# instancia base: el reparto uniforme necesita unas 300 consultas por
# configuración para no confundir la mejor con las que están a 0.054 de ella.
# UCB1 recibe menos (100 por configuración) porque su bucle directo
# O(B * |C|) tarda casi medio segundo por corrida, y con eso ya acierta.
@pytest.mark.parametrize(
    "algoritmo, por_config",
    [(reparto_uniforme, 300), (sequential_halving, 150), (ucb1, 100)],
)
def test_caso_facil_elige_bien(algoritmo, por_config):
    buenas = 0
    for semilla in range(20):
        oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla)
        elegida, _ = algoritmo(oraculo, por_config * len(oraculo.configs))
        buenas += oraculo.arrepentimiento(elegida) <= 0.05
    assert buenas >= 16


def test_mejores_y_arrepentimiento():
    oraculo = OraculoRuidoso(BASE, 0.05, 0.05, semilla=8)
    mejor = next(iter(oraculo.mejores()))
    assert oraculo.arrepentimiento(mejor) == 0
    assert all(oraculo.arrepentimiento(c) >= 0 for c in range(len(oraculo.configs)))


# --- Cotas teóricas ----------------------------------------------------------

# En la instancia base las brechas son tan chicas que ambas cotas valen 1 para
# cualquier presupuesto razonable, así que la monotonía se prueba además con
# brechas anchas, donde las cotas sí bajan de 1.
BRECHAS_ANCHAS = np.array([0.9, 0.5, 0.4, 0.3])


@pytest.mark.parametrize("cota", [cota_uniforme, cota_sequential_halving])
@pytest.mark.parametrize("p", [BRECHAS_ANCHAS, OraculoRuidoso(BASE, 0.05, 0.05, 0).p])
def test_cotas_en_rango_y_no_crecientes(cota, p):
    valores = [cota(p, b) for b in range(0, 20001, 250)]
    assert all(0 <= v <= 1 for v in valores)
    assert all(a >= b for a, b in zip(valores, valores[1:]))


@pytest.mark.parametrize("cota", [cota_uniforme, cota_sequential_halving])
def test_cotas_bajan_de_uno_con_brechas_anchas(cota):
    assert cota(BRECHAS_ANCHAS, 20000) < 0.01


@pytest.mark.parametrize("cota", [cota_uniforme, cota_sequential_halving])
def test_cotas_triviales_con_empate(cota):
    assert cota(np.array([0.7, 0.7, 0.2]), 10**6) == 1.0


def test_h2():
    # Brechas ordenadas: 0.4, 0.5, 0.6 en las posiciones 2, 3, 4.
    assert h2(BRECHAS_ANCHAS) == pytest.approx(max(2 / 0.4**2, 3 / 0.5**2, 4 / 0.6**2))
    assert h2([0.7, 0.7, 0.2]) == math.inf
