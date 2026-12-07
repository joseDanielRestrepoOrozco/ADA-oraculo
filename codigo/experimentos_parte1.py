"""Genera las evidencias de la Parte 1 del Proyecto Oráculo."""

import csv
import json
import random
from itertools import accumulate, product
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exacto
import heuristicas
import instancias
import metaheuristicas
import reduccion
from modelo import Problema


RAIZ = Path(__file__).resolve().parent.parent
EVIDENCIAS = RAIZ / "evidencias" / "sintetico" / "parte1"
FIGURAS = RAIZ / "figuras" / "parte1"
REPETICIONES = 5
ESTILOS = (("o", "-"), ("s", "--"), ("^", "-."), ("D", ":"))


def guardar_csv(nombre, columnas, filas):
    with (EVIDENCIAS / f"{nombre}.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        escritor.writerows(filas)


def guardar_figura(nombre, figura, eje, etiqueta_x, etiqueta_y, lugar_leyenda="best"):
    eje.set(xlabel=etiqueta_x, ylabel=etiqueta_y)
    eje.grid(axis="y", color="0.88", linewidth=0.6)
    eje.set_axisbelow(True)
    eje.legend(fontsize=8, loc=lugar_leyenda)
    figura.savefig(FIGURAS / f"{nombre}.pdf")
    figura.savefig(FIGURAS / f"{nombre}.png", dpi=300)
    plt.close(figura)


def cronometrar(algoritmo, *argumentos):
    # La generación de las entradas queda fuera para medir solo el algoritmo.
    duraciones = []
    for _ in range(REPETICIONES):
        inicio = perf_counter()
        resultado = algoritmo(*argumentos)
        duraciones.append(perf_counter() - inicio)
    return resultado, median(duraciones)


def ajustar_proporcion(trabajo, tiempos):
    # Mínimos cuadrados en segundos con intercepto cero para estimar c.
    trabajo = np.asarray(trabajo, dtype=float)
    return float(np.dot(trabajo, tiempos) / np.dot(trabajo, trabajo))


def tiempo_vs_n(resumen):
    filas = []
    valores_n = (50, 100, 200, 400, 800, 1600, 3200)
    for n in valores_n:
        problema = instancias.peor_caso_poda(m=6, K=3, n=n)
        (_, optimo, nodos), segundos = cronometrar(exacto.backtracking, problema)
        tam_espacio = problema.tam_espacio()
        nodos_maximos = exacto.nodos_maximos(problema)
        assert optimo == 0 and nodos == nodos_maximos
        filas.append((n, tam_espacio, nodos, nodos_maximos, segundos))

    guardar_csv("tiempo_vs_n", ("n", "tam_espacio", "nodos", "nodos_maximos", "segundos"), filas)
    tiempos = [fila[-1] for fila in filas]
    trabajo = np.array(valores_n) * tam_espacio
    constante = ajustar_proporcion(trabajo, tiempos)
    resumen["tiempo_vs_n_pendiente_log_log"] = float(np.polyfit(np.log(valores_n), np.log(tiempos), 1)[0])
    resumen["tiempo_vs_n_coeficiente_segundos_por_configuracion_instancia"] = constante
    resumen["tiempo_vs_n_segundos_n_minimo"] = tiempos[0]
    resumen["tiempo_vs_n_segundos_n_maximo"] = tiempos[-1]

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.loglog(valores_n, constante * trabajo, "--", color="0.5", label=r"Ajuste $c\,|C|\,n$")
    eje.loglog(valores_n, tiempos, "o", color="0.1", label="Backtracking")
    eje.set_xticks(valores_n, labels=valores_n)
    guardar_figura("tiempo_vs_n", figura, eje, "Instancias de prueba, n", "Tiempo (s)")


def tiempo_vs_m(resumen):
    filas = []
    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    n = 100
    for indice, (K, limite_m) in enumerate(((2, 15), (3, 10))):
        mediciones = []
        for m in range(2, limite_m + 1):
            problema = instancias.peor_caso_poda(m, K, n)
            (_, optimo, nodos), segundos = cronometrar(exacto.backtracking, problema)
            tam_espacio = problema.tam_espacio()
            nodos_maximos = exacto.nodos_maximos(problema)
            assert optimo == 0 and nodos == nodos_maximos <= 2 * tam_espacio
            if segundos > 40:
                break
            mediciones.append((m, K, tam_espacio, nodos, nodos_maximos, segundos))

        filas.extend(mediciones)
        valores_m = [fila[0] for fila in mediciones]
        tiempos = [fila[-1] for fila in mediciones]
        trabajo = np.array([fila[2] for fila in mediciones]) * n
        marcador, estilo = ESTILOS[indice]
        constante = ajustar_proporcion(trabajo, tiempos)
        eje.semilogy(valores_m, constante * trabajo, linestyle=estilo, color="0.5",
                     label=rf"Ajuste $c\,{K}^m\,n$")
        eje.semilogy(valores_m, tiempos, marker=marcador, linestyle="none", color="0.1",
                     markersize=4.5, label=f"Backtracking, K = {K}")
        resumen[f"tiempo_vs_m_maximo_k_{K}"] = valores_m[-1]
        resumen[f"tiempo_vs_m_segundos_en_m_maximo_k_{K}"] = tiempos[-1]
        resumen[f"tiempo_vs_m_pendiente_log_tiempo_vs_m_k_{K}"] = float(
            np.polyfit(valores_m, np.log(tiempos), 1)[0]
        )
        resumen[f"tiempo_vs_m_coeficiente_segundos_por_configuracion_instancia_k_{K}"] = constante

    guardar_csv("tiempo_vs_m", ("m", "K", "tam_espacio", "nodos", "nodos_maximos", "segundos"), filas)
    eje.set_xticks(range(2, max(fila[0] for fila in filas) + 1))
    guardar_figura("tiempo_vs_m", figura, eje, "Categorías, m", "Tiempo (s)")


def tiempo_vs_rho(resumen):
    filas = []
    valores_rho = (64, 256, 1024, 4096, 16384, 65536)
    for rho in valores_rho:
        problema = instancias.aleatoria(k=(3,) * 6, n=200, rho=rho, semilla=0)
        _, segundos = cronometrar(exacto.fuerza_bruta, problema)
        filas.append((rho, segundos))

    guardar_csv("tiempo_vs_rho", ("rho", "segundos"), filas)
    tiempos = [fila[1] for fila in filas]
    resumen["tiempo_vs_rho_pendiente_log_log_rho_64_a_1024"] = float(
        np.polyfit(np.log(valores_rho[:3]), np.log(tiempos[:3]), 1)[0]
    )
    resumen["tiempo_vs_rho_pendiente_log_log_rho_4096_a_65536"] = float(
        np.polyfit(np.log(valores_rho[3:]), np.log(tiempos[3:]), 1)[0]
    )
    resumen["tiempo_vs_rho_segundos_rho_64"] = tiempos[0]
    resumen["tiempo_vs_rho_segundos_rho_65536"] = tiempos[-1]

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.loglog(valores_rho, tiempos, "o-", color="0.1", label="Fuerza bruta")
    eje.set_xticks(valores_rho, labels=[f"{rho:,}".replace(",", " ") for rho in valores_rho])
    guardar_figura("tiempo_vs_rho", figura, eje, r"Reglas, $\rho$ (bits)", "Tiempo (s)")


def poda_vs_m(resumen):
    filas = []
    valores_m = range(2, 11)
    medias_nodos, medias_ordenados = [], []
    n = 150
    resumen["poda_n"] = n
    for m in valores_m:
        mediciones = []
        for semilla in range(20):
            # Con una cobertura fija, agregar categorías puede hacer trivial el óptimo.
            problema = instancias.aleatoria(k=(3,) * m, n=n, rho=24, semilla=semilla, p_cubre=0.6 / m)
            _, optimo, nodos = exacto.backtracking(problema)
            _, optimo_ordenado, nodos_ordenando = exacto.backtracking(problema, ordenar=True)
            nodos_maximos = exacto.nodos_maximos(problema)
            assert optimo == optimo_ordenado < n
            mediciones.append((m, semilla, optimo, nodos, nodos_ordenando, nodos_maximos))

        filas.extend(mediciones)
        medias_nodos.append(mean(fila[3] / fila[5] for fila in mediciones))
        medias_ordenados.append(mean(fila[4] / fila[5] for fila in mediciones))
        resumen[f"poda_fraccion_media_nodos_m_{m}"] = medias_nodos[-1]
        resumen[f"poda_fraccion_media_nodos_ordenando_m_{m}"] = medias_ordenados[-1]
        resumen[f"poda_fraccion_media_optimo_m_{m}"] = mean(fila[2] / n for fila in mediciones)

    resumen["poda_fraccion_maxima_optimo"] = max(fila[2] for fila in filas) / n
    guardar_csv("poda_vs_m", ("m", "semilla", "optimo", "nodos", "nodos_ordenando", "nodos_maximos"), filas)
    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.semilogy(valores_m, medias_nodos, "o-", color="0.12", label="Poda")
    eje.semilogy(valores_m, medias_ordenados, "s--", color="0.45", label="Poda ordenando hijos")
    eje.axhline(1, color="0.3", linestyle=":", label="Árbol completo")
    eje.set_xticks(list(valores_m))
    guardar_figura("poda_vs_m", figura, eje, "Categorías, m", "Fracción media del árbol visitado")


def base_y_temperatura(resumen):
    filas = []
    for semilla in range(50):
        base = instancias.base(semilla)
        temperatura = instancias.con_temperatura(base, semilla)
        for variante, problema in (("base", base), ("temperatura", temperatura)):
            (_, optimo, nodos), segundos_bt = cronometrar(exacto.backtracking, problema)
            (_, optimo_fb), segundos_fb = cronometrar(exacto.fuerza_bruta, problema)
            _, optimo_ordenado, nodos_ordenando = exacto.backtracking(problema, ordenar=True)
            assert optimo == optimo_ordenado == optimo_fb
            filas.append((semilla, variante, problema.tam_espacio(), optimo, nodos, nodos_ordenando,
                          exacto.nodos_maximos(problema), segundos_bt, segundos_fb))

    guardar_csv("base_y_temperatura", ("semilla", "variante", "tam_espacio", "optimo", "nodos",
                "nodos_ordenando", "nodos_maximos", "segundos_backtracking", "segundos_fuerza_bruta"), filas)
    figura, eje = plt.subplots(figsize=(6.2, 4.2), layout="constrained")
    cajas = []
    for indice, variante in enumerate(("base", "temperatura")):
        mediciones = [fila for fila in filas if fila[1] == variante]
        cajas.extend([[fila[columna] for fila in mediciones] for columna in (4, 5)])
        limite = mediciones[0][6]
        assert limite == (269, 701)[indice]
        eje.hlines(limite, 0.55 + 2 * indice, 2.45 + 2 * indice, colors="0.32", linestyles="--",
                   label="Árbol completo" if indice == 0 else None)
        eje.annotate(str(limite), (2.45 + 2 * indice, limite), xytext=(-4, 4),
                     textcoords="offset points", ha="right", fontsize=8)
        resumen[f"{variante}_tam_espacio"] = mediciones[0][2]
        resumen[f"{variante}_nodos_maximos"] = limite
        resumen[f"{variante}_mediana_nodos"] = median(cajas[-2])
        resumen[f"{variante}_mediana_nodos_ordenando"] = median(cajas[-1])
        resumen[f"{variante}_media_optimo"] = mean(fila[3] for fila in mediciones)
        resumen[f"{variante}_mediana_segundos_backtracking"] = median(fila[7] for fila in mediciones)
        resumen[f"{variante}_mediana_segundos_fuerza_bruta"] = median(fila[8] for fila in mediciones)

    eje.boxplot(cajas, widths=0.44, medianprops={"color": "0.15", "linewidth": 1.7},
                flierprops={"marker": "o", "markersize": 3, "markeredgecolor": "0.35"})
    eje.set_xticks((1, 2, 3, 4), ("Base\nSin ordenar", "Base\nOrdenando",
                                 "Temperatura\nSin ordenar", "Temperatura\nOrdenando"))
    eje.set(xlim=(0.5, 4.5), ylim=(0, 763))
    eje.axvline(2.5, color="0.83", linewidth=0.8)
    guardar_figura("base_y_temperatura", figura, eje, "Variante y orden de visita", "Nodos visitados")


def comprobar_reduccion(resumen):
    filas = []
    for variables in range(4, 15):
        for semilla in range(30):
            _, clausulas = reduccion.formula_aleatoria(variables, round(4.3 * variables), semilla)
            satisfacible = reduccion.sat_fuerza_bruta(variables, clausulas) is not None
            problema = reduccion.desde_3sat(variables, clausulas)
            _, optimo, nodos = exacto.backtracking(problema)
            coincide = satisfacible == (optimo == len(clausulas))
            assert coincide
            filas.append((variables, len(clausulas), semilla, satisfacible, optimo, coincide,
                          nodos, exacto.nodos_maximos(problema)))

    guardar_csv("reduccion", ("variables", "clausulas", "semilla", "satisfacible", "resueltas_optimo",
                "coincide", "nodos", "nodos_maximos"), filas)
    resumen["reduccion_formulas"] = len(filas)
    resumen["reduccion_formulas_satisfacibles"] = sum(fila[3] for fila in filas)
    resumen["reduccion_formulas_coincidentes"] = sum(fila[5] for fila in filas)

    tiempos = []
    for variables in (50, 100, 200, 400, 800, 1600):
        _, clausulas = reduccion.formula_aleatoria(variables, round(4.3 * variables), semilla=0)
        problema, segundos = cronometrar(reduccion.desde_3sat, variables, clausulas)
        assert problema.m == variables and problema.n == len(clausulas)
        tiempos.append((variables, len(clausulas), variables * len(clausulas), segundos))

    guardar_csv("reduccion_tiempo", ("variables", "clausulas", "m_por_n", "segundos"), tiempos)
    trabajo = [fila[2] for fila in tiempos]
    segundos = [fila[3] for fila in tiempos]
    resumen["reduccion_tiempo_pendiente_log_log"] = float(np.polyfit(np.log(trabajo), np.log(segundos), 1)[0])
    resumen["reduccion_tiempo_segundos_50_variables"] = segundos[0]
    resumen["reduccion_tiempo_segundos_1600_variables"] = segundos[-1]

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.loglog(trabajo, segundos, "o-", color="0.1", label="Construcción de Prompt-Dec")
    guardar_figura("reduccion_tiempo", figura, eje, r"Tamaño del producto $m\,n$ (variables × cláusulas)", "Tiempo (s)")


def voraz_vs_optimo(resumen):
    filas = []
    opciones = ((2, 2, 2, 2), (3, 3, 3), (4, 3, 3, 2, 2), (2,) * 8)
    for semilla in range(500):
        k = opciones[semilla % len(opciones)]
        problema = instancias.una_regla(k, n=60, rho=12, semilla=semilla, p_cubre=0.2)
        _, optimo, _ = exacto.backtracking(problema)
        _, valor = heuristicas.voraz(problema)
        assert optimo > 0 and optimo >= valor and 2 * valor >= optimo
        filas.append((semilla, str(k), optimo, valor, valor / optimo))

    guardar_csv("voraz_vs_optimo", ("semilla", "k", "optimo", "voraz", "razon"), filas)
    razones = [fila[-1] for fila in filas]
    resumen["voraz_una_regla_razon_minima"] = min(razones)
    resumen["voraz_una_regla_razon_media"] = mean(razones)
    resumen["voraz_una_regla_semilla_peor"] = min(filas, key=lambda fila: fila[-1])[0]

    # Se prueban todas las coberturas con dos opciones por categoría y una
    # instancia por regla. Basta llegar a 1/2 para exhibir la cota ajustada.
    examinadas = 0
    peor_razon = 1.0
    for rho in range(1, 4):
        exigencias = [1 << regla for regla in range(rho)]
        for a0, a1, b0, b1 in product(range(1 << rho), repeat=4):
            problema = Problema([[a0, a1], [b0, b1]], exigencias, rho)
            config_optima, optimo = exacto.fuerza_bruta(problema)
            config_voraz, valor = heuristicas.voraz(problema)
            examinadas += 1
            assert 2 * valor >= optimo
            if optimo and valor / optimo < peor_razon:
                peor_razon = valor / optimo
                resumen["voraz_peor_instancia_razon"] = peor_razon
                resumen["voraz_peor_instancia_cobertura_por_categoria_y_opcion"] = [
                    [[regla for regla in range(rho) if opcion & (1 << regla)] for opcion in categoria]
                    for categoria in problema.cobertura
                ]
                resumen["voraz_peor_instancia_reglas_exigidas_por_instancia"] = [[regla] for regla in range(rho)]
                resumen["voraz_peor_instancia_configuracion_voraz"] = config_voraz
                resumen["voraz_peor_instancia_configuracion_optima"] = config_optima
                resumen["voraz_peor_instancia_valor_voraz"] = valor
                resumen["voraz_peor_instancia_valor_optimo"] = optimo

    assert peor_razon == 0.5
    resumen["voraz_instancias_pequenas_examinadas"] = examinadas

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.hist(razones, bins=np.linspace(0.5, 1.0, 21), color="0.68", edgecolor="0.2",
             label="Instancias aleatorias")
    eje.axvline(0.5, color="0.2", linestyle="--", label="Garantía de 1/2")
    eje.set_xlim(0.47, 1.02)
    guardar_figura("voraz_vs_optimo", figura, eje, "Razón entre valor voraz y óptimo", "Instancias (conteo)")


def coordenadas_vs_optimo(resumen):
    filas = []
    k = (4, 3, 3, 2, 2)
    for semilla in range(300):
        problema = instancias.aleatoria(k, n=150, rho=24, semilla=semilla, p_cubre=0.15)
        _, optimo, _ = exacto.backtracking(problema)
        config_voraz, valor_voraz = heuristicas.voraz(problema)
        _, desde_cero, historial_cero = heuristicas.busqueda_coordenadas(problema, (0,) * len(k))
        _, desde_voraz, historial_voraz = heuristicas.busqueda_coordenadas(problema, config_voraz)
        assert 0 < optimo and max(valor_voraz, desde_cero, desde_voraz) <= optimo
        assert valor_voraz <= desde_voraz
        filas.append((semilla, optimo, valor_voraz, desde_cero, desde_voraz,
                      len(historial_cero), len(historial_voraz)))

    guardar_csv("coordenadas_vs_optimo", ("semilla", "optimo", "voraz", "coord_desde_cero",
                "coord_desde_voraz", "evals_desde_cero", "evals_desde_voraz"), filas)
    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    cuantiles = np.arange(1, len(filas) + 1) / len(filas)
    metodos = (
        ("voraz", "Voraz"),
        ("coord_desde_cero", "Coordenadas desde cero"),
        ("coord_desde_voraz", "Coordenadas desde voraz"),
    )
    for indice, (metodo, etiqueta) in enumerate(metodos):
        razones = sorted(fila[indice + 2] / fila[1] for fila in filas)
        marcador, estilo = ESTILOS[indice]
        eje.plot(cuantiles, razones, color="0.15", linestyle=estilo, marker=marcador,
                 markevery=(8 * indice, 30), markersize=4, label=etiqueta)
        resumen[f"multirregla_{metodo}_razon_minima"] = razones[0]
        resumen[f"multirregla_{metodo}_razon_media"] = mean(razones)
        resumen[f"multirregla_{metodo}_fraccion_optima"] = razones.count(1.0) / len(razones)

    resumen["multirregla_media_evaluaciones_coord_desde_cero"] = mean(fila[5] for fila in filas)
    resumen["multirregla_media_evaluaciones_coord_desde_voraz"] = mean(fila[6] for fila in filas)
    eje.set_xlim(0, 1.02)
    guardar_figura("coordenadas_vs_optimo", figura, eje, "Fracción acumulada de instancias",
                   "Razón entre valor heurístico y óptimo", lugar_leyenda="lower right")


def contraejemplo(resumen):
    # Primera mitad: la razón 1/q de la búsqueda local, para varios q y m.
    filas = []
    valores_q = (2, 5, 10, 50, 100, 1000)
    valores_m = (2, 3, 5, 8)
    for q in valores_q:
        for m in valores_m:
            problema = instancias.contraejemplo(q, m)
            _, optimo, _ = exacto.backtracking(problema)
            _, coordenadas, _ = heuristicas.busqueda_coordenadas(problema, (0,) * m)
            assert coordenadas == 1 and optimo == q
            filas.append((q, m, coordenadas, optimo, coordenadas / optimo))
    guardar_csv("contraejemplo", ("q", "m", "coordenadas", "optimo", "razon"), filas)
    resumen["contraejemplo_valores_q"] = valores_q
    resumen["contraejemplo_razones_coordenadas_por_q"] = [1 / q for q in valores_q]

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    q_teoricos = np.geomspace(valores_q[0], valores_q[-1], 100)
    eje.loglog(q_teoricos, 1 / q_teoricos, "--", color="0.48", label="Razón teórica, 1/q")
    # Las cuatro series coinciden, así que basta un marcador por q.
    eje.loglog(valores_q, [fila[4] for fila in filas if fila[1] == valores_m[0]], "o",
               color="0.12", label="Coordenadas (m = 2, 3, 5 y 8)")
    eje.set_xticks(valores_q, labels=valores_q)
    guardar_figura("contraejemplo", figura, eje, "Instancias que resuelve el óptimo, q",
                   "Razón entre valor de coordenadas y óptimo")

    # Segunda mitad: ¿las metaheurísticas salen de la trampa? Que lo logren
    # no depende de q (el óptimo es un solo punto), sino de m: el espacio
    # tiene 2^m configuraciones y todas menos dos valen 0.
    evaluaciones, semillas, q = 2000, 20, 50
    valores_m = (2, 4, 6, 8, 10, 12, 14)
    filas = []
    for m in valores_m:
        problema = instancias.contraejemplo(q, m)
        exitos_recocido, exitos_genetico = 0, 0
        for semilla in range(semillas):
            _, recocido, _ = metaheuristicas.recocido_simulado(problema, semilla, evaluaciones)
            _, genetico, _ = metaheuristicas.genetico(problema, semilla, evaluaciones)
            exitos_recocido += recocido == q
            exitos_genetico += genetico == q
        filas.append((m, 2**m, evaluaciones, exitos_recocido / semillas, exitos_genetico / semillas))
    guardar_csv("contraejemplo_exito", ("m", "tam_espacio", "evaluaciones", "recocido_exito", "genetico_exito"), filas)
    resumen["contraejemplo_exito_valores_m"] = valores_m
    resumen["contraejemplo_exito_evaluaciones"] = evaluaciones
    resumen["contraejemplo_exito_recocido_por_m"] = [fila[3] for fila in filas]
    resumen["contraejemplo_exito_genetico_por_m"] = [fila[4] for fila in filas]

    figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    eje.plot(valores_m, [fila[3] for fila in filas], "o-", color="0.12", label="Recocido simulado")
    eje.plot(valores_m, [fila[4] for fila in filas], "s--", color="0.5", fillstyle="none", label="Genético")
    eje.set(xticks=valores_m, ylim=(-0.04, 1.06))
    guardar_figura("contraejemplo_exito", figura, eje, f"Categorías, m (q = {q}, {evaluaciones} evaluaciones)",
                   "Fracción de semillas que alcanza el óptimo")


def convergencia(resumen):
    evaluaciones = 3000
    muestras = (1, *range(25, evaluaciones + 1, 25))
    pruebas = (
        ("convergencia", instancias.aleatoria(k=(4,) * 8, n=150, rho=40, semilla=7, p_cubre=0.08)),
        ("convergencia_trampa", instancias.contraejemplo(q=50, m=10)),
    )
    metodos = (
        ("recocido_2", "Recocido, temperatura 2"),
        ("recocido_20", "Recocido, temperatura 20"),
        ("genetico", "Genético"),
        ("coordenadas_reinicios", "Coordenadas con reinicios"),
    )
    for nombre, problema in pruebas:
        filas = []
        _, optimo, nodos = exacto.backtracking(problema)
        resumen[f"{nombre}_optimo"] = optimo
        resumen[f"{nombre}_nodos_backtracking"] = nodos
        resumen[f"{nombre}_tam_espacio"] = problema.tam_espacio()
        evaluaciones_pasada = sum(problema.k)
        for semilla in range(30):
            _, _, recocido_2 = metaheuristicas.recocido_simulado(problema, semilla, evaluaciones, temp_inicial=2.0)
            _, _, recocido_20 = metaheuristicas.recocido_simulado(problema, semilla, evaluaciones, temp_inicial=20.0)
            _, _, genetico = metaheuristicas.genetico(problema, semilla, evaluaciones)

            rng = random.Random(semilla)
            coordenadas = []
            while len(coordenadas) < evaluaciones:
                inicial = metaheuristicas.config_al_azar(problema, rng)
                restantes = evaluaciones - len(coordenadas)
                max_pasadas = (restantes - 1) // evaluaciones_pasada
                config, valor, historial = heuristicas.busqueda_coordenadas(problema, inicial, max_pasadas)
                coordenadas.extend(historial)

                # Si la última pasada mejoró, aún toca seguir desde esa configuración.
                # Evaluamos solo el prefijo que cabe en el presupuesto, sin repetir su inicio.
                if len(historial) == 1 or historial[-1] > historial[-1 - evaluaciones_pasada]:
                    restantes = evaluaciones - len(coordenadas)
                    assert restantes < evaluaciones_pasada
                    actual = list(config)
                    for j, opciones in enumerate(problema.k):
                        if restantes == 0:
                            break
                        mejor_opcion = actual[j]
                        for opcion in range(min(restantes, opciones)):
                            actual[j] = opcion
                            nuevo = problema.resueltas(actual)
                            if nuevo > valor:
                                valor, mejor_opcion = nuevo, opcion
                            coordenadas.append(valor)
                            restantes -= 1
                        actual[j] = mejor_opcion

            # Cada reinicio baja el valor local, pero nunca borra el mejor de la corrida.
            historiales = (recocido_2, recocido_20, genetico, list(accumulate(coordenadas, max)))
            for (metodo, _), historial in zip(metodos, historiales):
                assert len(historial) == evaluaciones and historial[-1] <= optimo
                filas.extend((metodo, semilla, e, historial[e - 1]) for e in muestras)

        guardar_csv(nombre, ("metodo", "semilla", "evaluacion", "mejor_hasta_ahora"), filas)
        figura, eje = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
        eje.axhline(optimo, color="0.6", linewidth=1.5, label=f"Óptimo exacto ({optimo})")
        for indice, (metodo, etiqueta) in enumerate(metodos):
            series = np.array([fila[3] for fila in filas if fila[0] == metodo]).reshape(30, len(muestras))
            marcador, estilo = ESTILOS[indice]
            # Los marcadores se espacian por evaluación en el eje logarítmico.
            marcas = [0, 1, 2, 4, 8, 16, 32, 64, 120]
            eje.semilogx(muestras, series.mean(axis=0), linestyle=estilo, marker=marcador,
                         color="0.14", markevery=marcas, markersize=3.5, label=etiqueta)
            resumen[f"{nombre}_{metodo}_media_final"] = float(series[:, -1].mean())
            resumen[f"{nombre}_{metodo}_fraccion_optima_final"] = float((series[:, -1] == optimo).mean())
            resumen[f"{nombre}_{metodo}_media_100_evaluaciones"] = float(series[:, muestras.index(100)].mean())

        eje.set_xticks((1, 10, 100, 1000, 3000), labels=("1", "10", "100", "1 000", "3 000"))
        guardar_figura(nombre, figura, eje, "Evaluaciones de configuración (conteo)",
                       "Media del mejor valor hallado\n(instancias resueltas)")


def main():
    inicio = perf_counter()
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    resumen = {"repeticiones_por_medicion_de_tiempo": REPETICIONES}
    experimentos = (
        ("tiempo_vs_n", tiempo_vs_n),
        ("tiempo_vs_m", tiempo_vs_m),
        ("tiempo_vs_rho", tiempo_vs_rho),
        ("poda_vs_m", poda_vs_m),
        ("base_y_temperatura", base_y_temperatura),
        ("reduccion", comprobar_reduccion),
        ("voraz_vs_optimo", voraz_vs_optimo),
        ("coordenadas_vs_optimo", coordenadas_vs_optimo),
        ("contraejemplo", contraejemplo),
        ("convergencia", convergencia),
    )
    for nombre, experimento in experimentos:
        comienzo = perf_counter()
        experimento(resumen)
        print(f"{nombre} listo ({perf_counter() - comienzo:.2f} s)", flush=True)

    resumen["tiempo_total_segundos"] = perf_counter() - inicio
    with (EVIDENCIAS / "resumen.json").open("w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2, allow_nan=False)
        archivo.write("\n")


if __name__ == "__main__":
    main()
