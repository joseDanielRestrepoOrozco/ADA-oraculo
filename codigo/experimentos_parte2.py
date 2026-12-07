"""Genera los CSV y las figuras de los experimentos con el oráculo ruidoso."""

from copy import copy
import csv
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, StrMethodFormatter
import numpy as np

import instancias
import ruidoso


RAIZ = Path(__file__).resolve().parent.parent
EVIDENCIAS = RAIZ / "evidencias" / "sintetico" / "parte2"
FIGURAS = RAIZ / "figuras" / "parte2"
PROCESOS = min(6, os.cpu_count() or 1)

ALGORITMOS = (
    ruidoso.reparto_uniforme,
    ruidoso.sequential_halving,
    ruidoso.ucb1,
)
COTAS = {
    "reparto_uniforme": ruidoso.cota_uniforme,
    "sequential_halving": ruidoso.cota_sequential_halving,
}
NOMBRES = {
    "reparto_uniforme": "Uniforme",
    "sequential_halving": "Sequential Halving",
    "ucb1": "UCB1",
    "eliminacion_sucesiva": "Eliminación sucesiva",
}
ESTILOS = {
    "reparto_uniforme": {"color": "0.15", "marker": "o", "linestyle": "-"},
    "sequential_halving": {"color": "0.43", "marker": "s", "linestyle": "--"},
    "ucb1": {"color": "0.05", "marker": "^", "linestyle": "-."},
    "eliminacion_sucesiva": {"color": "0.26", "marker": "D", "linestyle": "none"},
}


def guardar_csv(nombre, columnas, filas):
    with (EVIDENCIAS / f"{nombre}.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas)


def guardar_figura(nombre, figura):
    for formato in ("pdf", "png"):
        figura.savefig(FIGURAS / f"{nombre}.{formato}", dpi=300)
    plt.close(figura)


def reiniciar(oraculo, semilla):
    oraculo.rng = np.random.default_rng(semilla)
    oraculo.consultas = 0
    oraculo.veces[:] = 0


def simular_lote(oraculo, algoritmo, parametro, presupuesto, semillas):
    # Cada lote trae la tabla ya calculada. Reiniciar el RNG hace que el resultado
    # de una repetición sea el mismo aunque cambie el orden de ejecución.
    brechas = oraculo.p.max() - oraculo.p
    mejores = oraculo.mejores()
    resultados = []
    for semilla in semillas:
        reiniciar(oraculo, semilla)
        elegida, consultas = algoritmo(oraculo, parametro)
        assert consultas == oraculo.consultas == oraculo.veces.sum()
        assert 0 <= consultas <= presupuesto
        if algoritmo is ruidoso.ucb1:
            assert consultas == presupuesto
        resultados.append((consultas, elegida in mejores, brechas[elegida],
                           oraculo.veces @ brechas))
    return resultados


def medir(grupo, oraculo, algoritmo, presupuesto, repeticiones, n0=None):
    parametro = n0 if n0 is not None else presupuesto
    tam_lote = math.ceil(repeticiones / (2 * PROCESOS))
    lotes = [
        (oraculo, algoritmo, parametro, presupuesto, range(inicio, min(inicio + tam_lote, repeticiones)))
        for inicio in range(0, repeticiones, tam_lote)
    ]
    resultados = np.concatenate(grupo.starmap(simular_lote, lotes))
    assert len(resultados) == repeticiones
    consultas, probabilidad, simple, acumulado = resultados.mean(axis=0)
    _, error_prob, error_simple, error_acumulado = resultados.std(axis=0, ddof=1) / math.sqrt(repeticiones)
    return {
        "algoritmo": algoritmo.__name__,
        "presupuesto": presupuesto,
        "consultas_usadas": float(consultas),
        "prob_identificar": float(probabilidad),
        "error_estandar_prob": float(error_prob),
        "arrepentimiento_medio": float(simple),
        "error_estandar_arrepentimiento": float(error_simple),
        "arrepentimiento_acumulado_medio": float(acumulado),
        "error_estandar_acumulado": float(error_acumulado),
    }


def graficar_serie(eje, filas, campo_x, campo_y, campo_error, algoritmo):
    estilo = ESTILOS[algoritmo]
    eje.errorbar(
        [fila[campo_x] for fila in filas],
        [fila[campo_y] for fila in filas],
        yerr=[fila[campo_error] for fila in filas],
        label=NOMBRES[algoritmo],
        capsize=2.5, markersize=4.5, markerfacecolor="white", **estilo,
    )


def ganadores_por_grupo(filas, grupo, campo, maximizar=False):
    # Se guardan todos los empates. El primer lugar usa la media observada.
    victorias = {}
    for valor_grupo in sorted({fila[grupo] for fila in filas}):
        parejas = [(fila["algoritmo"], fila[campo]) for fila in filas if fila[grupo] == valor_grupo]
        mejor = (max if maximizar else min)(valor for _, valor in parejas)
        victorias[str(valor_grupo)] = [nombre for nombre, valor in parejas if math.isclose(valor, mejor)]
    return victorias


def tabla_eliminacion():
    filas, totales = [], []
    casos = ((144, 1), (144, 2), (432, 1), (432, 2))
    figura, eje = plt.subplots(constrained_layout=True)
    ancho = 0.19
    for posicion, (tam_c, n0) in enumerate(casos):
        plan = ruidoso.plan_eliminacion(tam_c, n0, 150)
        rondas = len(plan)
        floor_log2 = tam_c.bit_length() - 1
        total = sum(consultas for _, _, _, consultas in plan)
        factible = n0 * 2 ** (rondas - 1) <= 150
        tope_usado = any(por_config < n0 * 2 ** ronda for ronda, _, por_config, _ in plan)
        cota = tam_c * n0 * floor_log2
        assert rondas == floor_log2 and total <= cota and tope_usado == (not factible)
        if (tam_c, n0) == (144, 1):
            assert (total, rondas) == (976, 7)
        for ronda, vivos, por_config, consultas in plan:
            filas.append(dict(tam_c=tam_c, n0=n0, ronda=ronda, sobrevivientes=vivos,
                              instancias_por_config=por_config, consultas=consultas))
        totales.append(dict(tam_c=tam_c, n0=n0, rondas=rondas, floor_log2=floor_log2,
                            total_consultas=total, cota=cota, exhaustivo=tam_c * 150,
                            factible=factible, tope_usado=tope_usado))
        eje.bar(np.arange(rondas) + (posicion - 1.5) * ancho,
                [ronda[3] for ronda in plan], ancho,
                color=("0.94", "0.80", "0.66", "0.52")[posicion],
                edgecolor="0.2", hatch=("", "//", "..", "xx")[posicion],
                label=fr"$|C|={tam_c}$, $n_0={n0}$")
    guardar_csv("tabla_eliminacion", tuple(filas[0]), filas)
    guardar_csv("tabla_eliminacion_resumen", tuple(totales[0]), totales)
    eje.set(xlabel="Ronda (desde 0)", ylabel="Consultas por ronda",
            xticks=range(max(fila["rondas"] for fila in totales)), ylim=(0, 1170))
    eje.legend(ncols=2, loc="upper left")
    guardar_figura("tabla_eliminacion", figura)
    return {"tabla_eliminacion": totales}


def comparar(grupo, oraculo, nombre, presupuestos, repeticiones, valores_n0):
    filas = []
    for presupuesto in presupuestos:
        for algoritmo in ALGORITMOS:
            fila = medir(grupo, oraculo, algoritmo, presupuesto, repeticiones)
            cota = COTAS.get(algoritmo.__name__)
            fila["cota_teorica"] = cota(oraculo.p, presupuesto) if cota else None
            filas.append(fila)
    for n0 in valores_n0:
        presupuesto = sum(ronda[3] for ronda in ruidoso.plan_eliminacion(len(oraculo.p), n0, oraculo.n))
        fila = medir(grupo, oraculo, ruidoso.eliminacion_sucesiva, presupuesto, repeticiones, n0)
        assert fila["consultas_usadas"] == presupuesto
        filas.append(fila)
    guardar_csv(nombre, (
        "algoritmo", "presupuesto", "consultas_usadas", "prob_identificar", "error_estandar_prob",
        "arrepentimiento_medio", "error_estandar_arrepentimiento", "cota_teorica",
    ), filas)

    umbral = len(oraculo.p) * math.ceil(math.log2(len(oraculo.p)))
    for sufijo, campo, error, etiqueta in (
        ("prob_identificar", "prob_identificar", "error_estandar_prob", "Frecuencia de identificación"),
        ("arrepentimiento", "arrepentimiento_medio", "error_estandar_arrepentimiento",
         "Arrepentimiento simple medio (probabilidad)"),
    ):
        figura, eje = plt.subplots(constrained_layout=True)
        eje.axvline(umbral, color="0.52", linestyle=":", label="Umbral de la primera ronda de SH")
        for algoritmo in NOMBRES:
            serie = [fila for fila in filas if fila["algoritmo"] == algoritmo]
            graficar_serie(eje, serie, "presupuesto", campo, error, algoritmo)
        eje.set(xscale="log", xlabel="Presupuesto de consultas", ylabel=etiqueta)
        eje.set_xticks(presupuestos)
        eje.tick_params(axis="x", labelsize=9, labelrotation=40)
        eje.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        eje.xaxis.set_minor_locator(NullLocator())
        eje.set_ylim(bottom=min(0, eje.get_ylim()[0]))
        eje.legend()
        guardar_figura(f"{nombre}_{sufijo}", figura)
    return filas


def resumen_comparacion(nombre, oraculo, filas, repeticiones):
    por_probabilidad = ganadores_por_grupo(filas, "presupuesto", "prob_identificar", maximizar=True)
    por_arrepentimiento = ganadores_por_grupo(filas, "presupuesto", "arrepentimiento_medio")
    cruces_prob = [int(b) for anterior, b in zip(por_probabilidad, list(por_probabilidad)[1:])
                   if por_probabilidad[anterior] != por_probabilidad[b]]
    cruces_arrepentimiento = [
        int(b) for anterior, b in zip(por_arrepentimiento, list(por_arrepentimiento)[1:])
        if por_arrepentimiento[anterior] != por_arrepentimiento[b]
    ]
    return {
        f"{nombre}_repeticiones": repeticiones,
        f"{nombre}_p_mejor": float(oraculo.p.max()),
        f"{nombre}_numero_de_optimos": len(oraculo.mejores()),
        f"{nombre}_brecha_minima": float(oraculo.p.max() - np.sort(oraculo.p)[-2]),
        f"{nombre}_umbral_consultas_primera_ronda_sh": len(oraculo.p) * math.ceil(math.log2(len(oraculo.p))),
        f"{nombre}_ganadores_identificacion_por_presupuesto": por_probabilidad,
        f"{nombre}_ganadores_arrepentimiento_por_presupuesto": por_arrepentimiento,
        f"{nombre}_cambios_ganador_identificacion": cruces_prob,
        f"{nombre}_cambios_ganador_arrepentimiento": cruces_arrepentimiento,
    }


def graficar_cotas(nombre, filas):
    hay_ceros = any(fila["error_observado"] == 0 for fila in filas)
    if hay_ceros:
        # Los ceros observados van en una franja separada porque el cero
        # no existe en la escala logarítmica. El CSV conserva la cota completa.
        figura, (eje, eje_ceros) = plt.subplots(
            2, 1, sharex=True, height_ratios=(10, 1), constrained_layout=True,
        )
        eje_ceros.set(xlabel="Presupuesto de consultas", yticks=[], ylabel="0 errores", ylim=(0, 1))
    else:
        figura, eje = plt.subplots(constrained_layout=True)
        eje.set_xlabel("Presupuesto de consultas")
    eje.set(xscale="log", yscale="log", ylabel="Probabilidad de error")

    series = [[fila for fila in filas if fila["algoritmo"] == algoritmo] for algoritmo in COTAS]
    hay_observaciones = series[0][0]["error_observado"] is not None
    cotas_iguales = all(u["cota_teorica"] == sh["cota_teorica"] for u, sh in zip(*series))
    for indice, (algoritmo, serie) in enumerate(zip(COTAS, series)):
        x = np.array([fila["presupuesto"] for fila in serie])
        estilo = ESTILOS[algoritmo]
        color = estilo["color"]
        if hay_observaciones:
            errores = np.array([fila["error_observado"] for fila in serie])
            ee = np.array([fila["error_estandar_prob"] for fila in serie])
            positivos = errores > 0
            eje.errorbar(x[positivos], errores[positivos], yerr=ee[positivos], capsize=2.5,
                         markersize=4.5, markerfacecolor="white",
                         label=f"{NOMBRES[algoritmo]} (observado)", **estilo)
            if hay_ceros:
                eje_ceros.scatter(x[~positivos], np.full(np.count_nonzero(~positivos), 0.7 - 0.4 * indice),
                                  marker=estilo["marker"], facecolors="white", edgecolors=color, s=24)
        if not cotas_iguales or indice == 0:
            etiqueta = "Ambas cotas" if cotas_iguales else f"{NOMBRES[algoritmo]} (cota)"
            eje.plot(x, [fila["cota_teorica"] for fila in serie],
                     color=color, linestyle=(":" if indice == 0 else (0, (7, 3))), label=etiqueta)

    if hay_ceros:
        eje.set_ylim(bottom=1e-4)
        eje.text(0.02, 0.05, r"La cota uniforme continúa por debajo de $10^{-4}$.",
                 ha="left", transform=eje.transAxes, fontsize=8)
    eje.set_ylim(top=1.6)
    eje.legend(fontsize=8, loc="center left" if hay_ceros else "lower left")
    guardar_figura(nombre, figura)


def comparacion_base(grupo, oraculo):
    filas = comparar(grupo, oraculo, "comparacion_base",
                     (144, 288, 576, 976, 1952, 4032, 8064, 16128, 21600), 200, (1, 2))
    cotas = [dict(fila, error_observado=1 - fila["prob_identificar"])
             for fila in filas if fila["algoritmo"] in COTAS]
    graficar_cotas("comparacion_base_cotas", cotas)
    return resumen_comparacion("comparacion_base", oraculo, filas, 200)


def comparacion_temperatura(grupo, oraculo):
    filas = comparar(grupo, oraculo, "comparacion_temperatura",
                     (432, 864, 1728, 3344, 6912, 13824, 27648, 64800), 100, (1,))
    return resumen_comparacion("comparacion_temperatura", oraculo, filas, 100)


def primer_presupuesto(cumple, inferior, superior):
    # Entre estos extremos el criterio pasa una sola vez de falso a verdadero.
    assert cumple(superior)
    while inferior < superior:
        medio = (inferior + superior) // 2
        if cumple(medio):
            superior = medio
        else:
            inferior = medio + 1
    return inferior


def cotas_utiles(grupo, base):
    presupuestos = np.unique(np.rint(np.geomspace(1_000, 10_000_000, 401)).astype(int)).tolist()
    filas_base = [
        dict(instancia="base_0", algoritmo=algoritmo, presupuesto=b,
             error_observado=None, cota_teorica=cota(base.p, b))
        for algoritmo, cota in COTAS.items() for b in presupuestos
    ]
    resumen = {"cotas_base_h2": ruidoso.h2(base.p)}
    for algoritmo, cota in COTAS.items():
        for sufijo, limite in (("1", 1), ("0_5", 0.5), ("0_05", 0.05)):
            resumen[f"cota_base_{algoritmo}_primer_b_menor_que_{sufijo}"] = primer_presupuesto(
                lambda b: cota(base.p, b) < limite, 0, presupuestos[-1],
            )
            resumen[f"cota_base_{algoritmo}_primer_b_de_malla_menor_que_{sufijo}"] = next(
                fila["presupuesto"] for fila in filas_base
                if fila["algoritmo"] == algoritmo and fila["cota_teorica"] < limite
            )
    menor = lambda b: ruidoso.cota_sequential_halving(base.p, b) < ruidoso.cota_uniforme(base.p, b)
    # Uniforme baja a saltos cada |C| consultas. Cada salto puede invertir la
    # comparación. Entre saltos solo baja la cota de Sequential Halving.
    tam_c = len(base.p)
    ultimo_salto = max(b for b in range(0, presupuestos[-1] + 1, tam_c) if not menor(b))
    resumen["cotas_base_primer_b_desde_el_que_sh_es_menor_hasta_1e7"] = primer_presupuesto(
        menor, ultimo_salto, ultimo_salto + tam_c,
    )
    resumen["cotas_base_primer_b_de_malla_desde_el_que_sh_es_menor"] = next(
        b for b in presupuestos if b >= resumen["cotas_base_primer_b_desde_el_que_sh_es_menor_hasta_1e7"]
    )

    mayor_brecha = -1.0
    for semilla in range(500):
        problema = instancias.aleatoria((3, 3, 2), 60, 12, semilla, p_cubre=0.3)
        candidato = ruidoso.OraculoRuidoso(problema, 0.05, 0.05, 0)
        probabilidades = np.sort(candidato.p)
        brecha = float(probabilidades[-1] - probabilidades[-2])
        if brecha > mayor_brecha:
            mayor_brecha, semilla_facil, facil = brecha, semilla, candidato
    assert mayor_brecha >= 0.15 and len(facil.mejores()) == 1
    nombre_facil = f"facil_{semilla_facil}"
    presupuestos_facil = (18, 36, 72, 90, 180, 360, 720, 1440, 2880, 5760, 11520)
    filas_facil = []
    for algoritmo in ALGORITMOS[:2]:
        cota = COTAS[algoritmo.__name__]
        for sufijo, limite in (("1", 1), ("0_5", 0.5), ("0_05", 0.05)):
            resumen[f"cota_facil_{algoritmo.__name__}_primer_b_menor_que_{sufijo}"] = primer_presupuesto(
                lambda b: cota(facil.p, b) < limite, 0, presupuestos_facil[-1],
            )
        for presupuesto in presupuestos_facil:
            fila = medir(grupo, facil, algoritmo, presupuesto, 200)
            fila.update(instancia=nombre_facil,
                        error_observado=(200 - round(200 * fila["prob_identificar"])) / 200,
                        cota_teorica=cota(facil.p, presupuesto))
            filas_facil.append(fila)
    guardar_csv("cotas_utiles", ("instancia", "algoritmo", "presupuesto",
                                "error_observado", "cota_teorica"), filas_base + filas_facil)
    graficar_cotas("cotas_utiles_base", filas_base)
    graficar_cotas("cotas_utiles_facil", filas_facil)
    resumen.update(cotas_facil_semilla=semilla_facil, cotas_facil_brecha_minima=mayor_brecha,
                   cotas_facil_p_mejor=float(facil.p.max()), cotas_facil_h2=ruidoso.h2(facil.p),
                   cotas_facil_primer_b_sin_errores_observados={
                       algoritmo: next(fila["presupuesto"] for fila in filas_facil
                                       if fila["algoritmo"] == algoritmo and fila["error_observado"] == 0)
                       for algoritmo in COTAS
                   },
                   cotas_facil_primer_b_medido_con_cota_menor_que_0_05={
                       algoritmo: next(fila["presupuesto"] for fila in filas_facil
                                       if fila["algoritmo"] == algoritmo and fila["cota_teorica"] < 0.05)
                       for algoritmo in COTAS
                   })
    return resumen


def escenarios(grupo, base):
    presupuesto = 4032
    filas = []
    for semilla in range(30):
        oraculo = base if semilla == 0 else ruidoso.OraculoRuidoso(instancias.base(semilla), 0.05, 0.05, 0)
        h2 = ruidoso.h2(oraculo.p)
        brecha = float(oraculo.p.max() - np.sort(oraculo.p)[-2])
        for algoritmo in ALGORITMOS:
            fila = medir(grupo, oraculo, algoritmo, presupuesto, 50)
            filas.append(dict(fila, semilla_instancia=semilla, h2=h2, brecha_minima=brecha))
    guardar_csv("escenarios", ("semilla_instancia", "h2", "brecha_minima", "algoritmo",
                               "prob_identificar", "arrepentimiento_medio"), filas)

    # Las instancias empatadas tienen H2 infinito y merecen aparecer en la
    # comparación. El segundo eje las muestra fuera de la escala logarítmica.
    figura, (eje, eje_empates) = plt.subplots(1, 2, sharey=True, width_ratios=(4, 1), constrained_layout=True)
    for indice, algoritmo in enumerate(ALGORITMOS):
        nombre = algoritmo.__name__
        serie = [fila for fila in filas if fila["algoritmo"] == nombre]
        estilo = dict(ESTILOS[nombre], linestyle="none")
        finitas = [f for f in serie if math.isfinite(f["h2"])]
        empatadas = [f for f in serie if math.isinf(f["h2"])]
        for destino, subserie, x in (
            (eje, finitas, [f["h2"] for f in finitas]),
            (eje_empates, empatadas, [indice] * len(empatadas)),
        ):
            destino.errorbar(x, [f["prob_identificar"] for f in subserie],
                             yerr=[f["error_estandar_prob"] for f in subserie],
                             label=NOMBRES[nombre], capsize=2, markersize=4.5,
                             markerfacecolor="white", alpha=0.8, **estilo)
    eje.set(xscale="log", xlabel=r"Dificultad $H_2$", ylabel="Frecuencia de identificación", ylim=(0, 1.04))
    eje_empates.set(xlim=(-0.5, 2.5), xticks=[], xlabel="H₂ = ∞\n(empates)")
    figura.legend(*eje.get_legend_handles_labels(), loc="outside upper center", ncols=3, fontsize=9)
    guardar_figura("escenarios", figura)

    filas_ruido = []
    precision = base.resuelve.mean(axis=1)
    for ruido in (0.0, 0.05, 0.1, 0.2, 0.3):
        # Solo cambia la ecuación del ruido. La matriz de aciertos exactos
        # es la misma y se puede compartir con el oráculo de la comparación.
        oraculo = copy(base)
        oraculo.epsilon = oraculo.delta = ruido
        oraculo.p = (1 - ruido) * precision + ruido * (1 - precision)
        oraculo.veces = np.zeros_like(base.veces)
        for algoritmo in ALGORITMOS:
            filas_ruido.append(dict(medir(grupo, oraculo, algoritmo, presupuesto, 200),
                                    epsilon=ruido, delta=ruido))
    guardar_csv("ruido", ("epsilon", "delta", "algoritmo", "prob_identificar", "arrepentimiento_medio"), filas_ruido)

    figura, eje = plt.subplots(constrained_layout=True)
    for algoritmo in ALGORITMOS:
        nombre = algoritmo.__name__
        serie = [fila for fila in filas_ruido if fila["algoritmo"] == nombre]
        graficar_serie(eje, serie, "epsilon", "arrepentimiento_medio",
                       "error_estandar_arrepentimiento", nombre)
    eje.set(xlabel="Nivel de ruido ε = δ (probabilidad)",
            ylabel="Arrepentimiento simple medio (probabilidad)",
            xticks=sorted({fila["epsilon"] for fila in filas_ruido}))
    eje.legend()
    guardar_figura("ruido", figura)

    sin_empate = {fila["semilla_instancia"]: fila["h2"] for fila in filas if math.isfinite(fila["h2"])}
    resumen = {
        "escenarios_presupuesto": presupuesto,
        "escenarios_numero_instancias_con_empate": 30 - len(sin_empate),
        "escenarios_h2_minimo_finito": min(sin_empate.values()),
        "escenarios_h2_maximo_finito": max(sin_empate.values()),
        "escenarios_frecuencia_media_por_algoritmo": {
            algoritmo.__name__: float(np.mean([fila["prob_identificar"] for fila in filas
                                              if fila["algoritmo"] == algoritmo.__name__]))
            for algoritmo in ALGORITMOS
        },
        "escenarios_ganadores_identificacion_por_semilla": ganadores_por_grupo(
            filas, "semilla_instancia", "prob_identificar", maximizar=True,
        ),
        "ruido_ganadores_identificacion_por_nivel": ganadores_por_grupo(
            filas_ruido, "epsilon", "prob_identificar", maximizar=True,
        ),
        "ruido_ganadores_arrepentimiento_por_nivel": ganadores_por_grupo(
            filas_ruido, "epsilon", "arrepentimiento_medio",
        ),
    }
    return resumen


def ucb1_costo(base, temperatura):
    filas = []
    for presupuesto in (2000, 4000, 8000, 16000):
        for oraculo in (base, temperatura):
            tiempos = []
            tam_c = len(oraculo.p)
            # El cronómetro mide la ejecución real de UCB1 con el oráculo
            # construido. Los procesos de simulación están ociosos aquí.
            for semilla in range(3):
                reiniciar(oraculo, semilla)
                inicio = perf_counter()
                _, consultas = ruidoso.ucb1(oraculo, presupuesto)
                tiempos.append(perf_counter() - inicio)
                assert consultas == oraculo.consultas == oraculo.veces.sum() == presupuesto
            filas.append(dict(tam_c=tam_c, presupuesto=presupuesto, producto=presupuesto * tam_c,
                              segundos=median(tiempos), error=float(np.std(tiempos, ddof=1) / math.sqrt(3)),
                              tiempos=tiempos))
    guardar_csv("ucb1_costo", ("tam_c", "presupuesto", "producto", "segundos"), filas)

    productos = np.array([fila["producto"] for fila in filas])
    tiempos = np.array([fila["segundos"] for fila in filas])
    pendiente, intercepto = np.polyfit(productos, tiempos, 1)
    prediccion = pendiente * productos + intercepto
    r2 = 1 - np.sum((tiempos - prediccion) ** 2) / np.sum((tiempos - tiempos.mean()) ** 2)

    figura, eje = plt.subplots(constrained_layout=True)
    for tam_c, simbolo, color in ((144, "o", "0.12"), (432, "s", "0.45")):
        serie = [fila for fila in filas if fila["tam_c"] == tam_c]
        eje.errorbar([fila["producto"] for fila in serie], [fila["segundos"] for fila in serie],
                     yerr=[fila["error"] for fila in serie], color=color, marker=simbolo,
                     markerfacecolor="white", linestyle="none", capsize=2.5, label=fr"$|C|={tam_c}$")
    orden = productos.argsort()
    eje.plot(productos[orden], prediccion[orden], "--", color="0.28", label="Ajuste por mínimos cuadrados")
    eje.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
    eje.set(xlabel="B × |C| (consultas × configuraciones)", ylabel="Tiempo mediano (s)", ylim=(0, None))
    eje.legend()
    guardar_figura("ucb1_costo", figura)

    # Segundo intento. Con 144 y 432 configuraciones el factor |C| casi no se
    # nota: numpy recalcula los índices tan rápido que manda el costo fijo de
    # cada paso. Para verlo se usan espacios más grandes, siempre con 5 000
    # pasos adaptativos (B = |C| + 5 000), y se ajusta tiempo = a + b |C|.
    filas_tam = []
    for k in (instancias.K_BASE, (4,) * 5, (4,) * 6, (4,) * 7, (4,) * 8):
        oraculo = ruidoso.OraculoRuidoso(instancias.aleatoria(k, 150, 24, 0), 0.05, 0.05, 0)
        tam_c = len(oraculo.p)
        tiempos_tam = []
        for semilla in range(3):
            reiniciar(oraculo, semilla)
            inicio = perf_counter()
            ruidoso.ucb1(oraculo, tam_c + 5000)
            tiempos_tam.append(perf_counter() - inicio)
        filas_tam.append(dict(tam_c=tam_c, pasos_adaptativos=5000, presupuesto=tam_c + 5000,
                              segundos=median(tiempos_tam)))
    guardar_csv("ucb1_costo_tam", ("tam_c", "pasos_adaptativos", "presupuesto", "segundos"), filas_tam)
    tamanos = np.array([fila["tam_c"] for fila in filas_tam])
    segundos_tam = np.array([fila["segundos"] for fila in filas_tam])
    por_config, fijo = np.polyfit(tamanos, segundos_tam, 1)

    figura, eje = plt.subplots(constrained_layout=True)
    eje.loglog(tamanos, segundos_tam, "o", color="0.12", label="UCB1, 5 000 pasos adaptativos")
    malla = np.geomspace(tamanos[0], tamanos[-1], 100)
    eje.loglog(malla, fijo + por_config * malla, "--", color="0.45", label="Ajuste a + b |C|")
    eje.set(xlabel="Configuraciones, |C|", ylabel="Tiempo mediano (s)")
    eje.legend()
    guardar_figura("ucb1_costo_tam", figura)

    reiniciar(base, 0)
    elegida, consultas = ruidoso.ucb1(base, 16128)
    assert consultas == base.consultas == base.veces.sum() == 16128
    reparto = [dict(config=int(c), p=float(base.p[c]), veces=int(base.veces[c]))
               for c in np.argsort(base.p, kind="stable")]
    guardar_csv("ucb1_reparto", ("config", "p", "veces"), reparto)
    figura, eje = plt.subplots(constrained_layout=True)
    eje.scatter([fila["p"] for fila in reparto], [fila["veces"] for fila in reparto], s=22,
                color="0.4", facecolors="none", label="Configuraciones")
    eje.scatter(base.p[elegida], base.veces[elegida], s=48, color="0.1", marker="D",
                label="Configuración elegida")
    eje.set(xlabel="Probabilidad real de éxito", ylabel="Consultas por configuración")
    eje.legend()
    guardar_figura("ucb1_reparto", figura)
    return {
        "ucb1_costo_pendiente_segundos_por_consulta_configuracion": float(pendiente),
        "ucb1_costo_intercepto_segundos": float(intercepto),
        "ucb1_costo_r_cuadrado": float(r2),
        "ucb1_costo_tam_segundos_fijos": float(fijo),
        "ucb1_costo_tam_segundos_por_configuracion": float(por_config),
        "ucb1_costo_tam_segundos_por_tam_c": {str(f["tam_c"]): f["segundos"] for f in filas_tam},
        "ucb1_costo_tiempos_segundos_por_tam_c_y_presupuesto": {
            f"{fila['tam_c']}_{fila['presupuesto']}": fila["tiempos"] for fila in filas
        },
        "ucb1_reparto_presupuesto": consultas,
        "ucb1_reparto_p_elegida": float(base.p[elegida]),
        "ucb1_reparto_consultas_elegida": int(base.veces[elegida]),
        "ucb1_reparto_consultas_al_optimo": int(base.veces[list(base.mejores())].sum()),
        "ucb1_reparto_consultas_mediana": float(np.median(base.veces)),
    }


def acumulado_vs_simple(grupo, base):
    filas = [
        medir(grupo, base, algoritmo, presupuesto, 100)
        for presupuesto in (976, 4032, 16128) for algoritmo in ALGORITMOS
    ]
    for fila in filas:
        fila["arrepentimiento_simple_medio"] = fila["arrepentimiento_medio"]
    guardar_csv("acumulado_vs_simple", ("algoritmo", "presupuesto", "arrepentimiento_acumulado_medio",
                                        "arrepentimiento_simple_medio", "prob_identificar"), filas)
    figura, ejes = plt.subplots(1, 2, figsize=(8.8, 3.65), constrained_layout=True)
    for eje, campo, error, etiqueta in zip(
        ejes,
        ("arrepentimiento_acumulado_medio", "arrepentimiento_simple_medio"),
        ("error_estandar_acumulado", "error_estandar_arrepentimiento"),
        ("Arrepentimiento acumulado medio\n(éxitos esperados perdidos)",
         "Arrepentimiento simple medio\n(probabilidad)"),
    ):
        for algoritmo in ALGORITMOS:
            nombre = algoritmo.__name__
            graficar_serie(eje, [fila for fila in filas if fila["algoritmo"] == nombre],
                           "presupuesto", campo, error, nombre)
        eje.set(xscale="log", xlabel="Presupuesto de consultas", ylabel=etiqueta)
        eje.set_xticks((976, 4032, 16128))
        eje.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        eje.xaxis.set_minor_locator(NullLocator())
    figura.legend(*ejes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, fontsize=9)
    guardar_figura("acumulado_vs_simple", figura)
    return {
        "acumulado_vs_simple_ganadores_acumulado_por_presupuesto": ganadores_por_grupo(
            filas, "presupuesto", "arrepentimiento_acumulado_medio",
        ),
        "acumulado_vs_simple_ganadores_simple_por_presupuesto": ganadores_por_grupo(
            filas, "presupuesto", "arrepentimiento_simple_medio",
        ),
        "acumulado_vs_simple_ganadores_identificacion_por_presupuesto": ganadores_por_grupo(
            filas, "presupuesto", "prob_identificar", maximizar=True,
        ),
    }


def main():
    inicio = perf_counter()
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.figsize": (7.0, 4.15),
        "font.size": 11,
        "axes.grid": True,
        "grid.color": "0.88",
        "grid.linewidth": 0.65,
        "legend.framealpha": 0.95,
        "pdf.fonttype": 42,
    })

    problema = instancias.base(0)
    base = ruidoso.OraculoRuidoso(problema, 0.05, 0.05, 0)
    temperatura = ruidoso.OraculoRuidoso(instancias.con_temperatura(problema, 0), 0.05, 0.05, 0)
    resumen = {"procesos_simulacion": PROCESOS}
    with Pool(PROCESOS) as grupo:
        experimentos = (
            (tabla_eliminacion, ()),
            (comparacion_base, (grupo, base)),
            (comparacion_temperatura, (grupo, temperatura)),
            (cotas_utiles, (grupo, base)),
            (escenarios, (grupo, base)),
            (ucb1_costo, (base, temperatura)),
            (acumulado_vs_simple, (grupo, base)),
        )
        for experimento, argumentos in experimentos:
            inicio_experimento = perf_counter()
            resumen.update(experimento(*argumentos))
            duracion = perf_counter() - inicio_experimento
            resumen[f"{experimento.__name__}_segundos"] = duracion
            print(f"{experimento.__name__} · {duracion:.1f} s", flush=True)

    resumen["tiempo_total_segundos"] = perf_counter() - inicio
    with (EVIDENCIAS / "resumen.json").open("w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False, allow_nan=False)
        archivo.write("\n")


if __name__ == "__main__":
    main()
