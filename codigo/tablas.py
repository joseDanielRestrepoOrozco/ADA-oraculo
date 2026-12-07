"""Pasa los números de los experimentos a LaTeX.

Los documentos no llevan resultados escritos a mano: cada cifra se cita como
\\dato{nombre} y este script escribe `docs/tablas/numeros.tex` con el valor
que hay en los archivos de `evidencias/`. Si se repite un experimento, basta
correr este script y volver a compilar para que el texto quede al día.

Uso: python codigo/tablas.py
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, median

RAIZ = Path(__file__).resolve().parent.parent
SINTETICO = RAIZ / "evidencias/sintetico"
REAL = RAIZ / "evidencias/real"
RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]

datos = {}


def leer_json(ruta):
    return json.loads(Path(ruta).read_text())


def leer_csv(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def num(x, decimales=0):
    """Número con coma decimal y espacio fino en los miles, como se escribe en español."""
    texto = f"{x:,.{decimales}f}"
    return texto.replace(",", "\\,").replace(".", "{,}")


def pct(x, decimales=0):
    return num(100 * x, decimales) + "\\,\\%"


def parte1():
    r = leer_json(SINTETICO / "parte1/resumen.json")

    # Tiempo contra n, m y rho.
    datos["pendiente-n"] = num(r["tiempo_vs_n_pendiente_log_log"], 2)
    datos["tiempo-n-min-ms"] = num(1000 * r["tiempo_vs_n_segundos_n_minimo"], 1)
    datos["tiempo-n-max-ms"] = num(1000 * r["tiempo_vs_n_segundos_n_maximo"], 0)
    # La pendiente de log(tiempo) contra m debe ser ln K: cada categoría multiplica el tiempo por K.
    datos["factor-m-k2"] = num(math.exp(r["tiempo_vs_m_pendiente_log_tiempo_vs_m_k_2"]), 2)
    datos["factor-m-k3"] = num(math.exp(r["tiempo_vs_m_pendiente_log_tiempo_vs_m_k_3"]), 2)
    datos["tiempo-m15-k2"] = num(r["tiempo_vs_m_segundos_en_m_maximo_k_2"], 2)
    datos["tiempo-m10-k3"] = num(r["tiempo_vs_m_segundos_en_m_maximo_k_3"], 2)
    datos["pendiente-rho-baja"] = num(r["tiempo_vs_rho_pendiente_log_log_rho_64_a_1024"], 2)
    datos["pendiente-rho-alta"] = num(r["tiempo_vs_rho_pendiente_log_log_rho_4096_a_65536"], 2)

    # Poda: fracción del árbol que se visita y cuánto crecen los nodos por categoría.
    poda = leer_csv(SINTETICO / "parte1/poda_vs_m.csv")
    for m in (5, 10):
        datos[f"poda-m{m}"] = pct(r[f"poda_fraccion_media_nodos_m_{m}"], 1)
        datos[f"poda-m{m}-ordenando"] = pct(r[f"poda_fraccion_media_nodos_ordenando_m_{m}"], 1)
    datos["poda-optimo-max"] = pct(r["poda_fraccion_maxima_optimo"], 0)
    nodos = {m: mean(int(f["nodos"]) for f in poda if int(f["m"]) == m) for m in (5, 10)}
    datos["poda-nodos-m5"] = num(nodos[5], 0)
    datos["poda-nodos-m10"] = num(nodos[10], 0)
    datos["poda-factor-por-categoria"] = num((nodos[10] / nodos[5]) ** (1 / 5), 2)
    datos["poda-casos"] = str(len(poda))
    datos["poda-ordenar-peor"] = str(sum(int(f["nodos_ordenando"]) > int(f["nodos"]) for f in poda))
    datos["poda-ordenar-mejor"] = str(sum(int(f["nodos_ordenando"]) < int(f["nodos"]) for f in poda))

    # Instancia base y variante con temperatura.
    for variante in ("base", "temperatura"):
        datos[f"{variante}-nodos"] = num(r[f"{variante}_mediana_nodos"], 1)
        datos[f"{variante}-nodos-ordenando"] = num(r[f"{variante}_mediana_nodos_ordenando"], 1)
        datos[f"{variante}-optimo"] = num(r[f"{variante}_media_optimo"], 1)
        datos[f"{variante}-ms-backtracking"] = num(1000 * r[f"{variante}_mediana_segundos_backtracking"], 1)
        datos[f"{variante}-ms-fuerza-bruta"] = num(1000 * r[f"{variante}_mediana_segundos_fuerza_bruta"], 1)
    datos["temperatura-factor-nodos"] = num(r["temperatura_mediana_nodos"] / r["base_mediana_nodos"], 2)

    # Reducción desde 3-SAT.
    datos["sat-formulas"] = str(r["reduccion_formulas"])
    datos["sat-satisfacibles"] = str(r["reduccion_formulas_satisfacibles"])
    datos["sat-coinciden"] = str(r["reduccion_formulas_coincidentes"])
    datos["sat-pendiente"] = num(r["reduccion_tiempo_pendiente_log_log"], 2)
    datos["sat-ms-1600"] = num(1000 * r["reduccion_tiempo_segundos_1600_variables"], 1)
    sat = leer_csv(SINTETICO / "parte1/reduccion.csv")
    for nombre, valor in (("si", "True"), ("no", "False")):
        fraccion = mean(int(f["nodos"]) / int(f["nodos_maximos"]) for f in sat if f["satisfacible"] == valor)
        datos[f"sat-arbol-{nombre}"] = pct(fraccion, 0)

    # Heurísticas contra el óptimo.
    datos["voraz-min"] = num(r["voraz_una_regla_razon_minima"], 2)
    datos["voraz-media"] = num(r["voraz_una_regla_razon_media"], 3)
    datos["voraz-pequenas"] = num(r["voraz_instancias_pequenas_examinadas"])
    for clave, nombre in (("voraz", "voraz"), ("coord_desde_cero", "coord"), ("coord_desde_voraz", "coordvoraz")):
        datos[f"multi-{nombre}-min"] = num(r[f"multirregla_{clave}_razon_minima"], 2)
        datos[f"multi-{nombre}-media"] = num(r[f"multirregla_{clave}_razon_media"], 3)
        datos[f"multi-{nombre}-optima"] = pct(r[f"multirregla_{clave}_fraccion_optima"], 0)
    datos["multi-coord-evals"] = num(r["multirregla_media_evaluaciones_coord_desde_cero"], 1)
    # La pasada voraz prueba una vez cada opción: 4+3+3+2+2 = 14 evaluaciones.
    datos["multi-coordvoraz-evals-total"] = num(14 + r["multirregla_media_evaluaciones_coord_desde_voraz"], 1)
    datos["multi-coordvoraz-evals"] = num(r["multirregla_media_evaluaciones_coord_desde_voraz"], 1)

    # La trampa: cuántas semillas de 20 llegan al óptimo según m.
    for m, recocido, genetico in zip(r["contraejemplo_exito_valores_m"],
                                     r["contraejemplo_exito_recocido_por_m"],
                                     r["contraejemplo_exito_genetico_por_m"]):
        datos[f"trampa-recocido-m{m}"] = f"{round(20 * recocido)}/20"
        datos[f"trampa-genetico-m{m}"] = f"{round(20 * genetico)}/20"

    # Convergencia: cuántas semillas de 30 terminan en el óptimo.
    for prueba, corto in (("convergencia", "conv"), ("convergencia_trampa", "convtrampa")):
        datos[f"{corto}-optimo"] = str(r[f"{prueba}_optimo"])
        datos[f"{corto}-nodos-exacto"] = num(r[f"{prueba}_nodos_backtracking"])
        for metodo, nombre in (("recocido_2", "recocido2"), ("recocido_20", "recocido20"),
                               ("genetico", "genetico"), ("coordenadas_reinicios", "reinicios")):
            datos[f"{corto}-{nombre}"] = f"{round(30 * r[f'{prueba}_{metodo}_fraccion_optima_final'])}/30"
            datos[f"{corto}-{nombre}-a100"] = num(r[f"{prueba}_{metodo}_media_100_evaluaciones"], 1)


def tabla_comparacion(nombre):
    """Tabla del informe: identificación y arrepentimiento por presupuesto."""
    filas = leer_csv(SINTETICO / f"parte2/{nombre}.csv")
    lineas = ["\\begin{tabular}{rrrrrrr}", "\\toprule",
              " & \\multicolumn{3}{c}{Identifica la mejor} & \\multicolumn{3}{c}{Arrepentimiento simple}\\\\",
              "$B$ & Uniforme & Seq.\\ Halving & UCB1 & Uniforme & Seq.\\ Halving & UCB1\\\\", "\\midrule"]
    presupuestos = sorted({int(f["presupuesto"]) for f in filas})
    for b in presupuestos:
        celdas = {f["algoritmo"]: f for f in filas if int(f["presupuesto"]) == b}
        orden = [celdas[a] for a in ("reparto_uniforme", "sequential_halving", "ucb1")]
        lineas.append(f"{num(b)} & " + " & ".join(pct(float(f["prob_identificar"]), 1) for f in orden) + " & "
                      + " & ".join(num(float(f["arrepentimiento_medio"]), 3) for f in orden) + "\\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"]
    (RAIZ / f"docs/tablas/{nombre}.tex").write_text("\n".join(lineas) + "\n")


def parte2():
    r = leer_json(SINTETICO / "parte2/resumen.json")
    tabla_comparacion("comparacion_base")
    tabla_comparacion("comparacion_temperatura")

    datos["p2-pmejor"] = num(r["comparacion_base_p_mejor"], 3)
    datos["p2-brecha"] = num(r["comparacion_base_brecha_minima"], 3)
    datos["p2-h2"] = num(r["cotas_base_h2"])
    datos["p2-umbral-sh"] = num(r["comparacion_base_umbral_consultas_primera_ronda_sh"])

    # Comparación en la instancia base: algunos puntos que el texto comenta.
    base = leer_csv(SINTETICO / "parte2/comparacion_base.csv")
    cortos = {"reparto_uniforme": "unif", "sequential_halving": "sh", "ucb1": "ucb",
              "eliminacion_sucesiva": "elim"}
    for f in base:
        clave = f"{cortos[f['algoritmo']]}-{f['presupuesto']}"
        datos[f"p2-id-{clave}"] = pct(float(f["prob_identificar"]), 1)
        datos[f"p2-arr-{clave}"] = num(float(f["arrepentimiento_medio"]), 3)
        datos[f"p2-usadas-{clave}"] = num(float(f["consultas_usadas"]))
    # El arrepentimiento medio solo entre las repeticiones que fallaron.
    elim = next(f for f in base if f["algoritmo"] == "eliminacion_sucesiva" and f["presupuesto"] == "976")
    datos["p2-arr-falla-elim-976"] = num(float(elim["arrepentimiento_medio"]) / (1 - float(elim["prob_identificar"])), 3)

    temperatura = leer_csv(SINTETICO / "parte2/comparacion_temperatura.csv")
    for f in temperatura:
        clave = f"{cortos[f['algoritmo']]}-{f['presupuesto']}"
        datos[f"p2t-id-{clave}"] = pct(float(f["prob_identificar"]), 0)
    datos["p2t-pmejor"] = num(r["comparacion_temperatura_p_mejor"], 2)
    datos["p2t-optimos"] = str(r["comparacion_temperatura_numero_de_optimos"])

    # Desde qué presupuesto dicen algo las cotas.
    datos["cota-unif-b1"] = num(r["cota_base_reparto_uniforme_primer_b_menor_que_1"])
    datos["cota-unif-b005"] = num(r["cota_base_reparto_uniforme_primer_b_menor_que_0_05"])
    datos["cota-sh-b1"] = num(r["cota_base_sequential_halving_primer_b_menor_que_1"])
    datos["cota-sh-b005"] = num(r["cota_base_sequential_halving_primer_b_menor_que_0_05"])
    datos["cota-cruce"] = num(r["cotas_base_primer_b_desde_el_que_sh_es_menor_hasta_1e7"])
    datos["facil-brecha"] = num(r["cotas_facil_brecha_minima"], 3)
    datos["facil-h2"] = num(r["cotas_facil_h2"], 1)
    datos["facil-sin-errores"] = num(r["cotas_facil_primer_b_sin_errores_observados"]["sequential_halving"])
    datos["facil-cota-unif-b005"] = num(r["cota_facil_reparto_uniforme_primer_b_menor_que_0_05"])
    datos["facil-cota-sh-b005"] = num(r["cota_facil_sequential_halving_primer_b_menor_que_0_05"])

    # Escenarios: 30 instancias con el mismo presupuesto, y niveles de ruido.
    medias = r["escenarios_frecuencia_media_por_algoritmo"]
    datos["esc-presupuesto"] = num(r["escenarios_presupuesto"])
    for algoritmo, corto in cortos.items():
        if algoritmo in medias:
            datos[f"esc-media-{corto}"] = pct(medias[algoritmo], 0)
    ganadores = r["escenarios_ganadores_identificacion_por_semilla"]
    datos["esc-gana-sh"] = str(sum("sequential_halving" in g for g in ganadores.values()))
    datos["esc-instancias"] = str(len(ganadores))
    datos["esc-empates"] = str(r["escenarios_numero_instancias_con_empate"])
    for f in leer_csv(SINTETICO / "parte2/ruido.csv"):
        clave = f"{cortos[f['algoritmo']]}-{f['epsilon'].replace('.', '')}"
        datos[f"ruido-id-{clave}"] = pct(float(f["prob_identificar"]), 1)
        datos[f"ruido-arr-{clave}"] = num(float(f["arrepentimiento_medio"]), 3)

    # UCB1: costo de cómputo y en qué gasta las consultas.
    tiempos = r["ucb1_costo_tam_segundos_por_tam_c"]
    datos["ucb-seg-144"] = num(tiempos["144"], 2)
    datos["ucb-seg-65536"] = num(tiempos["65536"], 2)
    pasos = 5000
    datos["ucb-micro-fijo"] = num(1e6 * r["ucb1_costo_tam_segundos_fijos"] / pasos, 0)
    datos["ucb-nano-por-config"] = num(1e9 * r["ucb1_costo_tam_segundos_por_configuracion"] / pasos, 1)
    datos["ucb-cruce"] = num(r["ucb1_costo_tam_segundos_fijos"] / r["ucb1_costo_tam_segundos_por_configuracion"], 0)
    datos["ucb-reparto-elegida"] = str(r["ucb1_reparto_consultas_elegida"])
    datos["ucb-reparto-p-elegida"] = num(r["ucb1_reparto_p_elegida"], 3)
    datos["ucb-reparto-optimo"] = str(r["ucb1_reparto_consultas_al_optimo"])
    datos["ucb-reparto-mediana"] = num(r["ucb1_reparto_consultas_mediana"], 1)
    for f in leer_csv(SINTETICO / "parte2/acumulado_vs_simple.csv"):
        clave = f"{cortos[f['algoritmo']]}-{f['presupuesto']}"
        datos[f"acum-{clave}"] = num(float(f["arrepentimiento_acumulado_medio"]))
        # No todos gastan el tope completo: también se da por consulta hecha.
        # El gasto de cada algoritmo es fijo para un tope dado y está en la comparación base.
        usadas = next(float(g["consultas_usadas"]) for g in base
                      if (g["algoritmo"], g["presupuesto"]) == (f["algoritmo"], f["presupuesto"]))
        datos[f"acum-pc-{clave}"] = num(float(f["arrepentimiento_acumulado_medio"]) / usadas, 3)


def leer_registro(nombre):
    return [json.loads(linea) for linea in open(REAL / nombre)]


def indices(config):
    """La configuración como se escribe en el texto: (rol, estrategia, formato, estilo, cierre)."""
    return "(" + ",".join(str(config[r]) for r in RANURAS) + ")"


def tabla_por_ranura(nombre, registro):
    """Aciertos de cada opción de cada ranura en la primera pasada de una búsqueda.

    La opción con la que terminó la pasada va en negrita. En cada fila las
    demás ranuras están fijas en el valor que tenía la búsqueda al llegar ahí.
    """
    filas = [f for f in registro if f["etapa"] == "inicio" or f["etapa"].startswith("pasada1-")]
    actual, mejor = dict(filas[0]["config"]), filas[0]["aciertos"]
    lineas = ["\\begin{tabular}{l" + "r" * 8 + "}", "\\toprule",
              "Ranura & " + " & ".join(f"op.\\ {o}" for o in range(8)) + "\\\\", "\\midrule"]
    for ranura in RANURAS:
        celdas = {actual[ranura]: mejor}
        for f in filas:
            if f["etapa"] == f"pasada1-{ranura}":
                celdas[f["config"][ranura]] = f["aciertos"]
                if f["aciertos"] > mejor:
                    actual, mejor = dict(f["config"]), f["aciertos"]
        texto = [f"\\textbf{{{celdas[o]}}}" if o == actual[ranura] else str(celdas[o]) for o in range(8)]
        lineas.append(f"{ranura.capitalize()} & " + " & ".join(texto) + "\\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"]
    (RAIZ / f"docs/tablas/{nombre}.tex").write_text("\n".join(lineas) + "\n")


def segundos_celda(ruta, fragmento):
    """Cuánto tardó, en un cuaderno ejecutado, la celda de código que contiene `fragmento`."""
    for celda in leer_json(ruta)["cells"]:
        if celda["cell_type"] == "code" and fragmento in "".join(celda["source"]):
            tiempos = celda["metadata"]["execution"]
            inicio, fin = (datetime.fromisoformat(tiempos[clave].replace("Z", "+00:00"))
                           for clave in ("iopub.execute_input", "shell.execute_reply"))
            return (fin - inicio).total_seconds()
    raise ValueError(f"no hay una celda con {fragmento!r} en {ruta}")


def binomial_dos_colas(a, b):
    """Prueba de signos exacta: probabilidad de un reparto tan desigual como (a, b) si fuera 50/50."""
    n, k = a + b, min(a, b)
    cola = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * cola)


def real():
    r = leer_json(REAL / "resumen.json")
    campana = leer_registro("consultas.jsonl")
    segundo = leer_registro("consultas_segundo_arranque.jsonl")
    r2 = leer_json(REAL / "resumen_segundo_arranque.json")

    # Los cuatro finalistas de la primera entrega: lo que dieron allá y lo que dieron acá.
    cortos = {"successive_halving": "sh", "backtracking": "bt", "coordenadas": "cs", "aleatoria": "al"}
    for f in leer_csv(RAIZ / "evidencias/historico_mn5/comparacion.csv"):
        datos[f"r-mn5-{cortos[f['metodo']]}"] = str(round(100 * float(f["busqueda_n100"])))
        datos[f"r-a100-{cortos[f['metodo']]}"] = str(r["finalistas_entrega1_busqueda"][f["metodo"]])

    # La campaña.
    datos["r-elegida"] = indices(r["elegida"])
    datos["r-elegida-aciertos"] = str(r["aciertos_busqueda_elegida"])
    datos["r-val-n"] = str(r["instancias_validacion"])
    datos["r-val-anterior"] = str(r["aciertos_validacion_entrega1"])
    datos["r-val-elegida"] = str(r["aciertos_validacion_elegida"])
    datos["r-val-anterior-pct"] = pct(r["aciertos_validacion_entrega1"] / r["instancias_validacion"], 1)
    datos["r-val-elegida-pct"] = pct(r["aciertos_validacion_elegida"] / r["instancias_validacion"], 1)
    datos["r-temp-03"] = str(r["aciertos_busqueda_por_temperatura"]["0.3"])
    datos["r-temp-07"] = str(r["aciertos_busqueda_por_temperatura"]["0.7"])
    datos["r-nuevas-1"] = num(r["consultas_nuevas"])
    datos["r-reusadas-1"] = num(r["consultas_reusadas"])
    datos["r-min-1"] = num(r["segundos_gpu"] / 60, 1)
    datos["r-gpu"] = r["gpu"].replace("NVIDIA ", "")
    datos["r-vram"] = num(r["vram_maxima_gb"], 1)
    datos["r-tope"] = num(r["presupuesto"])
    # En la primera pasada: cuántas vecinas se midieron y cuántas empataron con la elegida.
    pasada1 = [f for f in campana if f["etapa"].startswith("pasada1-") and f["nuevas"]]
    datos["r-vecinas-1"] = str(len(pasada1))
    datos["r-peor-vecina"] = str(min(f["aciertos"] for f in pasada1))

    # ¿La mejora en validación podría ser casualidad? Se miran solo las
    # instancias que una configuración acierta y la otra no.
    val = [f for f in campana if f["etapa"] == "validacion"]
    falla_anterior, falla_elegida = set(val[0]["ids_fallados"]), set(val[1]["ids_fallados"])
    gana, pierde = len(falla_anterior - falla_elegida), len(falla_elegida - falla_anterior)
    datos["r-signos-gana"] = str(gana)
    datos["r-signos-pierde"] = str(pierde)
    datos["r-signos-p"] = num(binomial_dos_colas(gana, pierde), 3)

    # El segundo arranque.
    datos["r2-partida"] = indices(r2["config_partida"])
    datos["r2-partida-aciertos"] = str(r2["aciertos_partida"])
    datos["r2-elegida"] = indices(r2["elegida"])
    datos["r2-elegida-aciertos"] = str(r2["aciertos_busqueda_elegida"])
    datos["r2-nuevas"] = num(r2["consultas_nuevas"])
    datos["r2-min"] = num(r2["segundos_gpu"] / 60, 1)
    datos["r-nuevas-total"] = num(r2["consultas_nuevas_acumuladas"])
    datos["r-min-total"] = num((r["segundos_gpu"] + r2["segundos_gpu"]) / 60, 1)
    datos["r-tope-usado"] = pct(r2["consultas_nuevas_acumuladas"] / r["presupuesto"])

    tabla_por_ranura("real_por_ranura", campana)

    # Lo que se llegó a ver del espacio.
    medidas = {json.dumps(f["config"], sort_keys=True): f["aciertos"]
               for f in campana + segundo if f["instancias"] == 100}
    datos["r-configs-medidas"] = str(len(medidas))
    # La misma estrategia (la 4) con dos estilos distintos: sirve con uno y estorba con el otro.
    def aciertos_de(rol, estrategia, formato, estilo, cierre):
        config = dict(zip(RANURAS, (rol, estrategia, formato, estilo, cierre)), temperatura=0.0)
        return str(medidas[json.dumps(config, sort_keys=True)])
    datos["r-e2-estilo0"] = aciertos_de(1, 2, 0, 0, 3)
    datos["r-e4-estilo0"] = aciertos_de(1, 4, 0, 0, 3)
    datos["r-e4-estilo7"] = aciertos_de(1, 4, 0, 7, 3)
    datos["r-espacio-visto"] = pct(len(medidas) / (8 ** 5 * 3), 2)
    datos["r-mediana-medidas"] = num(median(medidas.values()), 0)

    # Robustez al tamaño de lote y la decisión.
    robustez = leer_json(REAL / "robustez_lote.json")
    lineas = ["\\begin{tabular}{lrrrr}", "\\toprule",
              "Configuración & Temp. & Lote 96 & Lote 16 & Suma\\\\", "\\midrule"]
    for f in robustez:
        lineas.append(f"{indices(f['config'])} & {num(f['config']['temperatura'], 1)} & {f['aciertos_lote96']} & "
                      f"{f['aciertos_lote16']} & {f['aciertos_lote96'] + f['aciertos_lote16']}\\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"]
    (RAIZ / "docs/tablas/real_robustez.tex").write_text("\n".join(lineas) + "\n")
    datos["r-robustez-max-dif"] = str(max(abs(f["aciertos_lote96"] - f["aciertos_lote16"]) for f in robustez))

    # La decisión: las tres aspirantes medidas en validación con lote 16.
    d = leer_json(REAL / "decision_entrega.json")
    datos["r-candidata"] = indices(d["candidata"]["config"])
    datos["r-candidata-temp"] = num(d["candidata"]["config"]["temperatura"], 1)
    anterior, campana16, candidata = d["validacion"]
    for clave, fila in (("anterior", anterior), ("campana", campana16), ("candidata", candidata)):
        datos[f"r-dec-val-{clave}"] = str(fila["aciertos"])
        datos[f"r-dec-val-{clave}-pct"] = pct(fila["aciertos"] / fila["instancias"], 1)
        en_busqueda = next(f for f in robustez if f["config"] == fila["config"])
        datos[f"r-rob-{clave}-96"] = str(en_busqueda["aciertos_lote96"])
        datos[f"r-rob-{clave}-16"] = str(en_busqueda["aciertos_lote16"])
    datos["r-dec-original"] = indices(d["regla_original"]["config"])
    entrega = leer_json(RAIZ / "entrega.json")
    assert entrega["config"] == d["config_final"], "entrega.json no coincide con la decisión registrada"
    datos["r-entrega"] = indices(entrega["config"])
    datos["r-entrega-temp"] = num(entrega["config"]["temperatura"], 1)
    datos["r-entrega-semana"] = str(entrega["semana"])
    # La entregada contra cada una de las otras dos, instancia por instancia.
    falla_entregada = set(next(f for f in d["validacion"] if f["config"] == entrega["config"])["ids_fallados"])
    for clave, fila in (("anterior", anterior), ("candidata", candidata)):
        gana = len(set(fila["ids_fallados"]) - falla_entregada)
        pierde = len(falla_entregada - set(fila["ids_fallados"]))
        datos[f"r-dec-gana-{clave}"] = str(gana)
        datos[f"r-dec-pierde-{clave}"] = str(pierde)
        datos[f"r-dec-p-{clave}"] = num(binomial_dos_colas(gana, pierde), 3)

    # Las cuentas completas: lo que hay en cada caché de respuestas.
    respuestas = {nombre: len(leer_json(REAL / f"cache_{nombre}.json"))
                  for nombre in ("oraculo", "lote16", "evaluacion")}
    datos["r-cache-busqueda"] = num(respuestas["oraculo"])
    datos["r-cache-sobrantes"] = str(respuestas["oraculo"] - r2["consultas_nuevas_acumuladas"])
    datos["r-cache-lote16"] = num(respuestas["lote16"])
    datos["r-cache-evaluacion"] = num(respuestas["evaluacion"])
    datos["r-cache-total"] = num(sum(respuestas.values()))

    # La entrega quedó medida dos veces con lote 16 sobre búsqueda y validación:
    # sola (robustez) y dentro del archivo completo (calificación). Los lotes no
    # agrupan las mismas instancias, así que algunos textos cambian.
    calificacion, robusto = leer_json(REAL / "cache_evaluacion.json"), leer_json(REAL / "cache_lote16.json")
    comunes = [clave for clave in calificacion if clave in robusto]
    datos["r-comp-n"] = str(len(comunes))
    datos["r-comp-distintas"] = str(sum(calificacion[c][2] != robusto[c][2] for c in comunes))
    datos["r-comp-veredicto"] = str(sum(calificacion[c][0] != robusto[c][0] for c in comunes))

    # Lo que fue a la GPU después de la búsqueda, con lote 16. La robustez y
    # dos de las tres validaciones se generaron en la primera ejecución del
    # cuaderno 01; la tercera validación, en la ejecución que se entrega.
    primera = REAL / "cuaderno01_primera_ejecucion.ipynb"
    entregado = RAIZ / "notebooks/01_busqueda_y_resultados.ipynb"
    nuevas_robustez = len(robustez) * r["instancias_busqueda"]
    seg_robustez = segundos_celda(primera, "robustez_lote.json")
    seg_validacion = (segundos_celda(primera, "decision_entrega.json")
                      + segundos_celda(entregado, "decision_entrega.json"))
    seg_evaluacion = segundos_celda(REAL / "cuaderno02_primera_ejecucion.ipynb", 'desc="calificando"')
    datos["r-rob-nuevas"] = num(nuevas_robustez)
    datos["r-rob-min"] = num(seg_robustez / 60, 1)
    datos["r-val16-nuevas"] = num(respuestas["lote16"] - nuevas_robustez)
    datos["r-val16-min"] = num(seg_validacion / 60, 1)
    datos["r-eval-min"] = num(seg_evaluacion / 60, 1)
    datos["r-gpu-nuevas"] = num(r2["consultas_nuevas_acumuladas"] + respuestas["lote16"] + respuestas["evaluacion"])
    datos["r-gpu-min"] = num((r["segundos_gpu"] + r2["segundos_gpu"]
                              + seg_robustez + seg_validacion + seg_evaluacion) / 60, 0)

    # La entrega medida sobre todas las instancias visibles (notebook 02).
    e = leer_json(REAL / "evaluacion_entrega.json")
    datos["r-eval-n"] = str(e["instancias"])
    datos["r-eval-aciertos"] = str(e["aciertos"])
    datos["r-eval-pct"] = pct(e["precision"], 1)
    particion = {x["id"]: x["split"] for x in leer_json(RAIZ / "datos_visibles.json")}
    for nombre in ("busqueda", "validacion", "descartada"):
        propias = [x for x in e["por_instancia"] if particion[x["id"]] == nombre]
        datos[f"r-eval-{nombre}"] = f"{sum(x['acierto'] for x in propias)}/{len(propias)}"

    # La comparación de la Parte 2 repetida sobre las respuestas reales.
    rp = leer_json(REAL / "parte2_datos_reales_resumen.json")
    datos["rp-configs"] = str(rp["configuraciones"])
    datos["rp-mejor"] = pct(rp["mejor_precision"])
    datos["rp-empatadas"] = str(rp["configuraciones_empatadas_en_el_mejor"])
    datos["rp-cerca"] = str(rp["configuraciones_a_dos_aciertos_o_menos"])
    datos["rp-seg"] = num(rp["segundos_gpu_por_consulta"], 2)
    datos["rp-exhaustivo"] = num(rp["consultas_exhaustivo"])
    datos["rp-min-exhaustivo"] = num(rp["minutos_gpu_exhaustivo"], 0)
    # Lo que costaría medir las 32 768 configuraciones sobre las 100 instancias.
    datos["r-dias-exhaustivo"] = num(8 ** 5 * 100 * rp["segundos_gpu_por_consulta"] / 86400, 0)
    cortos = {"uniforme": "unif", "sequential_halving": "sh", "ucb1": "ucb"}
    for f in leer_csv(REAL / "parte2_datos_reales.csv"):
        clave = f"{cortos[f['algoritmo']]}-{f['presupuesto']}"
        datos[f"rp-id-{clave}"] = pct(float(f["prob_identificar"]), 1)
        datos[f"rp-arr-{clave}"] = num(float(f["arrepentimiento_medio"]), 3)
        datos[f"rp-min-{f['presupuesto']}"] = num(float(f["minutos_gpu"]), 0)


def escribir():
    lineas = ["% Archivo generado por codigo/tablas.py. No editar a mano.",
              "\\newcommand{\\dato}[1]{\\ifcsname dato@#1\\endcsname\\csname dato@#1\\endcsname"
              "\\else\\textbf{??#1??}\\fi}"]
    for nombre in sorted(datos):
        lineas.append(f"\\expandafter\\def\\csname dato@{nombre}\\endcsname{{{datos[nombre]}}}")
    (RAIZ / "docs/tablas/numeros.tex").write_text("\n".join(lineas) + "\n")
    print(f"{len(datos)} datos escritos en docs/tablas/numeros.tex")


if __name__ == "__main__":
    (RAIZ / "docs/tablas").mkdir(exist_ok=True)
    parte1()
    parte2()
    real()
    escribir()
