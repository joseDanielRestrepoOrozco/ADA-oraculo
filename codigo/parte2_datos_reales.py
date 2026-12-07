"""La comparación de la Parte 2 con respuestas del modelo real (sección 2.6, opcional).

La búsqueda real dejó anotado, para cada configuración que midió, qué
instancias acertó el modelo. Eso es una instancia pequeña de verdad: las
configuraciones medidas son los "brazos" y las 100 instancias de búsqueda son
las instancias de prueba.

Aquí se repite la comparación de la Parte 2 sobre esa tabla. Una consulta es
sortear una instancia y mirar la respuesta que el modelo ya dio para ese par
(configuración, instancia), así que no se gasta GPU. El costo en GPU que
habría tenido cada presupuesto se calcula con el tiempo por consulta que se
midió en la corrida real.

De paso dibuja cómo avanzó la búsqueda real: cada configuración medida y la
mejor encontrada hasta ese momento, contra las consultas gastadas.

Uso: python codigo/parte2_datos_reales.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modelo import Problema, mascara
from ruidoso import OraculoRuidoso, reparto_uniforme, sequential_halving, ucb1

RAIZ = Path(__file__).resolve().parent.parent
REPETICIONES = 200
PRESUPUESTOS = [100, 200, 400, 800, 1600, 3200, 6400]
ALGORITMOS = {"uniforme": reparto_uniforme, "sequential_halving": sequential_halving, "ucb1": ucb1}


def leer_registro():
    """Las evaluaciones de la búsqueda real, en orden: la campaña y luego el segundo arranque."""
    filas = []
    for nombre in ("consultas.jsonl", "consultas_segundo_arranque.jsonl"):
        for linea in open(RAIZ / "evidencias/real" / nombre):
            filas.append(dict(json.loads(linea), registro=nombre))
    return filas


def tabla_real(registro):
    """Devuelve (configs, problema, segundos_por_consulta) a partir del registro de la búsqueda."""
    datos = json.load(open(RAIZ / "datos_visibles.json"))
    ids = [x["id"] for x in datos if x["split"] == "busqueda"]
    posicion = {iid: i for i, iid in enumerate(ids)}

    configs, aciertos = [], []
    segundos, nuevas = 0.0, 0
    for fila in registro:
        segundos += fila["segundos"]
        nuevas += fila["nuevas"]
        # Solo sirven las evaluaciones sobre las 100 de búsqueda, una vez por configuración.
        if fila["instancias"] != len(ids) or fila["config"] in configs:
            continue
        falladas = {posicion[iid] for iid in fila["ids_fallados"]}
        configs.append(fila["config"])
        aciertos.append(mascara(i for i in range(len(ids)) if i not in falladas))

    # Truco para reusar el simulador tal cual: una sola categoría con una
    # opción por configuración medida, y la "regla i" es "acertó la instancia i".
    exigencias = [mascara([i]) for i in range(len(ids))]
    problema = Problema([aciertos], exigencias, len(ids))
    return configs, problema, segundos / nuevas


def figura_busqueda(registro, carpeta):
    """Un punto por evaluación sobre las 100 de búsqueda y la mejor hasta ese momento."""
    gastadas, mejor = 0, 0
    eje_x, puntos, mejores = [], [], []
    inicio_segundo = None
    for fila in registro:
        if inicio_segundo is None and fila["registro"] != "consultas.jsonl":
            inicio_segundo = gastadas
        gastadas += fila["nuevas"]
        # Las repeticiones que salieron del caché no costaron nada: no se dibujan.
        if fila["instancias"] != 100 or fila["config"]["temperatura"] != 0.0 or not fila["nuevas"]:
            continue
        mejor = max(mejor, fila["aciertos"])
        eje_x.append(gastadas)
        puntos.append(fila["aciertos"])
        mejores.append(mejor)

    plt.figure(figsize=(6, 3.4))
    plt.scatter(eje_x, puntos, s=10, color="0.6", label="cada configuración medida")
    plt.step(eje_x, mejores, where="post", color="C0", label="mejor hasta el momento")
    plt.axvline(inicio_segundo, color="0.3", linestyle=":", label="empieza el segundo arranque")
    plt.xlabel("consultas nuevas acumuladas")
    plt.ylabel("aciertos sobre 100 instancias")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    plt.tight_layout()
    plt.savefig(carpeta / "busqueda_costo.pdf")
    plt.savefig(carpeta / "busqueda_costo.png", dpi=300)
    plt.close()


def main():
    registro = leer_registro()
    configs, problema, seg_por_consulta = tabla_real(registro)
    # Sin ruido añadido: el ruido que hay es el de verdad, sortear instancias.
    oraculo = OraculoRuidoso(problema, 0.0, 0.0, 0)
    print(f"{len(configs)} configuraciones medidas, {problema.n} instancias, "
          f"mejor precisión {oraculo.p.max():.2f}, {seg_por_consulta:.2f} s de GPU por consulta")

    filas = []
    for nombre, algoritmo in ALGORITMOS.items():
        for presupuesto in PRESUPUESTOS:
            identifico, arrepentimiento = [], []
            for semilla in range(REPETICIONES):
                oraculo.rng = np.random.default_rng(semilla)
                elegida, _ = algoritmo(oraculo, presupuesto)
                identifico.append(elegida in oraculo.mejores())
                arrepentimiento.append(oraculo.arrepentimiento(elegida))
            filas.append({
                "algoritmo": nombre,
                "presupuesto": presupuesto,
                "minutos_gpu": round(presupuesto * seg_por_consulta / 60, 2),
                "prob_identificar": np.mean(identifico),
                "arrepentimiento_medio": round(float(np.mean(arrepentimiento)), 5),
                "error_estandar_arrepentimiento": round(float(np.std(arrepentimiento) / np.sqrt(REPETICIONES)), 5),
            })

    salida = RAIZ / "evidencias/real/parte2_datos_reales.csv"
    with open(salida, "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    # Lo que costó de verdad medirlas todas, para comparar contra los presupuestos.
    exhaustivo = len(configs) * problema.n
    resumen = {
        "configuraciones": len(configs),
        "instancias": problema.n,
        "mejor_precision": float(oraculo.p.max()),
        "configuraciones_empatadas_en_el_mejor": len(oraculo.mejores()),
        # Las que quedaron a uno o dos aciertos de la mejor: las difíciles de separar.
        "configuraciones_a_dos_aciertos_o_menos": int(((oraculo.p.max() - oraculo.p) * problema.n <= 2.5).sum()) - len(oraculo.mejores()),
        "segundos_gpu_por_consulta": round(seg_por_consulta, 3),
        "consultas_exhaustivo": exhaustivo,
        "minutos_gpu_exhaustivo": round(exhaustivo * seg_por_consulta / 60, 1),
    }
    json.dump(resumen, open(RAIZ / "evidencias/real/parte2_datos_reales_resumen.json", "w"), indent=1)

    carpeta = RAIZ / "figuras/real"
    carpeta.mkdir(parents=True, exist_ok=True)
    figura_busqueda(registro, carpeta)
    estilos = {"uniforme": ("o", "--"), "sequential_halving": ("s", "-"), "ucb1": ("^", ":")}
    plt.figure(figsize=(6, 3.6))
    for nombre, (marca, linea) in estilos.items():
        propias = [f for f in filas if f["algoritmo"] == nombre]
        plt.errorbar([f["presupuesto"] for f in propias],
                     [f["arrepentimiento_medio"] for f in propias],
                     yerr=[f["error_estandar_arrepentimiento"] for f in propias],
                     marker=marca, linestyle=linea, capsize=2, label=nombre.replace("_", " "))
    plt.xscale("log")
    plt.xlabel("presupuesto B (consultas)")
    plt.ylabel("arrepentimiento simple medio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(carpeta / "parte2_datos_reales.pdf")
    plt.savefig(carpeta / "parte2_datos_reales.png", dpi=300)
    print("escrito", salida)


if __name__ == "__main__":
    main()
