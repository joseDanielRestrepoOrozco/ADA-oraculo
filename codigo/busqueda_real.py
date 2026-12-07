"""Búsqueda con el oráculo real (un modelo de lenguaje en GPU). Sección 2.6 del enunciado.

Aquí no hay modelo sintético: cada consulta es una generación de verdad en la
GPU, así que lo que se cuida es el número de consultas nuevas.

El procedimiento de la campaña planificada quedó escrito ANTES de hacer la
primera consulta y no se cambió después de ver resultados (la etapa extra del
final sí se añadió después, y así se dice):

  0. Medir de nuevo los cuatro finalistas de la primera entrega.
  1. Búsqueda por coordenadas (Algoritmo 2.3.2) partiendo de la configuración
     que entregamos la primera vez, midiendo cada candidata sobre las 100
     instancias de búsqueda.
  2. Elegir la de mayor precisión en búsqueda (si empatan, se queda la más antigua).
  3. Validar la elegida y la anterior sobre las instancias de validación.
     Dentro de la campaña la validación solo informa: no se usa para elegir.
     La decisión final de qué entregar (notebook 01, sección 8) sí la usa, como veto.
  4. Probar la elegida con temperatura 0.3 y 0.7 (la sexta categoría).

Cada evaluación queda anotada en `evidencias/real/consultas.jsonl` y las
respuestas completas del modelo quedan en el caché del oráculo.

Después de esa corrida sobró presupuesto y agregamos una etapa más, que no
estaba en el plan original (ver `segundo_arranque`): repetir la búsqueda por
coordenadas desde otro punto de partida, para ver si la primera se había
quedado en un óptimo local. Su registro va aparte.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))  # oraculo.py y ayudas.py son los archivos del curso, en la raíz

SEMILLA = 1
PRESUPUESTO = 12_000   # tope de consultas nuevas: pares (configuración, instancia) que llegan a la GPU
MAX_PASADAS = 3
RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]
OPCIONES = 8           # opciones por ranura en el catálogo del curso

# Finalistas de la primera entrega (búsqueda en MareNostrum 5, 6 de noviembre).
ENTREGA_1 = {"rol": 4, "estrategia": 2, "formato": 0, "estilo": 7, "cierre": 3, "temperatura": 0.0}
OTROS_FINALISTAS = {
    "backtracking": {"rol": 1, "estrategia": 3, "formato": 0, "estilo": 5, "cierre": 3, "temperatura": 0.0},
    "coordenadas": {"rol": 3, "estrategia": 1, "formato": 1, "estilo": 4, "cierre": 5, "temperatura": 0.0},
    "aleatoria": {"rol": 6, "estrategia": 2, "formato": 2, "estilo": 7, "cierre": 6, "temperatura": 0.0},
}


class Contador:
    """Lleva la cuenta del gasto y escribe una línea por cada evaluación."""

    def __init__(self, oraculo, ruta, ya_gastadas=0):
        self.oraculo = oraculo
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta.write_text("")
        # Consultas que de verdad fueron a la GPU. Si hubo una etapa anterior,
        # se arranca desde lo que ella gastó: el tope es uno solo.
        self.nuevas = ya_gastadas
        self.reusadas = 0     # consultas que ya estaban en el caché
        self.segundos = 0.0

    def alcanza(self, cuantas):
        # Se pregunta antes de cada candidata de la búsqueda por coordenadas,
        # que es la parte que puede crecer. Las etapas fijas (finalistas,
        # validación y temperaturas) cuestan como mucho 774 consultas y no preguntan.
        return self.nuevas + cuantas <= PRESUPUESTO

    def medir(self, etapa, config, instancias):
        """Evalúa la configuración y deja el registro. Devuelve los aciertos."""
        en_cache = len(self.oraculo.cache)
        inicio = time.time()
        r = self.oraculo.evaluar(config, instancias, semilla=SEMILLA, desc=etapa)
        nuevas = len(self.oraculo.cache) - en_cache
        self.nuevas += nuevas
        self.reusadas += r.n - nuevas
        self.segundos += time.time() - inicio
        aciertos = round(r.precision * r.n)
        fila = {
            "etapa": etapa,
            "config": config,
            "instancias": r.n,
            "aciertos": aciertos,
            "nuevas": nuevas,
            "segundos": round(time.time() - inicio, 2),
            "ids_fallados": [t["id"] for t in r.trazas],
            "familias_falladas": dict(Counter(t["violo"] for t in r.trazas)),
        }
        with self.ruta.open("a") as f:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
        print(f"[{etapa}] {aciertos}/{r.n}  nuevas={nuevas}  total_nuevas={self.nuevas}  {config}", flush=True)
        return aciertos


def coordenadas(contador, instancias, inicial):
    """Algoritmo 2.3.2 sobre el oráculo real. Devuelve (config, aciertos, agotado)."""
    actual = dict(inicial)
    mejor = contador.medir("inicio", actual, instancias)
    for pasada in range(1, MAX_PASADAS + 1):
        mejoro = False
        for ranura in RANURAS:
            for opcion in range(OPCIONES):
                if opcion == actual[ranura]:
                    continue
                if not contador.alcanza(len(instancias)):
                    return actual, mejor, True
                candidata = dict(actual, **{ranura: opcion})
                aciertos = contador.medir(f"pasada{pasada}-{ranura}", candidata, instancias)
                # Solo me muevo si mejora de verdad: con empate conservo la opción actual.
                if aciertos > mejor:
                    actual, mejor, mejoro = candidata, aciertos, True
        if not mejoro:
            break
    return actual, mejor, False


def campana(oraculo, busqueda, validacion, carpeta="evidencias/real"):
    """Corre el procedimiento completo y devuelve el resumen (también lo guarda)."""
    carpeta = Path(carpeta)
    contador = Contador(oraculo, carpeta / "consultas.jsonl")

    finalistas = {"successive_halving": contador.medir("entrega1", ENTREGA_1, busqueda)}
    for nombre, config in OTROS_FINALISTAS.items():
        finalistas[nombre] = contador.medir("entrega1", config, busqueda)

    elegida, aciertos, agotado = coordenadas(contador, busqueda, ENTREGA_1)

    validacion_anterior = contador.medir("validacion", ENTREGA_1, validacion)
    validacion_elegida = contador.medir("validacion", elegida, validacion)

    temperaturas = {}
    for t in (0.3, 0.7):
        temperaturas[str(t)] = contador.medir("temperatura", dict(elegida, temperatura=t), busqueda)

    resumen = {
        "modelo": oraculo.nombre_modelo,
        "semilla": SEMILLA,
        "presupuesto": PRESUPUESTO,
        "agotado": agotado,
        "instancias_busqueda": len(busqueda),
        "instancias_validacion": len(validacion),
        "finalistas_entrega1_busqueda": finalistas,
        "elegida": elegida,
        "aciertos_busqueda_elegida": aciertos,
        "aciertos_validacion_entrega1": validacion_anterior,
        "aciertos_validacion_elegida": validacion_elegida,
        "aciertos_busqueda_por_temperatura": temperaturas,
        "consultas_nuevas": contador.nuevas,
        "consultas_reusadas": contador.reusadas,
        "segundos_gpu": round(contador.segundos, 1),
    }
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    return resumen


def segundo_arranque(oraculo, busqueda, carpeta="evidencias/real"):
    """Etapa extra: otra búsqueda por coordenadas, desde otro punto de partida.

    La primera búsqueda convergió gastando menos de la mitad del tope. Como
    la búsqueda local puede quedarse en un óptimo local (Ejemplo 2.1), se
    repite desde el mejor de los otros finalistas de la primera entrega, con
    el presupuesto que sobró. Necesita el `resumen.json` de `campana`.
    """
    carpeta = Path(carpeta)
    primera = json.loads((carpeta / "resumen.json").read_text())
    medidos = primera["finalistas_entrega1_busqueda"]
    partida = max(OTROS_FINALISTAS, key=lambda nombre: medidos[nombre])

    contador = Contador(oraculo, carpeta / "consultas_segundo_arranque.jsonl",
                        ya_gastadas=primera["consultas_nuevas"])
    elegida, aciertos, agotado = coordenadas(contador, busqueda, OTROS_FINALISTAS[partida])

    resumen = {
        "partida": partida,
        "config_partida": OTROS_FINALISTAS[partida],
        "aciertos_partida": medidos[partida],
        "elegida": elegida,
        "aciertos_busqueda_elegida": aciertos,
        "agotado": agotado,
        "consultas_nuevas": contador.nuevas - primera["consultas_nuevas"],
        "consultas_nuevas_acumuladas": contador.nuevas,
        "segundos_gpu": round(contador.segundos, 1),
    }
    (carpeta / "resumen_segundo_arranque.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    return resumen


if __name__ == "__main__":
    import torch
    from ayudas import cargar_datos, cargar_modelo, dividir
    from oraculo import Oraculo

    # Uso: python codigo/busqueda_real.py            -> la campaña completa
    #      python codigo/busqueda_real.py segundo    -> solo la etapa extra
    modelo = cargar_modelo("qwen17b")
    busqueda, validacion = dividir(cargar_datos(str(RAIZ / "datos_visibles.json")))
    oraculo = Oraculo(modelo, busqueda, validacion, cache=str(RAIZ / "evidencias/real/cache_oraculo.json"),
                      lote=96, presupuesto=256_000_000)
    if sys.argv[1:] == ["segundo"]:
        resumen = segundo_arranque(oraculo, busqueda, RAIZ / "evidencias/real")
        ruta = RAIZ / "evidencias/real/resumen_segundo_arranque.json"
    else:
        resumen = campana(oraculo, busqueda, validacion, RAIZ / "evidencias/real")
        ruta = RAIZ / "evidencias/real/resumen.json"
    resumen["gpu"] = torch.cuda.get_device_name(0)
    resumen["vram_maxima_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    ruta.write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    print(json.dumps(resumen, indent=1, ensure_ascii=False))
