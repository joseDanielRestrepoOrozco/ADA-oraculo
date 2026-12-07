# Proyecto Oráculo · Grupo G07

Configuración óptima de *prompts* bajo presupuesto de consultas.
Análisis y Diseño de Algoritmos, 2026-B, Universidad de Caldas.

- Juan Diego Rendón Tabares (37632)
- Jose Daniel Restrepo Orozco (36733)

## Inicio rápido

```bash
python -m venv .venv && .venv/bin/pip install -r requisitos.txt
.venv/bin/python -m pytest pruebas -q
```

Debe terminar con `57 passed`. No hace falta GPU para esto.

## Documentación

| Si quiere... | Abra |
|---|---|
| Las demostraciones, los experimentos y los resultados | `docs/informe_tecnico.pdf` |
| Ejecutar algo paso a paso | `docs/manual_usuario.pdf` |
| Saber qué hace cada archivo y cada función | `docs/manual_tecnico.pdf` |
| Ver qué probamos, qué falló y qué cambiamos | `docs/bitacora.pdf` |
| Ver cómo respondimos a cada comentario de la primera entrega | Apéndice A del informe |

## Contenido de la entrega

| Ruta | Contenido |
|---|---|
| `codigo/` | Nuestros algoritmos y los programas que generan cada resultado |
| `pruebas/` | Pruebas automáticas de las dos partes |
| `notebooks/` | Los dos cuadernos de Colab, entregados **ya ejecutados** |
| `evidencias/` | Lo que produjo cada corrida: CSV, registros y respuestas completas del modelo |
| `figuras/` | Las gráficas del informe |
| `docs/` | Los cuatro documentos (PDF y fuentes LaTeX) |
| `oraculo.py`, `ayudas.py`, `datos_visibles.json`, `proyecto_oraculo.ipynb` | Archivos del curso, **sin modificar** |
| `entrega.json` | La configuración que entregamos |

## Reproducción de los resultados

**1. Experimentos sintéticos (sin GPU, unos 10 minutos).**

```bash
.venv/bin/python codigo/experimentos_parte1.py   # Parte 1: cerca de 1 minuto
.venv/bin/python codigo/experimentos_parte2.py   # Parte 2: entre 6 y 10 minutos
```

Escriben los CSV en `evidencias/sintetico/` y las gráficas en `figuras/`.
Los conteos (nodos, aciertos, probabilidades) salen idénticos en cualquier máquina; los tiempos en milisegundos cambian.

**2. Los documentos.**

```bash
.venv/bin/python codigo/parte2_datos_reales.py   # la Parte 2 repetida sobre las respuestas reales
.venv/bin/python codigo/tablas.py                # pasa los números de evidencias/ a LaTeX
bash docs/compilar.sh                            # necesita tectonic o Docker
```

Ningún número del informe está escrito a mano: todos salen de `evidencias/`.

**3. El modelo real (Colab con GPU).**

1. Abra `notebooks/01_busqueda_y_resultados.ipynb` en Colab y elija *Entorno de ejecución ▸ Cambiar tipo ▸ GPU*.
2. Pulse *Ejecutar todo*.

Con el caché entregado no se repite ninguna consulta de la búsqueda y tarda unos minutos.
Sin el caché repite la búsqueda completa en la GPU.

La primera celda clona el repositorio del equipo si el cuaderno se abrió suelto.
Si en cambio tiene la entrega como archivo comprimido, súbalo al panel *Archivos* de Colab
y ejecute antes, en una celda del mismo cuaderno: `!unzip -q entrega.zip -d /content/proyecto`.
Debe quedar la carpeta `/content/proyecto/codigo/`. Los pasos completos están en el manual de usuario.

**4. Calificar la entrega sobre cualquier archivo de instancias.**

1. Abra `notebooks/02_evaluacion_entrega.ipynb` en Colab con GPU.
2. Cambie `DATOS` en la primera celda por la ruta de su archivo.
3. Pulse *Ejecutar todo*. Evalúa **todas** las instancias del archivo.

Con un archivo distinto de `datos_visibles.json` el cuaderno usa un caché y un archivo de resultado
con el nombre de ese archivo, así que todas las respuestas se generan de nuevo en la GPU.
Si su archivo se llama también `datos_visibles.json`, borre antes `evidencias/real/cache_evaluacion.json`:
el caché reconoce cada instancia solo por su `id` y devolvería nuestras respuestas.

## Resultado con el modelo real

Configuración entregada (`entrega.json`): rol 1, estrategia 2, formato 0, estilo 7, cierre 3, temperatura 0.

| Medida | Primera entrega (4,2,0,7,3) | Esta entrega (1,2,0,7,3) |
|---|---|---|
| Búsqueda, 100 instancias | 15 | 18 |
| Validación, 87 instancias | 12 (13,8 %) | 22 (25,3 %) |
| Todas las visibles, 450 instancias | no se midió | 122 (27,1 %) |

- La búsqueda gastó 10 942 consultas de un tope de 12 000 (73 minutos de GPU en una A100).
- Una segunda búsqueda encontró una configuración con 19 aciertos en búsqueda. En validación acertó 15 de 87 y no se entregó.
- La regla de decisión se corrigió después de ver su primer resultado. Está explicado en la sección 6 del informe y en la bitácora.
- No sabemos qué dará el conjunto privado: son otras instancias y otra máquina.

Estos números salen de `evidencias/real/`; el detalle está en la sección 6 del informe.

## Dependencias

- `requisitos.txt`: NumPy, Matplotlib y pytest. Es todo lo que se necesita sin GPU.
- `codigo/preparar_colab.sh`: instala en Colab las librerías del modelo y baja los verificadores públicos. Los cuadernos lo llaman solos. Los pesos del modelo los descarga `cargar_modelo` (del curso) desde Hugging Face.
- No hay módulos propios fuera de esta carpeta.
