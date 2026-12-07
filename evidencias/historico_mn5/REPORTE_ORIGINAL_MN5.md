# Reporte agregado — heuristic_test

Generado en MN5: 2026-11-06T16:25:53+01:00

## Búsqueda y validación

| Algoritmo | Job / nodo | Validación (n=30) | Mejor configuración: rol, estrategia, formato, estilo, cierre, T | Inferencias nuevas | Tiempo búsqueda (min) |
|---|---|---|---|---:|---:|
| bt | 48632259 / as01r2b19 | 23.3% (n=30) | [1, 3, 0, 5, 3, 0.0] | 3920 | 36.45 |
| sh | 48637229 / as01r2b14 | 20.0% (n=30) | [4, 2, 0, 7, 3, 0.0] | 1902 | 52.03 |
| cs | 48644376 / as01r3b30 | 10.0% (n=30) | [3, 1, 1, 4, 5, 0.0] | 780 | 8.24 |
| baseline | 48644814 / as01r2b14 | 16.7% (n=30) | [6, 2, 2, 7, 6, 0.0] | 1200 | 10.62 |

## Telemetría de la fase completa

| Fase | Caché final | Duración telemetría (s) | CPU-s | RAM máx (MiB) | VRAM máx atributiva (MiB) | Uso GPU medio / máx (%) | Potencia media (W) | Energía dispositivo (Wh estimada) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bt | 3952 | 2240.298 | 2223.63 | 3974.273 | 8222.0 | 84.072 / 100.0 | 279.228 | 172.372 |
| sh | 5884 | 3187.956 | 3128.24 | 2405.156 | 7404.0 | 68.331 / 100.0 | 202.672 | 177.375 |
| cs | 6694 | 557.546 | 531.34 | 2286.637 | 8038.0 | 83.02 / 98.0 | 261.857 | 38.031 |
| baseline | 7924 | 680.786 | 672.78 | 4145.242 | 7966.0 | 84.994 / 100.0 | 277.633 | 51.12 |

## Interpretación y procedencia

- Cada fase usa la misma partición pseudoaleatoria de 100 instancias de búsqueda y la semilla original; validación final n=30 de 87 datos separados. No se cambiaron instancias ni verificadores científicos.
- Se conservaron todos los presupuestos: 4.000 consultas para backtracking, 4.000 para successive halving, 3.000 para coordenadas y 1.200 para baseline; presupuesto global 16.000.
- Las inferencias nuevas se leen de `consultas`; reutilizaciones, número de llamadas, estado `agotado` y trayectoria están en cada `algoritmos.json`. Los tiempos de búsqueda excluyen carga, preflight/smoke y validación, mientras que la telemetría incluye fase completa.
- La copia de caché es un snapshot aislado en cada `job_<id>`. Una respuesta se omite solo si ya existe la clave completa modelo + configuración + id del caso + semilla.
- **No se afirma que un algoritmo sea el mejor**: n=30 es pequeño, las diferencias en precisión son discretas y no se realizó un contraste estadístico con todos los finalistas. Una evaluación posterior con los cuatro finalistas sobre el mismo conjunto ampliado debe preceder cualquier selección.
- Cada fase puede devolver una configuración elegida según su propia optimización parcial; la columna de «mejor configuración» significa finalista de **esa fase**, no ganador agregado.
- Para el intento `48644675`: falló antes del gate por `HEURISTIC_TEST_ROOT: falta ROOT`; no fue un fallo de GPU ni algoritmo. No se suma como fase científica ni se mezcla con baseline `48644814`.
- Medidas de CPU/RAM son muestreo de procesos de la fase; GPU media/potencia/energía se refieren al dispositivo asignado, no exclusividad por proceso. La energía es una integral estimada de potencias muestreadas.
- **BT agotó su presupuesto de 4.000**; no implica óptimo global. Se conserva el estado explícitamente en el archivo de cada fase.

## Integridad de artefactos

El reporte se generó solo cuando cada uno de los cuatro jobs tuvo `SALLOC_RUNNER_FINISHED ... STATUS=0`, una única fase esperada en `algoritmos.json`, configuración idéntica a `validacion.json`, `n=30`, GPU-OK y `reporte_recursos.json` completo.

No se alteró `48609818`; no se modificó ni relanzó P17. La cadena de ejecución no reside en el box.
