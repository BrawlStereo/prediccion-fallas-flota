# Parte 3 · Predicción de fallas por equipo (solución)

Implementa el análisis propuesto en la parte 1. Al cierre de cada día, estima para cada equipo la probabilidad de que tenga al menos un ticket de mantenimiento correctivo en los próximos 7 días. Reporte final: [`entregables-finales/Reto1_Flex_Reporte_Final.pdf`](../../entregables-finales/Reto1_Flex_Reporte_Final.pdf) (lo genera `reporte/build_report.py`).

| Archivo | Contenido |
|---|---|
| [`run_failure_prediction.py`](run_failure_prediction.py) | Etapas `val` (elige y congela) y `test` (evalúa una sola vez) |
| [`make_figures.py`](make_figures.py) | Figuras en `figures/` |
| [`reporte/build_report.py`](reporte/build_report.py) | Genera el PDF a partir de `results/` y `figures/` |
| `results/` | Métricas de validación y prueba, búsqueda de hiperparámetros, importancia de variables, horizontes, regresión, `decisions.json` y `test_access.json` |

El código del panel y de las variables está en [`../src/failures.py`](../src/failures.py).

## Planteamiento

- **Falla.** Un ticket correctivo válido: sin cancelados ni borradores, sin folios repetidos y con equipo. Son 11,060 tickets de 876 equipos.
- **Unidad.** Cada par (equipo, día). La etiqueta es y = 1 si el equipo tiene al menos un ticket en los días t+1 a t+7.
- **Variables.** 14 numéricas más el tipo de equipo, todas causales (solo usan tickets con fecha ≤ t):
  - tickets en el día, en 7, 30 y 90 días, y acumulados;
  - días desde el último ticket y desde el primero;
  - downtime y tiempo de reparación de los últimos 30 días;
  - tasa de fallas de su tipo de equipo;
  - carga de toda la flota y día de la semana.

  Se comprobó que las variables del día t no cambian si se borran los tickets posteriores.
- **Partición temporal.** Entrenamiento ene–dic 2025, validación ene–abr 2026 y prueba may–ago 2026. Cada conjunto deja fuera sus últimos 7 días, para que ninguna etiqueta dependa del conjunto siguiente.
- **Modelos.** Los de la propuesta: regresión logística, Random Forest y LightGBM (gradient boosting), con pesos de clase balanceados. Se comparan contra la heurística de ordenar los equipos por sus tickets de los últimos 30 días. La búsqueda de hiperparámetros tuvo un presupuesto declarado (9 configuraciones) y se eligió por PR-AUC en validación.

## Resultados en prueba

| Modelo | PR-AUC val | PR-AUC prueba | % que falla, top-10 diario | % que falla, top-25 diario |
|---|---|---|---|---|
| Heurística (tickets 30 días) | 0.361 | 0.399 | 74 % | 60 % |
| **Regresión logística (elegida)** | **0.419** | **0.447** | **75 %** | **63 %** |
| Random Forest | 0.402 | 0.442 | 75 % | 63 % |
| LightGBM | 0.409 | 0.441 | 75 % | 62 % |

Tasa base en prueba: 0.083 (en promedio, 73 de 876 equipos fallan en los 7 días siguientes).

- **Horizonte.** Con 1, 3, 7, 14 y 30 días el modelo siempre supera a la heurística. A más días, más fácil es acertar: con N = 30, el 96 % de los 25 equipos de mayor riesgo falla en el mes.
- **Por tipo de equipo.** Funciona bien en inyectoras (PR-AUC 0.64 contra una tasa base de 0.36) y apenas mejora el azar en periféricos con pocas fallas.
- **Regresión de días hasta la siguiente falla (tope de 60 días).** Ningún modelo supera a la mediana por tipo de equipo (12.1 días de error medio en prueba).

## Reproducir

Desde `reto1-flex-tickets/`:

```bash
python 3_prediccion_fallas/run_failure_prediction.py val    # ~2 min; escribe results/decisions.json
python 3_prediccion_fallas/run_failure_prediction.py test   # aplica las decisiones congeladas
python 3_prediccion_fallas/make_figures.py
python 3_prediccion_fallas/reporte/build_report.py
```

`test_access.json` guarda el SHA-256 de `decisions.json` y la fecha de la evaluación original. Si `val` se vuelve a correr y las decisiones salen idénticas, no reescribe el archivo.
