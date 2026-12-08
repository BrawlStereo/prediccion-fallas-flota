# Parte 2 · Mapeo de la columna Q a la columna AB

Clasificar el texto de cierre del técnico, columna Q (`Work Description (Close Details)`, en español), en la categoría de la columna AB (`Dispositivo`, pieza o tipo de intervención, en inglés).

| Archivo | Contenido |
|---|---|
| [`run_mapping.py`](run_mapping.py) | Pipeline reproducible (usa `src/text.py` y `src/mapping.py`). Escribe `results/` |
| [`notebooks/Mapping_Q_to_AB.ipynb`](notebooks/Mapping_Q_to_AB.ipynb) | Desarrollo completo: limpieza, normalización de etiquetas, modelos, ajuste, resultados y función de predicción |
| [`notebooks/Mapping_Head_Tail.ipynb`](notebooks/Mapping_Head_Tail.ipynb) | Experimento con etiquetas frecuentes (SVM) y poco frecuentes (vecinos más cercanos), con tres variantes de ruteo |
| [`reporte/Reporte_Mapeo.pdf`](reporte/Reporte_Mapeo.pdf) (y `.md`) | Reporte del entregable |
| `figures/` | Figuras del reporte |
| `results/` | `comparacion_modelos.csv`, `accuracy_por_frecuencia.csv`, `f1_por_etiqueta.csv`, `resumen.json` |

## Resultados (test, 1,023 tickets)

| Modelo | Accuracy | Top-3 accuracy | Macro-F1 |
|---|---|---|---|
| Etiqueta más frecuente | 0.185 | 0.185 | 0.002 |
| Naive Bayes, palabras | 0.473 | 0.671 | 0.160 |
| Regresión logística, palabras | 0.487 | 0.692 | 0.147 |
| SVM, palabras | 0.506 | 0.696 | 0.197 |
| SVM, caracteres | 0.527 | 0.717 | 0.239 |
| SVM, palabras + caracteres | 0.520 | 0.716 | 0.231 |
| **SVM, palabras + caracteres (ajustado, C = 0.3)** | **0.531** | **0.731** | **0.226** |

- **Exactitud por frecuencia.** El modelo acierta el 70 % en las etiquetas con 50 tickets o más, y casi nunca en las que tienen menos de 10.
- **Etiquetas raras.** Dividir el problema en etiquetas frecuentes y poco frecuentes no supera al SVM base, ni con las tres mejoras de ruteo.

## Reproducir

Desde `reto1-flex-tickets/`:

```bash
python 2_mapeo_q_ab/run_mapping.py    # ~5 min la primera vez (lectura del Excel); reproduce exactamente la tabla anterior
```

Las predicciones para los 3,377 tickets sin etiqueta incluyen el texto de cada ticket. Por eso se guardan en `data/interim/`, que no se versiona.

Los notebooks se versionan **sin salidas**, porque estas muestran texto de los tickets. Para verlos ejecutados, corre `python reproduce.py --notebooks` desde `reto1-flex-tickets/`; las copias quedan en `data/interim/notebooks/`.

Se verificó que funcionan en la nueva estructura, con scikit-learn 1.9 en lugar de la 1.6 original:
- **`Mapping_Q_to_AB`.** Todas las cifras coinciden con el reporte. Solo cambia el orden de algunas etiquetas empatadas en el `classification_report`.
- **`Mapping_Head_Tail`.** Solo las filas con umbral 30 difieren, en ±0.003, por empates entre vecinos más cercanos. Las configuraciones ganadoras y las conclusiones son las mismas.
