# Entrega 3: modelo avanzado, confiabilidad y política de mantenimiento

Reporte final entregado: [`entregables-finales/Reto2_Flota_Reporte_Final.pdf`](../../entregables-finales/Reto2_Flota_Reporte_Final.pdf). Integra las tres entregas en detalle (13 páginas más anexos).
Presentación para gerencia: [`presentacion/presentacion_gerencia.pdf`](presentacion/presentacion_gerencia.pdf).

[`reporte/entrega3.pdf`](reporte/entrega3.pdf) es la versión que regenera `reporte/build_report.py` desde `results/` (7 páginas de cuerpo más 2 de anexos), con las mismas cifras.

## Contenido

| Actividad | Dónde | Qué hace |
|---|---|---|
| Experimentos | [`run_week3.py`](run_week3.py) | Etapas `train`, `val` y `test` (ver abajo) |
| 3.1 Modelo avanzado | `src/models.py` (`TransformerNet`) | Codificador Transformer con codificación posicional sinusoidal y token de máquina; L ∈ {24, 72} |
| 3.2 Incertidumbre y calibración | `src/calibration.py`, `run_week3.py` | Ensamble de 5 CNN-LSTM, MC Dropout (30 pasadas), temperatura y Platt comparados fuera de muestra, Brier y ECE |
| 3.3 Interpretabilidad | `src/interpret.py` | Integrated Gradients por canal y hora, por componente |
| 3.4 Política | `src/policy.py` | Simulación de las tres políticas, umbral elegido en validación, calendario, sensibilidad |
| 3.5 Comunicación | [`make_figures.py`](make_figures.py), [`reporte/build_report.py`](reporte/build_report.py) | Figuras y PDF; todas las cifras se leen de `results/` |

## Protocolo: el conjunto de prueba se usa una sola vez

```bash
python entrega3/run_week3.py train   # entrena 5 CNN-LSTM (semillas 14-18) y 2 Transformer (L = 24, 72); ~15 min en GPU
python entrega3/run_week3.py val     # solo train/val; escribe results/decisions.json
python entrega3/run_week3.py test    # lee decisions.json sin modificarlo; guarda su SHA-256 en results/test_access.json
python entrega3/make_figures.py
python entrega3/reporte/build_report.py
```

- **`val`** nunca carga `test.parquet`. Ahí se decide todo:
  - la L del Transformer (por PR-AUC);
  - el calibrador de cada modelo (por log-verosimilitud fuera de muestra: se ajusta en septiembre y se evalúa en octubre, y al revés);
  - θ y k de la política de cada modelo (mínimo costo);
  - el modelo de deep learning elegido (mínimo costo; empate → mayor PR-AUC);
  - los intervalos del calendario por componente (con las fallas de entrenamiento y validación);
  - las mismas decisiones para cada escenario de sensibilidad.
- **`test`** se niega a correr sin `decisions.json`.

Al reproducir, si las decisiones recalculadas en `val` son idénticas a las congeladas, `decisions.json` no se reescribe (su SHA-256 sigue coincidiendo con el registrado). `test` conserva la fecha de la evaluación original y anota `ultima_reproduccion`. Los CSV se escriben con LF y el PDF es determinista: después de `python reproduce.py`, `git status` solo debe mostrar `test_access.json`.

Los pesos de los 7 modelos (`results/runs/*/model.pt`, < 1 MB en total) están versionados, así que `val` y `test` se reproducen sin reentrenar. Las predicciones intermedias van en `data/interim/preds/` (no versionadas).

## Resultados en prueba (nov–dic 2015, 121 fallas)

| Política | Costo anual | Ahorro vs operar hasta la falla | Fallas evitadas | Falsas alarmas / semana |
|---|---|---|---|---|
| Operar hasta la falla | 10.87 M | — | 0 / 121 | — |
| Reemplazo por calendario (3 000 por reemplazo) | 8.37 M | 23 % | 68 / 121 | — |
| **Alertas del Transformer (θ = 0.307, k = 3)** | **2.22 M** | **80 %** | **121 / 121** | **1.5** |
| Cota: predictor perfecto | 2.17 M | 80 % | 121 / 121 | 0 |

| Modelo | PR-AUC val | PR-AUC prueba | F1 macro prueba |
|---|---|---|---|
| Regresión logística | 0.858 | 0.861 | 0.954 |
| LightGBM | 0.999 | 0.999 | 0.994 |
| CNN-LSTM | 0.993 | 0.996 | 0.960 |
| Ensamble CNN-LSTM (5) | 0.994 | 0.997 | 0.958 |
| Transformer (L = 72), elegido | 0.999 | 0.996 | 0.911 |

Cifras exactas en `results/metrics_test.csv`, `results/policy_costs_test.csv` y `results/sensitivity_*_test.csv`.

## Decisiones y supuestos

- **Política del modelo.** Se interviene en la hora t si p ≥ θ durante k horas seguidas. La intervención cubre (t, t + 24 h]: una falla en esa ventana se evita y cuesta 3 000; sin falla, es una falsa alarma (600). No se lanza otra intervención en la máquina mientras la ventana está abierta.
- **Calendario.** Cada componente se cambia al llegar a la edad T_c, además de los reemplazos existentes. Una falla con edad > T_c se evita. Costo por reemplazo: 3 000 en el caso base y 600 como cota favorable. Es una simulación optimista para el calendario.
- **Anualización.** ×8 760 / 1 463 h (ventana en que se cuentan las fallas del periodo), la misma para las tres políticas.
- **Sensibilidad.** R = C_f / C_fa ∈ {6, …, 100} (con umbral y calendario re-elegidos en validación para cada R) y variación de una vía de cada costo.
- **Hardware.** Entrenado en CUDA (RTX 4050). Las Entregas 1 y 2 se corrieron en MPS (Apple M3). La GPU no es bit a bit determinista.
