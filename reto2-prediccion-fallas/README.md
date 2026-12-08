# Reto 2 · Predicción de fallas en una flota de máquinas

Proyecto del curso *Machine Learning y Deep Learning*. Es un sistema de alerta temprana que estima, para cada máquina y cada hora, si fallará en las próximas 24 h y qué componente fallará. Además, traduce esa predicción a una política de mantenimiento con impacto económico. Se usa el conjunto *Microsoft Azure Predictive Maintenance*.

**Equipo:** Baltazar Servin, Diana Delgado, Braulio Antero.

## Resultado final (conjunto de prueba, nov–dic 2015)

La política de alertas basada en un codificador Transformer evitaría las **121 fallas** del periodo con **1.5 falsas alarmas por semana** en toda la flota. El costo anual estimado es **2.22 M** frente a 10.87 M de operar hasta la falla (**ahorro de 80 %**) y 8.37 M del reemplazo por calendario. Todas las decisiones se tomaron en validación; prueba se usó una sola vez. Detalle en el [reporte final](../entregables-finales/Reto2_Flota_Reporte_Final.pdf) y en la [presentación para gerencia](entrega3/presentacion/presentacion_gerencia.pdf).

## Entregas

| Entrega | Contenido | Carpeta | Reporte |
|---|---|---|---|
| 1 | Integración de datos, etiquetado y línea base (1.1–1.5) | [`entrega1/`](entrega1/README.md) | [`entrega1.pdf`](entrega1/reporte/entrega1.pdf) |
| 2 | Modelos secuenciales de deep learning (2.1–2.4) | [`entrega2/`](entrega2/README.md) | [`entrega2.pdf`](entrega2/reporte/entrega2.pdf) |
| 3 | Transformer, incertidumbre, calibración, interpretabilidad, política y evaluación final (3.1–3.5) | [`entrega3/`](entrega3/README.md) | [**`Reto2_Flota_Reporte_Final.pdf`**](../entregables-finales/Reto2_Flota_Reporte_Final.pdf) (reporte final, integra las tres entregas) · [`presentacion_gerencia.pdf`](entrega3/presentacion/presentacion_gerencia.pdf) |

## Reproducir

Requiere Python 3.12. Desde esta carpeta (`reto2-prediccion-fallas/`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# GPU NVIDIA (opcional, recomendado para --retrain):
#   pip install torch --index-url https://download.pytorch.org/whl/cu124

python reproduce.py              # tablas -> predicciones (pesos versionados) -> val -> test -> figuras -> PDF   (~15 min)
python reproduce.py --retrain    # además reentrena los modelos de la Entrega 3                                (~20 min más con GPU)
python reproduce.py --all        # además re-ejecuta las Entregas 1 y 2 completas                               (horas)
```

- `reproduce.py` regenera `entrega3/results/`, `entrega3/figures/` y `entrega3/reporte/entrega3.pdf` (la versión del reporte que produce `build_report.py`). `../entregables-finales/Reto2_Flota_Reporte_Final.pdf` es la versión entregada, que integra las tres entregas con todo detalle a partir de los mismos resultados.
- `requirements-lock.txt` fija las versiones exactas con que se generaron los resultados.
- Las semillas están fijas: 42 en la línea base y 14–18 en deep learning.
- El cómputo en GPU no es bit a bit determinista: si se reentrena, las métricas pueden variar en la tercera cifra decimal.
- En macOS, LightGBM necesita OpenMP: `brew install libomp`.

## Estructura

```
README.md
PROJECT.md               Enunciado del proyecto
requirements.txt
reproduce.py             Regenera las cifras del reporte final
data/
  raw/                   CSV originales (PdM_*.csv)
  interim/               Tablas y predicciones generadas (no versionadas)
src/                     Código compartido entre entregas
  data.py                Carga de datos, constantes y partición temporal
  pipeline.py            CSV -> data/interim/{train,val,test}.parquet (variables y etiquetas)
  labels.py              Etiquetas binaria y multiclase (H = 24 h)
  features.py            Variables de la línea base
  baselines.py           Regresión logística y LightGBM (protocolo de la Entrega 1)
  metrics.py             PR-AUC, ROC-AUC, recall con precisión >= 0.80, F1 por clase, tiempo de anticipación
  windows.py             Tensor de entrada (ventanas de L horas, normalización, entradas estáticas)
  models.py              GRU, TCN, CNN-LSTM y Transformer con dos salidas
  train.py               Pérdida combinada, desbalance, entrenamiento con early stopping, MC Dropout
  calibration.py         Temperature scaling, Platt, Brier, ECE, diagramas de confiabilidad
  interpret.py           Integrated Gradients
  policy.py              Simulación de las políticas de mantenimiento y costos
  plots.py               Estilo de figuras
entrega1/  entrega2/  entrega3/   Notebooks o scripts, figuras, resultados y reporte de cada entrega
```

La guía de EDA del curso está en [`../docs/EDA_Guide.md`](../docs/EDA_Guide.md).

## Datos

Microsoft. *Azure Predictive Maintenance* (Azure AI Gallery). Conjunto público y simulado, incluido en `data/raw/`: `PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_maint.csv`, `PdM_failures.csv` y `PdM_machines.csv`.
