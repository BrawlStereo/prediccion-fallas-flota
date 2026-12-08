# Retos de Machine Learning y Deep Learning: mantenimiento predictivo

Repositorio del equipo para los dos retos del curso *Machine Learning y Deep Learning* (Tec de Monterrey, 7.º semestre). Los dos retos atacan la misma pregunta, **predecir fallas de máquinas**, con datos muy distintos:

| Reto | Datos | Qué se construyó | Carpeta |
|---|---|---|---|
| **1 · Flex** | Tickets reales de mantenimiento correctivo del área de Moldeo (Excel del socio formador, no versionado) | EDA, clasificador de texto de la nota de cierre a la pieza intervenida (columna Q → AB) y modelo de riesgo de falla por equipo a 7 días | [`reto1-flex-tickets/`](reto1-flex-tickets/README.md) |
| **2 · Predicción de fallas en una flota** | *Microsoft Azure Predictive Maintenance* (público, simulado): telemetría horaria de 100 máquinas | Línea base, modelos secuenciales (GRU, TCN, CNN-LSTM, Transformer), calibración, interpretabilidad y política de mantenimiento con costos | [`reto2-prediccion-fallas/`](reto2-prediccion-fallas/README.md) |

**Equipo:** Baltazar Servín, Diana Delgado, Braulio Antero.

**Entregables finales** (presentación y reportes en PDF): [`entregables-finales/`](entregables-finales/README.md).

## Resultados en una línea

- **Reto 1.**
  - *Mapeo Q → AB:* 53.1 % de accuracy y 73.1 % de top-3 accuracy.
  - *Riesgo de falla:* de los 10 equipos con mayor riesgo cada día, el 75 % falla en la semana siguiente (8 % al azar). Ver el [reporte](entregables-finales/Reto1_Flex_Reporte_Final.pdf).
- **Reto 2.** La política de alertas evita las 121 fallas del periodo de prueba con 1.5 falsas alarmas por semana. Estima un ahorro anual del 80 % frente a operar hasta la falla. Ver el [reporte final](entregables-finales/Reto2_Flota_Reporte_Final.pdf).

## Estructura

```
README.md
entregables-finales/         Presentación final y reporte final de cada reto (PDF)
docs/                        Material del curso compartido (guía de EDA con sus figuras)
reto1-flex-tickets/          Reto 1: README, código (src/), EDA, mapeo Q -> AB y predicción de fallas
reto2-prediccion-fallas/     Reto 2: README, enunciado, código (src/), entregas 1-3 y reportes
```

Cada reto es independiente: tiene su propio `requirements.txt`, su `reproduce.py` y su carpeta `src/`. Los comandos de cada README se ejecutan **desde la carpeta del reto**. Ambos usan Python 3.12 y pueden compartir un mismo entorno virtual:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    macOS/Linux: source .venv/bin/activate
pip install -r reto1-flex-tickets/requirements.txt -r reto2-prediccion-fallas/requirements.txt
```

## Datos

- **Reto 1.** Los Excel de Flex contienen nombres de empleados, y su confidencialidad no está confirmada con el socio. Por eso **no se versionan**: hay que copiarlos en `reto1-flex-tickets/data/raw/` (ver su [README](reto1-flex-tickets/data/raw/README.md)).
- **Reto 2.** El conjunto es público y está incluido en `reto2-prediccion-fallas/data/raw/`.
