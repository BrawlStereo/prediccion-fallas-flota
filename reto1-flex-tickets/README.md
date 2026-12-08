# Reto 1 · Flex: tickets de mantenimiento del área de Moldeo

Proyecto con el socio formador **Flex** (planta GDL B7). Los datos son los tickets de mantenimiento correctivo del área de Moldeo, de enero 2025 a agosto 2026: inyectoras (IMM), robots, secadores, termorreguladores y otros periféricos.

**Objetivo del socio:** *"quieren poder predecir las fallas de las máquinas"* (pregunta 1.1 de [`docs/Preguntas_Socio_Formador.md`](docs/Preguntas_Socio_Formador.md)).

**Equipo:** Baltazar Servín, Diana Delgado, Braulio Antero.

## Contenido

| Parte | Qué resuelve | Carpeta | Documento |
|---|---|---|---|
| 1. Análisis exploratorio | EDA de los dos archivos, propuesta de análisis y preguntas al socio | [`1_eda/`](1_eda/README.md) | [`Analisis_Propuesto.pdf`](1_eda/reporte/Analisis_Propuesto.pdf) |
| 2. Mapeo Q → AB | Clasificador de texto: de la nota de cierre del técnico (columna Q) a la pieza o tipo de intervención (columna AB) | [`2_mapeo_q_ab/`](2_mapeo_q_ab/README.md) | [`Reporte_Mapeo.pdf`](2_mapeo_q_ab/reporte/Reporte_Mapeo.pdf) |
| 3. Predicción de fallas | **Solución:** riesgo de falla de cada equipo en los próximos 7 días (el análisis propuesto en la parte 1) | [`3_prediccion_fallas/`](3_prediccion_fallas/README.md) | [`Reporte_Prediccion_Fallas.pdf`](3_prediccion_fallas/reporte/Reporte_Prediccion_Fallas.pdf) |

Los enunciados de las partes 1 y 2 están en [`docs/Enunciados.md`](docs/Enunciados.md).

## Resultados principales

**1. Análisis exploratorio.**
- **Volumen.** 11,150 tickets de 878 equipos, con una mediana de solo 3 tickets por equipo.
- **Calidad.** Cuatro columnas están 100 % vacías, y `Downtime` vale 0 en el 55.8 % de los tickets.
- **Concentración.** Las inyectoras (IMM) concentran el 48 % de los tickets.
- **Propuesta.** Con esto se propuso predecir *si un equipo fallará en los próximos N días*, con variables de tipo de equipo y de historial de fallas.

**2. Mapeo Q → AB.**
- **Etiquetas.** Se normalizaron de 519 a 337.
- **Modelo.** SVM lineal sobre TF-IDF de palabras y de caracteres.
- **Desempeño.** 53.1 % de accuracy y 73.1 % de top-3 accuracy en test, contra 18.5 % del modelo que siempre predice la etiqueta más frecuente.
- **Límite.** Las etiquetas con pocos tickets casi nunca se aciertan. Dividir el problema en etiquetas frecuentes y poco frecuentes no mejoró el resultado.

**3. Predicción de fallas.** Prueba de mayo a agosto 2026, evaluada una sola vez con las decisiones congeladas en validación.

| | Tasa base (al azar) | Heurística: más tickets en 30 días | **Regresión logística (elegida)** |
|---|---|---|---|
| PR-AUC, falla en los próximos 7 días | 0.083 | 0.399 | **0.447** |
| De los 10 equipos con mayor riesgo cada día, % que falla en la semana | 8 % | 74 % | **75 %** |
| De los 25 equipos con mayor riesgo cada día, % que falla en la semana | 8 % | 60 % | **63 %** |

- **Uso recomendado.** El modelo sirve para **priorizar inspecciones**, sobre todo de inyectoras (PR-AUC de 0.64 en IMM). No anticipa todas las fallas: una lista diaria de 50 equipos cubre el 38 % de los que fallan.
- **Regresión.** Predecir *cuándo* volverá a fallar un equipo no supera a la mediana por tipo de equipo (12.1 días de error medio).
- **Límite principal.** Solo hay historial de tickets: no hay sensores, horas de operación ni mantenimiento preventivo.

## Estructura

```
README.md
requirements.txt
reproduce.py                 Regenera resultados, figuras y el reporte de la parte 3
data/
  raw/                       Excel de Flex (NO versionados; ver data/raw/README.md)
  interim/                   Caché seudonimizada, modelos y predicciones (no versionados)
docs/
  Enunciados.md              Instrucciones de los entregables
  Preguntas_Socio_Formador.md  Preguntas y respuestas de la sesión con Flex
src/                         Código compartido
  data.py                    Carga de los Excel, seudonimización de nombres, limpieza de tickets
  text.py                    Limpieza del texto (Q) y normalización de etiquetas (AB)
  mapping.py                 Modelos del mapeo Q -> AB
  failures.py                Panel equipo-día, variables causales, etiquetas y métricas de la lista diaria
1_eda/                       Notebook del EDA y documento de análisis propuesto + preguntas
2_mapeo_q_ab/                Script reproducible, notebooks, figuras, resultados y reporte del mapeo
3_prediccion_fallas/         Script con etapas val/test, figuras, resultados y reporte de la solución
```

## Reproducir

Requiere Python 3.12 y los dos Excel de Flex en `data/raw/`. Desde esta carpeta:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python reproduce.py               # mapeo + predicción de fallas + figuras + reporte (~8 min)
python reproduce.py --notebooks   # además ejecuta los notebooks del EDA y del mapeo (copias en data/interim/notebooks/)
```

`2_mapeo_q_ab/run_mapping.py` reproduce exactamente las cifras del reporte de mapeo (misma semilla y partición).

## Privacidad de los datos

- **Excel fuera del repositorio.** Los archivos de Flex contienen nombres de empleados (`Requested for`), y la confidencialidad no está confirmada (pregunta 10.1 al socio). Por eso no se suben al repositorio.
- **Seudonimización.** `src/data.py` reemplaza los nombres por seudónimos al cargar, y todo el código lee los datos a través de ese módulo.
- **Notebooks sin salidas.** Los notebooks se versionan sin salidas, porque estas muestran texto de los tickets, nombres de equipos y folios. Para verlos ejecutados, corre `python reproduce.py --notebooks` (las copias quedan en `data/interim/notebooks/`, que no se versiona) o ábrelos en Jupyter con los Excel en `data/raw/`. **No subas versiones con salidas.**
- **Lo que sí se versiona.** Código, README, resultados agregados (métricas, tablas y figuras) y los reportes del equipo. Los reportes incluyen algunos ejemplos de texto de tickets. Antes de hacer público el repositorio, conviene confirmar con Flex qué se puede mostrar.
