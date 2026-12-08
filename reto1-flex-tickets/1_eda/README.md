# Parte 1 · Análisis exploratorio

| Archivo | Contenido |
|---|---|
| [`notebooks/EDA_Flex.ipynb`](notebooks/EDA_Flex.ipynb) | EDA de la hoja `Data` (tickets crudos) y de la hoja `2024` (resumen de downtime): estadística descriptiva, relación entre ambos archivos, variables univariadas y multivariadas, calidad de datos (faltantes, duplicados, ceros, constantes, outliers) y conclusiones |
| [`reporte/Analisis_Propuesto.pdf`](reporte/Analisis_Propuesto.pdf) (y `.md`) | Análisis sugerido (variable dependiente e independientes, métodos) y preguntas para el socio formador |

Las respuestas obtenidas en la sesión con Flex están en [`../docs/Preguntas_Socio_Formador.md`](../docs/Preguntas_Socio_Formador.md). El análisis propuesto se implementó en la [parte 3](../3_prediccion_fallas/README.md).

## Hallazgos

- **Volumen.** 11,150 tickets y 42 columnas en el crudo, y 10,167 eventos de downtime en el procesado. El 99.9 % de los folios `REQ-` del procesado aparecen en el crudo.
- **Calidad.**
  - `Assigned to`, `Tickets found`, `Total repair time` y `Time of response` están 100 % vacías.
  - Los campos de clasificación de falla tienen entre 12 % y 46 % de faltantes.
- **Downtime.** Muy sesgado a la derecha, con valores de 0 en el 55.8 % de los tickets. Según el socio, un 0 es una medición muy corta, no un dato faltante.
- **Equipos.** 878 equipos con una mediana de 3 tickets por equipo. Las inyectoras (IMM) concentran el 48 % de los tickets, y el downtime cambia según el tipo y la marca del equipo.

## Reproducir

Desde `reto1-flex-tickets/`, con los Excel en `data/raw/`:

```bash
python -m jupyter nbconvert --to notebook --execute --output-dir data/interim/notebooks 1_eda/notebooks/EDA_Flex.ipynb
```

El notebook se versiona **sin salidas**, porque estas muestran texto de tickets y nombres de equipos de Flex. La copia ejecutada queda en `data/interim/notebooks/`, que no se versiona. El notebook lee los datos con `src.data`, que reemplaza los nombres de `Requested for` por seudónimos.
