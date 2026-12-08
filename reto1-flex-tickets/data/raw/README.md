# Datos de Flex (no versionados)

Coloca aquí los dos archivos que entregó el socio formador, con estos nombres exactos:

| Archivo | Hoja que se usa | Contenido |
|---|---|---|
| `Clasificacion de Tickets 2021.xlsm` | `Data` (y `Catalogo`) | Tickets crudos de mantenimiento correctivo: 11,150 filas × 42 columnas |
| `Resumen Downtime Current.xlsx` | `2024` | Resumen procesado de eventos de downtime: 10,167 filas × 28 columnas |

## Por qué no están en el repositorio

- La columna `Requested for` contiene **nombres reales de personas** (135 distintos).
- Son datos internos de Flex, y la pregunta de confidencialidad al socio (10.1 en `docs/Preguntas_Socio_Formador.md`) no tiene respuesta todavía.

El código nunca expone esos nombres: `src/data.py` los reemplaza por seudónimos (`persona_001`, …) al cargar, y todos los notebooks y scripts leen los datos a través de ese módulo.

La primera lectura del Excel tarda alrededor de un minuto. Después se guarda una copia seudonimizada en `data/interim/` (tampoco se versiona).
