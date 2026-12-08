# Entregables finales

| Archivo | Contenido |
|---|---|
| [`Presentacion_Final.pdf`](Presentacion_Final.pdf) | Presentación final de los dos retos (36 diapositivas) |
| [`Reto1_Flex_Reporte_Final.pdf`](Reto1_Flex_Reporte_Final.pdf) | Reto 1 · Flex: predicción del riesgo de falla por equipo con el historial de tickets (5 páginas) |
| [`Reto2_Flota_Reporte_Final.pdf`](Reto2_Flota_Reporte_Final.pdf) | Reto 2 · Flota de 100 máquinas (Azure PdM): reporte final que integra las tres entregas |

## De dónde sale cada archivo

- **`Reto1_Flex_Reporte_Final.pdf`.** Lo genera `reto1-flex-tickets/3_prediccion_fallas/reporte/build_report.py` directamente en esta carpeta, a partir de `results/` y `figures/` de esa parte. El reporte del mapeo Q → AB se queda en `reto1-flex-tickets/2_mapeo_q_ab/reporte/`.
- **`Reto2_Flota_Reporte_Final.pdf`.** Es la versión entregada del reporte final. `reto2-prediccion-fallas/entrega3/reporte/build_report.py` regenera una versión más corta (`entrega3.pdf`) con las mismas cifras.
- **`Presentacion_Final.pdf`.** Presentación entregada. La presentación para gerencia del reto 2 está en `reto2-prediccion-fallas/entrega3/presentacion/`.
