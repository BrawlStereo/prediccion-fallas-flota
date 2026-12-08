---
title: "Propuesta de Análisis y Preguntas al Socio Formador"
subtitle: "Reto Flex"
author: "Baltazar Servín, Diana Delgado, Braulio Antero"
date: "23 de septiembre de 2026"
lang: es
mainfont: "Helvetica Neue"
geometry: margin=2.5cm
fontsize: 11pt
---

# 1. Análisis propuesto

El análisis propuesto es anticipar cuándo volverá a fallar una máquina, para poder programar mantenimiento preventivo antes del paro en vez de solo reaccionar a él.

**Objetivo:** anticipar la ventana de tiempo en la que una máquina tiene alta probabilidad de volver a
fallar, para priorizar la atención de mantenimiento antes de que ocurra el paro.

**Factibilidad con los datos actuales:** esta pregunta se apoya en `Equipment ID` y `Opened`, ambos prácticamente completos, suficientes para reconstruir el historial de fallas de cada máquina en el tiempo.

Un problema es el volumen de historial por máquina: hay 878 equipos únicos, pero la mediana es de solo 3 tickets por equipo y 25% de los equipos tienen un único ticket registrado, esto es insuficiente para estimar un patrón de falla por máquina individual. Por eso proponemos modelar por tipo de equipo.

- **Variable dependiente (Y):** se probará principalmente como clasificación binaria, "¿fallará este equipo en los próximos N días?", y de forma complementaria como regresión sobre el tiempo hasta la siguiente falla (diferencia entre fechas `Opened` de tickets consecutivos del mismo equipo).

- **Variables independientes (X):** `EQ Type`, `Brand`, `Model`, `Functional area`, tiempo desde la última falla, número de fallas acumuladas, `Repair Time` de la falla anterior, si la última fue correctiva (`Corrective`), y variables temporales (mes, semana).

- **Métodos a probar:**

  - **Clasificación:** Regresión Logística y K-Nearest Neighbors como línea base interpretable, Árboles de Decisión, Random Forest y Gradient Boosting (XGBoost) para capturar relaciones no lineales. Dado el desbalance esperado (pocos casos de "sí falla" en la ventana), se usará `class_weight='balanced'` y se evaluará con precisión, recall y F1 por clase, no solo accuracy.
  
  - **Regresión:** Regresión Lineal como línea base, y Random Forest / Gradient Boosting Regressor para relaciones no lineales, evaluados con MAE y MSE.

# 2. Preguntas para el socio formador

## Sobre el negocio y el objetivo

1. Definir la ventana de predicción que más sirve (¿anticipar con días de margen? ¿con semanas?).

2. ¿Existe ya un programa de mantenimiento preventivo con el que este modelo debería complementarse o compararse?

## Sobre los datos

3. Las columnas `Assigned to`, `Total repair time`, `Tickets found` y `Time of response` del archivo crudo están 100% vacías. ¿Deberían estar pobladas o son campos que ya no se usan?

4. `Downtime` es 0 en cerca del 59% de los tickets del archivo crudo. ¿Un `Downtime` de 0 significa que la máquina no se detuvo, o que el tiempo de paro no se capturó?

5. Los campos de clasificación de falla tienen entre 12% y 46% de valores faltantes. ¿Faltan porque el ticket no requería esa clasificación, o es un vacío de captura que deberíamos imputar?

6. ¿Hay información adicional por equipo que no está en estos archivos y que sería valiosa (antigüedad de la máquina, horas de operación, historial de mantenimiento preventivo programado, costo de refacciones)?