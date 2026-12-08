---
title: "Mapeo de la columna Q a la columna AB"
subtitle: "Reto Flex"
author: "Baltazar Servín, Diana Delgado, Braulio Antero"
date: "13 de octubre de 2026"
lang: es
mainfont: "Helvetica Neue"
geometry: margin=2.5cm
fontsize: 11pt
---

# Objetivo

Implementar un algoritmo que reciba el texto de la columna Q (`Work Description (Close Details)`) del archivo `Clasificacion de Tickets 2021.xlsm` y regrese la categoría de la columna AB (`Dispositivo`).

La columna Q es la nota de cierre que escribe el técnico en español (por ejemplo, "se realiza limpieza de husillo") y la columna AB es la pieza o tipo de intervención, capturada a mano en inglés (por ejemplo, `Screw cleaning`).

# 1. Procesamiento

## Datos

De los 11,150 tickets de la hoja `Data`, se usaron los **5,222** que tienen texto en Q y etiqueta en AB. Los 3,377 tickets que tienen texto pero no tienen etiqueta se separaron para clasificarlos al final con el modelo.

## Limpieza del texto (Q)

Las notas tienen faltas de ortografía, acentos inconsistentes y palabras pegadas. A cada texto se le aplicó:

1. Conversión a minúsculas.
2. Eliminación de acentos (`válvula` $\rightarrow$ `valvula`).
3. Eliminación de puntuación y símbolos (se conservan los números, como en `zona 2`).
4. Eliminación de *stopwords* en español (artículos, preposiciones, pronombres).

## Normalización de etiquetas (AB)

La columna AB tenía **519** etiquetas distintas, pero muchas eran la misma categoría escrita de otra forma (`Installation` / `installation`, `Door's switch` / `Door´s switch`, `Can communication` / `Can comunication`). Se normalizaron así:

1. Minúsculas, quitar espacios extra y unificar apóstrofes.
2. Un diccionario de correcciones para errores de dedo, variantes y plurales (`alaignment` $\rightarrow$ `alignment`, `buscan error` $\rightarrow$ `bus can error`, `offsets` $\rightarrow$ `offset`).

Con esto quedaron **337** etiquetas, y el 97.1% de los tickets tiene una etiqueta que coincide con el catálogo oficial de la hoja `Catalogo`. Se conservaron todas las etiquetas, sin agrupar las poco frecuentes.

Las etiquetas están muy desbalanceadas: unas pocas (`operation`, `installation`, `screw cleaning`, `validation`) concentran gran parte de los tickets, mientras que **111 etiquetas aparecen en un solo ticket**.

![Etiquetas de la columna AB antes de normalizar. Izquierda: las 30 más frecuentes. Derecha: número de tickets por etiqueta, ordenadas de mayor a menor (escala logarítmica).](../figures/01_frecuencia_etiquetas.png){width=100%}

## Partición train / test

Se hizo una partición 80/20 estratificada por etiqueta. Las 111 etiquetas con un solo ticket se mandaron completas a train, ya que no es posible evaluarlas.

| Conjunto | Tickets | Etiquetas |
|---|---|---|
| Train | 4,199 | 337 |
| Test | 1,023 | 182 |

# 2. Algoritmo

## Representación del texto

El texto se convierte en números con **TF-IDF**, que asigna a cada término un peso alto si aparece en la nota pero es poco común en el resto de las notas. Se probaron dos variantes:

- **Palabras:** palabras individuales y pares de palabras (1-2 gramas).
- **Caracteres:** fragmentos de 3 a 5 letras. Esta variante es más robusta a las faltas de ortografía, porque `husillocon` comparte casi todos sus fragmentos con `husillo`.

## Modelos comparados

| Modelo | Representación | Clasificador |
|---|---|---|
| Baseline | — | Siempre predice la etiqueta más frecuente |
| NB-palabras | Palabras | Complement Naive Bayes |
| LR-palabras | Palabras | Regresión logística |
| SVM-palabras | Palabras | SVM lineal |
| SVM-caracteres | Caracteres | SVM lineal |
| SVM-palabras+caracteres | Ambas | SVM lineal |

## Ajuste de hiperparámetros

Al modelo SVM con palabras y caracteres se le ajustaron el parámetro de regularización `C` (0.3, 1, 3) y el balanceo de clases (`None`, `balanced`) con validación cruzada de 3 particiones sobre train, optimizando macro-F1. La mejor combinación fue `C = 0.3` sin balanceo.

## Modelo final

El modelo ajustado se reentrenó con todos los tickets etiquetados y se envolvió en la función `predecir_dispositivo(texto, top_k)`, que recibe el texto crudo de la columna Q y regresa la etiqueta de la columna AB, o las `k` etiquetas más probables.

# 3. Resultados

## Comparación de modelos

Métricas sobre el conjunto de test:

| Modelo | Accuracy | Top-3 accuracy | Macro-F1 |
|---|---|---|---|
| Baseline | 0.185 | 0.185 | 0.002 |
| NB-palabras | 0.473 | 0.671 | 0.160 |
| LR-palabras | 0.487 | 0.692 | 0.147 |
| SVM-palabras | 0.506 | 0.696 | 0.197 |
| SVM-caracteres | 0.527 | 0.717 | 0.239 |
| SVM-palabras+caracteres | 0.520 | 0.716 | 0.231 |
| **SVM-palabras+caracteres (ajustado)** | **0.531** | **0.731** | **0.226** |

- **Accuracy:** porcentaje de tickets con la etiqueta correcta.
- **Top-3 accuracy:** porcentaje de tickets donde la etiqueta correcta está entre las 3 más probables.
- **Macro-F1:** promedio del F1 de cada etiqueta, donde todas pesan igual.

El modelo final acierta la etiqueta exacta en el **53.1%** de los casos, contra 18.5% del baseline, y en el **73.1%** de los casos la etiqueta correcta está entre sus 3 primeras opciones. Los modelos con fragmentos de caracteres superan a los que solo usan palabras.

![Comparación de los modelos en el conjunto de test.](../figures/02_comparacion_modelos.png){width=100%}

## Desempeño por etiqueta

Las etiquetas frecuentes y con vocabulario claro se clasifican bien, por ejemplo `screw cleaning` (F1 = 0.91), `lubrication` (0.85), `alignment` (0.77) e `installation` (0.73). Las etiquetas genéricas tienen un desempeño bajo, como `validation` (0.33), `reset` (0.24) y `software` (0.24).

En la matriz de confusión se observa que la mayoría de los errores se concentran en las columnas de `operation` y `validation`. Por ejemplo, 16 tickets de `validation` se clasificaron como `operation`. Las etiquetas de piezas concretas, como `screw cleaning`, `nozzle heater` o `lubrication`, casi no se confunden entre sí.

![Matriz de confusión de las 15 etiquetas más frecuentes en test. Las filas son la etiqueta real y las columnas la predicción; el número es el conteo de tickets y el color, la proporción de la fila.](../figures/03_matriz_confusion.png){width=95%}

## Desempeño según la frecuencia de la etiqueta

Los tickets de test se agruparon según cuántos tickets tiene su etiqueta en todo el dataset:

| Tickets de la etiqueta | Accuracy |
|---|---|
| 2-4 | 0.056 |
| 5-9 | 0.182 |
| 10-49 | 0.362 |
| 50+ | 0.696 |

Entre más ejemplos tiene una etiqueta, mejor la clasifica el modelo. Las etiquetas con menos de 10 tickets casi nunca se aciertan.

## Ejemplos de predicción

| Texto (columna Q) | Top 3 predicciones |
|---|---|
| se realiza limpieza de husillo con purga | screw cleaning, air in water system, door's switch |
| se cambia resistencia de la boquilla, queda calentando | nozzle heater, reset, operation |
| se restablece alarma de comunicacion can y queda trabajando | can communication, bus can error, electrical connector |
| se cambia manguera de aire del robot por fuga | air hose, y axis hose, bus can error |
| se ajusta micro de la puerta de seguridad | door's switch, security door, pokayoke |

# 4. División en etiquetas frecuentes y poco frecuentes

## Idea

Como el modelo falla en las etiquetas con pocos tickets, se probó dividir el problema en dos grupos según cuántos tickets tiene cada etiqueta en train:

- **Frecuentes:** se clasifican con el mismo SVM, reentrenado solo con estas etiquetas.
- **Poco frecuentes:** se clasifican con **vecinos más cercanos**: se busca el ticket de train más parecido (similitud coseno sobre TF-IDF de caracteres) y se regresa su etiqueta. Esto funciona aunque la etiqueta tenga un solo ejemplo.

La entrada sigue siendo solo la columna Q, y se usa la misma partición train/test, para que los resultados sean comparables.

## Ruteo

Al predecir un ticket nuevo no se sabe a qué grupo pertenece, así que el modelo tiene que decidirlo a partir del texto. Para esto, al SVM se le agrega una clase extra, `__rare__`, que agrupa todos los tickets de etiquetas poco frecuentes. Si el SVM predice una etiqueta frecuente, esa es la respuesta; si predice `__rare__`, el ticket se manda a vecinos cercanos.

Se probaron umbrales de 5, 10, 20 y 30 tickets para considerar una etiqueta como frecuente:

| Umbral | Etiquetas frecuentes | Etiquetas poco frecuentes | Tickets de test poco frecuentes |
|---|---|---|---|
| 5 | 114 | 223 | 68 |
| 10 | 74 | 263 | 129 |
| 20 | 37 | 300 | 259 |
| 30 | 25 | 312 | 335 |

## Resultados

Ninguna combinación supera al modelo base. La mejor (umbral 5, 5 vecinos) obtiene **51.2%** de accuracy y 67.7% de top-3 accuracy, contra 53.1% y 73.1% del SVM base. Entre más alto el umbral, peor el resultado.

Para entender por qué, se evaluó cada pieza por separado:

| Umbral | Frecuentes: SVM base | Frecuentes: SVM solo frecuentes | Poco frecuentes: SVM base | Poco frecuentes: vecinos | Total con ruteo perfecto |
|---|---|---|---|---|---|
| 5 | 0.564 | 0.563 | 0.059 | 0.309 | 0.546 |
| 10 | 0.589 | 0.598 | 0.124 | 0.341 | 0.566 |
| 20 | 0.623 | 0.652 | 0.259 | 0.363 | 0.579 |
| 30 | 0.658 | 0.690 | 0.269 | 0.337 | 0.575 |

- Reentrenar el SVM solo con etiquetas frecuentes las mejora un poco (con umbral 20 o 30).
- Vecinos cercanos acierta más que el SVM base en las etiquetas poco frecuentes.
- Si se supiera de antemano a qué grupo pertenece cada ticket (ruteo perfecto), el sistema llegaría a ~58%.

El problema es el ruteo. La clase `__rare__` mezcla cientos de etiquetas distintas y no tiene un vocabulario propio, así que el SVM no aprende a reconocerla. Por ejemplo, con umbral 10 solo el 31% de los tickets que manda a vecinos cercanos son realmente poco frecuentes, y deja pasar la mitad de los que sí lo son. Un ruteo por confianza (mandar a vecinos cercanos los tickets donde el SVM tiene un puntaje bajo) fue todavía peor.

![Izquierda: accuracy total según el umbral y la forma de rutear. Derecha: accuracy dentro de cada grupo de etiquetas.](../figures/04_division_frecuentes_raras.png){width=100%}

## Mejoras al ruteo

Se probaron tres formas de rutear mejor, eligiendo sus parámetros con validación cruzada sobre train:

1. **Probabilidades:** en vez de una decisión dura, la probabilidad de `__rare__` se reparte entre las etiquetas poco frecuentes según los vecinos cercanos, y gana la etiqueta más probable.
2. **Margen ajustado:** se manda a vecinos cercanos solo si `__rare__` le gana a la mejor etiqueta frecuente por un margen elegido para maximizar el accuracy total.
3. **Compuerta aprendida:** una regresión logística decide el ruteo con el puntaje del SVM y la similitud con los tickets frecuentes y poco frecuentes.

| Modelo | Umbral | Accuracy | Top-3 accuracy | Macro-F1 |
|---|---|---|---|---|
| SVM base | — | **0.531** | **0.731** | **0.226** |
| Ruteo con `__rare__` | 5 | 0.512 | 0.677 | 0.203 |
| Probabilidades | 10 | 0.525 | 0.717 | 0.208 |
| Margen ajustado | 5 | 0.530 | — | 0.224 |
| Compuerta aprendida | 10 | 0.526 | — | 0.187 |

Las tres mejoras cierran casi toda la brecha, pero ninguna supera al SVM base. Al ajustarse al accuracy total, el ruteo aprende a mandar casi ningún ticket a vecinos cercanos (9 de 1,023 con el margen ajustado), lo que equivale a no dividir.

![Accuracy total en test con las mejoras al ruteo.](../figures/05_mejoras_ruteo.png){width=70%}

# 5. Conclusiones

- El mejor modelo es un SVM lineal con TF-IDF de palabras y caracteres, con 53.1% de accuracy y 73.1% de top-3 accuracy. Por esto, puede usarse para sugerir al técnico las etiquetas más probables.
- El principal límite es el desbalance: la mayoría de las etiquetas tienen muy pocos tickets y el modelo no puede aprenderlas.
- Dividir las etiquetas en frecuentes y poco frecuentes no mejora el resultado usando solo el texto de Q. Cada parte funciona mejor por separado, y con un ruteo perfecto se llegaría a ~58%, pero decidir el grupo solo con el texto es tan difícil como clasificar el ticket. Con las mejoras al ruteo, el resultado empata, pero no supera, al modelo base.
- Como siguientes pasos se propone usar una señal adicional para decidir el grupo, por ejemplo el `Class2` del catálogo como paso intermedio, o columnas como `EQ Type` o `Description`.
