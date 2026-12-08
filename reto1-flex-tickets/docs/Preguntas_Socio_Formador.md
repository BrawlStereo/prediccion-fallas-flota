# Sesión con Socio Formador (Flex): Preguntas y Respuestas

## 1. El problema y el objetivo del negocio

**1.1** **[PRIORIDAD]** Con sus propias palabras, ¿cuál es el problema que quieren resolver con estos datos?

**Respuesta:** Quieren poder predecir las fallas de las máquinas.

**1.2** **[PRIORIDAD]** ¿Qué decisión o acción concreta tomarían con el resultado de nuestro análisis?

**Respuesta:**

**1.3** **[PRIORIDAD]** ¿Quién usaría el resultado en el día a día (técnicos de mantenimiento, supervisores, gerencia, producción)?

**Respuesta:**

**1.4** **[PRIORIDAD]** ¿Cómo sabrían que el proyecto fue un éxito? ¿Hay algún KPI o métrica que les importe mover (downtime total, número de fallas, tiempo de respuesta, MTBF, MTTR, costo)?

**Respuesta:**

**1.5** ¿Qué les preocupa más: cuántas veces falla una máquina, cuánto tiempo dura parada, o cuánto cuesta cada paro?

**Respuesta:**

**1.6** ¿Cómo atienden hoy las fallas? ¿Cómo deciden hoy qué máquina atender primero?

**Respuesta:**

**1.7** ¿Tienen un programa de mantenimiento preventivo? Si sí, ¿cómo funciona, con qué frecuencia se hace y dónde se registra?

**Respuesta:**

**1.8** ¿Ya intentaron algún análisis o modelo con estos datos antes? ¿Qué funcionó y qué no?

**Respuesta:**

**1.9** ¿Tienen alguna hipótesis o sospecha sobre qué causa más downtime (ciertas máquinas, marcas, turnos, moldes, temporadas)?

**Respuesta:**

**1.10** ¿Qué tipo de entregable esperan (modelo predictivo, dashboard, reporte con hallazgos, herramienta que usen ellos)? ¿Hay alguna herramienta o plataforma que debamos usar o evitar?

**Respuesta:**

### Sobre nuestra propuesta (predecir cuándo volverá a fallar una máquina)

**1.11** **[PRIORIDAD]** ¿Les sería útil anticipar qué máquinas tienen alta probabilidad de fallar pronto? ¿O hay otra pregunta que les interese más?

**Respuesta:** El objetivo del socio es predecir las fallas de las máquinas (ver 1.1). Pendiente: qué exactamente quieren predecir (ver sección 13).

**1.12** **[PRIORIDAD]** Si pudiéramos avisar antes de una falla, ¿con cuánto tiempo de anticipación les sirve el aviso (horas, días, semanas)?

**Respuesta:**

**1.13** ¿Qué es peor para ustedes: una falsa alarma (revisar una máquina que no iba a fallar) o una falla que no se detectó? ¿Cuánto cuesta cada una, aunque sea aproximado?

**Respuesta:**

**1.14** ¿Tienen un costo estimado por hora de paro? ¿Cambia según el tipo de equipo o la máquina?

**Respuesta:**

---

## 2. La planta y los equipos

**2.1** ¿Qué es "GDL B7"? ¿Es una planta, un edificio, una línea?

**Respuesta:**

**2.2** ¿Qué se produce en el área de Moldeo? ¿Para qué industrias o clientes?

**Respuesta:**

**2.3** ¿Cómo son los turnos? ¿La planta opera 24/7? ¿Hay paros programados, vacaciones o días festivos en los que no se opera?

**Respuesta:**

**2.4** ¿Cuántos equipos hay en total en el área, incluyendo los que nunca han tenido un ticket?

**Respuesta:**

**2.5** Los equipos tienen nombres como "Robusta", "Las Vegas", "Aguascalientes". ¿Qué representa ese nombre: una máquina, una celda, una ubicación?

**Respuesta:**

**2.6** ¿Cuál es la relación entre `Equipment Name`, `Equipment ID`, `Location` y `Equipment Location`? ¿Cuál identifica de forma única a una máquina física?

**Respuesta:**

**2.7** ¿Una inyectora (IMM) trabaja junto con otros equipos (robot, secador, termorregulador, cargador, feeder) como una celda? Si falla uno de esos periféricos, ¿se para la inyectora?

**Respuesta:**

**2.8** ¿Hubo equipos que se dieron de alta, de baja, se reubicaron o se renombraron durante el periodo de los datos?

**Respuesta:**

**2.9** ¿El molde o el número de parte que está corriendo una máquina influye en las fallas? ¿Ese dato existe en algún lado?

**Respuesta:**

---

## 3. El proceso de levantar y cerrar tickets

**3.1** **[PRIORIDAD]** Explíquenos el ciclo de vida de un ticket: ¿quién lo abre, cuándo, en qué sistema, quién lo atiende y quién lo cierra?

**Respuesta:**

**3.2** ¿Qué sistema o software usan para registrar los tickets?

**Respuesta:** Se usan 2 sistemas. Sistema 1: se crea el ticket para alertar al técnico. Sistema 2: mide el tiempo de downtime de la máquina y también maneja piezas/refacciones. (Pendiente: nombre de cada sistema.)

**3.3** **[PRIORIDAD]** ¿Todo paro de máquina genera un ticket? ¿Hay paros que no se registran?

**Respuesta:** No siempre. Puede haber downtime medido en el Sistema 2 sin que se haya creado un ticket en el Sistema 1 (aparece como "SIN TICKET").

**3.4** ¿Se abre un ticket por cada falla, o un ticket puede cubrir varias fallas o varias visitas? Si una falla se repite, ¿se abre un ticket nuevo o se reabre el anterior?

**Respuesta:**

**3.5** ¿Los trabajos de mantenimiento preventivo también se registran como tickets aquí, o en otro sistema?

**Respuesta:**

**3.6** ¿Quién llena los campos de clasificación de la falla (Major Code, Minor code, Sub Sistema, Dispositivo, Class2, Class3)? ¿Al abrir o al cerrar el ticket?

**Respuesta:**

**3.7** ¿Quién escribe `Description` y quién escribe `Work Description (Close Details)`? ¿Hay algún formato o es texto libre?

**Respuesta:**

**3.8** ¿Cambió la forma de registrar tickets (sistema, catálogos, reglas, personal) en algún momento del periodo de los datos?

**Respuesta:**

---

## 4. Archivo crudo: `Clasificacion de Tickets 2021.xlsm` (hoja `Data`)

**4.1** El archivo se llama "2021" pero las fechas que vimos van de 2025 a 2026. ¿Por qué el nombre? ¿Existen datos de 2021 a 2024?

**Respuesta:**

**4.2** ¿Cómo se generó este archivo? ¿Es una exportación directa del sistema? ¿Tiene macros o pasos manuales?

**Respuesta:**

**4.3** ¿El archivo tiene otras hojas aparte de `Data` que debamos revisar?

**Respuesta:**

### Significado de columnas

> Regla general del socio: un 0 = el técnico no capturó el valor al cerrar el ticket. Excepción: `Downtime` (ver 6.3).

Para cada columna: ¿qué significa, cómo se llena (manual o automático) y en qué unidades está?

| Columna | Pregunta específica | Respuesta |
|---|---|---|
| `Number` | Encontramos 38 folios repetidos. ¿Por qué un folio aparecería más de una vez? | |
| `State` | ¿Qué significa cada estado (Completed, Active, Cancelled, Closed, …)? ¿Cuál es la diferencia entre Completed y Closed? ¿Por qué hay tickets "Active" con fechas antiguas? | |
| `time 24` | Parece tener valores parecidos a `State`. ¿Qué es? | |
| `Equipment Name` | ¿Es el nombre de la máquina? | |
| `Assigned to` | Está vacía. ¿Debería tener datos? ¿Se puede conseguir? | |
| `Updated` | Tiene fechas y también textos como "Primero". ¿Qué significa? | |
| `Opened` | ¿Es el momento en que inició la falla o en que se registró el ticket? | |
| `Date created` | ¿En qué se diferencia de `Opened`? | |
| `Work end` | ¿Es cuando terminó la reparación o cuando volvió a producir la máquina? | |
| `Repair Time` | ¿En qué unidades está? ¿Se calcula o lo captura el técnico? ¿Qué significa un 0? | 0 = no capturado por el técnico (regla general de ceros). |
| `Description` | ¿Quién la escribe? | |
| `Requested for` | ¿Quién es esta persona (operador, supervisor, técnico)? | |
| `Functional area` | ¿Qué son Moldeo, Operaciones Secundarias, Tool Room y "GDL B7"? | |
| `Major Code` / `Minor code` | ¿Existe un catálogo oficial? ¿Cómo se relacionan entre sí? ¿Por qué algunos tienen prefijo "B7-" y otros no? | |
| `Active` | ¿Qué representa? | |
| `Problem Type` | ¿Qué significa "Up" y "Down"? ¿"Up" quiere decir que la máquina siguió trabajando? | |
| `Workgroup` | ¿Qué representa? ¿Hay otros grupos de trabajo cuyos tickets no vienen aquí? | |
| `Work Description (Close Details)` | ¿Quién la escribe y cuándo? | |
| `Location` / `Equipment Location` | ¿En qué se diferencian? | |
| `Equipment ID` | ¿Es el identificador único y permanente de cada equipo? | |
| `Close date supervisor` | Tiene valores como 0 y 19.54. ¿Qué es? | 0 = no capturado (regla general de ceros). Pendiente: qué es el campo. |
| `Eq2` | Tiene valores "US Dollars" y "Mexican Peso". ¿Qué significa? | |
| `Fecha` | ¿Cómo se calcula ("año 2026 Mes 8")? | |
| `EQ Type` | ¿Existe un catálogo de tipos de equipo? Hay 70 tipos, ¿algunos son el mismo con otro nombre? | |
| `Sub Sistema` / `Dispositivo` | ¿Qué representan? ¿Por qué faltan en muchos tickets? | |
| `Class2` / `Class3` | ¿Qué representan? ¿Cómo se relacionan con Major/Minor code? | |
| `Downtime` | **[PRIORIDAD]** ¿Cómo se calcula y en qué unidades? ¿De dónde sale este dato? | |
| `week`, `Day`, `im` | ¿Se calculan a partir de qué fecha? ¿Qué significa "im"? | |
| `Eq2 - Workgroup` | ¿Qué es? | |
| `Eq` | ¿Cómo se forma y para qué se usa? | |
| `Valid` / `Val` | ¿Qué significan? Tienen valores del 1 al 4. ¿Qué indica cada valor? | |
| `Duplicado` | ¿Qué indica? ¿Cómo se determina si un ticket es duplicado? ¿Debemos excluirlos? | |
| `Tickets found` | Está vacía. ¿Debería tener datos? | |
| `Total repair time` | Está vacía. ¿Debería tener datos? ¿En qué se diferencia de `Repair Time`? | |
| `Time of response` | Está vacía. ¿Se puede conseguir? Nos ayudaría a medir el tiempo de respuesta. | |

**4.4** ¿Hay columnas que ustedes sepan que no son confiables o que debamos ignorar?

**Respuesta:**

**4.5** ¿Qué columnas son calculadas (fórmulas en Excel) y cuáles vienen del sistema?

**Respuesta:**

---

## 5. Archivo procesado: `Resumen Downtime Current.xlsx` (hoja `2024`)

**5.1** **[PRIORIDAD]** ¿Cómo se construyó este archivo a partir del crudo? ¿Qué pasos, filtros o reglas se aplicaron? ¿Quién lo hace y cada cuánto?

**Respuesta:**

**5.2** **[PRIORIDAD]** ¿Para qué se usa hoy este archivo (reportes, juntas, KPIs)?

**Respuesta:**

**5.3** **[PRIORIDAD]** ¿Cuál de los dos archivos debemos tomar como fuente principal?

**Respuesta:**

**5.4** La hoja se llama "2024" pero las fechas que vimos son de 2025 y 2026. ¿Por qué? ¿Hay otras hojas o versiones de otros años?

**Respuesta:**

**5.5** El crudo tiene ~11,150 filas y el procesado ~10,167, pero solo ~4,900 folios "REQ-" del procesado aparecen en el crudo. ¿De dónde vienen las demás filas?

**Respuesta:**

**5.6** Hay filas en `Ticket` que no tienen un folio "REQ-". ¿Qué son esos valores?

**Respuesta:** "SIN TICKET" significa que no se creó ticket en el Sistema 1 (tickets), pero el tiempo de paro sí se midió en el Sistema 2 (downtime). (Pendiente: significado de otros valores que no sean "REQ-" ni "SIN TICKET", si existen.)

**5.7** Un mismo `Ticket` aparece en varias filas. ¿Qué representa cada fila: un paro distinto, un turno, una actualización?

**Respuesta:**

**5.8** **[PRIORIDAD]** ¿El `Downtime` de este archivo sale de la misma fuente que el del crudo, o de otro sistema (por ejemplo, señales de la máquina o un sistema de producción)?

**Respuesta:** El downtime lo mide el Sistema 2, que es distinto al sistema de tickets (Sistema 1). (Pendiente: confirmar de qué sistema sale cada archivo y cada columna `Downtime`; ver sección 11.)

**5.9** ¿De dónde salen `Brand` y `Model`? ¿Existe un maestro de equipos que podamos obtener?

**Respuesta:**

### Significado de columnas

| Columna | Pregunta específica | Respuesta |
|---|---|---|
| (general) | Varias columnas tienen números en el nombre (`ISSUE 13`, `Description 9`, `Eq Type 26`, `2nd class 29`…). ¿Qué significan esos números? | |
| `Equipo` | ¿Es lo mismo que `Equipment Name` del crudo? | |
| `Opened` / `Update` | ¿Son inicio y fin del paro? ¿Es lo mismo que en el crudo? | |
| `Reason` | ¿Qué valores puede tomar? ¿Qué significa "cambio de modelo por falla de mantenimiento"? | |
| `Downtime` | ¿Unidades? ¿Cómo se calcula? | |
| `ISSUE 13` / `Clase 13` | ¿Qué representan y en qué se diferencian? | `ISSUE 13`: categoría que viene del sistema; la captura el supervisor. Pendiente: `Clase 13`. |
| `Dia`, `mes`, `Semana`, `Año`, `Fecha completa` | ¿A partir de qué fecha se calculan? | |
| `Equipo 26` / `Eq Type 26` | ¿En qué se diferencian? ¿Es lo mismo que `EQ Type` del crudo? | |
| `Sub system 27` / `Device 28` | ¿Qué representan? ¿Qué significa el valor 0? | 0 = no capturado (regla general de ceros). Pendiente: qué representan. |
| `EQ2` | ¿Para qué se usa? | |
| `DD` | ¿Qué es? Parece combinar nombre y un número. | Lo arma el gerente para revisar duplicados: nombre de la máquina + fecha. |
| `2nd class 29` / `Class2 29` | ¿Qué representan y en qué se diferencian? ¿Quién asigna esa clasificación? | |
| `ss` | ¿Qué significa? | Contador para revisar duplicados; se busca si hay algún 2. |
| `Corrective` | ¿Qué valores puede tener y qué significa cada uno? | |
| `Automotive? As on Aug-2024` | ¿Qué indica? ¿Cambia con el tiempo? | |
| `Brand` / `Model` | ¿De dónde salen? | |

---

## 6. Definición de Downtime y tiempos

**6.1** **[PRIORIDAD]** ¿Cuál es su definición oficial de "downtime"? ¿Empieza cuando la máquina se detiene, cuando se abre el ticket o cuando llega el técnico? ¿Termina cuando se repara o cuando vuelve a producir?

**Respuesta:**

**6.2** **[PRIORIDAD]** ¿Qué diferencia hay entre `Downtime` y `Repair Time`?

**Respuesta:**

**6.3** **[PRIORIDAD]** En el crudo muchos tickets tienen `Downtime` = 0. ¿Significa que la máquina no se detuvo, o que no se capturó?

**Respuesta:** `Downtime` funciona distinto a las demás variables: 0 significa que la medición fue muy pequeña; según el socio, probablemente un doble clic en el botón de paro de la máquina. En las demás variables, 0 = el técnico no capturó el valor al cerrar el ticket.

**6.4** Hay paros muy largos (más de 40–60 horas). ¿Son reales? ¿Incluyen esperar refacciones, fines de semana o tiempo sin programa de producción?

**Respuesta:**

**6.5** ¿Se registra cuando una máquina trabaja con capacidad reducida (sin pararse por completo)?

**Respuesta:**

**6.6** ¿En qué zona horaria están las fechas?

**Respuesta:**

**6.7** ¿Qué tan rápido se captura un ticket después de la falla? ¿Hay tickets que se capturan horas o días después?

**Respuesta:**

---

## 7. Clasificación de fallas

**7.1** ¿Existe un catálogo oficial de códigos de falla? ¿Nos lo pueden compartir?

**Respuesta:**

**7.2** ¿Cuál es la jerarquía entre Major Code → Minor code → Sub Sistema → Dispositivo → Class2 → Class3?

**Respuesta:**

**7.3** **[PRIORIDAD]** Los campos de clasificación tienen muchos valores faltantes. ¿Faltan porque el ticket no lo requería, porque son campos nuevos, o porque no se llenaron?

**Respuesta:**

**7.4** ¿Qué tan confiable es la clasificación? ¿Los técnicos eligen siempre la categoría correcta?

**Respuesta:**

**7.5** ¿Les interesa que clasifiquemos fallas automáticamente a partir del texto (`Description`, `Work Description`)?

**Respuesta:**

**7.6** ¿Hay categorías que ustedes consideren más críticas o costosas?

**Respuesta:**

---

## 8. Periodo y calidad de los datos

**8.1** ¿Qué periodo cubren los datos exactamente? ¿Está completo o faltan meses o semanas?

**Respuesta:**

**8.2** ¿Hubo eventos especiales en el periodo (cambio de sistema, paros de planta, auditorías, cambio de personal, nuevas líneas) que debamos conocer?

**Respuesta:**

**8.3** ¿Hay errores de captura conocidos que debamos limpiar?

**Respuesta:**

**8.4** ¿Hay tickets de prueba, cancelados o duplicados que debamos excluir? ¿Qué regla usan ustedes?

**Respuesta:**

---

## 9. Datos adicionales

**9.1** **[PRIORIDAD]** ¿Pueden darnos más historial (años anteriores)?

**Respuesta:**

**9.2** **[PRIORIDAD]** ¿Existe alguno de estos datos y nos lo pueden compartir?

| Dato | ¿Existe? | ¿Lo pueden compartir? | Notas |
|---|---|---|---|
| Maestro de equipos (antigüedad, fecha de instalación, marca, modelo, capacidad) | | | |
| Horas de operación / ciclos por máquina | | | |
| Calendario y registros de mantenimiento preventivo | | | |
| Molde / número de parte que corre cada máquina | | | |
| Programa de producción / volúmenes | | | |
| Turnos y técnico que atendió | | | |
| Refacciones usadas y su costo | | | |
| Sensores / PLC / MES (temperaturas, presiones, alarmas) | | | |
| Costo de downtime por hora | | | |
| Catálogos de códigos de falla | | | |

**Respuesta (otros datos):**

**9.3** ¿Nos pueden dar datos nuevos más adelante para validar el modelo?

**Respuesta:**

---

## 10. Logística y restricciones

**10.1** ¿Hay restricciones de confidencialidad sobre los datos o los resultados (qué podemos mostrar en presentaciones o repositorios)?

**Respuesta:**

**10.2** ¿Quién es nuestro contacto para dudas de datos? ¿Cuál es el mejor canal?

**Respuesta:**

**10.3** ¿Podemos tener revisiones intermedias con ustedes? ¿Con qué frecuencia?

**Respuesta:**

**10.4** ¿Sería posible visitar la planta o ver cómo se levanta un ticket?

**Respuesta:**

**10.5** ¿Hay algo importante de los datos o del problema que no hayamos preguntado?

**Respuesta:**

---

## 11. Seguimiento: los dos sistemas (tickets y downtime)

Contexto dado por el socio: el Sistema 1 crea el ticket para alertar al técnico; el Sistema 2 mide el tiempo de downtime y maneja piezas/refacciones. "SIN TICKET" = no hubo ticket en el Sistema 1, pero el Sistema 2 sí midió el paro.

**11.1** **[PRIORIDAD]** ¿Cómo se llaman los dos sistemas?

**Respuesta:**

**11.2** **[PRIORIDAD]** ¿De qué sistema sale cada archivo? ¿El crudo viene solo del Sistema 1, y el procesado combina ambos?

**Respuesta:**

**11.3** **[PRIORIDAD]** El crudo también tiene una columna `Downtime`. ¿De dónde sale ese valor si el Sistema 1 no mide el downtime?

**Respuesta:**

**11.4** **[PRIORIDAD]** ¿Cómo se enlaza un registro del Sistema 2 con un ticket del Sistema 1? ¿Por número de ticket, por equipo y hora, manualmente?

**Respuesta:**

**11.5** ¿Cómo detecta el Sistema 2 que una máquina se detuvo? ¿Es automático (señal de la máquina) o alguien lo registra?

**Respuesta:**

**11.6** ¿Cuándo empieza y termina de contar el tiempo el Sistema 2?

**Respuesta:**

**11.7** ¿Por qué ocurren paros "SIN TICKET"? ¿Son paros que no requirieron técnico, que se atendieron sin ticket, o que se olvidó registrar?

**Respuesta:**

**11.8** ¿Puede haber tickets en el Sistema 1 sin registro de downtime en el Sistema 2? ¿Qué significaría?

**Respuesta:**

**11.9** ¿Los paros "SIN TICKET" deben contarse como fallas para nuestro análisis?

**Respuesta:**

**11.10** ¿Qué información de piezas/refacciones guarda el Sistema 2? ¿Nos la pueden compartir y cómo se enlaza con el equipo o el paro?

**Respuesta:**

**11.11** ¿El Sistema 2 identifica a la máquina con el mismo identificador que el Sistema 1 (`Equipment ID` / `Equipment Name`)?

**Respuesta:**

**11.12** ¿El Sistema 2 registra paros por otras causas además de mantenimiento (cambio de molde, falta de material, falta de operador)? ¿Esos vienen en el archivo procesado?

**Respuesta:**

**11.13** ¿Podemos obtener una exportación directa del Sistema 2 (sin procesar)?

**Respuesta:**

---

## 12. Seguimiento: significado de los ceros

Contexto dado por el socio: en todas las variables, 0 = el técnico no capturó el valor al cerrar el ticket. `Downtime` es la excepción: 0 = medición muy pequeña, probablemente un doble clic en el botón de paro.

**12.1** **[PRIORIDAD]** En el crudo, 55.8% de los tickets tienen `Downtime` = 0. ¿Es esperado que más de la mitad de los tickets sean paros muy pequeños o dobles clics?

**Respuesta:**

**12.2** **[PRIORIDAD]** En el procesado no hay ningún `Downtime` = 0 (el mínimo es 0.000084 h, ~0.3 s). ¿El 0 del crudo es un valor redondeado, o viene de otra fuente o cálculo?

**Respuesta:**

**12.3** ¿Hay un umbral de tiempo debajo del cual un paro se considera ruido (doble clic) y no un paro real? ¿Cuál es?

**Respuesta:**

**12.4** Si un paro con `Downtime` = 0 tiene un ticket, ¿hubo una falla real que atender, aunque la máquina no se haya detenido de forma medible?

**Respuesta:**

**12.5** ¿La regla "0 = no capturado" aplica también a `Repair Time`? (23% de los tickets del crudo tienen `Repair Time` = 0.)

**Respuesta:**

**12.6** ¿Hay variables donde un 0 sí sea un valor real (además de `Downtime`)?

**Respuesta:**

**12.7** Además de los ceros, ¿las celdas vacías también significan "no capturado", o significan otra cosa?

**Respuesta:**

---

## 13. Seguimiento: predecir fallas

Contexto dado por el socio: quieren poder predecir las fallas de las máquinas.

**13.1** **[PRIORIDAD]** ¿Qué cuenta como una "falla" para ustedes: un ticket, un registro de downtime en el Sistema 2, o ambos? ¿Los paros "SIN TICKET" y los dobles clics cuentan?

**Respuesta:**

**13.2** **[PRIORIDAD]** ¿Qué quieren saber de la falla: si va a ocurrir, cuándo, en qué máquina, de qué tipo, o cuánto va a durar el paro?

**Respuesta:**

**13.3** **[PRIORIDAD]** ¿La predicción debe ser por máquina individual, por tipo de equipo, por marca/modelo o por área?

**Respuesta:**

**13.4** ¿Les interesan todos los tipos de equipo (IMM, robots, secadores, termorreguladores, etc.) o solo algunos?

**Respuesta:**

**13.5** ¿Les interesan todas las fallas o solo ciertos tipos (por ejemplo, las que paran la máquina, las más largas o las más costosas)?

**Respuesta:**

**13.6** ¿Cada cuánto necesitan la predicción (cada turno, diario, semanal)?

**Respuesta:**

**13.7** ¿Qué acción tomarían cuando el modelo prediga una falla (revisión preventiva, tener refacciones listas, asignar técnico)?

**Respuesta:**

**13.8** ¿Necesitan saber por qué el modelo predice una falla (interpretabilidad), o solo la predicción?

**Respuesta:**

**13.9** ¿Qué nivel de acierto consideran útil? ¿Con qué lo compararían?

**Respuesta:**

(Relacionadas, ya en el documento: 1.12 ventana de anticipación, 1.13 costo de falsa alarma vs falla no detectada, 11.9 si los "SIN TICKET" cuentan como falla.)

---

## 14. Seguimiento: duplicados (`DD` y `ss`)

Contexto dado por el socio: `DD` = nombre de la máquina + fecha, lo usa el gerente para revisar duplicados; `ss` es un contador para ver si hay algún 2.

Lo que vimos en el archivo: `ss` = 2 en 6 filas. Son 6 pares con el mismo `DD`, todos del 30 de noviembre de 2025. En 5 pares, una fila tiene folio "REQ-" y la otra "Sin Ticket", con el mismo `Opened`, `Update` y `Downtime`. En el otro par (Las Americas), las dos filas tienen folios "REQ-" distintos.

**14.1** **[PRIORIDAD]** Cuando `ss` = 2, ¿cuál de las dos filas es la buena? ¿Debemos eliminar una?

**Respuesta:**

**14.2** ¿Saben por qué se duplicaron registros el 30 de noviembre de 2025?

**Respuesta:**

**14.3** En los pares "REQ-" + "Sin Ticket", ¿es el mismo paro registrado dos veces? ¿Debemos quedarnos con la fila que tiene ticket?

**Respuesta:**

**14.4** En el par de Las Americas, dos tickets distintos tienen exactamente el mismo paro. ¿Cómo debemos tratarlo?

**Respuesta:**

**14.5** ¿Esta revisión de duplicados se hace siempre antes de usar el archivo? ¿Los duplicados que encuentran se corrigen en algún lado?

**Respuesta:**

**14.6** El archivo crudo tiene `Duplicado`, `Valid` y `Val` con valores de 1 a 4. ¿Funcionan igual que `ss` (contador de duplicados)? ¿Con qué llave se calculan?

**Respuesta:**

---

## 15. Seguimiento: `ISSUE 13`

Contexto dado por el socio: `ISSUE 13` es una categoría que viene del sistema y la captura el supervisor.

Lo que vimos en el archivo: `ISSUE 13` y `Clase 13` son idénticas en las 10,167 filas. `ISSUE 13` tiene 95 categorías, 1,602 ceros y 1,784 vacíos (~33% sin categoría). 94 de sus 95 categorías también aparecen en `Minor code` del crudo; en las filas que se pueden unir por folio, coinciden con `Minor code` en 6,782 de 8,385.

**15.1** **[PRIORIDAD]** ¿De cuál sistema viene: el de tickets (Sistema 1) o el de downtime (Sistema 2)?

**Respuesta:**

**15.2** ¿Es la misma clasificación que `Minor code` del crudo? Si sí, ¿por qué a veces no coinciden para el mismo ticket?

**Respuesta:**

**15.3** ¿`Clase 13` es una copia de `ISSUE 13`? (Son idénticas en todas las filas.)

**Respuesta:**

**15.4** ¿Qué supervisor la captura (de producción o de mantenimiento) y en qué momento: al abrir, al cerrar o después?

**Respuesta:**

**15.5** ¿Por qué ~33% de las filas no tienen categoría (0 o vacío)? ¿Se puede recuperar?

**Respuesta:**

**15.6** ¿Qué tan confiable es esta categoría? ¿Sería buena para usar como el tipo de falla a predecir?

**Respuesta:**

---

## Notas libres de la sesión

-
