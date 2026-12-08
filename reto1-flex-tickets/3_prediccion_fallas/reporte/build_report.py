"""Reporte de la solución del reto Flex: predicción de fallas por equipo. Lee results/ y figures/.

  python 3_prediccion_fallas/reporte/build_report.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART = HERE.parent
ROOT = PART.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd
from reportlab import rl_config
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, SimpleDocTemplate

from layout import MARGIN, SPACER, P, box, bullets, figure, footer, table, thousands
from src.data import clean_tickets, load_tickets
from src.failures import HORIZON, MAX_GAP, NUMERIC_FEATURES

RES, FIG = PART / "results", PART / "figures"
# El reporte final se escribe en la carpeta de entregables de la raíz del repositorio
OUT = ROOT.parent / "entregables-finales" / "Reto1_Flex_Reporte_Final.pdf"


def rd(name, **kw):
    return pd.read_csv(RES / name, encoding="utf-8", **kw)


dec = json.loads((RES / "decisions.json").read_text(encoding="utf-8"))
acc = json.loads((RES / "test_access.json").read_text(encoding="utf-8"))
mval, mtest = rd("metricas_val.csv", index_col=0), rd("metricas_test.csv", index_col=0)
search, hz = rd("busqueda_val.csv"), rd("horizontes_test.csv")
rval, rtest = rd("regresion_val.csv", index_col=0), rd("regresion_test.csv", index_col=0)
imp, por_tipo = rd("importancia_val.csv"), rd("por_tipo_test.csv")
tk = clean_tickets(load_tickets())
CH = dec["modelo_elegido"]
HEUR = "Heurística (tickets 30 días)"
t, v = mtest.loc[CH], mval.loc[CH]
th = mtest.loc[HEUR]
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
pct = lambda x: f"{100 * x:.0f} %"
n_fail_day = t["tasa base"] * acc["equipos"]
imm = por_tipo.set_index("tipo de equipo").loc["IMM"]
reg_best = dec["regresion"]["modelo_elegido"]

story = [P("Predicción de fallas por equipo con el historial de tickets", "title"),
         P("Reto Flex · Solución propuesta (continuación del análisis exploratorio y del mapeo Q → AB)", "subtitle"),
         P("Equipo: Baltazar Servín, Diana Delgado, Braulio Antero", "team")]

story.append(box([
    P("<b>Qué se resolvió.</b> El socio formador quiere predecir las fallas de las máquinas. Con el historial de "
      f"tickets de mantenimiento correctivo ({thousands(len(tk))} tickets válidos de {tk['Equipment ID'].nunique()} equipos, "
      f"enero 2025 a agosto 2026) construimos un modelo que, al cierre de cada día, estima para cada equipo la probabilidad "
      f"de que tenga al menos un ticket en los próximos {HORIZON} días. Es el análisis que propusimos en el entregable 1.", "box"),
    P(f"<b>Resultado en prueba</b> (mayo–agosto 2026, evaluado una sola vez con decisiones congeladas en validación). El modelo "
      f"elegido ({CH}) obtiene PR-AUC {f3(t['PR-AUC'])}, {t['PR-AUC'] / t['tasa base']:.1f} veces la tasa base "
      f"({f3(t['tasa base'])}). Si cada día se revisan los 10 equipos con mayor riesgo, el <b>{pct(t['precisión@10'])}</b> de ellos "
      f"tiene una falla en la semana siguiente; al azar sería el {pct(t['tasa base'])}. Supera a la regla simple de "
      f"«los que más tickets tuvieron en 30 días» (PR-AUC {f3(th['PR-AUC'])}), aunque por un margen moderado.", "box"),
    P("<b>Advertencia.</b> Solo hay historial de tickets: no hay sensores, horas de operación ni mantenimiento preventivo. "
      "Por eso el modelo aprende qué equipos fallan seguido, no detecta el deterioro de una máquina. Predecir "
      "<i>cuándo</i> volverá a fallar un equipo (regresión) no supera a la mediana por tipo de equipo.", "box")]))
story.append(SPACER)

# 1. datos
story.append(P("1. Datos y definición de falla", "h1"))
story.append(P(f"Se usa la hoja <font face='Courier'>Data</font> de <i>Clasificacion de Tickets 2021.xlsm</i>. Una <b>falla</b> es un "
               f"ticket de mantenimiento correctivo válido: se excluyen los tickets cancelados y los borradores "
               f"(<font face='Courier'>State</font> = Cancelled, Canceled o Draft), los folios repetidos (38) y los que no "
               f"tienen equipo. Quedan {thousands(len(tk))} tickets de {tk['Equipment ID'].nunique()} equipos "
               f"(<font face='Courier'>Equipment ID</font>). La columna <font face='Courier'>Requested for</font> "
               f"contiene nombres de personas y se seudonimiza al cargar; ningún resultado los usa."))
story.append(P("Decisiones abiertas con el socio (ver <i>docs/Preguntas_Socio_Formador.md</i>): no se cuentan los paros "
               "«SIN TICKET» del archivo de downtime (no hay folio ni equipo comparable), y un ticket con "
               "<font face='Courier'>Downtime</font> = 0 sí cuenta como falla (el socio indicó que es una medición muy "
               "corta, no ausencia de falla)."))
story.append(figure(FIG / "01_tickets_por_mes.png", "Figura 1. Tickets válidos por mes y partición temporal (agosto 2026 "
                    "tiene solo 24 días).", width=0.82))

# 2. planteamiento
story.append(P("2. Planteamiento", "h1"))
story += bullets([
    "<b>Unidad:</b> cada (equipo, día). La predicción se hace al cierre del día t, con los tickets abiertos hasta ese día.",
    f"<b>Etiqueta:</b> y = 1 si el equipo tiene al menos un ticket en los días t+1, …, t+{HORIZON}. Se probaron también "
    "1, 3, 14 y 30 días, porque el socio no ha definido con cuánta anticipación le sirve el aviso.",
    "<b>Partición temporal:</b> entrenamiento ene–dic 2025, validación ene–abr 2026 y prueba may–ago 2026. En cada "
    f"conjunto se dejan fuera los últimos {HORIZON} días, para que ninguna etiqueta dependa del conjunto siguiente.",
    "<b>Universo:</b> los equipos con al menos un ticket en los datos; no hay un maestro de equipos que incluya los "
    "que nunca fallaron."])
feat_desc = [["Variable", "Descripción"],
             ["tickets_hoy, tickets_7d / 30d / 90d, tickets_total", "Tickets del equipo en el día, en ventanas móviles y acumulados"],
             ["dias_desde_ultimo, sin_historial", "Días desde el último ticket (999 y bandera si aún no tiene)"],
             ["dias_desde_primero", "Días desde su primer ticket registrado (antigüedad aproximada en el sistema)"],
             ["downtime_30d, repair_30d, tickets_down_90d", "Horas de downtime y de reparación en 30 días; tickets «Down» en 90"],
             ["tasa_tipo_30d", "Tickets por equipo del mismo tipo en los últimos 30 días"],
             ["tickets_flota_7d, dia_semana", "Carga de toda la flota en la semana y día de la semana"],
             ["tipo_* (13)", "Tipo de equipo (EQ Type, los 12 más frecuentes y «Otro»), codificado en one-hot"]]
story.append(table(feat_desc, f"Tabla 1. Variables ({len(NUMERIC_FEATURES)} numéricas y 13 de tipo de equipo). Todas son "
                   "causales: se comprobó que las variables del día t no cambian si se borran los tickets posteriores a t.",
                   col_widths=[7 * cm, 10.5 * cm]))

# 3. modelos
story.append(P("3. Modelos y selección", "h1"))
story.append(P("Los modelos propuestos en el entregable 1 son regresión logística, Random Forest y gradient boosting "
               "(LightGBM, de la misma familia que XGBoost), todos con pesos de clase balanceados, comparados contra una "
               "heurística sin aprendizaje: ordenar los equipos por sus tickets de los últimos 30 días. K-Nearest "
               "Neighbors se descartó porque, con 300 mil filas y variables de escalas muy distintas, es lento y no "
               "aporta una forma de decisión distinta a la de los otros modelos. Presupuesto declarado de búsqueda, "
               "elegido por PR-AUC en validación:"))
srows = [["Modelo", "Configuración", "PR-AUC val"]]
for _, r in search.iterrows():
    srows.append([r["modelo"], json.loads(r["params"]).__repr__().replace("'", ""), f3(r["PR-AUC val"])])
story.append(table(srows, "Tabla 2. Búsqueda de hiperparámetros en validación (LightGBM: número de árboles por early stopping).",
                   col_widths=[4 * cm, 9 * cm, 3 * cm]))
story.append(P(f"Los tres modelos quedan a menos de 0.02 de PR-AUC entre sí; gana la regresión logística "
               f"({f3(v['PR-AUC'])}), la más simple e interpretable. El umbral de alerta se fijó en validación como "
               f"el que maximiza F1 ({dec['umbrales_f1'][CH]:.2f})."))

# 4. resultados
story.append(P("4. Resultados en prueba", "h1"))
order = [HEUR, "Regresión logística", "Random Forest", "LightGBM"]
rows = [["Modelo", "PR-AUC val", "PR-AUC prueba", "ROC-AUC", "Precisión / recall (umbral de val)", "Precisión top-10", "Precisión top-25"]]
for m in order:
    a, b = mval.loc[m], mtest.loc[m]
    rows.append([f"<b>{m} (elegido)</b>" if m == CH else m, f3(a["PR-AUC"]), f3(b["PR-AUC"]), f3(b["ROC-AUC"]),
                 f"{f2(b['precisión'])} / {f2(b['recall'])}", pct(b["precisión@10"]), pct(b["precisión@25"])])
story.append(table(rows, f"Tabla 3. Clasificación a {HORIZON} días (tasa base en prueba: {f3(t['tasa base'])}; "
                   f"{thousands(acc['filas_test'])} pares equipo-día, {acc['dias']} días).",
                   col_widths=[4.6 * cm, 1.7 * cm, 1.9 * cm, 1.7 * cm, 3.4 * cm, 2.1 * cm, 2.1 * cm],
                   highlight_rows=[order.index(CH) + 1], font_size=7.6))
story.append(figure(FIG / "02_comparacion_modelos.png", "Figura 2. PR-AUC en validación y en prueba.", width=0.7))
story.append(P(f"<b>Cómo se usaría.</b> Cada día, mantenimiento recibe la lista de los equipos con mayor riesgo. En prueba, "
               f"en promedio {n_fail_day:.0f} de los {acc['equipos']} equipos tienen una falla en los 7 días siguientes. "
               f"De los 10 primeros de la lista, el {pct(t['precisión@10'])} falla en esa semana; de los 25 primeros, el "
               f"{pct(t['precisión@25'])}; de los 50, el {pct(t['precisión@50'])}. A cambio, la lista de 50 cubre solo el "
               f"{pct(t['recall@50'])} de los equipos que fallan: el modelo sirve para <b>priorizar</b> inspecciones, no "
               f"para anticipar todas las fallas."))
story.append(figure(FIG / "03_lista_diaria_topk.png", "Figura 3. Precisión y cobertura de la lista diaria de los K equipos "
                    "con mayor riesgo (prueba).", width=0.95))

# 5. horizonte y tipo
story.append(P("5. Horizonte y tipo de equipo", "h1"))
hrows = [["N (días)", "Tasa base", "PR-AUC modelo", "PR-AUC heurística", "Precisión top-25", "Cobertura top-25"]]
for _, r in hz.iterrows():
    hrows.append([str(int(r["N (días)"])), f3(r["tasa base"]), f3(r["PR-AUC modelo"]), f3(r["PR-AUC heurística"]),
                  pct(r["precisión@25"]), pct(r["recall@25"])])
story.append(table(hrows, "Tabla 4. Sensibilidad al horizonte (prueba). La configuración es la elegida para 7 días; el número "
                   "de árboles, cuando aplica, se ajustó en validación para cada N.", col_widths=[2 * cm] + [2.7 * cm] * 5))
story.append(P("Entre más largo el horizonte, más fácil es acertar (la tasa base sube) y el modelo supera a la heurística en "
               "todos los casos. A un día el PR-AUC es bajo en términos absolutos (0.14), aunque sea casi 9 veces la tasa "
               "base: con solo el historial de tickets, anticipar la falla de mañana es poco confiable. La elección de N "
               "es del socio: depende de cuánto tiempo necesita para planear una intervención."))
story.append(figure(FIG / "06_por_tipo.png", f"Figura 4. PR-AUC frente a la tasa base por tipo de equipo (prueba).", width=0.68))
story.append(P(f"El desempeño depende del tipo de equipo. En las inyectoras (IMM), que concentran la mitad de los tickets, "
               f"el modelo llega a PR-AUC {f3(imm['PR-AUC'])} con una tasa base de {f3(imm['tasa base'])}. En los periféricos "
               f"con pocas fallas (termorreguladores, cargadores, controladores, feeders) apenas mejora el azar: casi no "
               f"tienen historial del que aprender. La importancia por permutación (Figura 5) confirma que el riesgo lo "
               f"explican el tipo de equipo, el historial acumulado y reciente de tickets y los días desde el último."))
story.append(figure(FIG / "05_importancia.png", f"Figura 5. Importancia por permutación del modelo elegido (validación).", width=0.62))

# 6. regresión
story.append(P("6. ¿Cuándo volverá a fallar? (regresión)", "h1"))
story.append(P(f"La propuesta incluía, de forma complementaria, predecir los días hasta la siguiente falla. Para cada día con "
               f"ticket de un equipo, la variable objetivo son los días hasta su siguiente ticket, con tope de {MAX_GAP} días; "
               f"solo se usan días con {MAX_GAP} días de seguimiento dentro del mismo conjunto, para que la etiqueta se "
               f"conozca completa. A las variables anteriores se agregan el downtime, el tiempo de reparación, el tipo de "
               f"problema y el Major Code del ticket del día."))
rrows = [["Modelo", "MAE val (días)", "MAE prueba (días)", "MedAE prueba (días)"]]
for m in rtest.index:
    rrows.append([f"<b>{m} (elegido)</b>" if m == reg_best else m, f2(rval.loc[m, "MAE (días)"]),
                  f2(rtest.loc[m, "MAE (días)"]), f2(rtest.loc[m, "MedAE (días)"])])
story.append(table(rrows, f"Tabla 5. Regresión de los días hasta la siguiente falla ({int(rtest['eventos'].iloc[0])} eventos en prueba).",
                   col_widths=[5.5 * cm, 3.2 * cm, 3.2 * cm, 3.4 * cm], highlight_rows=[list(rtest.index).index(reg_best) + 1]))
story.append(P("Ningún modelo de aprendizaje supera a la mediana por tipo de equipo: el tiempo entre fallas de un equipo es "
               "muy variable y el historial de tickets no explica esa variación. La pregunta útil para el socio es la de "
               "clasificación (¿qué equipos tienen alto riesgo esta semana?), no la fecha exacta de la siguiente falla."))

# 7. limitaciones
story.append(P("7. Limitaciones y siguientes pasos", "h1"))
story += bullets([
    "<b>Solo historial de tickets.</b> Sin sensores, horas de operación, molde ni calendario de mantenimiento preventivo, "
    "el modelo reconoce equipos con fallas frecuentes, no su deterioro. Esos datos (pregunta 9.2 al socio) son lo que más "
    "mejoraría la predicción.",
    "<b>Definición de falla.</b> Falta confirmar con el socio si los paros «SIN TICKET» y los tickets con Downtime = 0 "
    "deben contar como falla (preguntas 11.9 y 13.1), y qué horizonte le sirve (1.12).",
    "<b>Tipo de falla.</b> El modelo predice si habrá una falla, no de qué tipo. El clasificador de texto del entregable 2 "
    "(Q → AB) puede completar la categoría de los tickets sin etiqueta y permitir modelos por tipo de falla.",
    "<b>Uso en planta.</b> Una lista diaria de 10 a 25 equipos para inspección, recalculada cada noche y medida contra las "
    "fallas reales durante un piloto antes de cambiar la forma de trabajar."])

story.append(PageBreak())
story.append(P("Anexo. Reproducibilidad", "h1"))
story.append(P("Desde <font face='Courier'>reto1-flex-tickets/</font>, con los dos archivos de Flex en "
               "<font face='Courier'>data/raw/</font> (no se versionan; ver <font face='Courier'>data/raw/README.md</font>):"))
for c in ["python 3_prediccion_fallas/run_failure_prediction.py val    # train y val; congela decisiones",
          "python 3_prediccion_fallas/run_failure_prediction.py test   # prueba, una sola vez",
          "python 3_prediccion_fallas/make_figures.py",
          "python 3_prediccion_fallas/reporte/build_report.py"]:
    story.append(P(c.replace(" ", "&nbsp;"), "code"))
story.append(P(f"<font face='Courier'>val</font> no evalúa prueba y escribe <font face='Courier'>results/decisions.json</font> "
               f"(modelo, hiperparámetros, número de árboles, umbrales y configuración por horizonte). "
               f"<font face='Courier'>test</font> se niega a correr sin ese archivo y guarda su SHA-256 en "
               f"<font face='Courier'>results/test_access.json</font> (<font face='Courier'>{acc['decisions_sha256'][:32]}…</font>, "
               f"evaluado el {acc['evaluado'].replace('T', ' ')}). Semilla 14 en todos los modelos."))


def build():
    rl_config.invariant = 1  # PDF idéntico byte a byte al regenerarlo
    doc = SimpleDocTemplate(str(OUT), pagesize=(21.59 * cm, 27.94 * cm), leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Predicción de fallas por equipo — Reto Flex",
                            author="Baltazar Servín, Diana Delgado, Braulio Antero")
    doc.build(story, onFirstPage=footer("Reto Flex · Predicción de fallas"), onLaterPages=footer("Reto Flex · Predicción de fallas"))
    print("escrito", OUT)


if __name__ == "__main__":
    build()
