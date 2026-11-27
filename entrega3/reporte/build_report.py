"""Reporte técnico final (Entrega 3). Lee las tablas de entrega{1,2,3}/results y las figuras; escribe
entrega3/reporte/entrega3.pdf.

  python entrega3/reporte/build_report.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from reportlab import rl_config
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

from layout import (MARGIN, SPACER, TEXT_W, P, box, bullets, figure, fmt, footer, table, thousands)

E1, E2, E3 = ROOT / "entrega1", ROOT / "entrega2", ROOT / "entrega3"
R1, R2, R3 = E1 / "results", E2 / "results", E3 / "results"
F1, F2, F3 = E1 / "figures", E2 / "figures", E3 / "figures"
OUT = E3 / "reporte" / "entrega3.pdf"


def rd(path, **kw):
    return pd.read_csv(path, encoding="utf-8", **kw)


dec = json.loads((R3 / "decisions.json").read_text(encoding="utf-8"))
acc = json.loads((R3 / "test_access.json").read_text(encoding="utf-8"))
CH = dec["modelo_elegido"]
pol = dec["politica"][CH]
mval = rd(R3 / "metrics_val.csv", index_col=0)
mtest = rd(R3 / "metrics_test.csv", index_col=0)
costs = rd(R3 / "policy_costs_test.csv")
sens = rd(R3 / "sensitivity_ratio_test.csv")
oneway = rd(R3 / "sensitivity_oneway_test.csv")
calx = rd(R3 / "calibration_crossfit_val.csv")
runs = rd(R3 / "runs_summary.csv")
lt = rd(R3 / "lead_time_test.csv")
conf = rd(R3 / "confusion_test.csv", index_col=0)
e2 = rd(R2 / "final_summary.csv", index_col=0)
e2arch = rd(R2 / "comparison_architectures.csv", index_col=0)
e2wl = rd(R2 / "window_length.csv", index_col=0)
iv = rd(R3 / "interventions_test.csv")

af = acc["factor_anual"]
weeks = acc["semanas"]
n_fail = acc["fallas_en_periodo"]
row = lambda name: costs[costs["política"] == name].iloc[0]
rtf = row("Operar hasta la falla")
cal3 = row("Calendario (C_cal = 3 000 (base))")
cal6 = row("Calendario (C_cal = 600)")
mod = row(f"Alertas del modelo: {CH}")
perfect = row("(cota) Predictor perfecto")
lgb_pol = row("(referencia) Alertas: LightGBM")
cnn_pol = row("(referencia) Alertas: CNN-LSTM")
comp_ok = acc["componente_correcto_en_intervenciones_acertadas"]
M = lambda x: f"{x / 1e6:.2f} M"
pct = lambda x: f"{x:.0f} %"
TR_L = dec["transformer_L"]
lead_mean = lt["lead_h"].mean()
_pv = sens.pivot(index="R", columns="política", values="costo anual")
CAL6_WINS = [R for R in _pv.index if _pv.loc[R, "Calendario (C_cal = 600)"] < _pv.loc[R, f"Alertas: {CH}"]]
CAL3_SAVES = [R for R in _pv.index if _pv.loc[R, "Calendario (C_cal = 3 000 (base))"] < _pv.loc[R, "Operar hasta la falla"]]
R_MIN = _pv.index.min()
SAVE_RMIN = 100 * (_pv.loc[R_MIN, "Operar hasta la falla"] - _pv.loc[R_MIN, f"Alertas: {CH}"]) / _pv.loc[R_MIN, "Operar hasta la falla"]
ALERT_ROWS = costs[costs["política"].str.contains("Alertas") & ~costs["política"].str.contains("Regresión")]
GAP_MAX = 100 * (ALERT_ROWS["costo anual"].max() / perfect["costo anual"] - 1)
lead_med = lt["lead_h"].median()


def label_table():
    rows = [["Conjunto", "Periodo de t", "Horas", "Positivas", "Tasa", "comp1", "comp2", "comp3", "comp4"]]
    per = {"train": ("Entrenamiento", "ene–ago"), "val": ("Validación", "sep–oct"), "test": ("Prueba", "nov–dic")}
    for s, (name, rng) in per.items():
        d = pd.read_parquet(ROOT / "data" / "interim" / f"{s}.parquet", columns=["y_bin", "y_cls"])
        cls = d["y_cls"].value_counts(normalize=True)
        rows.append([name, rng, thousands(len(d)), thousands(d["y_bin"].sum()), f"{100 * d['y_bin'].mean():.2f} %",
                     *[f"{100 * cls.get(k, 0):.2f} %" for k in range(1, 5)]])
    return rows


story = []
# =============================================================================== portada + resumen
story += [P("Predicción de fallas en una flota de máquinas — Reporte final", "title"),
          P("Integración de datos, modelos secuenciales, confiabilidad y política de mantenimiento", "subtitle"),
          P("Equipo: Baltazar Servin, Diana Delgado, Braulio Antero · 27 de noviembre", "team")]

story.append(box([
    P("<b>Resumen.</b> Construimos un sistema de alerta temprana que estima, para cada una de las 100 máquinas y cada hora, "
      "la probabilidad de una falla en las próximas 24 h y el componente que fallará. Comparamos una línea base clásica "
      "(regresión logística, LightGBM), tres arquitecturas secuenciales (GRU, TCN, CNN-LSTM) y, en esta entrega, un "
      f"codificador Transformer, un ensamble de 5 CNN-LSTM y MC Dropout. Todas las decisiones (modelo, calibración, umbral, "
      f"calendario y la tabla de sensibilidad) se congelaron en validación y el conjunto de prueba (nov–dic 2015) se usó "
      f"una sola vez.", "box"),
    P(f"<b>Resultado en prueba.</b> El modelo elegido ({CH}, L = {TR_L} h) obtuvo PR-AUC {fmt(mtest.loc[CH, 'PR-AUC'])}. "
      f"Con la política de alertas (umbral {pol['umbral']:.2f}, {pol['k']} h seguidas) se habrían evitado "
      f"<b>{int(mod['fallas evitadas'])} de {n_fail} fallas</b> con <b>{int(mod['falsas alarmas'])} falsas alarmas</b> "
      f"({mod['falsas alarmas/semana']:.1f} por semana) y una anticipación mediana de {lead_med:.0f} h. El costo anual estimado "
      f"es <b>{M(mod['costo anual'])}</b> frente a {M(rtf['costo anual'])} de operar hasta la falla (<b>ahorro de "
      f"{pct(mod['ahorro %'])}</b>) y {M(cal3['costo anual'])} del reemplazo por calendario. El resultado queda a "
      f"{100 * (mod['costo anual'] / perfect['costo anual'] - 1):.0f} % del de un predictor perfecto. La ventaja es robusta "
      f"a la razón entre el costo de falla y el de falsa alarma: frente al calendario realista, el modelo es la política más "
      f"barata en todo el rango estudiado (R = {R_MIN:g} a 100).", "box"),
    P("<b>Advertencia honesta.</b> El conjunto es simulado y casi determinista: el error asociado al componente aparece "
      "exactamente 24 h antes de la falla. Por eso los modelos rozan la perfección y LightGBM sobre variables agregadas "
      "sigue siendo el mejor clasificador. En una planta real esperamos cifras menores (sección 10).", "box")]))
story.append(SPACER)

# =============================================================================== 1. problema y datos
story.append(P("1. Problema, datos y partición", "h1"))
story.append(P("Datos: <i>Microsoft Azure Predictive Maintenance</i> (simulado, 2015): telemetría horaria de cuatro sensores "
               "(volt, rotate, pressure, vibration) para 100 máquinas de 4 modelos (876 100 filas, sin faltantes), 3 919 errores "
               "no fatales, 3 286 reemplazos de componentes y 761 fallas. <b>Etiqueta:</b> y(t) = 1 si la máquina presenta una "
               "falla de cualquier componente en (t, t + 24 h]; la multiclase indica el componente de la falla más próxima "
               "(ninguno, comp1–comp4). Se construye solo con <font face='Courier'>PdM_failures</font>. La partición temporal "
               "es la obligatoria; una hora pertenece a un conjunto solo si t + 24 h también cae en él (margen de H horas en "
               "cada frontera), así ninguna etiqueta depende del conjunto siguiente."))
story.append(table(label_table(), "Tabla 1. Horas por conjunto y proporción de positivas (binaria y por componente), H = 24 h. "
                   "Hay ≈ 50 horas sanas por cada positiva.", col_widths=[2.3 * cm, 2 * cm, 1.8 * cm, 1.7 * cm, 1.5 * cm] + [1.5 * cm] * 4))

# =============================================================================== 2. E1
story.append(P("2. Semana 1: integración de datos, fuga de información y línea base", "h1"))
story.append(P("<b>Hallazgos del análisis exploratorio.</b> Los cuatro modelos de máquina tienen la misma distribución de "
               "sensores. Cada componente tiene una firma en un solo sensor: comp1 eleva volt, comp2 reduce rotate, comp3 "
               "eleva pressure y comp4 eleva vibration, con un escalón ≈ 48 h antes de la falla (d de Cohen de 3.4 a 4.3; "
               "Figura A1 en el anexo). Además, el error asociado (error1→comp1, error2/3→comp2, error4→comp3, error5→comp4) "
               "se emite <b>exactamente 24 h antes</b> de la falla en el 94 % de los casos."))
story.append(P("<b>Fuga de información.</b> <font face='Courier'>PdM_failures</font> está contenido en "
               "<font face='Courier'>PdM_maint</font>: 743 de 761 fallas tienen un reemplazo del mismo componente a la misma "
               "hora, y otros 279 reemplazos ocurren en la misma visita. Cualquier variable que mire hacia adelante reconstruye "
               "la etiqueta (PR-AUC 0.97 por sí sola), y agregar por día calendario deja ver el registro de las 06:00 desde la "
               "madrugada. Además, todas las fallas caen en una rejilla de visitas cada 15 días. Decisiones: las variables de "
               "mantenimiento usan solo registros con fecha ≤ t, no hay agregaciones por día calendario y las ventanas son "
               "retrospectivas."))
story.append(P(f"<b>Línea base.</b> 31 variables causales (medias y desviaciones móviles de 3 h y 24 h, conteo de errores en "
               f"24 h, horas desde el último reemplazo, modelo y antigüedad). En validación, la regresión logística obtuvo "
               f"PR-AUC {fmt(mval.loc['Regresión logística', 'PR-AUC'])} y LightGBM {fmt(mval.loc['LightGBM', 'PR-AUC'])}. "
               f"Lo casi perfecto no es una fuga: toda la información está disponible en t, pero la simulación hace el problema "
               f"casi determinista."))

# =============================================================================== 3. E2
story.append(P("3. Semana 2: modelos secuenciales", "h1"))
story.append(P("<b>Tensor.</b> Para cada (m, t), una ventana de L horas con 13 canales (4 sensores, 5 indicadores horarios de "
               "error y log(1 + horas desde el último reemplazo) de cada componente) más el modelo (embedding) y la antigüedad. "
               "Normalización z-score global con estadísticas de entrenamiento: normalizar por modelo no aporta (misma "
               "distribución) y normalizar por máquina absorbería el escalón previo a la falla. <b>Arquitecturas</b> con dos "
               "salidas y pérdida BCE + λ·CE: GRU de 2 capas, TCN con convoluciones causales dilatadas (campo receptivo 253 h) "
               "y CNN-LSTM. La selección fue por etapas, con el PR-AUC de validación como criterio: CNN-LSTM → L = 24 → pérdida "
               "ponderada. La búsqueda con Optuna (20 ensayos) no superó la configuración inicial."))
e2rows = [["Modelo (validación, Entrega 2)", "PR-AUC", "ROC-AUC", "Recall P ≥ 0.80", "F1 macro"]]
for name in ["Regresión logística", "LightGBM"]:
    r = e2arch.loc[name]
    e2rows.append([name, fmt(r["PR-AUC"]), fmt(r["ROC-AUC"]), fmt(r["recall@P≥0.80"]), fmt(r["F1 macro"])])
for name in ["GRU", "TCN", "CNN-LSTM"]:
    r = e2arch.loc[name]
    e2rows.append([f"{name} (L = 72)", fmt(r["PR-AUC"]), fmt(r["ROC-AUC"]), fmt(r["recall@P≥0.80"]), fmt(r["F1 macro"])])
for L in (24, 168):
    r = e2wl.loc[L]
    e2rows.append([f"CNN-LSTM (L = {L})", fmt(r["PR-AUC"]), fmt(r["ROC-AUC"]), fmt(r["recall@P≥0.80"]), fmt(r["F1 macro"])])
r = e2.iloc[-1]
e2rows.append(["CNN-LSTM final (Optuna, L = 24)", fmt(r["PR-AUC"]), fmt(r["ROC-AUC"]), fmt(r["recall@P≥0.80"]), fmt(r["F1 macro"])])
story.append(table(e2rows, "Tabla 2. Comparación de la Entrega 2 en validación (corridas en Apple M3).",
                   col_widths=[6 * cm, 2.2 * cm, 2.2 * cm, 2.8 * cm, 2.2 * cm]))
story.append(P("<b>Conclusión de la semana 2.</b> El deep learning supera a la regresión logística, pero no a LightGBM. La regla "
               "que decide la etiqueta (error del tipo k en las últimas 24 h con el sensor k desplazado) es una interacción de "
               "dos variables agregadas que un gradient boosting aprende con pocos árboles. Las ventanas largas no ayudan "
               "porque la información útil cabe en un día. La variabilidad entre corridas (≈ 0.005 de PR-AUC) es del orden de "
               "las diferencias entre configuraciones."))

# =============================================================================== 4. Transformer
story.append(P("4. Modelo avanzado: codificador Transformer (3.1, opción a)", "h1"))
story.append(figure(F3 / "01_transformer.png", "Figura 1. Transformer con codificación posicional sinusoidal y token de máquina. "
                    "La atención es bidireccional dentro de la ventana, que solo contiene horas ≤ t.", width=0.98))
tr_runs = runs[runs["arquitectura"] == "transformer"].set_index("L")
cnn_runs = runs[runs["arquitectura"] == "cnnlstm"]
story.append(P(f"Cada hora se proyecta a d = 64 y se le suma la codificación posicional sinusoidal (Vaswani et al., 2017). "
               f"El <b>token de máquina</b> (embedding del modelo + antigüedad, proyectados a 64) se antepone a la secuencia, "
               f"como el [CLS] de BERT, y su estado final alimenta la misma cabeza doble que las demás arquitecturas. Tiene 2 "
               f"capas, 4 cabezas, FF 128, pre-norm y dropout 0.1 ({thousands(int(tr_runs.loc[24, 'parámetros']))} parámetros). "
               f"Se usó el mismo protocolo que en la semana 2 (AdamW, lr 5·10<super>−4</super>, pérdida ponderada, early "
               f"stopping sobre el PR-AUC de validación, semilla 14) con un <b>presupuesto declarado de dos corridas</b>: "
               f"L ∈ {{24, 72}}. Con L = 72 alcanzó PR-AUC {fmt(dec['transformer_pr_auc_val']['72'], 4)} en validación, "
               f"contra {fmt(dec['transformer_pr_auc_val']['24'], 4)} con L = 24 y "
               f"{cnn_runs['PR-AUC val'].min():.3f}–{cnn_runs['PR-AUC val'].max():.3f} de los 5 CNN-LSTM. Una explicación posible es "
               f"que a la atención no le estorba la ventana larga: puede ignorar las horas irrelevantes sin comprimirlas en un "
               f"estado recurrente. La sección 7 muestra, sin embargo, que esa ventaja no se sostuvo en prueba."))

# =============================================================================== 5. calibración e incertidumbre
story.append(P("5. Incertidumbre y calibración (3.2)", "h1"))
story.append(P("<b>Calibración.</b> La pérdida ponderada (pos_weight ≈ 48) entrena con una prior efectiva de 50 % y sobreestima "
               "la probabilidad en la zona ambigua (Entrega 2). Comparamos tres opciones: sin cambio, temperature scaling "
               "(p = σ(z/T)) y Platt (σ(az + b)). Para no evaluar con los mismos datos con que se ajusta, la comparación es "
               "cruzada dentro de validación: se ajusta en septiembre, se evalúa en octubre y viceversa. Luego, el calibrador "
               "con menor log-verosimilitud se ajusta con toda validación."))
crow = [["Modelo", "Sin calibrar: Brier / ECE", "Temperatura: Brier / ECE", "Platt: Brier / ECE", "Elegido"]]
for name in ["Transformer", "Ensamble CNN-LSTM (5)", "CNN-LSTM", "LightGBM"]:
    g = calx[calx["modelo"] == name].set_index("calibrador")
    cell = lambda k: f"{g.loc[k, 'Brier']:.5f} / {g.loc[k, 'ECE']:.5f}"
    chosen_k = g.index[g["elegido"]][0]
    crow.append([name, cell("none"), cell("temperature"), cell("platt"),
                 {"none": "sin cambio", "temperature": "temperatura", "platt": "Platt"}[chosen_k]])
story.append(table(crow, "Tabla 3. Calibración evaluada fuera de muestra dentro de validación (ajuste en un mes, evaluación en el otro). "
                   "ECE con 15 bins.", col_widths=[3.6 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm, 1.8 * cm]))
trc = dec["calibradores"]["Transformer"]
story.append(P(f"Para el Transformer, Platt reduce el Brier de {calx.query('modelo == \"Transformer\" and calibrador == \"none\"')['Brier'].iloc[0]:.5f} "
               f"a {calx.query('modelo == \"Transformer\" and calibrador == \"platt\"')['Brier'].iloc[0]:.5f}. Con a = {trc['a']:.2f} y "
               f"b = {trc['b']:.2f}, la corrección equivale a restar {-trc['b'] / trc['a']:.1f} al logit, cerca del "
               f"desplazamiento de log(48) ≈ 3.9 que introduce la ponderación, y a hacer la curva algo más pronunciada. Una temperatura sola no puede corregir un "
               f"desplazamiento, por eso no basta. En prueba, el Transformer calibrado tiene ECE {mtest.loc[CH, 'ECE']:.4f}: "
               f"en el bin 0.9–0.98 predice 0.96 y se observa 0.95."))
story.append(figure(F3 / "02_calibration_uncertainty.png", "Figura 2. Izquierda y centro: diagramas de confiabilidad en validación "
                    "antes y después de calibrar. Derecha: porcentaje de horas mal clasificadas (con el umbral de la política) "
                    "según la desviación estándar de la probabilidad entre las 30 pasadas de MC Dropout (Transformer) o entre "
                    "los 5 miembros del ensamble (CNN-LSTM).", width=1.0))
unc = pd.read_parquet(ROOT / "data" / "interim" / "preds" / "uncertainty_val.parquet")
thr_tr = dec["politica"]["Transformer"]["umbral"]
err_tr = ((unc["p_tr"] >= thr_tr).astype(int) != unc["y"])
hi_unc = unc["std_tr"] >= 0.1
story.append(P(f"<b>Incertidumbre.</b> Usamos dos métodos: <b>MC Dropout</b> (Gal y Ghahramani, 2016) en el Transformer, con "
               f"30 pasadas con dropout activo, y un <b>ensamble de 5 CNN-LSTM</b> con semillas 14–18. El ensamble mejora "
               f"poco al mejor miembro (PR-AUC {fmt(mval.loc['Ensamble CNN-LSTM (5)', 'PR-AUC'], 4)} contra "
               f"{fmt(mval.loc['CNN-LSTM', 'PR-AUC'], 4)}), pero la dispersión sí es informativa: las "
               f"horas con desviación ≥ 0.1 en el Transformer son solo el {100 * hi_unc.mean():.2f} % del total y concentran "
               f"el {100 * err_tr[hi_unc].sum() / max(err_tr.sum(), 1):.0f} % de sus errores en validación. Esto da un uso "
               f"operativo directo: una alerta con incertidumbre alta puede marcarse como «inspección», no como «reemplazo»."))

# =============================================================================== 6. interpretabilidad
story.append(P("6. Interpretabilidad (3.3)", "h1"))
story.append(figure(F3 / "03_integrated_gradients.png", "Figura 3. Integrated Gradients (32 pasos, línea de referencia = 0, que "
                    "tras normalizar es «máquina en su valor medio y sin errores») del logit binario, promediados sobre las "
                    "horas positivas de validación de cada componente. Arriba: Transformer (L = 72). Abajo: ensamble CNN-LSTM.", width=1.0))
story.append(P("Usamos Integrated Gradients (Sundararajan et al., 2017), que cumple completitud: la suma de las atribuciones "
               "es igual al logit menos el de la referencia. Los dos modelos aprendieron <b>exactamente la firma que encontró "
               "el análisis exploratorio</b>: para cada componente, la alerta la impulsan su error asociado (error1, error2 y "
               "error3, error4, error5) y su sensor (volt, rotate, pressure, vibration), mientras que los canales de los otros "
               "componentes pesan poco. El Transformer, con 72 h de ventana, atribuye casi todo a las últimas ≈ 24 h, donde "
               "aparece el error precursor, y casi nada a las horas anteriores, aunque el escalón de sensores ya está presente "
               "desde 48 h antes de la falla. El CNN-LSTM reparte la atribución a lo largo de su ventana de 24 h. Las horas "
               "desde el último reemplazo aportan poco (ligeramente en negativo en el CNN-LSTM), así que el artefacto de "
               "calendario de la semana 1 no dirige las alertas. Esto confirma que el modelo no es una caja negra con un "
               "atajo inesperado, pero también que depende del error precursor: si en planta ese error no existiera o "
               "llegara tarde, la anticipación caería (sección 10)."))

# =============================================================================== 7. resultados en prueba
story.append(P("7. Resultados finales en el conjunto de prueba", "h1"))
order = ["Regresión logística", "LightGBM", "CNN-LSTM", "Ensamble CNN-LSTM (5)", "Transformer"]
trows = [["Modelo", "PR-AUC val", "PR-AUC prueba", "ROC-AUC prueba", "Recall P ≥ 0.80", "Precisión / recall al umbral de val", "F1 macro", "Brier", "Fallas antic."]]
for name in order:
    v, t = mval.loc[name], mtest.loc[name]
    lab = f"<b>{name} (elegido)</b>" if name == CH else name
    trows.append([lab, fmt(v["PR-AUC"], 4), fmt(t["PR-AUC"], 4), fmt(t["ROC-AUC"], 4), fmt(t["recall@P≥0.80"]),
                  f"{t['precisión @umbral val']:.3f} / {t['recall @umbral val']:.3f}", fmt(t["F1 macro"]), f"{t['Brier']:.4f}",
                  f"{int(round(t['fallas anticipadas'] * t['fallas']))}/{int(t['fallas'])}"])
story.append(table(trows, f"Tabla 4. Métricas finales en prueba (nov–dic 2015, {thousands(144000)} horas, {n_fail} fallas). Probabilidades "
                   "calibradas con el calibrador ajustado en validación. «Al umbral de val»: precisión y recall en prueba con el "
                   "umbral que daba precisión ≥ 0.80 en validación (congelado). Anticipación: alerta sostenida ≥ 3 h con ese umbral.",
                   col_widths=[3.6 * cm, 1.5 * cm, 1.6 * cm, 1.7 * cm, 1.7 * cm, 2.9 * cm, 1.4 * cm, 1.3 * cm, 1.6 * cm],
                   highlight_rows=[order.index(CH) + 1], font_size=7.4))
tc = mtest.loc[CH]
story.append(P(f"<b>Lectura.</b> En prueba, todos los modelos generalizan e incluso mejoran ligeramente respecto a validación. "
               f"Pero <b>la ventaja del Transformer en validación no se sostuvo</b>: su PR-AUC en prueba "
               f"({fmt(tc['PR-AUC'], 4)}) empata con el CNN-LSTM ({fmt(mtest.loc['CNN-LSTM', 'PR-AUC'], 4)}) y queda debajo de "
               f"LightGBM ({fmt(mtest.loc['LightGBM', 'PR-AUC'], 4)}). Las diferencias en validación eran del orden de la "
               f"variabilidad entre corridas, como ya advertimos en la Entrega 2. La cabeza multiclase del Transformer es la "
               f"más débil (F1 macro {fmt(tc['F1 macro'])}): confunde horas sanas con comp1 "
               f"({int(conf.loc['ninguno', 'comp1'])} horas; matriz en el anexo). Esto importa poco para la operación, porque "
               f"el componente solo se consulta cuando hay alerta: en las intervenciones acertadas, el componente con mayor "
               f"probabilidad fue el correcto en el {100 * comp_ok['test']:.0f} % de los casos en prueba "
               f"({100 * comp_ok['val']:.0f} % en validación)."))

# =============================================================================== 8. política
story.append(P("8. Política de mantenimiento y costo anual (3.4)", "h1"))
story.append(P("<b>Cómo se simula cada política.</b> Las tres políticas se evalúan sobre las mismas fallas observadas del "
               "periodo, con los costos del enunciado (falla no anticipada 15 000, intervención acertada 3 000, "
               "falsa alarma 600). El mantenimiento programado que ya existe en los datos es común a todas y no se cuenta."))
story += bullets([
    "<b>Operar hasta la falla:</b> cada falla cuesta 15 000.",
    f"<b>Alertas del modelo:</b> regla causal. Se interviene la máquina en la hora t si p ≥ θ durante k horas seguidas "
    f"(t−k+1, …, t). La intervención cubre (t, t + 24 h]: cada falla de la máquina en esa ventana se evita y cuesta 3 000; "
    f"si no hay falla, es una falsa alarma (600). Mientras la ventana está abierta no se lanza otra intervención en esa "
    f"máquina. θ y k ∈ {{1, 2, 3}} se eligen minimizando el costo <b>en validación</b>.",
    "<b>Reemplazo por calendario:</b> cada componente se cambia cuando su edad llega a T<sub>c</sub>, además de los reemplazos "
    "existentes. Una falla observada con edad mayor que T<sub>c</sub> se evita. T<sub>c</sub> ∈ {15, 30, …, 360 días, ∞} se "
    "elige por componente con las fallas de entrenamiento y validación (ene–oct). Supuesto base: cada reemplazo forzado cuesta "
    "3 000 (paro planeado + componente, lo mismo que una intervención acertada); como cota favorable al calendario se "
    "muestra también 600. La simulación es optimista para el calendario: supone que el componente nuevo no falla antes del "
    "siguiente evento observado."])
story.append(figure(F3 / "04_policy_threshold_val.png", f"Figura 4. Costo anual en validación según el umbral, para k = 1, 2 y 3. "
                    f"La meseta es amplia (≈ 10<super>−3</super> a 0.5): el umbral elegido (θ = {pol['umbral']:.3f}, k = {pol['k']}, "
                    f"centro de la meseta en escala logit) y el umbral de Bayes para probabilidades calibradas, "
                    f"C<sub>fa</sub>/(C<sub>f</sub> − C<sub>tp</sub> + C<sub>fa</sub>) = 0.048, caen dentro.", width=0.74))
ptab = [["Política (prueba, anualizado ×" + f"{af:.2f})", "Costo anual", "Ahorro vs operar hasta la falla", "Fallas evitadas",
         "Interv. / reempl.", "Falsas alarmas / semana", "Parámetros (elegidos en val)"]]
plist = [(rtf, "Operar hasta la falla", "—"),
         (cal3, "Reemplazo por calendario (C<sub>cal</sub> = 3&nbsp;000)", cal3["T (días)"].replace("comp", "c") + " días"),
         (mod, f"<b>Alertas del modelo ({CH})</b>", f"θ = {pol['umbral']:.3f}, k = {pol['k']}"),
         (cal6, "Calendario, cota favorable (C<sub>cal</sub> = 600)", cal6["T (días)"].replace("comp", "c") + " días"),
         (lgb_pol, "Referencia: alertas con LightGBM", f"θ = {dec['politica']['LightGBM']['umbral']:.3f}, k = {dec['politica']['LightGBM']['k']}"),
         (cnn_pol, "Referencia: alertas con CNN-LSTM", f"θ = {dec['politica']['CNN-LSTM']['umbral']:.3f}, k = {dec['politica']['CNN-LSTM']['k']}"),
         (perfect, "Cota: predictor perfecto", "—")]
for r, name, par in plist:
    fa = "—" if pd.isna(r["falsas alarmas/semana"]) else f"{r['falsas alarmas/semana']:.1f}"
    ptab.append([name, M(r["costo anual"]), f"{M(r['ahorro anual vs operar hasta la falla'])} ({r['ahorro %']:.0f} %)",
                 f"{int(r['fallas evitadas'])}/{n_fail}", str(int(r["intervenciones"])), fa, par])
story.append(table(ptab, f"Tabla 5. <b>Costo anual estimado</b> de las tres políticas en prueba (nov–dic 2015: {weeks:.1f} semanas, "
                   f"{n_fail} fallas), anualizado a 100 máquinas × 8 760 h; u.m. = unidades monetarias. Las filas de referencia "
                   f"usan su propio umbral congelado en validación.",
                   col_widths=[4.6 * cm, 1.6 * cm, 2.6 * cm, 1.5 * cm, 1.4 * cm, 1.7 * cm, 3.4 * cm], highlight_rows=[3], font_size=7.4))
story.append(figure(F3 / "06_costs_test.png", "Figura 5. Costo anual estimado por política en prueba; entre paréntesis, la reducción "
                    "frente a operar hasta la falla.", width=0.72))
story.append(P(f"<b>Lectura.</b> Operar hasta la falla costaría {M(rtf['costo anual'])} al año ({n_fail * af:.0f} fallas). El "
               f"calendario con costo realista ahorra {cal3['ahorro %']:.0f} %: cambiar cada componente cada 45–75 días evita "
               f"{int(cal3['fallas evitadas'])} de {n_fail} fallas, pero a cambio de {int(cal3['intervenciones'])} reemplazos, la "
               f"mayoría innecesarios. Las alertas del modelo evitan las {int(mod['fallas evitadas'])} fallas con "
               f"{int(mod['intervenciones'])} intervenciones ({int(mod['falsas alarmas'])} falsas alarmas, "
               f"{mod['falsas alarmas/semana']:.1f} por semana en toda la flota) y ahorran <b>{M(mod['ahorro anual vs operar hasta la falla'])} "
               f"al año ({mod['ahorro %']:.0f} %)</b>. Solo el calendario con reemplazos a 600, que cobra al calendario cinco veces "
               f"menos por reemplazar un componente que al modelo por intervenir, se acerca ({M(cal6['costo anual'])}). Las cuatro "
               f"políticas de alertas con modelos competitivos quedan a menos de {np.ceil(GAP_MAX):.0f} % del predictor perfecto: con estos datos, el costo lo domina el "
               f"precio de la intervención, no el modelo. Elegir el Transformer en lugar de LightGBM cuesta "
               f"{M(mod['costo anual'] - lgb_pol['costo anual'])} al año ({int(mod['falsas alarmas']) - int(lgb_pol['falsas alarmas'])} "
               f"falsas alarmas más en el periodo)."))

# =============================================================================== 9. sensibilidad
story.append(P("9. Análisis de sensibilidad", "h1"))
story.append(P("Variamos la razón R = C<sub>f</sub>/C<sub>fa</sub> de 6 a 100, con C<sub>fa</sub> = 600 y C<sub>tp</sub> = 3 000 fijos "
               "(R = 25 es el caso base). Para <b>cada</b> R se volvieron a elegir, en validación y en entrenamiento+validación, "
               "el umbral, k y los intervalos del calendario. Esas decisiones se congelaron antes de abrir prueba, así que la "
               "tabla de sensibilidad tampoco usa información de prueba."))
story.append(figure(F3 / "07_sensitivity_test.png", "Figura 6. Izquierda: costo anual en prueba según R. Derecha: ahorro frente a "
                    "operar hasta la falla. La línea vertical marca el caso base.", width=0.98))
piv = sens.pivot(index="R", columns="política", values="costo anual")
srows = [["R = C<sub>f</sub>/C<sub>fa</sub>", "C<sub>f</sub>", "Operar hasta la falla", "Calendario (3&nbsp;000)", "Calendario (600)",
          f"Alertas {CH}", "Ahorro del modelo", "Umbral, k"]]
trs = sens[sens["política"] == f"Alertas: {CH}"].set_index("R")
for R in piv.index:
    rr, mm = piv.loc[R, "Operar hasta la falla"], piv.loc[R, f"Alertas: {CH}"]
    srows.append([f"{R:g}", thousands(600 * R), M(rr), M(piv.loc[R, "Calendario (C_cal = 3 000 (base))"]),
                  M(piv.loc[R, "Calendario (C_cal = 600)"]), M(mm), f"{100 * (rr - mm) / rr:.0f} %",
                  f"{trs.loc[R, 'umbral']:.3f}, {int(trs.loc[R, 'k'])}"])
story.append(table(srows, "Tabla 6. Costo anual en prueba (millones de u.m.) según R, con las decisiones re-optimizadas en validación para cada R.",
                   col_widths=[2.3 * cm, 1.5 * cm, 2.6 * cm, 2.4 * cm, 2.3 * cm, 2.3 * cm, 2 * cm, 1.9 * cm],
                   highlight_rows=[list(piv.index).index(25.0) + 1], font_size=7.4))
ow = oneway.set_index("variación")
lab = {"fail": "C<sub>f</sub>", "tp": "C<sub>tp</sub>", "fa": "C<sub>fa</sub>"}
owr = [["Costo variado (resto en caso base)", "Bajo: modelo / operar hasta la falla", "Ahorro", "Alto: modelo / operar hasta la falla", "Ahorro"]]
for c, (lo, hi) in {"fail": ("fail=7500", "fail=30000"), "tp": ("tp=1500", "tp=6000"), "fa": ("fa=300", "fa=1200")}.items():
    a, b = ow.loc[lo], ow.loc[hi]
    owr.append([f"{lab[c]}: {lo.split('=')[1]} → {hi.split('=')[1]}", f"{M(a['costo anual modelo'])} / {M(a['costo anual operar hasta la falla'])}",
                f"{100 * a['ahorro anual modelo'] / a['costo anual operar hasta la falla']:.0f} %",
                f"{M(b['costo anual modelo'])} / {M(b['costo anual operar hasta la falla'])}",
                f"{100 * b['ahorro anual modelo'] / b['costo anual operar hasta la falla']:.0f} %"])
story.append(table(owr, "Tabla 7. Sensibilidad de una vía (±50 % / ×2) de cada costo, en prueba.",
                   col_widths=[4.4 * cm, 4.2 * cm, 1.6 * cm, 4.2 * cm, 1.6 * cm]))
be = 3000 + (mod["falsas alarmas"] / mod["fallas evitadas"]) * 600
story.append(P(f"<b>Conclusiones de la sensibilidad.</b> (1) El costo del modelo casi no depende de R ("
               f"{M(trs['costo anual'].min())}–{M(trs['costo anual'].max())}), porque evita prácticamente todas las fallas: "
               f"lo que cambia con R es cuánto cuesta no tenerlo. (2) Punto de equilibrio: las alertas convienen mientras "
               f"C<sub>f</sub> &gt; C<sub>tp</sub> + (falsas alarmas/fallas evitadas)·C<sub>fa</sub> ≈ {thousands(be)}, es decir, "
               f"R &gt; {be / 600:.1f} aproximadamente. Con R = {R_MIN:g} todavía ahorran {SAVE_RMIN:.0f} %. (3) El umbral elegido es estable: el mismo para R ≥ 15, y "
               f"más alto y con menos falsas alarmas cuando la falla es barata. (4) El calendario realista solo ahorra a partir "
               f"de R ≈ {min(CAL3_SAVES):g}; en la cota favorable (600) supera al modelo solo cuando la falla es relativamente "
               f"barata (R ≤ {max(CAL6_WINS):g}), porque ahí evitar una falla con un reemplazo de 600 sale más barato que "
               f"una intervención de 3 000. (5) El supuesto más influyente es C<sub>tp</sub>: duplicarlo eleva el costo del modelo "
               f"a {M(ow.loc['tp=6000', 'costo anual modelo'])}, que aun así es {100 * ow.loc['tp=6000', 'ahorro anual modelo'] / ow.loc['tp=6000', 'costo anual operar hasta la falla']:.0f} % "
               f"más barato que operar hasta la falla."))

# =============================================================================== 10. limitaciones y conclusiones
story.append(P("10. Limitaciones, paso a producción y conclusiones", "h1"))
story += bullets([
    "<b>Datos simulados y casi deterministas.</b> El error precursor exacto a 24 h y el escalón de sensores a 48 h no existen "
    "en una planta. Esperamos PR-AUC y anticipación menores, más falsas alarmas y una brecha más chica (o invertida) entre "
    "LightGBM y los modelos secuenciales, que leen tendencias. La anticipación (mediana "
    f"{lead_med:.0f} h) está topada por los datos: la información distintiva aparece 24 h antes.",
    "<b>Supuestos económicos.</b> Costos fijos por evento; las intervenciones siempre evitan la falla; el calendario se simula "
    "de forma optimista; la anualización extrapola 61 días y no considera estacionalidad.",
    "<b>Selección con empates.</b> El Transformer se eligió por un empate en costo de validación, desempatado por PR-AUC. En "
    "prueba, LightGBM y CNN-LSTM resultaron marginalmente mejores, una diferencia del orden del ruido entre corridas.",
    "<b>Para producción:</b> (i) ingestión horaria con control de faltantes y deriva (recalcular la normalización y "
    "monitorear el PR-AUC con las fallas que se vayan registrando); (ii) recalibrar cada trimestre con datos recientes; "
    "(iii) definir el flujo de la alerta (orden de trabajo con el componente sugerido y un nivel de confianza tomado de "
    "MC Dropout); (iv) registrar mantenimiento y fallas con marcas de tiempo exactas, sin agregaciones diarias, para no "
    "reintroducir fugas; (v) piloto en paralelo (modo sombra) de 2–3 meses antes de actuar sobre las alertas."])
story.append(P(f"<b>Conclusión.</b> El sistema de alertas, con cualquiera de los modelos competitivos, reduce el costo esperado "
               f"de fallas en ≈ {mod['ahorro %']:.0f} % frente a operar hasta la falla y en "
               f"{100 * (cal3['costo anual'] - mod['costo anual']) / cal3['costo anual']:.0f} % frente al calendario realista, "
               f"con unas {mod['falsas alarmas/semana']:.1f} falsas alarmas por semana en una flota de 100 máquinas. El modelo "
               f"avanzado aportó calibración, incertidumbre e interpretabilidad coherentes con la física simulada, pero no más "
               f"exactitud que la línea base. Con estos datos, el valor está en la política y en su calibración más que en la "
               f"arquitectura."))

story.append(P("Referencias", "h1"))
refs = ["Microsoft. <i>Predictive Maintenance Modelling Guide</i> y conjunto Azure Predictive Maintenance (Azure AI Gallery).",
        "Vaswani, A. et al. (2017). Attention Is All You Need. <i>NeurIPS</i>.",
        "Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. <i>NAACL</i> (token [CLS]).",
        "Hochreiter, S. y Schmidhuber, J. (1997). Long Short-Term Memory. <i>Neural Computation</i>.",
        "Bai, S., Kolter, J. Z. y Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271.",
        "Gal, Y. y Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. <i>ICML</i>.",
        "Lakshminarayanan, B., Pritzel, A. y Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. <i>NeurIPS</i>.",
        "Guo, C. et al. (2017). On Calibration of Modern Neural Networks. <i>ICML</i> (temperature scaling).",
        "Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. <i>Advances in Large Margin Classifiers</i>.",
        "Sundararajan, M., Taly, A. y Yan, Q. (2017). Axiomatic Attribution for Deep Networks. <i>ICML</i> (Integrated Gradients).",
        "Barlow, R. y Proschan, F. (1965). <i>Mathematical Theory of Reliability</i>. Wiley (reemplazo por edad / calendario).",
        "Ke, G. et al. (2017). LightGBM. <i>NeurIPS</i>. · Akiba, T. et al. (2019). Optuna. <i>KDD</i>. · Paszke, A. et al. (2019). PyTorch. <i>NeurIPS</i>."]
story += bullets(refs, "ref")
MAIN_END = len(story)

# =============================================================================== anexos
story.append(PageBreak())
story.append(P("Anexo A. Reproducibilidad y protocolo de uso del conjunto de prueba", "h1"))
story.append(P("Todo el código está en el repositorio (tag <font face='Courier'>entrega3</font>). Desde la raíz, con Python 3.12 y "
               "<font face='Courier'>pip install -r requirements.txt</font>:"))
for c in ["python reproduce.py            # pipeline + val + test (pesos versionados) + figuras + PDF",
          "python reproduce.py --retrain  # además reentrena los 7 modelos de la Entrega 3 (≈ 20 min, GPU)",
          "python reproduce.py --all      # además re-ejecuta las Entregas 1 y 2 completas"]:
    story.append(P(c.replace(" ", "&nbsp;"), "code"))
story.append(P(f"<b>Protocolo.</b> <font face='Courier'>run_week3.py val</font> no carga <font face='Courier'>test.parquet</font> y "
               f"escribe <font face='Courier'>results/decisions.json</font> con todo lo que se decide: el L del Transformer, los "
               f"calibradores, el modelo elegido, θ y k por modelo, los intervalos del calendario y las decisiones de cada "
               f"escenario de sensibilidad. <font face='Courier'>run_week3.py test</font> se niega a correr sin ese archivo, lo "
               f"lee sin modificarlo y guarda su SHA-256 en <font face='Courier'>results/test_access.json</font> "
               f"(<font face='Courier'>{acc['decisions_sha256'][:32]}…</font>, evaluado el {acc['evaluado'].replace('T', ' ')}). "
               f"Antes de esa evaluación corregimos dos detalles que no cambian ninguna decisión: la codificación UTF-8 de los "
               f"JSON y la ventana de anualización (1 463 h, la misma para las tres políticas). Semillas: 42 en la línea base, "
               f"14–18 en deep learning, 14 en MC Dropout. Los modelos de la Entrega 3 se entrenaron en CUDA (RTX 4050) y los "
               f"de la Entrega 2 en MPS (Apple M3). El CNN-LSTM con semilla 14 reproduce la configuración final de la Entrega "
               f"2 y obtuvo PR-AUC de validación {fmt(cnn_runs[cnn_runs['semilla'] == 14]['PR-AUC val'].iloc[0], 4)}, contra "
               f"0.991 en MPS: el cómputo en GPU no es bit a bit determinista."))
rrows = [["Corrida", "Arquitectura", "L", "Semilla", "Parámetros", "Épocas (mejor)", "PR-AUC val (mejor época)", "s/época"]]
for _, r in runs.iterrows():
    rrows.append([r["corrida"], r["arquitectura"], str(int(r["L"])), str(int(r["semilla"])), thousands(r["parámetros"]),
                  f"{int(r['épocas'])} ({int(r['mejor época'])})", fmt(r["PR-AUC val"], 4), f"{r['s/época']:.0f}"])
story.append(table(rrows, "Tabla A1. Corridas de la Entrega 3 (pérdida ponderada, hasta 12 épocas, paciencia 3). CNN-LSTM con los "
                   "hiperparámetros de Optuna de la Entrega 2.", col_widths=[3.2 * cm, 2.3 * cm, 1 * cm, 1.4 * cm, 2 * cm, 2.3 * cm, 3.4 * cm, 1.6 * cm]))

story.append(P("Anexo B. Figuras complementarias", "h1"))
story.append(figure(F1 / "03_prefailure_signature.png", "Figura A1 (Entrega 1). Telemetría promedio en las 72 h previas a cada falla, "
                    "por componente; banda gris: rango P25–P75 de las horas sanas.", width=1.0))
story.append(figure(F3 / "05_calendar_trainval.png", "Figura A2. Elección del intervalo del calendario por componente con las fallas de "
                    "entrenamiento y validación (círculo: T elegido; punteado: sin calendario).", width=0.95))
story.append(figure(F3 / "08_test_timeline.png", "Figura A3. Una máquina vista de cerca en prueba: probabilidad calibrada, eventos reales "
                    "e intervenciones de la política. La falsa alarma del 7 de diciembre la dispara un error sin falla posterior.", width=1.0))
story.append(figure(F3 / "09_lead_time_test.png", f"Figura A4. Anticipación por falla en prueba con el umbral de la política "
                    f"(media {lead_mean:.1f} h, mediana {lead_med:.0f} h).", width=0.6))
cm_rows = [["real \\ predicho"] + list(conf.columns)] + [[i] + [thousands(v) for v in conf.loc[i]] for i in conf.index]
story.append(table(cm_rows, f"Tabla A2. Matriz de confusión multiclase del {CH} en prueba (horas).", col_widths=[3 * cm] + [2.2 * cm] * 5))
lt_s = lt.groupby("failure")["lead_h"].agg(["size", lambda s: s.notna().sum(), "median", "mean", "min", "max"])
lrows = [["Componente", "Fallas", "Anticipadas", "Mediana (h)", "Media (h)", "Mín (h)", "Máx (h)"]]
for c, r in lt_s.iterrows():
    lrows.append([c, str(int(r.iloc[0])), str(int(r.iloc[1])), f"{r['median']:.0f}", f"{r['mean']:.1f}", f"{r['min']:.0f}", f"{r['max']:.0f}"])
lrows.append(["total", str(len(lt)), str(int(lt["lead_h"].notna().sum())), f"{lead_med:.0f}", f"{lead_mean:.1f}",
              f"{lt['lead_h'].min():.0f}", f"{lt['lead_h'].max():.0f}"])
story.append(table(lrows, "Tabla A3. Tiempo de anticipación por componente en prueba (primera alerta sostenida ≥ 3 h con el umbral de la política).",
                   col_widths=[2.6 * cm] + [2 * cm] * 6))


def build():
    rl_config.invariant = 1  # PDF idéntico byte a byte al regenerarlo (sin fecha de creación ni ID aleatorio)
    doc = SimpleDocTemplate(str(OUT), pagesize=(21.59 * cm, 27.94 * cm), leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Entrega 3 — Predicción de fallas",
                            author="Baltazar Servin, Diana Delgado, Braulio Antero")
    doc.build(story, onFirstPage=footer("Entrega 3"), onLaterPages=footer("Entrega 3"))
    print("escrito", OUT)


if __name__ == "__main__":
    build()
