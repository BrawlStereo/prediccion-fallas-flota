"""Entregable 2: mapeo de la columna Q a la columna AB, de punta a punta.

  python 2_mapeo_q_ab/run_mapping.py          (desde reto1-flex-tickets/)

Escribe en 2_mapeo_q_ab/results/:
- comparacion_modelos.csv: accuracy, top-3 accuracy y macro-F1 en test de los 7 modelos.
- accuracy_por_frecuencia.csv: accuracy del modelo final según cuántos tickets tiene la etiqueta.
- f1_por_etiqueta.csv: precisión, recall y F1 de las 20 etiquetas más frecuentes en test.
- resumen.json: tamaños, mejores hiperparámetros y ejemplos de predicción.

Las predicciones para los 3,377 tickets sin etiqueta contienen texto de los tickets, así que se guardan en
data/interim/ (no versionado).
"""
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from src.data import INTERIM_DIR, load_catalog, load_tickets
from src.mapping import (RANDOM_STATE, candidate_models, evaluate, fit_final, labeled_dataset, split, tune_svm)
from src.text import normalize_label

RES = HERE / "results"
EJEMPLOS = [
    "se realiza limpieza de husillo con purga",
    "se cambia resistencia de la boquilla, queda calentando",
    "se restablece alarma de comunicacion can y queda trabajando",
    "se cambia manguera de aire del robot por fuga",
    "se ajusta micro de la puerta de seguridad",
]


def main():
    RES.mkdir(parents=True, exist_ok=True)
    raw = load_tickets()
    df, sin_etiqueta = labeled_dataset(raw)
    catalogo = load_catalog()
    en_catalogo = df["etiqueta_ab"].isin(catalogo["Dispositivo"].map(normalize_label)).mean()
    vc = df["etiqueta_ab"].value_counts()
    train, test = split(df)
    X_train, y_train = train["texto_q_limpio"], train["etiqueta_ab"]
    X_test, y_test = test["texto_q_limpio"], test["etiqueta_ab"]
    print(f"tickets con Q y AB: {len(df):,} | sin AB: {len(sin_etiqueta):,} | etiquetas {df['etiqueta_ab_raw'].nunique()} -> {vc.size}")
    print(f"train {len(train):,} ({y_train.nunique()} etiquetas) | test {len(test):,} ({y_test.nunique()} etiquetas)")

    modelos = candidate_models()
    filas = []
    for nombre, m in modelos.items():
        m.fit(X_train, y_train)
        filas.append(evaluate(nombre, m, X_test, y_test))
    grid = tune_svm(modelos["SVM-palabras+caracteres"], X_train, y_train)
    best = grid.best_estimator_
    filas.append(evaluate("SVM-palabras+caracteres (ajustado)", best, X_test, y_test))
    tabla = pd.DataFrame(filas).set_index("Modelo")
    tabla.to_csv(RES / "comparacion_modelos.csv")
    print(tabla.round(3))

    y_pred = best.predict(X_test)
    bins, labels = [1, 4, 9, 49, np.inf], ["2-4", "5-9", "10-49", "50+"]
    grupos = test.assign(ok=(y_test == y_pred), grupo=pd.cut(test["etiqueta_ab"].map(vc), bins=bins, labels=labels))
    por_freq = grupos.groupby("grupo", observed=False)["ok"].agg(accuracy="mean", tickets="size")
    por_freq.to_csv(RES / "accuracy_por_frecuencia.csv")
    top20 = y_test.value_counts().head(20).index
    rep = classification_report(y_test, y_pred, labels=top20, zero_division=0, output_dict=True)
    pd.DataFrame({k: rep[k] for k in top20}).T.to_csv(RES / "f1_por_etiqueta.csv")

    final = fit_final(best, df)
    ejemplos = {t: final.predict(t, top_k=3) for t in EJEMPLOS}
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    sin_etiqueta.assign(prediccion=final.predict(sin_etiqueta["texto_q"].tolist())).to_csv(
        INTERIM_DIR / "predicciones_sin_etiqueta.csv", index=False)

    resumen = {"tickets_etiquetados": len(df), "tickets_sin_etiqueta": len(sin_etiqueta),
               "etiquetas_antes": int(df["etiqueta_ab_raw"].nunique()), "etiquetas_despues": int(vc.size),
               "etiquetas_un_ticket": int((vc == 1).sum()), "en_catalogo": float(en_catalogo),
               "train": len(train), "test": len(test), "etiquetas_train": int(y_train.nunique()),
               "etiquetas_test": int(y_test.nunique()), "mejores_parametros": grid.best_params_,
               "semilla": RANDOM_STATE, "ejemplos_top3": ejemplos}
    (RES / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("mejores parámetros:", grid.best_params_)
    for t, p in ejemplos.items():
        print(f"  {t:60s} -> {p}")


if __name__ == "__main__":
    main()
