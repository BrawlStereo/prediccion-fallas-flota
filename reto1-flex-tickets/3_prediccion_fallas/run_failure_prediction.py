"""Entregable 3 (solución): predicción de fallas por equipo con el historial de tickets de Flex.

  python 3_prediccion_fallas/run_failure_prediction.py val    # solo train y val; congela decisiones
  python 3_prediccion_fallas/run_failure_prediction.py test   # aplica las decisiones congeladas, una vez
  python 3_prediccion_fallas/run_failure_prediction.py all

Protocolo (igual que en el reto 2): `val` elige modelo, hiperparámetros, número de árboles, umbral y la
configuración de cada horizonte usando solo entrenamiento (2025) y validación (ene-abr 2026), y escribe
results/decisions.json. `test` se niega a correr sin ese archivo y evalúa may-ago 2026 una sola vez.

Presupuesto declarado de búsqueda (validación, PR-AUC):
- Regresión logística: C en {0.1, 1, 10}.
- Random Forest: min_samples_leaf en {20, 100}.
- LightGBM (gradient boosting, en lugar de XGBoost): num_leaves en {15, 63} x min_child_samples en {100, 500},
  árboles por early stopping sobre validación.
Todos con pesos de clase balanceados (como se declaró en la propuesta). Semilla 14.
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, median_absolute_error,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import INTERIM_DIR, clean_tickets, load_tickets
from src.failures import (HORIZON, MAX_GAP, DailyHistory, classification_panel, design_matrix, regression_events,
                          topk_daily)

SEED = 14
RES = HERE / "results"
MODELS = INTERIM_DIR / "models_fallas"
DECISIONS = RES / "decisions.json"
HORIZONS = (1, 3, 7, 14, 30)
TOPK = (10, 25, 50)
CLASSIFIERS = ("Regresión logística", "Random Forest", "LightGBM")


_to_csv = pd.DataFrame.to_csv
pd.DataFrame.to_csv = lambda self, *a, **kw: _to_csv(self, *a, **{"lineterminator": "\n", **kw})


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def same_content(path, obj, ignore=("creado",)):
    """True si el JSON en `path` tiene el mismo contenido que `obj`, salvo las llaves de `ignore`."""
    if not Path(path).exists():
        return False
    old = json.loads(Path(path).read_text(encoding="utf-8"))
    new = json.loads(json.dumps(obj, ensure_ascii=False, default=float))
    return {k: v for k, v in old.items() if k not in ignore} == {k: v for k, v in new.items() if k not in ignore}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def make_logreg(C):
    return make_pipeline(FunctionTransformer(log1p_nonneg), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def make_rf(leaf):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", max_samples=0.3,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


def make_lgbm(leaves, child, n_estimators=3000):
    return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.03, num_leaves=leaves,
                              min_child_samples=child, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=1.0, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1,
                              deterministic=True, force_row_wise=True)


def fit_lgbm_es(params, X, y, Xv, yv):
    m = make_lgbm(**params)
    m.fit(X, y, eval_set=[(Xv, yv)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, int(m.best_iteration_)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.nanargmax(f1))
    return float(thr[i])


def clf_metrics(df, p, thr=None):
    y = df["y"].to_numpy()
    out = {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p), "tasa base": float(y.mean())}
    if thr is not None:
        yhat = (p >= thr).astype(int)
        out.update({"umbral": thr, "precisión": precision_score(y, yhat, zero_division=0),
                    "recall": recall_score(y, yhat), "F1": f1_score(y, yhat)})
    d = df[["fecha", "y"]].assign(score=p)
    for k in TOPK:
        pk, rk = topk_daily(d, "score", k)
        out[f"precisión@{k}"], out[f"recall@{k}"] = pk, rk
    return out


def data(horizon=HORIZON):
    hist = DailyHistory(clean_tickets(load_tickets()))
    panels = {s: classification_panel(hist, s, horizon) for s in ("train", "val", "test")}
    return hist, panels


# =========================================================================== etapa val
def stage_val():
    RES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist = DailyHistory(clean_tickets(load_tickets()))
    tr, va = classification_panel(hist, "train"), classification_panel(hist, "val")
    Xtr, Xva = design_matrix(tr, hist.types), design_matrix(va, hist.types)
    ytr, yva = tr["y"].to_numpy(), va["y"].to_numpy()
    print(f"panel listo en {time.time() - t0:.0f} s: train {len(tr):,} (tasa {ytr.mean():.3f}) · val {len(va):,} (tasa {yva.mean():.3f})")

    search, chosen = [], {}
    # regresión logística
    for C in (0.1, 1.0, 10.0):
        m = make_logreg(C).fit(Xtr, ytr)
        search.append({"modelo": "Regresión logística", "params": {"C": C},
                       "PR-AUC val": average_precision_score(yva, m.predict_proba(Xva)[:, 1])})
    # random forest
    for leaf in (20, 100):
        m = make_rf(leaf).fit(Xtr, ytr)
        search.append({"modelo": "Random Forest", "params": {"leaf": leaf},
                       "PR-AUC val": average_precision_score(yva, m.predict_proba(Xva)[:, 1])})
    # lightgbm con early stopping
    for leaves in (15, 63):
        for child in (100, 500):
            m, it = fit_lgbm_es({"leaves": leaves, "child": child}, Xtr, ytr, Xva, yva)
            search.append({"modelo": "LightGBM", "params": {"leaves": leaves, "child": child, "n_estimators": it},
                           "PR-AUC val": average_precision_score(yva, m.predict_proba(Xva)[:, 1])})
    sdf = pd.DataFrame(search)
    sdf["params"] = sdf["params"].map(json.dumps)
    sdf.to_csv(RES / "busqueda_val.csv", index=False)
    print(sdf.round(4).to_string())

    # mejor configuración de cada modelo, reentrenada y guardada; umbral = máximo F1 en validación
    rows, thresholds = [], {}
    builders = {"Regresión logística": lambda p: make_logreg(p["C"]), "Random Forest": lambda p: make_rf(p["leaf"]),
                "LightGBM": lambda p: make_lgbm(p["leaves"], p["child"], p["n_estimators"])}
    for name in CLASSIFIERS:
        best = sdf[sdf["modelo"] == name].sort_values("PR-AUC val", ascending=False).iloc[0]
        params = json.loads(best["params"])
        m = builders[name](params).fit(Xtr, ytr)
        joblib.dump(m, MODELS / f"{name}.joblib")
        p = m.predict_proba(Xva)[:, 1]
        thresholds[name] = best_f1_threshold(yva, p)
        chosen[name] = params
        rows.append({"modelo": name, **clf_metrics(va, p, thresholds[name])})
    heur = va["tickets_30d"] + va["tickets_90d"] / 1000
    thresholds["Heurística (tickets 30 días)"] = best_f1_threshold(yva, heur)
    rows.insert(0, {"modelo": "Heurística (tickets 30 días)", **clf_metrics(va, heur.to_numpy(), thresholds["Heurística (tickets 30 días)"])})
    mval = pd.DataFrame(rows).set_index("modelo")
    mval.to_csv(RES / "metricas_val.csv")
    print(mval.round(3).to_string())
    winner = max(CLASSIFIERS, key=lambda n: mval.loc[n, "PR-AUC"])
    print("modelo elegido:", winner)

    # importancia por permutación del modelo elegido (validación, caída de PR-AUC)
    model = joblib.load(MODELS / f"{winner}.joblib")
    idx = np.random.default_rng(SEED).choice(len(Xva), size=min(30_000, len(Xva)), replace=False)
    pi = permutation_importance(model, Xva.iloc[idx], yva[idx], scoring="average_precision", n_repeats=5,
                                random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"variable": Xva.columns, "importancia": pi.importances_mean, "desv": pi.importances_std})
    imp.sort_values("importancia", ascending=False).to_csv(RES / "importancia_val.csv", index=False)

    # sensibilidad al horizonte: misma configuración del ganador; árboles por early stopping para cada N
    horizons = {}
    for N in HORIZONS:
        trN, vaN = classification_panel(hist, "train", N), classification_panel(hist, "val", N)
        XtrN, XvaN = design_matrix(trN, hist.types), design_matrix(vaN, hist.types)
        if winner == "LightGBM":
            p0 = {k: chosen[winner][k] for k in ("leaves", "child")}
            mN, it = fit_lgbm_es(p0, XtrN, trN["y"], XvaN, vaN["y"])
            prm = {**p0, "n_estimators": it}
        else:
            prm = chosen[winner]
            mN = builders[winner](prm).fit(XtrN, trN["y"])
        joblib.dump(mN, MODELS / f"horizonte_{N}.joblib")
        horizons[str(N)] = {"params": prm, "PR-AUC val": average_precision_score(vaN["y"], mN.predict_proba(XvaN)[:, 1]),
                            "tasa base val": float(vaN["y"].mean())}
        print(f"N = {N:2d}: PR-AUC val {horizons[str(N)]['PR-AUC val']:.3f} (tasa base {horizons[str(N)]['tasa base val']:.3f})")

    # regresión: días hasta la siguiente falla (tope MAX_GAP)
    rtr, rva = regression_events(hist, "train"), regression_events(hist, "val")
    majors = sorted(rtr["major_code"].unique())
    extra = ("downtime_hoy", "repair_hoy", "down_hoy")
    Rtr, Rva = design_matrix(rtr, hist.types, majors, extra), design_matrix(rva, hist.types, majors, extra)
    med = float(np.median(rtr["y"]))
    med_type = rtr.groupby("eq_type_grp")["y"].median()
    reg_models = {
        "Mediana global": None, "Mediana por tipo de equipo": None,
        "Regresión lineal": make_pipeline(FunctionTransformer(log1p_nonneg), StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                               n_jobs=-1, random_state=SEED),
        "LightGBM": lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1",
                                      random_state=SEED, n_jobs=-1, verbose=-1, deterministic=True, force_row_wise=True),
    }
    rrows, reg_params = [], {}
    for name, m in reg_models.items():
        if name == "Mediana global":
            pred = np.full(len(rva), med)
        elif name == "Mediana por tipo de equipo":
            pred = rva["eq_type_grp"].map(med_type).fillna(med).to_numpy()
        elif name == "LightGBM":
            m.fit(Rtr, rtr["y"], eval_set=[(Rva, rva["y"])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            reg_params[name] = {"n_estimators": int(m.best_iteration_)}
            m.set_params(n_estimators=int(m.best_iteration_))
            m.fit(Rtr, rtr["y"])
            pred = m.predict(Rva)
            joblib.dump(m, MODELS / "reg_LightGBM.joblib")
        else:
            m.fit(Rtr, np.log1p(rtr["y"]) if name == "Regresión lineal" else rtr["y"])
            pred = np.expm1(m.predict(Rva)) if name == "Regresión lineal" else m.predict(Rva)
            joblib.dump(m, MODELS / f"reg_{name}.joblib")
        pred = np.clip(pred, 1, MAX_GAP)
        rrows.append({"modelo": name, "MAE (días)": mean_absolute_error(rva["y"], pred),
                      "MedAE (días)": median_absolute_error(rva["y"], pred)})
    rval = pd.DataFrame(rrows).set_index("modelo")
    rval.to_csv(RES / "regresion_val.csv")
    print(f"regresión: train {len(rtr):,} eventos · val {len(rva):,}")
    print(rval.round(2).to_string())
    reg_winner = rval["MAE (días)"].idxmin()

    decisions = {"creado": datetime.now().isoformat(timespec="seconds"),
                 "nota": "Generado solo con train y val. La etapa test lo lee y no lo modifica.",
                 "horizonte": HORIZON, "modelo_elegido": winner, "hiperparametros": chosen, "umbrales_f1": thresholds,
                 "horizontes": horizons, "regresion": {"modelo_elegido": reg_winner, "mediana_train": med,
                                                       "mediana_por_tipo": med_type.to_dict(), "params": reg_params,
                                                       "majors": majors, "tope_dias": MAX_GAP}}
    if same_content(DECISIONS, decisions):
        print("las decisiones recalculadas son idénticas a las congeladas; decisions.json no se modifica")
    else:
        jdump(decisions, DECISIONS)
    print("decisiones congeladas en", DECISIONS.relative_to(ROOT), "sha256", sha256(DECISIONS)[:16])


# =========================================================================== etapa test
def stage_test():
    if not DECISIONS.exists():
        raise SystemExit("Falta results/decisions.json: corre primero la etapa val.")
    dec = json.loads(DECISIONS.read_text(encoding="utf-8"))
    hist = DailyHistory(clean_tickets(load_tickets()))
    te = classification_panel(hist, "test")
    Xte = design_matrix(te, hist.types)
    rows, scores = [], {}
    heur = (te["tickets_30d"] + te["tickets_90d"] / 1000).to_numpy()
    scores["Heurística (tickets 30 días)"] = heur
    for name in CLASSIFIERS:
        scores[name] = joblib.load(MODELS / f"{name}.joblib").predict_proba(Xte)[:, 1]
    for name, p in scores.items():
        rows.append({"modelo": name, **clf_metrics(te, p, dec["umbrales_f1"][name])})
    mtest = pd.DataFrame(rows).set_index("modelo")
    mtest.to_csv(RES / "metricas_test.csv")
    print(mtest.round(3).to_string())

    winner = dec["modelo_elegido"]
    pw = scores[winner]
    by_type = []
    for g, d in te.assign(p=pw).groupby("eq_type_grp"):
        if d["y"].sum() >= 10:
            by_type.append({"tipo de equipo": g, "equipos": d["Equipment ID"].nunique(), "tasa base": d["y"].mean(),
                            "PR-AUC": average_precision_score(d["y"], d["p"])})
    pd.DataFrame(by_type).sort_values("equipos", ascending=False).to_csv(RES / "por_tipo_test.csv", index=False)
    # predicción diaria del modelo elegido (sin nombres; para las figuras)
    te.assign(p=pw)[["Equipment ID", "fecha", "eq_type_grp", "y", "p"]].to_parquet(INTERIM_DIR / "pred_test.parquet", index=False)

    hrows = []
    for N in HORIZONS:
        teN = classification_panel(hist, "test", N)
        pN = joblib.load(MODELS / f"horizonte_{N}.joblib").predict_proba(design_matrix(teN, hist.types))[:, 1]
        heurN = (teN["tickets_30d"] + teN["tickets_90d"] / 1000).to_numpy()
        pk, rk = topk_daily(teN[["fecha", "y"]].assign(s=pN), "s", 25)
        hrows.append({"N (días)": N, "tasa base": teN["y"].mean(), "PR-AUC modelo": average_precision_score(teN["y"], pN),
                      "PR-AUC heurística": average_precision_score(teN["y"], heurN), "ROC-AUC modelo": roc_auc_score(teN["y"], pN),
                      "precisión@25": pk, "recall@25": rk})
    hdf = pd.DataFrame(hrows)
    hdf.to_csv(RES / "horizontes_test.csv", index=False)
    print(hdf.round(3).to_string())

    reg = dec["regresion"]
    rte = regression_events(hist, "test")
    extra = ("downtime_hoy", "repair_hoy", "down_hoy")
    Rte = design_matrix(rte, hist.types, reg["majors"], extra)
    rrows = []
    for name in ("Mediana global", "Mediana por tipo de equipo", "Regresión lineal", "Random Forest", "LightGBM"):
        if name == "Mediana global":
            pred = np.full(len(rte), reg["mediana_train"])
        elif name == "Mediana por tipo de equipo":
            pred = rte["eq_type_grp"].map(reg["mediana_por_tipo"]).fillna(reg["mediana_train"]).to_numpy()
        else:
            m = joblib.load(MODELS / f"reg_{name}.joblib")
            pred = np.expm1(m.predict(Rte)) if name == "Regresión lineal" else m.predict(Rte)
        pred = np.clip(pred, 1, reg["tope_dias"])
        rrows.append({"modelo": name, "MAE (días)": mean_absolute_error(rte["y"], pred),
                      "MedAE (días)": median_absolute_error(rte["y"], pred),
                      "eventos": len(rte)})
    rtest = pd.DataFrame(rrows).set_index("modelo")
    rtest.to_csv(RES / "regresion_test.csv")
    print(rtest.round(2).to_string())
    access = RES / "test_access.json"
    digest, now = sha256(DECISIONS), datetime.now().isoformat(timespec="seconds")
    first = json.loads(access.read_text(encoding="utf-8")) if access.exists() else {}
    evaluated = first["evaluado"] if first.get("decisions_sha256") in (digest, None) and "evaluado" in first else now
    jdump({"evaluado": evaluated, "ultima_reproduccion": now if evaluated != now else None,
           "decisions_sha256": digest, "filas_test": len(te), "equipos": te["Equipment ID"].nunique(),
           "dias": te["fecha"].nunique(), "periodo": [str(te["fecha"].min().date()), str(te["fecha"].max().date())]},
          access)
    print("prueba evaluada con decisions.json sha256", digest[:16])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["val", "test", "all"])
    a = ap.parse_args()
    if a.stage in ("val", "all"):
        stage_val()
    if a.stage in ("test", "all"):
        stage_test()
