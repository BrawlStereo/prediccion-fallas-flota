"""Líneas base clásicas de la Entrega 1 como funciones (mismo protocolo que entrega1/notebooks/05_baseline.ipynb):

- Regresión logística: imputación por mediana y estandarización ajustadas en train, L2 con C = 1.
- LightGBM: hiperparámetros fijos; número de árboles por early stopping en un holdout temporal interno de train
  (ajuste ene-jun, evaluación jul-ago) y reentrenamiento con todo train. Validación no interviene. Semilla 42.
"""
import warnings

import lightgbm as lgb
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES as F

SEED = 42
# LightGBM >= 4.6 avisa que eval_set cambiará de nombre; se conserva por compatibilidad con la Entrega 1.
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
LGB_PARAMS = dict(learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1)


def fit_logreg(tr, target):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=3000)).fit(tr[F], tr[target])


def fit_lgbm(tr, target, objective):
    inner_fit = tr["datetime"] <= pd.Timestamp("2015-06-29 23:00")  # t + 24 h <= 30 jun
    inner_val = tr["datetime"] >= pd.Timestamp("2015-07-01 00:00")
    metric = "average_precision" if objective == "binary" else "multi_logloss"
    probe = lgb.LGBMClassifier(n_estimators=3000, objective=objective, **LGB_PARAMS)
    probe.fit(tr.loc[inner_fit, F], tr.loc[inner_fit, target],
              eval_set=[(tr.loc[inner_val, F], tr.loc[inner_val, target])], eval_metric=metric,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.LGBMClassifier(n_estimators=max(probe.best_iteration_, 10), objective=objective,
                              **LGB_PARAMS).fit(tr[F], tr[target])


def fit_all(tr):
    """Devuelve {nombre: (modelo binario, modelo multiclase)}."""
    return {"Regresión logística": (fit_logreg(tr, "y_bin"), fit_logreg(tr, "y_cls")),
            "LightGBM": (fit_lgbm(tr, "y_bin", "binary"), fit_lgbm(tr, "y_cls", "multiclass"))}
