"""Mapeo de la columna Q (`Work Description (Close Details)`) a la columna AB (`Dispositivo`).

Código del entregable 2 en forma de funciones (mismo procedimiento y semilla que
`2_mapeo_q_ab/notebooks/Mapping_Q_to_AB.ipynb`):

- 5,222 tickets con texto en Q y etiqueta en AB; las etiquetas se normalizan (519 -> 337).
- Partición 80/20 estratificada por etiqueta; las etiquetas con un solo ticket van completas a train.
- TF-IDF de palabras (1-2 gramas) y de caracteres (3-5 gramas) con Naive Bayes, regresión logística y SVM lineal.
- El SVM con palabras + caracteres se ajusta (C, class_weight) con validación cruzada de 3 particiones
  sobre train, optimizando macro-F1, y se reentrena con todos los tickets etiquetados.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .data import COL_AB, COL_Q
from .text import clean_text, normalize_label

RANDOM_STATE = 14


def labeled_dataset(raw):
    """(df, sin_etiqueta): tickets con Q y AB (texto limpio y etiqueta normalizada), y tickets con Q sin AB."""
    df = raw[[COL_Q, COL_AB]].dropna().astype(str).reset_index(drop=True)
    df.columns = ["texto_q", "etiqueta_ab_raw"]
    df["texto_q_limpio"] = df["texto_q"].map(clean_text)
    df["etiqueta_ab"] = df["etiqueta_ab_raw"].map(normalize_label)
    sin = raw.loc[raw[COL_AB].isna() & raw[COL_Q].notna(), [COL_Q]].astype(str)
    sin.columns = ["texto_q"]
    return df, sin.reset_index(drop=True)


def split(df, random_state=RANDOM_STATE):
    """80/20 estratificado; las etiquetas con un solo ticket van solo a train."""
    vc = df["etiqueta_ab"].value_counts()
    counts = df["etiqueta_ab"].map(vc)
    single, multi = df[counts == 1], df[counts >= 2]
    train_m, test = train_test_split(multi, test_size=0.2, random_state=random_state, stratify=multi["etiqueta_ab"])
    train = pd.concat([train_m, single]).sample(frac=1, random_state=random_state)
    return train, test


def word_tfidf():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)


def char_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)


def candidate_models(random_state=RANDOM_STATE):
    return {
        "Baseline": Pipeline([("tfidf", word_tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "NB-palabras": Pipeline([("tfidf", word_tfidf()), ("clf", ComplementNB(alpha=0.3))]),
        "LR-palabras": Pipeline([("tfidf", word_tfidf()), ("clf", LogisticRegression(C=10, max_iter=2000))]),
        "SVM-palabras": Pipeline([("tfidf", word_tfidf()), ("clf", LinearSVC(random_state=random_state))]),
        "SVM-caracteres": Pipeline([("tfidf", char_tfidf()), ("clf", LinearSVC(random_state=random_state))]),
        "SVM-palabras+caracteres": Pipeline([
            ("tfidf", FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])),
            ("clf", LinearSVC(random_state=random_state))]),
    }


def tune_svm(model, X, y, random_state=RANDOM_STATE):
    grid = GridSearchCV(model, param_grid={"clf__C": [0.3, 1.0, 3.0], "clf__class_weight": [None, "balanced"]},
                        scoring="f1_macro", cv=KFold(n_splits=3, shuffle=True, random_state=random_state), n_jobs=-1)
    grid.fit(X, y)
    return grid


def topk_accuracy(model, X, y, k=3):
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
    else:
        return np.nan
    topk = model.classes_[np.argsort(-scores, axis=1)[:, :k]]
    return float(np.mean([yt in row for yt, row in zip(y, topk)]))


def evaluate(name, model, X, y):
    y_pred = model.predict(X)
    return {"Modelo": name, "Accuracy": accuracy_score(y, y_pred), "Top-3 accuracy": topk_accuracy(model, X, y),
            "Macro-F1": f1_score(y, y_pred, average="macro", zero_division=0)}


class DispositivoClassifier:
    """Modelo final: recibe el texto crudo de la columna Q y regresa la etiqueta de AB (o las top-k)."""

    def __init__(self, model):
        self.model = model

    def predict(self, texto, top_k=1):
        unico = isinstance(texto, str)
        limpios = [clean_text(t) for t in ([texto] if unico else texto)]
        if top_k == 1:
            res = list(self.model.predict(limpios))
        else:
            scores = self.model.decision_function(limpios)
            res = [list(self.model.classes_[np.argsort(-s)[:top_k]]) for s in scores]
        return res[0] if unico else res


def fit_final(best_model, df):
    """Reentrena el modelo ajustado con todos los tickets etiquetados."""
    m = clone(best_model)
    m.fit(df["texto_q_limpio"], df["etiqueta_ab"])
    return DispositivoClassifier(m)
