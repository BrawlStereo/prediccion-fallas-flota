"""Calibración de probabilidades (actividad 3.2).

- Temperature scaling (Guo et al., 2017): p = sigmoid(z / T), un solo parámetro; no cambia el orden.
- Escalado de Platt (temperatura + sesgo): p = sigmoid(a z + b). Hace falta porque la pérdida ponderada
  (pos_weight ≈ 48) desplaza los logits en ≈ log(48): una temperatura sola no corrige un desplazamiento.
Ambos se ajustan minimizando la log-verosimilitud en validación. Ninguno usa prueba.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import brier

FIXED_BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.98, 1.0001]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def nll(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Calibrator:
    """kind: 'none' | 'temperature' | 'platt'. Parámetros a (pendiente = 1/T) y b (sesgo)."""

    def __init__(self, kind="platt"):
        self.kind, self.a, self.b = kind, 1.0, 0.0

    def fit(self, z, y):
        z, y = np.asarray(z, float), np.asarray(y, float)
        if self.kind == "none":
            return self
        if self.kind == "temperature":
            f = lambda w: nll(y, sigmoid(np.exp(w[0]) * z))
            r = minimize(f, x0=[0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
            self.a, self.b = float(np.exp(r.x[0])), 0.0
        else:
            f = lambda w: nll(y, sigmoid(np.exp(w[0]) * z + w[1]))
            r = minimize(f, x0=[0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
            self.a, self.b = float(np.exp(r.x[0])), float(r.x[1])
        return self

    def transform(self, z):
        return sigmoid(self.a * np.asarray(z, float) + self.b)

    @property
    def temperature(self):
        return 1.0 / self.a

    def to_dict(self):
        return {"kind": self.kind, "a": self.a, "b": self.b, "T": self.temperature}


def ece(y, p, n_bins=15):
    """Expected calibration error con bins de igual ancho."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability(y, p, bins=FIXED_BINS):
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    g = df.groupby(pd.cut(df["p"], bins, right=False), observed=True).agg(
        n=("y", "size"), p_media=("p", "mean"), frac_pos=("y", "mean"))
    g.index = g.index.astype(str)
    return g


def calibration_report(y, p):
    return {"Brier": brier(y, p), "NLL": nll(y, p), "ECE": ece(y, p),
            "p media": float(np.mean(p)), "tasa real": float(np.mean(y))}


def crossfit_compare(z, y, groups, kinds=("none", "temperature", "platt")):
    """Compara calibradores de forma honesta dentro de validación: ajusta en un grupo (p. ej. septiembre)
    y evalúa en el otro (octubre), y viceversa. Devuelve las métricas agregadas fuera de muestra."""
    z, y, groups = np.asarray(z, float), np.asarray(y, float), np.asarray(groups)
    rows = []
    for kind in kinds:
        p_oof = np.empty_like(z)
        for g in np.unique(groups):
            fit_m, ev_m = groups != g, groups == g
            p_oof[ev_m] = Calibrator(kind).fit(z[fit_m], y[fit_m]).transform(z[ev_m])
        rows.append({"calibrador": kind, **calibration_report(y, p_oof)})
    return pd.DataFrame(rows).set_index("calibrador")
