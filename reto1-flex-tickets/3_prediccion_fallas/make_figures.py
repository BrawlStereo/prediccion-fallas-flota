"""Figuras de la predicción de fallas (leen solo results/ y los tickets ya seudonimizados).

  python 3_prediccion_fallas/make_figures.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data import clean_tickets, load_tickets
from src.failures import SPLITS

RES = HERE / "results"
FIG = HERE / "figures"
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 100, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5})
DEEP = sns.color_palette("deep")
BLUE, ORANGE, GREEN, RED, GRAY = DEEP[0], DEEP[1], DEEP[2], DEEP[3], "#8a8a8a"
dec = json.loads((RES / "decisions.json").read_text(encoding="utf-8"))
CHOSEN = dec["modelo_elegido"]
HEUR = "Heurística (tickets 30 días)"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_tickets_mes():
    tk = clean_tickets(load_tickets())
    m = tk.set_index("Opened").resample("MS").size()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    colors = {"train": BLUE, "val": ORANGE, "test": GREEN}
    names = {"train": "entrenamiento", "val": "validación", "test": "prueba"}
    for s, (lo, hi) in SPLITS.items():
        hi = hi or str(tk["fecha"].max().date())
        sel = m[(m.index >= pd.Timestamp(lo)) & (m.index <= pd.Timestamp(hi))]
        ax.bar(sel.index, sel.values, width=25, color=colors[s], label=names[s])
    ax.set(title="Tickets válidos por mes y partición temporal", ylabel="tickets", xlabel="")
    ax.legend(loc="upper right")
    save(fig, "01_tickets_por_mes")


def fig_modelos():
    v = pd.read_csv(RES / "metricas_val.csv", index_col=0)
    t = pd.read_csv(RES / "metricas_test.csv", index_col=0)
    order = [HEUR, "Regresión logística", "Random Forest", "LightGBM"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(order))
    ax.barh(y + 0.2, v.loc[order, "PR-AUC"], height=0.38, color=GRAY, label="validación")
    ax.barh(y - 0.2, t.loc[order, "PR-AUC"], height=0.38, color=BLUE, label="prueba")
    for i, m in enumerate(order):
        ax.text(t.loc[m, "PR-AUC"] + 0.005, i - 0.2, f"{t.loc[m, 'PR-AUC']:.3f}", va="center", fontsize=8.5)
    ax.axvline(t["tasa base"].iloc[0], color=RED, ls="--", lw=1)
    ax.text(t["tasa base"].iloc[0] + 0.005, -0.75, "tasa base (prueba)", color="#333", fontsize=8)
    ax.set_ylim(-0.95, len(order) - 0.45)
    ax.set_yticks(y, [o + (" (elegido)" if o == CHOSEN else "") for o in order])
    ax.set(title="PR-AUC por modelo: ¿fallará el equipo en los próximos 7 días?", xlabel="PR-AUC", xlim=(0, 0.55))
    ax.legend(loc="lower right")
    save(fig, "02_comparacion_modelos")


def fig_topk():
    t = pd.read_csv(RES / "metricas_test.csv", index_col=0)
    ks = [10, 25, 50]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, metric, title in [(axes[0], "precisión", "Precisión de la lista diaria"),
                              (axes[1], "recall", "Fallas cubiertas por la lista diaria")]:
        for name, col, mk in [(CHOSEN, BLUE, "o"), (HEUR, ORANGE, "s")]:
            ax.plot(ks, [t.loc[name, f"{metric}@{k}"] for k in ks], marker=mk, color=col, label=name)
        if metric == "precisión":
            ax.axhline(t["tasa base"].iloc[0], color=RED, ls="--", lw=1, label="al azar (tasa base)")
        ax.set(title=title, xlabel="equipos revisados por día (K)", xticks=ks, ylim=(0, 1),
               ylabel="fracción con falla en 7 días" if metric == "precisión" else "fracción de equipos que fallan")
        ax.legend(loc="best")
    fig.suptitle("Prueba (may–ago 2026): revisar cada día los K equipos con mayor riesgo", y=1.03, fontsize=11)
    plt.tight_layout()
    save(fig, "03_lista_diaria_topk")


def fig_horizonte():
    h = pd.read_csv(RES / "horizontes_test.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(h["N (días)"], h["PR-AUC modelo"], "o-", color=BLUE, label=f"{CHOSEN}")
    ax.plot(h["N (días)"], h["PR-AUC heurística"], "s-", color=ORANGE, label=HEUR)
    ax.plot(h["N (días)"], h["tasa base"], "--", color=RED, label="tasa base")
    ax.set_xscale("log")
    ax.set_xticks(h["N (días)"], h["N (días)"].astype(str))
    ax.set(title="Efecto del horizonte de predicción (prueba)", xlabel="horizonte N (días)", ylabel="PR-AUC", ylim=(0, 0.8))
    ax.legend()
    save(fig, "04_horizonte")


def fig_importancia():
    imp = pd.read_csv(RES / "importancia_val.csv").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(imp["variable"], imp["importancia"], xerr=imp["desv"], color=BLUE)
    ax.set(title=f"Importancia por permutación ({CHOSEN}, validación)", xlabel="caída de PR-AUC al permutar la variable")
    save(fig, "05_importancia")


def fig_por_tipo():
    d = pd.read_csv(RES / "por_tipo_test.csv").sort_values("PR-AUC")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    y = np.arange(len(d))
    ax.barh(y + 0.2, d["tasa base"], height=0.38, color=GRAY, label="tasa base")
    ax.barh(y - 0.2, d["PR-AUC"], height=0.38, color=BLUE, label="PR-AUC del modelo")
    ax.set_yticks(y, [f"{t} ({n})" for t, n in zip(d["tipo de equipo"], d["equipos"])])
    ax.set(title="Desempeño por tipo de equipo (prueba; entre paréntesis, equipos)", xlabel="")
    ax.legend(loc="lower right")
    save(fig, "06_por_tipo")


if __name__ == "__main__":
    for f in (fig_tickets_mes, fig_modelos, fig_topk, fig_horizonte, fig_importancia, fig_por_tipo):
        f()
        print("ok", f.__name__)
