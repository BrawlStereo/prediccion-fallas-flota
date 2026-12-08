"""Figuras de la Entrega 3 (leen solo entrega3/results/ y las predicciones en data/interim/preds/).

  python entrega3/make_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

from src.data import COMPS, load_errors, load_failures, load_maint
from src.plots import savefig, set_style
from src.policy import COSTS, bayes_threshold

RES = ROOT / "entrega3" / "results"
FIG = ROOT / "entrega3" / "figures"
PRED = ROOT / "data" / "interim" / "preds"
set_style()
plt.rcParams.update({"lines.linewidth": 1.6, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8})
DEEP = sns.color_palette("deep")
C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_BROWN, C_GRAY = DEEP[0], DEEP[1], DEEP[2], DEEP[3], DEEP[4], DEEP[5], "#7f7f7f"
COMP_COLORS = {"comp1": DEEP[0], "comp2": DEEP[1], "comp3": DEEP[2], "comp4": DEEP[3]}
dec = json.loads((RES / "decisions.json").read_text(encoding="utf-8"))
CHOSEN = dec["modelo_elegido"]
MUSD = 1e6


def fig_transformer():
    fig, ax = plt.subplots(figsize=(12, 2.3))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    boxes = [
        (0.1, 1.25, 1.35, "ventana\nL × 13", "#e8ecf2"),
        (1.75, 1.25, 1.55, "proyección lineal\n13 → 64\n+ cod. posicional", "#c6d5ea"),
        (0.1, 0.1, 1.35, "modelo (emb. 4)\n+ antigüedad", "#d9cfe8"),
        (1.75, 0.1, 1.55, "token de máquina\n(lineal 5 → 64)", "#d9cfe8"),
        (3.8, 0.55, 2.4, "codificador Transformer\n2 capas · 4 cabezas · d = 64\nFF 128 · pre-norm · GELU", "#a8c0e0"),
        (6.7, 0.55, 1.6, "estado final del\ntoken de máquina", "#c6d5ea"),
        (8.8, 0.55, 1.5, "capa oculta\nReLU · dropout", "#f1e3c3"),
        (10.8, 0.55, 1.5, "2 salidas:\nbinaria (1)\nmulticlase (5)", "#f1e3c3"),
    ]
    for x, y, w, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, 0.95, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="#555", lw=0.8))
        ax.text(x + w / 2, y + 0.475, txt, ha="center", va="center", fontsize=8)
    arrows = [((1.45, 1.72), (1.75, 1.72)), ((1.45, 0.57), (1.75, 0.57)), ((3.3, 1.72), (3.8, 1.2)),
              ((3.3, 0.57), (3.8, 0.9)), ((6.2, 1.02), (6.7, 1.02)), ((8.3, 1.02), (8.8, 1.02)), ((10.3, 1.02), (10.8, 1.02))]
    for a, b in arrows:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#333", lw=0.9))
    ax.text(3.55, 2.2, "secuencia = [token de máquina, h(t−L+1), …, h(t)]   (atención solo dentro de la ventana: todas las horas son ≤ t)",
            fontsize=8, color="#333", va="top")
    savefig(fig, "01_transformer", FIG)
    plt.close(fig)


def _calibrated(df, name):
    from src.calibration import Calibrator
    cal = dec["calibradores"][name]
    cb = Calibrator(cal["kind"])
    cb.a, cb.b = cal["a"], cal["b"]
    col = {"Ensamble CNN-LSTM (5)": "z_ensemble", "CNN-LSTM": "z_cnnlstm_s14", "LightGBM": "z_lgbm",
           "Regresión logística": "z_logreg", "Transformer": f"z_transformer_L{dec['transformer_L']}"}[name]
    return 1 / (1 + np.exp(-np.clip(df[col], -50, 50))), cb.transform(df[col])


def fig_calibration_uncertainty():
    from src.calibration import reliability
    va = pd.read_parquet(PRED / "val.parquet")
    unc = pd.read_parquet(PRED / "uncertainty_val.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, name in zip(axes[:2], ["Transformer", "Ensamble CNN-LSTM (5)"]):
        raw, cal = _calibrated(va, name)
        kind = {"platt": "Platt", "temperature": "temperatura", "none": "sin cambio"}[dec["calibradores"][name]["kind"]]
        for p, col, lab in [(raw, C_GRAY, "sin calibrar"), (cal, C_BLUE, f"calibrado ({kind})")]:
            r = reliability(va["y_bin"], p)
            br = np.mean((p - va["y_bin"]) ** 2)
            ax.plot(r["p_media"], r["frac_pos"], "-o", ms=4, color=col, label=f"{lab}, Brier {br:.5f}")
        ax.plot([0, 1], [0, 1], ":", color="black", lw=1, label="calibración perfecta")
        ax.set(title=f"Confiabilidad: {name} (validación)", xlabel="probabilidad predicha (media por bin)",
               ylabel="fracción de positivos observada", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="upper left", fontsize=7.5)
    ax = axes[2]
    bins = [0, 0.001, 0.01, 0.05, 0.1, 0.2, 1.0]
    labels = ["<0.001", "0.001–0.01", "0.01–0.05", "0.05–0.1", "0.1–0.2", "≥0.2"]
    width = 0.38
    for off, (pcol, scol, name, col) in zip((-width / 2, width / 2), [("p_tr", "std_tr", "Transformer", C_BLUE),
                                                                      ("p_ens", "std_ens", "Ensamble CNN-LSTM (5)", C_ORANGE)]):
        thr = dec["politica"][name]["umbral"]
        err = ((unc[pcol] >= thr).astype(int) != unc["y"]).astype(int)
        g = pd.DataFrame({"e": err, "s": unc[scol]}).groupby(pd.cut(unc[scol], bins, include_lowest=True), observed=False).agg(n=("e", "size"), e=("e", "mean"))
        x = np.arange(len(g)) + off
        ax.bar(x, 100 * g["e"].fillna(0), width=width * 0.92, color=col,
               label=f"{'MC Dropout (30 pasadas)' if name == 'Transformer' else 'ensamble de 5'}: {name}")
        for xi, (n, e) in zip(x, zip(g["n"], g["e"])):
            if n > 0:
                ax.text(xi, 100 * (0 if np.isnan(e) else e) + 0.8, f"{int(n)}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(title="Horas mal clasificadas según la incertidumbre (número: horas en el bin)", xlabel="desviación estándar de p entre pasadas / miembros",
           ylabel="% de horas con error (umbral de la política)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(fontsize=7.5, loc="upper left")
    plt.tight_layout()
    savefig(fig, "02_calibration_uncertainty", FIG)
    plt.close(fig)


def fig_ig():
    nice = None
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), sharey=True, gridspec_kw={"hspace": 0.45})
    for row, (key, title) in enumerate([("transformer", f"Transformer (L = {dec['transformer_L']})"), ("cnnlstm", "Ensamble CNN-LSTM (L = 24)")]):
        ig = pd.read_csv(RES / f"ig_val_{key}.csv")
        chans = list(dict.fromkeys(ig["canal"]))
        nice = [c.replace("_ind", "").replace("log_h_since_", "h desde ") for c in chans]
        vmax = ig["ig"].abs().quantile(0.998)
        for ax, c in zip(axes[row], COMPS):
            m = ig[ig["comp"] == c].pivot(index="canal", columns="lag_h", values="ig").loc[chans]
            m = m[sorted(m.columns, reverse=True)]
            im = ax.imshow(m.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
            step = 12 if m.shape[1] > 24 else 6
            ticks = [i for i, v in enumerate(m.columns) if v % step == 0]
            ax.set_xticks(ticks, [str(int(m.columns[i])) for i in ticks])
            ax.set_title(f"{title}: {c}", fontsize=9)
            ax.set_xlabel("horas antes de t", fontsize=8)
            ax.grid(False)
        cb = fig.colorbar(im, ax=list(axes[row]), fraction=0.012, pad=0.01)
        cb.set_label("IG medio (logit)", fontsize=8)
    for r in range(2):
        axes[r][0].set_yticks(range(len(nice)), nice, fontsize=7.5)
    fig.suptitle("Integrated Gradients del logit binario en las horas positivas de validación, por componente que falla "
                 "(rojo: empuja hacia la alerta)", fontsize=10.5, y=0.97)
    savefig(fig, "03_integrated_gradients", FIG)
    plt.close(fig)


def fig_policy_val():
    sw = pd.read_parquet(RES / "policy_sweep_val.parquet")
    sw = sw[sw["modelo"] == CHOSEN]
    pol = dec["politica"][CHOSEN]
    af = dec["politica"][CHOSEN]["costo_anual_val"] / dec["politica"][CHOSEN]["costo_val"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for k, col in zip((1, 2, 3), (C_BLUE, C_ORANGE, C_GREEN)):
        g = sw[sw["k"] == k].sort_values("umbral")
        ax.plot(g["umbral"], g["costo"] * af / MUSD, color=col, label=f"k = {k} h seguidas")
    rtf = sw["fallas"].iloc[0] * COSTS["fail"] * af / MUSD
    ax.axhline(rtf, color=C_RED, ls="--", lw=1)
    ax.text(1.2e-5, rtf * 0.93, "operar hasta la falla", color="#333", fontsize=8, va="top")
    ax.axvline(pol["umbral"], color="black", ls=":", lw=1)
    ax.text(pol["umbral"] * 1.15, rtf * 0.55, f"umbral elegido\nθ = {pol['umbral']:.3g}, k = {pol['k']}", fontsize=8)
    ax.axvline(bayes_threshold(), color=C_GRAY, ls="-.", lw=1)
    ax.text(bayes_threshold() * 1.15, rtf * 0.3, f"umbral de Bayes\n{bayes_threshold():.3f}", fontsize=8, color="#333")
    ax.set_xscale("logit")
    ax.set(title=f"Costo anual estimado según el umbral ({CHOSEN}, validación)", xlabel="umbral θ (escala logit)",
           ylabel="millones de u.m. por año", ylim=(0, rtf * 1.1))
    ax.legend(loc="center right")
    plt.tight_layout()
    savefig(fig, "04_policy_threshold_val", FIG)
    plt.close(fig)


def fig_calendar():
    cal = pd.read_csv(RES / "calendar_sweep_trainval.csv")
    days = (pd.Timestamp("2015-10-31 23:00") - pd.Timestamp("2015-01-01")).total_seconds() / 86400
    af = 365 / days
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (label, c_cal) in zip(axes, [("C_cal = 3 000 (base)", 3000.0), ("C_cal = 600", 600.0)]):
        for c in COMPS:
            g = cal[(cal["comp"] == c) & np.isfinite(cal["T_dias"])].sort_values("T_dias")
            cost = (g["reemplazos_forzados"] * c_cal + g["fallas"] * COSTS["fail"]) * af / MUSD
            ax.plot(g["T_dias"], cost, "-o", ms=3, color=COMP_COLORS[c], label=c)
            inf = cal[(cal["comp"] == c) & ~np.isfinite(cal["T_dias"])].iloc[0]
            ax.axhline(inf["fallas"] * COSTS["fail"] * af / MUSD, color=COMP_COLORS[c], ls=":", lw=1)
            T = dec["calendario_T_dias"][label][c]
            if np.isfinite(T):
                ax.plot([T], [cost[g["T_dias"] == T].iloc[0]], "o", ms=8, mfc="none", mec="black")
        ax.set(title=f"Calendario por componente, train+val ({label})", xlabel="intervalo de reemplazo T (días)",
               ylabel="millones de u.m. por año")
        ax.legend(title="punteado: sin calendario", title_fontsize=7.5, ncol=2)
    plt.tight_layout()
    savefig(fig, "05_calendar_trainval", FIG)
    plt.close(fig)


def fig_costs_test():
    ct = pd.read_csv(RES / "policy_costs_test.csv")
    keep = ct[~ct["política"].str.startswith("(referencia) Alertas: Regresión")]
    keep = keep.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    cols = []
    for p in keep["política"]:
        if p.startswith("Alertas del modelo"):
            cols.append(C_BLUE)
        elif p.startswith("(referencia)") or p.startswith("(cota)"):
            cols.append("#b8c4d6")
        elif p.startswith("Calendario"):
            cols.append(C_ORANGE)
        else:
            cols.append(C_RED)
    y = np.arange(len(keep))
    ax.barh(y, keep["costo anual"] / MUSD, color=cols, height=0.62)
    for i, (v, s) in enumerate(zip(keep["costo anual"], keep["ahorro %"])):
        ax.text(v / MUSD + 0.08, i, f"{v / MUSD:.2f} M" + (f"  ({s:+.0f} %)".replace("+", "−") if abs(s) > 0.5 else ""),
                va="center", fontsize=8)
    ax.set_yticks(y, keep["política"])
    ax.set(title="Costo anual estimado en prueba (nov–dic 2015, anualizado)", xlabel="millones de u.m. por año",
           xlim=(0, keep["costo anual"].max() / MUSD * 1.28))
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    savefig(fig, "06_costs_test", FIG)
    plt.close(fig)


def fig_sensitivity():
    s = pd.read_csv(RES / "sensitivity_ratio_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    styles = {"Operar hasta la falla": (C_RED, "--"), "Calendario (C_cal = 3 000 (base))": (C_ORANGE, "-"),
              "Calendario (C_cal = 600)": (C_ORANGE, ":"), f"Alertas: {CHOSEN}": (C_BLUE, "-"), "Alertas: LightGBM": (C_GRAY, "-.")}
    for pol, (col, ls) in styles.items():
        g = s[s["política"] == pol].sort_values("R")
        axes[0].plot(g["R"], g["costo anual"] / MUSD, ls, marker="o", ms=3, color=col, label=pol.replace("Alertas: ", "alertas: "))
    axes[0].axvline(25, color="black", ls=":", lw=1)
    axes[0].text(26, axes[0].get_ylim()[1] * 0.9, "caso base\n(15 000 / 600 = 25)", fontsize=7.5)
    axes[0].set_xscale("log")
    axes[0].set_xticks([6, 10, 25, 50, 100], ["6", "10", "25", "50", "100"])
    axes[0].set(title="Costo anual en prueba según la razón C_falla / C_falsa alarma", xlabel="R = C_f / C_fa (C_fa = 600, C_tp = 3 000)",
                ylabel="millones de u.m. por año")
    axes[0].legend(fontsize=7.5)
    rtf = s[s["política"] == "Operar hasta la falla"].set_index("R")["costo anual"]
    for pol, (col, ls) in styles.items():
        if pol == "Operar hasta la falla":
            continue
        g = s[s["política"] == pol].set_index("R")["costo anual"].sort_index()
        axes[1].plot(g.index, 100 * (rtf.loc[g.index] - g) / rtf.loc[g.index], ls, marker="o", ms=3, color=col)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xscale("log")
    axes[1].set_xticks([6, 10, 25, 50, 100], ["6", "10", "25", "50", "100"])
    axes[1].set(title="Ahorro frente a operar hasta la falla", xlabel="R = C_f / C_fa", ylabel="% de ahorro")
    plt.tight_layout()
    savefig(fig, "07_sensitivity_test", FIG)
    plt.close(fig)


def fig_test_timeline():
    te = pd.read_parquet(PRED / "test.parquet")
    te["p"] = _calibrated(te, CHOSEN)[1]
    iv = pd.read_csv(RES / "interventions_test.csv", parse_dates=["datetime"])
    failures, errors, maint = load_failures(), load_errors(), load_maint()
    lo, hi = te["datetime"].min(), te["datetime"].max() + pd.Timedelta(hours=24)
    fpm = failures[(failures["datetime"] > lo) & (failures["datetime"] <= hi)].groupby("machineID").size()
    fa = iv[~iv["acertada"]].groupby("machineID").size()
    mid = int((fpm + fa.reindex(fpm.index).fillna(0) * 0.5).idxmax())
    g = te[te["machineID"] == mid].sort_values("datetime")
    thr = dec["politica"][CHOSEN]["umbral"]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(g["datetime"], g["p"], color=C_BLUE, lw=1, label="p(falla en 24 h), calibrada")
    ax.fill_between(g["datetime"], 0, g["y_bin"], color=C_RED, alpha=0.12, step="mid", label="ventana positiva real")
    ax.axhline(thr, color=C_GRAY, ls="--", lw=1, label=f"umbral θ = {thr:.3g}")
    for df, c, mk, lab, yv in [(errors, C_ORANGE, "x", "error", 1.05), (maint, C_GREEN, "^", "reemplazo", 1.12), (failures, C_RED, "v", "falla", 1.19)]:
        s = df[(df["machineID"] == mid) & (df["datetime"] >= lo) & (df["datetime"] <= hi)]
        ax.plot(s["datetime"], np.full(len(s), yv), mk, color=c, ms=6, label=lab, ls="none")
    ivm = iv[iv["machineID"] == mid]
    for _, r in ivm.iterrows():
        ax.axvline(r["datetime"], color=C_GREEN if r["acertada"] else C_PURPLE, lw=1.2, alpha=0.8)
    ax.plot([], [], color=C_GREEN, label="intervención acertada")
    ax.plot([], [], color=C_PURPLE, label="falsa alarma")
    ax.set(title=f"Máquina {mid} en el periodo de prueba: probabilidad, eventos e intervenciones de la política", ylim=(0, 1.26), ylabel="probabilidad")
    ax.legend(fontsize=7.5, ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    savefig(fig, "08_test_timeline", FIG)
    plt.close(fig)


def fig_lead_test():
    lt = pd.read_csv(RES / "lead_time_test.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    v = lt["lead_h"].dropna()
    ax.hist(v, bins=np.arange(0, max(v.max(), 48) + 2, 1), color=C_BLUE)
    ax.axvline(24, color=C_RED, ls="--", lw=1, label="H = 24 h")
    ax.set(title=f"Anticipación por falla en prueba (n = {len(lt)}, {lt['lead_h'].isna().sum()} sin alerta sostenida)",
           xlabel="horas entre la primera alerta sostenida (≥ 3 h) y la falla", ylabel="fallas")
    ax.legend()
    plt.tight_layout()
    savefig(fig, "09_lead_time_test", FIG)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_transformer, fig_calibration_uncertainty, fig_ig, fig_policy_val, fig_calendar, fig_costs_test,
              fig_sensitivity, fig_test_timeline, fig_lead_test):
        f()
        print("ok", f.__name__)
