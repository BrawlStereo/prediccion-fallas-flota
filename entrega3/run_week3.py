"""Entrega 3: modelo avanzado, incertidumbre, interpretabilidad, política de mantenimiento y evaluación final.

Tres etapas, en este orden (desde la raíz del repositorio):

  python entrega3/run_week3.py train   # entrena: líneas base, ensamble de 5 CNN-LSTM, Transformer (L = 24 y 72)
  python entrega3/run_week3.py val     # SOLO validación: calibración, incertidumbre, IG, umbral, calendario,
                                       # sensibilidad; escribe results/decisions.json (decisiones congeladas)
  python entrega3/run_week3.py test    # ÚNICO uso de prueba: aplica decisions.json sin modificarlo
  python entrega3/run_week3.py all     # las tres

`val` no carga test.parquet en ningún momento (SplitIndex solo de train y val). `test` se niega a correr si
decisions.json no existe y guarda su hash SHA-256 junto a los resultados, para que se pueda verificar que las
decisiones no cambiaron después de ver prueba. Los pesos de los modelos (model.pt, pocos cientos de KB) se
versionan: `val` y `test` se pueden reproducir sin reentrenar.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.baselines import fit_all
from src.calibration import Calibrator, calibration_report, crossfit_compare, reliability
from src.data import COMPS, INTERIM_DIR, SPLITS, load_failures, load_maint, load_split
from src.features import ALL_FEATURES
from src.interpret import ig_ensemble
from src.labels import CLASSES
from src.metrics import binary_report, confusion, f1_per_class, lead_time
from src.models import build_model, n_params
from src.pipeline import build_interim
from src.policy import (COSTS, AlertSimulator, bayes_threshold, calendar_cost, choose_threshold,
                        component_ages_at_failure, recost, simulate_calendar, threshold_grid)
from src.train import fit, get_device, predict_logits, set_seed
from src.windows import CHANNELS, prepare

E3 = ROOT / "entrega3"
RES = E3 / "results"
RUNS = RES / "runs"
PRED_DIR = INTERIM_DIR / "preds"
DECISIONS = RES / "decisions.json"

# --------------------------------------------------------------------------- configuración declarada
E2_BEST = json.loads((ROOT / "entrega2" / "results" / "optuna_best.json").read_text(encoding="utf-8"))
CNN_HP = {k: v for k, v in E2_BEST["best_params"].items() if k in ("hidden", "dropout", "filters")}
CNN_TRAIN = {"lr": E2_BEST["best_params"]["lr"], "weight_decay": E2_BEST["best_params"]["weight_decay"],
             "lam": E2_BEST["best_params"]["lam"], "batch": 512, "max_epochs": 12, "patience": 3}
L_CNN = E2_BEST["L"]  # 24
ENSEMBLE_SEEDS = (14, 15, 16, 17, 18)  # la semilla 14 reproduce la corrida final de la Entrega 2
TRANSFORMER_HP = dict(d_model=64, heads=4, layers=2, ff=128, dropout=0.1)
TRANSFORMER_TRAIN = {"lr": 5e-4, "weight_decay": 1e-4, "lam": 1.0, "batch": 512, "max_epochs": 12, "patience": 3}
TRANSFORMER_L = (24, 72)  # presupuesto declarado: 2 corridas
COST_RATIOS = (6, 8, 10, 15, 20, 25, 35, 50, 75, 100)  # C_f / C_fa con C_fa = 600 y C_tp = 3 000
CAL_COSTS = {"C_cal = 3 000 (base)": 3000.0, "C_cal = 600": 600.0}
CAL_T_DAYS = list(range(15, 361, 15))
ONEWAY = {"fail": (7_500.0, 30_000.0), "tp": (1_500.0, 6_000.0), "fa": (300.0, 1_200.0)}
DL_MODELS = ("CNN-LSTM", "Ensamble CNN-LSTM (5)", "Transformer")


# CSV con finales de línea LF también en Windows (pandas usa os.linesep por defecto)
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


# =========================================================================== etapa 1: entrenamiento
def stage_train():
    build_interim()
    RUNS.mkdir(parents=True, exist_ok=True)
    for f in PRED_DIR.glob("*.parquet"):  # predicciones de modelos anteriores
        f.unlink()
    device = get_device()
    t0 = time.time()
    wt, norm, splits, machines, start = prepare(device)  # solo train y val
    print(f"tensor listo en {time.time() - t0:.0f} s en {device}; train {len(splits['train'])}, val {len(splits['val'])}")

    def train_one(name, arch, L, hp, tk, seed):
        set_seed(seed)
        model = build_model(arch, **hp)
        print(f"\n=== {name}: {arch} L={L} seed={seed} {hp} {tk} ({n_params(model):,} parámetros)")
        model, hist = fit(model, wt, splits["train"], splits["val"], L, strategy="weighted", seed=seed, **tk)
        out = RUNS / name
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        torch.save(model.state_dict(), out / "model.pt")
        best = max(hist, key=lambda r: r["val_pr_auc"])
        jdump({"name": name, "arch": arch, "L": L, "seed": seed, "hp": hp, "train": tk, "n_params": n_params(model),
               "best_epoch": int(best["epoch"]), "epochs": len(hist), "val_pr_auc": float(best["val_pr_auc"]),
               "seconds": float(sum(r["seconds"] for r in hist)), "device": str(device)}, out / "config.json")

    for s in ENSEMBLE_SEEDS:
        train_one(f"cnnlstm_s{s}", "cnnlstm", L_CNN, CNN_HP, CNN_TRAIN, s)
    for L in TRANSFORMER_L:
        train_one(f"transformer_L{L}", "transformer", L, TRANSFORMER_HP, TRANSFORMER_TRAIN, 14)


def load_model(name, device):
    cfg = json.loads((RUNS / name / "config.json").read_text(encoding="utf-8"))
    model = build_model(cfg["arch"], **cfg["hp"])
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location=device))
    return model.to(device).eval(), cfg


# =========================================================================== predicciones
def predictions(split):
    """Logits/probabilidades sin calibrar de todos los modelos en un conjunto ('val' o 'test')."""
    path = PRED_DIR / f"{split}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    build_interim()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    wt, norm, sp, machines, start = prepare(device, splits=(split,))
    s = sp[split]
    out = pd.DataFrame({"machineID": s.machineID, "datetime": s.datetime, "y_bin": s.y_bin.astype(int),
                        "y_cls": s.y_cls, "h_to_failure": s.h_to_failure})
    # deep learning
    zb_members, pc_members = [], []
    for seed in ENSEMBLE_SEEDS:
        model, cfg = load_model(f"cnnlstm_s{seed}", device)
        zb, zc = predict_logits(model, wt, s, cfg["L"])
        out[f"z_cnnlstm_s{seed}"] = zb
        zb_members.append(zb)
        pc_members.append(torch.softmax(torch.from_numpy(zc), 1).numpy())
        if seed == ENSEMBLE_SEEDS[0]:
            for i, c in enumerate(CLASSES):
                out[f"pc_cnnlstm_{c}"] = pc_members[-1][:, i]
    out["z_ensemble"] = np.mean(zb_members, axis=0)
    pc = np.mean(pc_members, axis=0)
    for i, c in enumerate(CLASSES):
        out[f"pc_ensemble_{c}"] = pc[:, i]
    for L in TRANSFORMER_L:
        model, cfg = load_model(f"transformer_L{L}", device)
        zb, zc = predict_logits(model, wt, s, cfg["L"])
        out[f"z_transformer_L{L}"] = zb
        pcz = torch.softmax(torch.from_numpy(zc), 1).numpy()
        for i, c in enumerate(CLASSES):
            out[f"pc_transformer_L{L}_{c}"] = pcz[:, i]
    # líneas base (se reentrenan: deterministas, semilla 42)
    tr = load_split("train")
    df = load_split(split)
    assert (df["datetime"].to_numpy() == out["datetime"].to_numpy()).all()
    for name, (mb, mc) in fit_all(tr).items():
        key = "lgbm" if name == "LightGBM" else "logreg"
        p = np.clip(mb.predict_proba(df[ALL_FEATURES])[:, 1], 1e-9, 1 - 1e-9)
        out[f"z_{key}"] = np.log(p / (1 - p))
        pcb = mc.predict_proba(df[ALL_FEATURES])
        for i, c in enumerate(CLASSES):
            out[f"pc_{key}_{c}"] = pcb[:, i]
    out.to_parquet(path, index=False)
    return out


def model_columns(transformer_L):
    """nombre -> (columna de logit binario, prefijo de probabilidades multiclase)."""
    return {"Regresión logística": ("z_logreg", "pc_logreg"), "LightGBM": ("z_lgbm", "pc_lgbm"),
            "CNN-LSTM": (f"z_cnnlstm_s{ENSEMBLE_SEEDS[0]}", "pc_cnnlstm"),
            "Ensamble CNN-LSTM (5)": ("z_ensemble", "pc_ensemble"),
            "Transformer": (f"z_transformer_L{transformer_L}", f"pc_transformer_L{transformer_L}")}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def metrics_row(df, p, pc, thr_lead, failures):
    rep = binary_report(df["y_bin"], p, 0.80)
    f1 = f1_per_class(df["y_cls"], pc, CLASSES)
    lt = lead_time(pd.DataFrame({"machineID": df["machineID"], "datetime": df["datetime"], "p": p}), failures, thr_lead)
    return {"PR-AUC": rep["PR-AUC"], "ROC-AUC": rep["ROC-AUC"], "recall@P≥0.80": rep["recall@P≥0.80"],
            "umbral P≥0.80": rep["umbral"], "F1 macro": f1["macro"], **{f"F1 {c}": f1[c] for c in CLASSES},
            **{k: v for k, v in calibration_report(df["y_bin"], p).items() if k in ("Brier", "NLL", "ECE")},
            "fallas": len(lt), "fallas anticipadas": float(lt["lead_h"].notna().mean()),
            "anticipación mediana (h)": float(lt["lead_h"].median()), "anticipación media (h)": float(lt["lead_h"].mean())}


# =========================================================================== etapa 2: validación
def stage_val():
    RES.mkdir(parents=True, exist_ok=True)
    failures, maint = load_failures(), load_maint()
    va = predictions("val")
    month = pd.to_datetime(va["datetime"]).dt.month.to_numpy()

    # --- 3.1 Transformer: L elegida por PR-AUC de validación (presupuesto declarado de 2 corridas)
    tl = {L: binary_report(va["y_bin"], sigmoid(va[f"z_transformer_L{L}"]))["PR-AUC"] for L in TRANSFORMER_L}
    transformer_L = max(tl, key=tl.get)
    cols = model_columns(transformer_L)
    runs = []
    for d in sorted(RUNS.iterdir()):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        runs.append({"corrida": c["name"], "arquitectura": c["arch"], "L": c["L"], "semilla": c["seed"],
                     "parámetros": c["n_params"], "épocas": c["epochs"], "mejor época": c["best_epoch"],
                     "PR-AUC val": c["val_pr_auc"], "s/época": c["seconds"] / c["epochs"]})
    pd.DataFrame(runs).to_csv(RES / "runs_summary.csv", index=False)

    # --- 3.2 calibración: comparación honesta (ajuste en un mes, evaluación en el otro) y ajuste final en validación
    calib, cal_rows, rel_rows = {}, [], []
    for name, (zc, _) in cols.items():
        cmp_ = crossfit_compare(va[zc], va["y_bin"], month)
        kind = cmp_["NLL"].idxmin()
        calib[name] = Calibrator(kind).fit(va[zc], va["y_bin"])
        for k, r in cmp_.iterrows():
            cal_rows.append({"modelo": name, "calibrador": k, **r.to_dict(), "elegido": k == kind})
    cal_cmp = pd.DataFrame(cal_rows)
    cal_cmp.to_csv(RES / "calibration_crossfit_val.csv", index=False)
    ens = cols["Ensamble CNN-LSTM (5)"][0]
    for label, p in [("sin calibrar", sigmoid(va[ens])), ("calibrado", calib["Ensamble CNN-LSTM (5)"].transform(va[ens]))]:
        r = reliability(va["y_bin"], p)
        r["versión"] = label
        rel_rows.append(r.reset_index().rename(columns={"p": "bin"}))
    pd.concat(rel_rows).to_csv(RES / "reliability_ensemble_val.csv", index=False)

    # --- métricas en validación (probabilidad calibrada)
    pv = {name: calib[name].transform(va[zc]) for name, (zc, _) in cols.items()}
    rows = []
    for name, (zc, pref) in cols.items():
        thr = binary_report(va["y_bin"], pv[name])["umbral"]
        rows.append({"modelo": name, **metrics_row(va, pv[name], va[[f"{pref}_{c}" for c in CLASSES]].to_numpy(), thr, failures)})
    val_metrics = pd.DataFrame(rows).set_index("modelo")
    val_metrics.to_csv(RES / "metrics_val.csv")
    print(val_metrics[["PR-AUC", "ROC-AUC", "recall@P≥0.80", "F1 macro", "Brier", "ECE"]].round(4))

    # --- incertidumbre (3.2): ensamble de 5 CNN-LSTM (desviación entre miembros) y MC Dropout del Transformer
    members = np.stack([calib["Ensamble CNN-LSTM (5)"].transform(va[f"z_cnnlstm_s{s}"]) for s in ENSEMBLE_SEEDS], 1)
    mc = mc_dropout_val(transformer_L, calib["Transformer"])
    unc = pd.DataFrame({"y": va["y_bin"], "p_ens": pv["Ensamble CNN-LSTM (5)"], "std_ens": members.std(1),
                        "p_tr": pv["Transformer"], "p_tr_mc": mc.mean(1), "std_tr": mc.std(1)})
    unc.to_parquet(PRED_DIR / "uncertainty_val.parquet", index=False)

    # --- 3.4 política: umbral y k por modelo, mínimo costo en validación
    grid = threshold_grid(None)
    sims = {name: AlertSimulator(pd.DataFrame({"machineID": va["machineID"], "datetime": va["datetime"], "p": pv[name]}), failures)
            for name in cols}
    policy, sweeps, sw_by = {}, [], {}
    for name, sim in sims.items():
        sw = sim.sweep(grid)
        sw["modelo"] = name
        sweeps.append(sw)
        sw_by[name] = sw
        thr, k = choose_threshold(sw)
        r = sim.run(thr, k)
        r["costo"] = sim.cost(r)
        policy[name] = {"umbral": thr, "k": k, "costo_val": r["costo"], "costo_anual_val": r["costo"] * sim.annual_factor(),
                        **{kk: r[kk] for kk in ("fallas", "fallas_evitadas", "falsas_alarmas", "intervenciones")}}
    pd.concat(sweeps).to_parquet(RES / "policy_sweep_val.parquet", index=False)

    # modelo elegido entre los de deep learning: menor costo en validación; empate -> mayor PR-AUC
    chosen = min(DL_MODELS, key=lambda m: (round(policy[m]["costo_val"], 6), -val_metrics.loc[m, "PR-AUC"]))
    print("modelo elegido:", chosen, policy[chosen])

    # --- calendario: T por componente en el periodo train+val (fallas hasta el 31 oct), para cada C_cal
    lo, hi = SPLITS["train"][0], SPLITS["val"][1]
    grid_T = [d * 24 for d in CAL_T_DAYS] + [np.inf]
    cal_rows = []
    for T in grid_T:
        sim = simulate_calendar(maint, failures, {c: T for c in COMPS}, lo, hi)
        for c in COMPS:
            cal_rows.append({"T_dias": T / 24, "comp": c, **sim.loc[c].to_dict()})
    cal_tv = pd.DataFrame(cal_rows)
    cal_tv.to_csv(RES / "calendar_sweep_trainval.csv", index=False)

    def best_T(c_cal, c_fail=COSTS["fail"]):
        cc = cal_tv.assign(costo=cal_tv["reemplazos_forzados"] * c_cal + cal_tv["fallas"] * c_fail)
        return {c: float(g.loc[g["costo"].idxmin(), "T_dias"]) for c, g in cc.groupby("comp")}

    calendar = {k: best_T(v) for k, v in CAL_COSTS.items()}
    ages = component_ages_at_failure(maint, failures[(failures["datetime"] > lo) & (failures["datetime"] <= hi)])
    ages.to_csv(RES / "failure_ages_trainval.csv", index=False)

    # --- sensibilidad: para cada razón C_f / C_fa se re-eligen umbral y T en validación / train+val
    sens = {}
    for R in COST_RATIOS:
        costs = {**COSTS, "fail": COSTS["fa"] * R}
        entry = {"costs": costs, "bayes": bayes_threshold(costs)}
        for name in (chosen, "LightGBM"):
            thr, k = choose_threshold(recost(sw_by[name], costs))
            entry[name] = {"umbral": thr, "k": k}
        entry["calendario"] = {k: best_T(v, costs["fail"]) for k, v in CAL_COSTS.items()}
        sens[str(R)] = entry
    oneway = {}
    for cname, vals in ONEWAY.items():
        for v in vals:
            costs = {**COSTS, cname: v}
            thr, k = choose_threshold(recost(sw_by[chosen], costs))
            oneway[f"{cname}={v:g}"] = {"costs": costs, "umbral": thr, "k": k,
                                        "calendario": {kk: best_T(vv, costs["fail"]) for kk, vv in CAL_COSTS.items()}}

    # --- 3.3 interpretabilidad: IG del logit binario en las horas positivas de validación
    integrated_gradients_val(transformer_L)

    decisions = {
        "creado": datetime.now().isoformat(timespec="seconds"),
        "nota": "Generado solo con train/val. La etapa test lo lee y no lo modifica.",
        "transformer_L": transformer_L, "transformer_pr_auc_val": tl,
        "calibradores": {k: v.to_dict() for k, v in calib.items()},
        "modelo_elegido": chosen, "politica": policy, "costos": COSTS, "umbral_bayes": bayes_threshold(),
        "calendario_T_dias": calendar, "sensibilidad": sens, "sensibilidad_1via": oneway,
        "umbral_lead_P080": {name: float(val_metrics.loc[name, "umbral P≥0.80"]) for name in cols},
    }
    if same_content(DECISIONS, decisions):
        # reproducción: mismas decisiones que las congeladas; se conserva el archivo original (y su SHA-256)
        print("\nlas decisiones recalculadas son idénticas a las congeladas; decisions.json no se modifica")
    else:
        jdump(decisions, DECISIONS)
    print(f"\ndecisiones congeladas en {DECISIONS.relative_to(ROOT)}  sha256 {sha256(DECISIONS)[:16]}…")


MC_PASSES = 30


def mc_dropout_val(transformer_L, calibrator):
    """MC Dropout (Gal y Ghahramani, 2016): 30 pasadas con dropout activo; probabilidad calibrada por pasada."""
    device = get_device()
    wt, norm, sp, machines, start = prepare(device, splits=("val",))
    model, cfg = load_model(f"transformer_L{transformer_L}", device)
    torch.manual_seed(14)
    out = []
    for _ in range(MC_PASSES):
        zb, _ = predict_logits(model, wt, sp["val"], cfg["L"], mc_dropout=True)
        out.append(calibrator.transform(zb))
    return np.stack(out, 1)


def integrated_gradients_val(transformer_L):
    """IG del logit binario en las horas positivas de validación, para el Transformer elegido y para el
    ensamble de CNN-LSTM. Guarda el promedio (con signo y en valor absoluto) por componente, hora y canal."""
    device = get_device()
    wt, norm, sp, machines, start = prepare(device, splits=("val",))
    s = sp["val"]
    pos = np.flatnonzero(s.y_bin == 1)
    grp = {"sensores": slice(0, 4), "errores": slice(4, 9), "horas desde reemplazo": slice(9, 13)}
    sets = {"transformer": ([load_model(f"transformer_L{transformer_L}", device)[0]], transformer_L),
            "cnnlstm": ([load_model(f"cnnlstm_s{seed}", device)[0] for seed in ENSEMBLE_SEEDS], L_CNN)}
    for key, (models, L) in sets.items():
        attr = ig_ensemble(models, wt, s.m[pos], s.t[pos], L, output="bin", steps=32)
        rows = []
        for k, c in enumerate(CLASSES[1:], start=1):
            sel = s.y_cls[pos] == k
            a, a_abs = attr[sel].mean(0), np.abs(attr[sel]).mean(0)
            for i in range(L):
                for j, ch in enumerate(CHANNELS):
                    rows.append({"comp": c, "lag_h": L - 1 - i, "canal": ch, "ig": float(a[i, j]),
                                 "ig_abs": float(a_abs[i, j]), "n": int(sel.sum())})
        pd.DataFrame(rows).to_csv(RES / f"ig_val_{key}.csv", index=False)
        htf = s.h_to_failure[pos]
        rows = []
        for h in range(1, 25):
            m = htf == h
            if m.any():
                rows.append({"h_to_failure": h, **{g: float(attr[m][:, :, sl].sum((1, 2)).mean()) for g, sl in grp.items()}})
        pd.DataFrame(rows).to_csv(RES / f"ig_by_htf_val_{key}.csv", index=False)


def component_hit(events, df, pref, failures, window=24):
    """Para cada intervención acertada: ¿el componente con mayor probabilidad (sin contar 'ninguno') en la
    hora de la intervención es uno de los que fallan en la ventana?"""
    key = df.set_index(["machineID", "datetime"])[[f"{pref}_{c}" for c in COMPS]]
    events = events.copy()
    pc = key.loc[list(zip(events["machineID"], events["datetime"]))].to_numpy()
    events["componente_predicho"] = [COMPS[i] for i in pc.argmax(1)]
    ok = []
    for r in events.itertuples():
        f = failures[(failures["machineID"] == r.machineID) & (failures["datetime"] > r.datetime)
                     & (failures["datetime"] <= r.datetime + pd.Timedelta(hours=window))]
        ok.append(bool(r.acertada) and r.componente_predicho in set(f["failure"].astype(str)))
    events["componente_correcto"] = ok
    return events


# =========================================================================== etapa 3: prueba (una sola vez)
def stage_test():
    if not DECISIONS.exists():
        raise SystemExit("Falta entrega3/results/decisions.json: corre primero la etapa val.")
    dec = json.loads(DECISIONS.read_text(encoding="utf-8"))
    digest = sha256(DECISIONS)
    failures, maint = load_failures(), load_maint()
    te = predictions("test")
    cols = model_columns(dec["transformer_L"])
    calib = {k: Calibrator(v["kind"]) for k, v in dec["calibradores"].items()}
    for k, v in dec["calibradores"].items():
        calib[k].a, calib[k].b = v["a"], v["b"]
    pt = {name: calib[name].transform(te[zc]) for name, (zc, _) in cols.items()}

    # métricas en prueba (umbral de anticipación congelado: el de precisión ≥ 0.80 en validación)
    rows = []
    for name, (zc, pref) in cols.items():
        pc = te[[f"{pref}_{c}" for c in CLASSES]].to_numpy()
        r = metrics_row(te, pt[name], pc, dec["umbral_lead_P080"][name], failures)
        thr = dec["umbral_lead_P080"][name]
        yhat = pt[name] >= thr
        r["precisión @umbral val"] = float((te["y_bin"][yhat] == 1).mean()) if yhat.any() else np.nan
        r["recall @umbral val"] = float(yhat[te["y_bin"] == 1].mean())
        rows.append({"modelo": name, **r})
    test_metrics = pd.DataFrame(rows).set_index("modelo")
    test_metrics.to_csv(RES / "metrics_test.csv")
    chosen = dec["modelo_elegido"]
    confusion(te["y_cls"], te[[f"{cols[chosen][1]}_{c}" for c in CLASSES]].to_numpy(), CLASSES).to_csv(RES / "confusion_test.csv")
    lt = lead_time(pd.DataFrame({"machineID": te["machineID"], "datetime": te["datetime"], "p": pt[chosen]}),
                   failures, dec["politica"][chosen]["umbral"])
    lt.to_csv(RES / "lead_time_test.csv", index=False)
    rel = reliability(te["y_bin"], pt[chosen])
    rel.to_csv(RES / "reliability_test.csv")

    # política en prueba
    t_lo, t_hi = te["datetime"].min(), te["datetime"].max()
    t_hi_f = t_hi + pd.Timedelta(hours=24)
    sims = {name: AlertSimulator(pd.DataFrame({"machineID": te["machineID"], "datetime": te["datetime"], "p": pt[name]}), failures)
            for name in cols}
    any_sim = sims[chosen]
    af = any_sim.annual_factor()
    weeks = any_sim.period_hours() / (24 * 7)
    n_fail = any_sim.n_fail

    def model_row(name, costs, thr, k, label):
        r = sims[name].run(thr, k)
        cost = sims[name].cost(r, costs)
        return {"política": label, "costo periodo": cost, "costo anual": cost * af, "fallas": n_fail,
                "fallas evitadas": r["fallas_evitadas"], "fallas no anticipadas": r["fallas_no_anticipadas"],
                "intervenciones": r["intervenciones"], "falsas alarmas": r["falsas_alarmas"],
                "falsas alarmas/semana": r["falsas_alarmas"] / weeks, "anticipación media (h)": r["anticipacion_media_h"],
                "umbral": thr, "k": k}

    def calendar_row(T_days, c_cal, costs, label):
        sim = simulate_calendar(maint, failures, {c: T_days[c] * 24 for c in COMPS}, t_lo, t_hi_f)
        cost = calendar_cost(sim, c_cal, costs)
        return {"política": label, "costo periodo": cost, "costo anual": cost * af, "fallas": int(sim["fallas"].sum() + sim["fallas_evitadas"].sum()),
                "fallas evitadas": int(sim["fallas_evitadas"].sum()), "fallas no anticipadas": int(sim["fallas"].sum()),
                "intervenciones": int(sim["reemplazos_forzados"].sum()), "falsas alarmas": np.nan,
                "falsas alarmas/semana": np.nan, "anticipación media (h)": np.nan,
                "T (días)": ", ".join(f"{c}: {'∞' if not np.isfinite(T_days[c]) else int(T_days[c])}" for c in COMPS)}

    def run_to_failure_row(costs):
        cost = n_fail * costs["fail"]
        return {"política": "Operar hasta la falla", "costo periodo": cost, "costo anual": cost * af, "fallas": n_fail,
                "fallas evitadas": 0, "fallas no anticipadas": n_fail, "intervenciones": 0, "falsas alarmas": 0,
                "falsas alarmas/semana": 0.0}

    rows = [run_to_failure_row(COSTS)]
    for k, c_cal in CAL_COSTS.items():
        rows.append(calendar_row(dec["calendario_T_dias"][k], c_cal, COSTS, f"Calendario ({k})"))
    pol = dec["politica"][chosen]
    rows.append(model_row(chosen, COSTS, pol["umbral"], pol["k"], f"Alertas del modelo: {chosen}"))
    for name in cols:
        if name != chosen:
            rows.append(model_row(name, COSTS, dec["politica"][name]["umbral"], dec["politica"][name]["k"], f"(referencia) Alertas: {name}"))
    rows.append({"política": "(cota) Predictor perfecto", "costo periodo": n_fail * COSTS["tp"], "costo anual": n_fail * COSTS["tp"] * af,
                 "fallas": n_fail, "fallas evitadas": n_fail, "fallas no anticipadas": 0, "intervenciones": n_fail,
                 "falsas alarmas": 0, "falsas alarmas/semana": 0.0, "anticipación media (h)": 24.0})
    costs_test = pd.DataFrame(rows)
    rtf = costs_test.loc[0, "costo anual"]
    costs_test["ahorro anual vs operar hasta la falla"] = rtf - costs_test["costo anual"]
    costs_test["ahorro %"] = 100 * costs_test["ahorro anual vs operar hasta la falla"] / rtf
    costs_test.to_csv(RES / "policy_costs_test.csv", index=False)
    print(costs_test[["política", "costo anual", "fallas evitadas", "falsas alarmas", "ahorro %"]].round(1).to_string())
    events = sims[chosen].run(pol["umbral"], pol["k"], detail=True)["eventos"]
    events = component_hit(events, te, cols[chosen][1], failures)
    events.to_csv(RES / "interventions_test.csv", index=False)
    va = predictions("val")  # solo para comparar la misma métrica en validación
    sim_val = AlertSimulator(pd.DataFrame({"machineID": va["machineID"], "datetime": va["datetime"],
                                           "p": calib[chosen].transform(va[cols[chosen][0]])}), failures)
    ev_val = component_hit(sim_val.run(pol["umbral"], pol["k"], detail=True)["eventos"], va, cols[chosen][1], failures)
    comp_acc = {s_: float(e.loc[e["acertada"], "componente_correcto"].mean()) for s_, e in (("val", ev_val), ("test", events))}

    # sensibilidad en prueba con las decisiones congeladas para cada razón
    srows = []
    for R, e in dec["sensibilidad"].items():
        costs = e["costs"]
        base = run_to_failure_row(costs)
        srows.append({"R": float(R), "política": "Operar hasta la falla", "costo anual": base["costo anual"]})
        for k, c_cal in CAL_COSTS.items():
            srows.append({"R": float(R), "política": f"Calendario ({k})", "costo anual": calendar_row(e["calendario"][k], c_cal, costs, "")["costo anual"]})
        for name in (chosen, "LightGBM"):
            r = model_row(name, costs, e[name]["umbral"], e[name]["k"], "")
            srows.append({"R": float(R), "política": f"Alertas: {name}", "costo anual": r["costo anual"],
                          "umbral": e[name]["umbral"], "k": e[name]["k"], "falsas alarmas/semana": r["falsas alarmas/semana"],
                          "fallas evitadas": r["fallas evitadas"]})
    sens = pd.DataFrame(srows)
    sens.to_csv(RES / "sensitivity_ratio_test.csv", index=False)
    orows = []
    for key, e in dec["sensibilidad_1via"].items():
        costs = e["costs"]
        r = model_row(chosen, costs, e["umbral"], e["k"], "")
        rtf_c = run_to_failure_row(costs)["costo anual"]
        cal = calendar_row(e["calendario"]["C_cal = 3 000 (base)"], 3000.0, costs, "")["costo anual"]
        orows.append({"variación": key, "costo anual modelo": r["costo anual"], "costo anual operar hasta la falla": rtf_c,
                      "costo anual calendario": cal, "ahorro anual modelo": rtf_c - r["costo anual"], "umbral": e["umbral"], "k": e["k"]})
    pd.DataFrame(orows).to_csv(RES / "sensitivity_oneway_test.csv", index=False)

    access_path = RES / "test_access.json"
    now = datetime.now().isoformat(timespec="seconds")
    first = json.loads(access_path.read_text(encoding="utf-8")) if access_path.exists() else {}
    if first.get("decisions_sha256") == digest:
        # mismas decisiones ya evaluadas: se conserva la fecha de la evaluación original y se anota la reproducción
        evaluated, reproduced = first["evaluado"], now
    else:
        evaluated, reproduced = now, None
    jdump({"evaluado": evaluated, "ultima_reproduccion": reproduced, "decisions_sha256": digest,
           "periodo_horas": [str(t_lo), str(t_hi)], "fallas_en_periodo": n_fail, "factor_anual": af,
           "semanas": weeks, "componente_correcto_en_intervenciones_acertadas": comp_acc},
          access_path)
    print(f"\nprueba evaluada con decisions.json sha256 {digest[:16]}…")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "val", "test", "all"])
    a = ap.parse_args()
    if a.stage in ("train", "all"):
        stage_train()
    if a.stage in ("val", "all"):
        stage_val()
    if a.stage in ("test", "all"):
        stage_test()
