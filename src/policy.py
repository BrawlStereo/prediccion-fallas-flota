"""Política de mantenimiento y costo esperado (actividad 3.4).

Costos (Tabla 3 del enunciado, unidades monetarias):
    falla no anticipada            C_f  = 15 000
    intervención preventiva acertada C_tp = 3 000   (hay una falla real en las 24 h siguientes)
    falsa alarma                   C_fa = 600     (inspección sin falla, paro planeado breve)

Las tres políticas se evalúan sobre las MISMAS fallas observadas de un periodo, contadas como en
src.metrics.lead_time: las fallas con fecha en (t_lo, t_hi + 24 h], donde [t_lo, t_hi] son las horas a
predecir del conjunto. Cada registro de PdM_failures es una falla (dos componentes que fallan en la misma
visita son dos fallas). El mantenimiento programado que ya existe en los datos es común a las tres
políticas y no se cuenta.

1. Operar hasta la falla: toda falla cuesta C_f.

2. Alertas del modelo (umbral θ, k horas seguidas). Regla causal: en la hora t se interviene la máquina si
   p ≥ θ en las horas t-k+1, ..., t y no hay otra intervención en curso. Una intervención en s cubre
   (s, s + 24 h]: cada falla de esa máquina en esa ventana se evita y cuesta C_tp; si no hay ninguna, la
   intervención es una falsa alarma (C_fa). Mientras dura la ventana no se lanza otra intervención en esa
   máquina (las ventanas no se traslapan, así que una falla no se cuenta dos veces).

3. Reemplazo por calendario: cada componente c se reemplaza cuando su edad (horas desde el último
   reemplazo) llega a T_c, además de los reemplazos que ya existen en los datos. Cada reemplazo forzado
   cuesta C_cal (supuesto base C_cal = C_tp = 3 000: paro planeado + componente; en la sensibilidad se usa
   también C_cal = C_fa = 600). Una falla observada con edad a > T_c se evita (el componente se habría
   cambiado antes) y no reinicia la edad; si a ≤ T_c ocurre y cuesta C_f. Es optimista para el calendario:
   supone que el componente nuevo no falla antes del siguiente evento observado.
"""
import numpy as np
import pandas as pd

from .data import COMPS

COSTS = {"fail": 15_000.0, "tp": 3_000.0, "fa": 600.0}
HOUR = np.timedelta64(1, "h")
YEAR_H = 24 * 365


def period_failures(failures, t_lo, t_hi, h=24):
    """Fallas que generan alguna hora positiva en [t_lo, t_hi] (fecha en (t_lo, t_hi + h])."""
    t_lo, t_hi = pd.Timestamp(t_lo), pd.Timestamp(t_hi)
    f = failures[(failures["datetime"] > t_lo) & (failures["datetime"] <= t_hi + pd.Timedelta(hours=h))]
    return f.sort_values(["machineID", "datetime"]).reset_index(drop=True)


def bayes_threshold(costs=COSTS):
    """Umbral óptimo por hora con probabilidades calibradas: intervenir si
    p C_tp + (1 - p) C_fa < p C_f  <=>  p > C_fa / (C_f - C_tp + C_fa)."""
    return costs["fa"] / (costs["fail"] - costs["tp"] + costs["fa"])


# ----------------------------------------------------------------------------- política del modelo
class AlertSimulator:
    """Precalcula por máquina las horas y probabilidades para barrer muchos umbrales rápido."""

    def __init__(self, pred, failures, window=24):
        pred = pred.sort_values(["machineID", "datetime"])
        self.t_lo, self.t_hi = pred["datetime"].min(), pred["datetime"].max()
        self.fail = period_failures(failures, self.t_lo, self.t_hi)
        self.n_fail = len(self.fail)
        self.window = np.timedelta64(window, "h")
        self.hours = len(pred) / pred["machineID"].nunique()
        self.n_machines = pred["machineID"].nunique()
        self.machines = []
        fails = {m: g["datetime"].to_numpy() for m, g in self.fail.groupby("machineID")}
        for mid, g in pred.groupby("machineID", sort=True):
            self.machines.append((mid, g["datetime"].to_numpy(), g["p"].to_numpy(),
                                  fails.get(mid, np.array([], dtype="datetime64[ns]"))))

    def run(self, thr, k=1, detail=False):
        n_tp_fail = n_fa = n_int = 0
        caught_leads, events = [], []
        for mid, times, p, tf in self.machines:
            hit = p >= thr
            if k > 1:
                run = hit.copy()
                for j in range(1, k):
                    run[j:] &= hit[:-j]
                    run[:j] = False
            else:
                run = hit
            idx = np.flatnonzero(run)
            if len(idx) == 0:
                continue
            # intervenciones sin traslape: la siguiente solo después de que termina la ventana de la anterior
            cand = times[idx]
            starts, j = [], 0
            while j < len(cand):
                starts.append(cand[j])
                j = np.searchsorted(cand, cand[j] + self.window, side="left")
            starts = np.array(starts)
            n_int += len(starts)
            if len(tf):
                # ¿qué intervención cubre cada falla? s < t_f <= s + window
                j = np.searchsorted(starts, tf, side="left") - 1  # última s < t_f
                ok = (j >= 0) & (tf - starts[np.maximum(j, 0)] <= self.window)
                covered = np.unique(j[ok])
                n_tp_fail += int(ok.sum())
                n_fa += len(starts) - len(covered)
                caught_leads.extend(((tf[ok] - starts[j[ok]]) / HOUR).tolist())
                if detail:
                    for s_i, s in enumerate(starts):
                        events.append({"machineID": mid, "datetime": s, "acertada": s_i in set(covered.tolist())})
            else:
                n_fa += len(starts)
                if detail:
                    events.extend({"machineID": mid, "datetime": s, "acertada": False} for s in starts)
        out = {"umbral": thr, "k": k, "fallas": self.n_fail, "fallas_evitadas": n_tp_fail,
               "fallas_no_anticipadas": self.n_fail - n_tp_fail, "intervenciones": n_int,
               "falsas_alarmas": n_fa, "anticipacion_media_h": float(np.mean(caught_leads)) if caught_leads else np.nan}
        if detail:
            out["eventos"] = pd.DataFrame(events)
        return out

    def cost(self, r, costs=COSTS):
        return r["fallas_evitadas"] * costs["tp"] + r["fallas_no_anticipadas"] * costs["fail"] + r["falsas_alarmas"] * costs["fa"]

    def period_hours(self):
        """Horas de la ventana en que se cuentan las fallas: (t_lo, t_hi + 24 h]."""
        return (self.t_hi - self.t_lo) / pd.Timedelta(hours=1) + 24

    def annual_factor(self):
        """De costo en el periodo a costo anual (100 máquinas, 8 760 h). Las tres políticas usan la misma
        ventana de fallas, así que usan el mismo factor."""
        return YEAR_H / self.period_hours()

    def sweep(self, thresholds, ks=(1, 2, 3), costs=COSTS):
        """Conteos por (umbral, k). Los conteos no dependen de los costos: para otra estructura de costos
        basta con recost(sweep, costs)."""
        rows = []
        for k in ks:
            for thr in thresholds:
                rows.append(self.run(thr, k))
        return recost(pd.DataFrame(rows), costs)


def recost(sweep_df, costs=COSTS):
    out = sweep_df.copy()
    out["costo"] = (out["fallas_evitadas"] * costs["tp"] + out["fallas_no_anticipadas"] * costs["fail"]
                    + out["falsas_alarmas"] * costs["fa"])
    return out


def threshold_grid(p, n=400):
    """Umbrales candidatos: escala logarítmica en p y en 1 - p (las probabilidades se concentran en los extremos)."""
    lo = np.logspace(-5, np.log10(0.5), n // 2)
    hi = 1 - np.logspace(np.log10(0.5), -7, n // 2)
    return np.unique(np.concatenate([lo, hi]))


def choose_threshold(sweep_df, cost_col="costo"):
    """Regla declarada: mínimo costo en validación; si hay empate (meseta), la k más chica y, dentro de ella,
    el umbral del centro de la meseta en escala logit (más robusto que un extremo)."""
    best = sweep_df[cost_col].min()
    plateau = sweep_df[sweep_df[cost_col] <= best + 1e-9]
    k = int(plateau["k"].min())
    pl = plateau[plateau["k"] == k].sort_values("umbral")
    logit = np.log(pl["umbral"] / (1 - pl["umbral"]))
    i = int(np.argmin(np.abs(logit - logit.median())))
    return float(pl["umbral"].iloc[i]), k


# ----------------------------------------------------------------------------- política por calendario
def component_ages_at_failure(maint, failures):
    """Edad (h) de cada componente que falla: horas desde su reemplazo anterior (estrictamente previo)."""
    rows = []
    for r in failures.itertuples():
        prev = maint[(maint["machineID"] == r.machineID) & (maint["comp"] == r.failure) & (maint["datetime"] < r.datetime)]
        age = (r.datetime - prev["datetime"].max()) / pd.Timedelta(hours=1) if len(prev) else np.nan
        rows.append({"machineID": r.machineID, "datetime": r.datetime, "failure": r.failure, "age_h": age})
    return pd.DataFrame(rows)


def simulate_calendar(maint, failures, T_h, t_lo, t_hi_f):
    """Simula el reemplazo por calendario en (t_lo, t_hi_f] para cada (máquina, componente).

    T_h: dict comp -> intervalo en horas (np.inf = no reemplazar). La política corre desde el primer
    reemplazo observado de cada componente (2014), así que la edad al inicio del periodo es la de régimen.
    En el "mundo de la política" la edad se reinicia con: los reemplazos observados que no son falla, las
    fallas que sí ocurren y los reemplazos forzados. Una falla observada se evita si hubo al menos un
    reemplazo forzado desde el último reinicio. Devuelve un DataFrame por componente.
    """
    t_lo, t_hi_f = np.datetime64(pd.Timestamp(t_lo), "ns"), np.datetime64(pd.Timestamp(t_hi_f), "ns")
    fail_keys = set(zip(failures["machineID"].tolist(), failures["datetime"].tolist(), failures["failure"].astype(str).tolist()))
    rows = []
    for c in COMPS:
        T = T_h[c]
        step = np.timedelta64(int(T), "h") if np.isfinite(T) else None
        forced = avoided = occurred = 0
        mc = maint[maint["comp"] == c]
        for mid, g in mc.groupby("machineID"):
            ev_times = np.sort(g["datetime"].to_numpy())
            last = ev_times[0]
            for ev in list(ev_times[1:]) + [t_hi_f + np.timedelta64(1, "h")]:
                end = min(ev, t_hi_f + np.timedelta64(1, "h"))
                n = 0
                if step is not None:
                    n = int((end - last - np.timedelta64(1, "ns")) // step)  # forzados con last + kT < end
                    if n > 0:
                        times = last + step * np.arange(1, n + 1)
                        forced += int(((times > t_lo) & (times <= t_hi_f)).sum())
                        last = times[-1]
                if ev > t_hi_f:
                    break
                in_period = bool(ev > t_lo)
                if (mid, pd.Timestamp(ev), c) in fail_keys:
                    if n > 0:
                        avoided += in_period  # el componente ya se había cambiado: no reinicia la edad
                    else:
                        occurred += in_period
                        last = ev
                else:
                    last = ev
        rows.append({"comp": c, "T_h": T, "reemplazos_forzados": forced, "fallas_evitadas": avoided,
                     "fallas": occurred})
    return pd.DataFrame(rows).set_index("comp")


def calendar_cost(sim, c_cal, costs=COSTS):
    return float(sim["reemplazos_forzados"].sum() * c_cal + sim["fallas"].sum() * costs["fail"])
