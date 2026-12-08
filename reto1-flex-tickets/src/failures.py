"""Predicción de fallas por equipo a partir del historial de tickets (análisis propuesto del entregable 1).

Planteamiento (ver 1_eda/reporte/Analisis_Propuesto.md):
- Una falla = un ticket de mantenimiento correctivo válido (`src.data.clean_tickets`).
- Unidad: (equipo, día). La predicción se hace al cierre del día t con los tickets abiertos hasta ese día.
- Clasificación: y = 1 si el equipo tiene al menos un ticket en los días t+1, ..., t+N (N = HORIZON).
- Regresión: días desde un día con ticket hasta el siguiente día con ticket del mismo equipo, con tope MAX_GAP.

Partición temporal (las horas t de cada conjunto se eligen para que la etiqueta, que mira N o MAX_GAP días al
futuro, quede dentro del mismo conjunto; así ninguna etiqueta depende del conjunto siguiente):
    entrenamiento: ene-dic 2025 · validación: ene-abr 2026 · prueba: may-ago 2026 (se usa una sola vez).

Todas las variables son causales: en el día t solo se usan tickets con fecha de apertura <= t.
El universo de equipos son los 878 `Equipment ID` con al menos un ticket en los datos (no hay maestro de equipos).
"""
import numpy as np
import pandas as pd

HORIZON = 7
MAX_GAP = 60
START = pd.Timestamp("2025-01-01")
SPLITS = {"train": ("2025-01-01", "2025-12-31"), "val": ("2026-01-01", "2026-04-30"),
          "test": ("2026-05-01", None)}  # None = último día con datos
WINDOWS = (7, 30, 90)
TOP_TYPES = 12

NUMERIC_FEATURES = (
    ["tickets_hoy"] + [f"tickets_{w}d" for w in WINDOWS] + ["tickets_total",
    "dias_desde_ultimo", "sin_historial", "dias_desde_primero",
    "downtime_30d", "repair_30d", "tickets_down_90d",
    "tasa_tipo_30d", "tickets_flota_7d", "dia_semana"])


def _major(s):
    """Major Code sin el prefijo 'B7-' (el EDA mostró las dos variantes del mismo código)."""
    return s.astype("string").str.replace(r"^B7-", "", regex=True).str.strip().str.upper()


class DailyHistory:
    """Matrices (equipo x día) con conteos y sumas diarias, base de todas las variables."""

    def __init__(self, tickets, end=None):
        t = tickets.copy()
        self.end = pd.Timestamp(end) if end is not None else t["fecha"].max()
        self.dates = pd.date_range(START, self.end, freq="D")
        T = len(self.dates)
        t = t[(t["fecha"] >= START) & (t["fecha"] <= self.end)]
        ids = sorted(t["Equipment ID"].unique())
        self.equipment = pd.DataFrame({"Equipment ID": ids})
        e = t["Equipment ID"].map({k: i for i, k in enumerate(ids)}).to_numpy()
        d = ((t["fecha"] - START).dt.days).to_numpy()
        E = len(ids)

        def acc(values):
            m = np.zeros((E, T))
            np.add.at(m, (e, d), values)
            return m

        self.count = acc(np.ones(len(t)))
        self.downtime = acc(pd.to_numeric(t["Downtime"], errors="coerce").fillna(0).to_numpy())
        self.repair = acc(pd.to_numeric(t["Repair Time"], errors="coerce").fillna(0).to_numpy())
        self.down = acc(t["Problem Type"].eq("Down").fillna(False).to_numpy().astype(float))

        # tipo de equipo: el más frecuente en sus tickets (atributo del equipo, no del resultado)
        eq_type = t.groupby("Equipment ID")["EQ Type"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "Sin tipo")
        self.equipment["eq_type"] = self.equipment["Equipment ID"].map(eq_type).fillna("Sin tipo")
        top = self.equipment["eq_type"].value_counts().head(TOP_TYPES).index
        self.equipment["eq_type_grp"] = np.where(self.equipment["eq_type"].isin(top), self.equipment["eq_type"], "Otro")
        self.types = sorted(self.equipment["eq_type_grp"].unique())

        # categoría del primer ticket de cada (equipo, día), para la regresión
        first = t.sort_values("Opened").drop_duplicates(["Equipment ID", "fecha"])
        major = _major(first["Major Code"]).fillna("SIN CODIGO")
        top_major = major.value_counts().head(10).index
        self.major_day = pd.Series(np.where(major.isin(top_major), major, "OTRO"),
                                   index=pd.MultiIndex.from_arrays([first["Equipment ID"], first["fecha"]]))

        # sumas acumuladas con una columna inicial de ceros: S[:, t+1] = suma de los días 0..t
        self._cs = {k: np.concatenate([np.zeros((E, 1)), np.cumsum(getattr(self, k), axis=1)], axis=1)
                    for k in ("count", "downtime", "repair", "down")}
        idx = np.arange(T)
        has = self.count > 0
        self._last = np.maximum.accumulate(np.where(has, idx, -1), axis=1)       # último día con ticket <= t
        nxt = np.where(has, idx, T + 10_000)
        self._next = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]         # primer día con ticket >= t
        first_day = np.where(has.any(axis=1), has.argmax(axis=1), T + 10_000)
        self._first = first_day
        # tasa del tipo de equipo: tickets por equipo del mismo tipo en los últimos 30 días
        grp = self.equipment["eq_type_grp"].to_numpy()
        type_counts = {g: self.count[grp == g].sum(axis=0) for g in self.types}
        n_type = {g: (grp == g).sum() for g in self.types}
        self._type_rate = np.zeros((E, T))
        for g in self.types:
            cs = np.concatenate([[0], np.cumsum(type_counts[g])])
            r30 = (cs[idx + 1] - cs[np.maximum(idx + 1 - 30, 0)]) / n_type[g]
            self._type_rate[grp == g] = r30
        fleet = np.concatenate([[0], np.cumsum(self.count.sum(axis=0))])
        self._fleet7 = fleet[idx + 1] - fleet[np.maximum(idx + 1 - 7, 0)]

    def day_index(self, date):
        return int((pd.Timestamp(date) - START).days)

    def _window(self, key, t, w):
        cs = self._cs[key]
        return cs[:, t + 1] - cs[:, max(t + 1 - w, 0)]

    def features_at(self, t):
        """Variables de todos los equipos al cierre del día de índice t (DataFrame de E filas)."""
        E = len(self.equipment)
        last = self._last[:, t]
        f = {"tickets_hoy": self.count[:, t]}
        for w in WINDOWS:
            f[f"tickets_{w}d"] = self._window("count", t, w)
        f["tickets_total"] = self._cs["count"][:, t + 1]
        f["dias_desde_ultimo"] = np.where(last >= 0, t - last, 999.0)
        f["sin_historial"] = (last < 0).astype(float)
        f["dias_desde_primero"] = np.where(self._first <= t, t - self._first, -1.0)
        f["downtime_30d"] = self._window("downtime", t, 30)
        f["repair_30d"] = self._window("repair", t, 30)
        f["tickets_down_90d"] = self._window("down", t, 90)
        f["tasa_tipo_30d"] = self._type_rate[:, t]
        f["tickets_flota_7d"] = np.full(E, self._fleet7[t])
        f["dia_semana"] = np.full(E, self.dates[t].dayofweek)
        df = pd.DataFrame(f)
        df.insert(0, "Equipment ID", self.equipment["Equipment ID"].to_numpy())
        df.insert(1, "fecha", self.dates[t])
        df["eq_type_grp"] = self.equipment["eq_type_grp"].to_numpy()
        return df

    def label_at(self, t, horizon):
        """1 si hay al menos un ticket en los días t+1..t+horizon."""
        return ((self._cs["count"][:, t + horizon + 1] - self._cs["count"][:, t + 1]) > 0).astype(int)

    def days_to_next(self, t):
        """Días hasta el siguiente día con ticket (estrictamente después de t)."""
        if t + 1 >= len(self.dates):
            return np.full(len(self.equipment), np.inf)
        return (self._next[:, t + 1] - t).astype(float)


def split_days(hist, split, horizon):
    """Índices de día t del conjunto, dejando `horizon` días al final para que la etiqueta no salga del conjunto."""
    lo, hi = SPLITS[split]
    lo_i = hist.day_index(lo)
    hi_i = hist.day_index(hi) if hi is not None else len(hist.dates) - 1
    return list(range(lo_i, hi_i - horizon + 1))


def classification_panel(hist, split, horizon=HORIZON):
    rows = []
    for t in split_days(hist, split, horizon):
        f = hist.features_at(t)
        f["y"] = hist.label_at(t, horizon)
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def regression_events(hist, split, max_gap=MAX_GAP):
    """Una fila por (equipo, día con ticket). y = días hasta el siguiente día con ticket, con tope max_gap.
    Solo días t con t + max_gap dentro del conjunto: la etiqueta se conoce completa y no cruza al siguiente."""
    rows = []
    for t in split_days(hist, split, max_gap):
        has = hist.count[:, t] > 0
        if not has.any():
            continue
        f = hist.features_at(t)[has].copy()
        f["downtime_hoy"] = hist.downtime[has, t]
        f["repair_hoy"] = hist.repair[has, t]
        f["down_hoy"] = hist.down[has, t]
        f["major_code"] = [hist.major_day.get((e, hist.dates[t]), "OTRO") for e in f["Equipment ID"]]
        f["y"] = np.minimum(hist.days_to_next(t)[has], max_gap)
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def design_matrix(df, types, majors=None, extra=()):
    """Variables numéricas + one-hot del tipo de equipo (y del Major Code en la regresión)."""
    X = df[list(NUMERIC_FEATURES) + list(extra)].astype(float).copy()
    for g in types:
        X[f"tipo_{g}"] = (df["eq_type_grp"] == g).astype(float)
    if majors is not None:
        for m in majors:
            X[f"codigo_{m}"] = (df["major_code"] == m).astype(float)
    return X


def topk_daily(df, score_col, k):
    """Precisión y recall promedio por día al revisar los k equipos con mayor puntaje cada día."""
    prec, rec = [], []
    for _, g in df.groupby("fecha"):
        top = g.nlargest(k, score_col)
        prec.append(top["y"].mean())
        pos = g["y"].sum()
        if pos > 0:
            rec.append(top["y"].sum() / pos)
    return float(np.mean(prec)), float(np.mean(rec))
