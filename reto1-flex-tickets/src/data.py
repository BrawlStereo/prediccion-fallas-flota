"""Carga de los datos de Flex (tickets de mantenimiento correctivo, área de Moldeo).

Fuentes (no versionadas; ver data/raw/README.md):
- `Clasificacion de Tickets 2021.xlsm`, hoja `Data`: tickets crudos (un renglón por ticket) y hoja `Catalogo`.
- `Resumen Downtime Current.xlsx`, hoja `2024`: resumen procesado de eventos de downtime.

Privacidad: la columna `Requested for` trae nombres reales de personas. Al cargar se reemplazan por
seudónimos estables (`persona_001`, `persona_002`, ...) y la tabla de correspondencia no se guarda. Todo el
código del proyecto lee los datos a través de este módulo, así que ningún resultado expone nombres.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"

RAW_TICKETS = RAW_DIR / "Clasificacion de Tickets 2021.xlsm"
RAW_DOWNTIME = RAW_DIR / "Resumen Downtime Current.xlsx"

PERSON_COLUMNS = ("Requested for", "Assigned to")
# Estados que no representan una intervención real
EXCLUDED_STATES = ("Cancelled", "Canceled", "Draft")

COL_Q = "Work Description (Close Details)"  # columna Q del Excel: nota de cierre del técnico
COL_AB = "Dispositivo"                      # columna AB del Excel: pieza o tipo de intervención


def _check(path):
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Copia los archivos de Flex en {RAW_DIR} (ver data/raw/README.md).")


def pseudonymize(df, columns=PERSON_COLUMNS):
    """Reemplaza nombres de personas por seudónimos estables (orden alfabético del nombre original)."""
    df = df.copy()
    for col in columns:
        if col in df.columns and df[col].notna().any():
            names = sorted(df[col].dropna().astype(str).str.strip().unique())
            mapping = {n: f"persona_{i + 1:03d}" for i, n in enumerate(names)}
            # conserva el dtype original (object) para no alterar los resúmenes del EDA
            df[col] = df[col].map(lambda v: mapping[str(v).strip()] if pd.notna(v) else v)
    return df


def load_tickets(use_cache=True):
    """Hoja `Data` del archivo crudo, con nombres seudonimizados. Una fila por ticket (11,150)."""
    cache = INTERIM_DIR / "tickets.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    _check(RAW_TICKETS)
    df = pseudonymize(pd.read_excel(RAW_TICKETS, sheet_name="Data", engine="openpyxl"))
    if use_cache:
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        # Las columnas mezclan textos y números (p. ej. `Updated` tiene fechas y la palabra "Primero"):
        # se guardan como texto para que parquet no falle; las fechas y números clave se conservan.
        safe = df.copy()
        for c in safe.columns:
            if safe[c].dtype == object:
                safe[c] = safe[c].astype("string")
        safe.to_parquet(cache, index=False)
        return pd.read_parquet(cache)
    return df


def load_catalog():
    """Catálogo `Dispositivo -> Class2` (columnas U y V de la hoja `Catalogo`)."""
    _check(RAW_TICKETS)
    cat = pd.read_excel(RAW_TICKETS, sheet_name="Catalogo", engine="openpyxl", header=None)
    cat = cat[[20, 21]].iloc[2:].dropna()
    cat.columns = ["Dispositivo", "Class2"]
    return cat.reset_index(drop=True)


def load_downtime(use_cache=True):
    """Hoja `2024` del resumen procesado de downtime (10,167 eventos)."""
    cache = INTERIM_DIR / "downtime.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    _check(RAW_DOWNTIME)
    df = pseudonymize(pd.read_excel(RAW_DOWNTIME, sheet_name="2024", engine="openpyxl"))
    df["Downtime"] = pd.to_numeric(df["Downtime"], errors="coerce")
    if use_cache:
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        safe = df.copy()
        for c in safe.columns:
            if safe[c].dtype == object:
                safe[c] = safe[c].astype("string")
        safe.to_parquet(cache, index=False)
        return pd.read_parquet(cache)
    return df


def clean_tickets(df):
    """Tickets válidos para modelar fallas: sin cancelados ni borradores, sin folios repetidos y con equipo.

    Devuelve una copia con `Opened` como fecha y `fecha` (día calendario de apertura).
    """
    out = df[~df["State"].isin(EXCLUDED_STATES)].copy()
    out = out.dropna(subset=["Equipment ID", "Opened"])
    out = out.sort_values("Opened").drop_duplicates("Number", keep="first")
    out["Opened"] = pd.to_datetime(out["Opened"])
    out["fecha"] = out["Opened"].dt.normalize()
    return out.reset_index(drop=True)
