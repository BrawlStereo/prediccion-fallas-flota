"""Pipeline de datos como función (mismo código que entrega1/notebooks/00_pipeline.ipynb).

CSV originales -> data/interim/{train,val,test}.parquet: una fila por máquina-hora con las 31 variables
causales de la línea base (src/features.py) y las etiquetas y_bin, y_cls, h_to_failure (src/labels.py).
Las horas del margen de H = 24 h entre conjuntos se descartan.

Uso:  python -m src.pipeline            (desde la raíz del repositorio)
"""
from .data import INTERIM_DIR, load_all
from .features import ALL_FEATURES, error_features, maint_features, sensor_features, static_features
from .labels import assign_label_split, make_labels

KEYS = ["machineID", "datetime"]
LABEL_COLS = ["y_bin", "y_cls", "h_to_failure"]
SPLIT_NAMES = ("train", "val", "test")


def build_interim(force=False, log=print):
    """Escribe las tres tablas si no existen (o si force=True). Devuelve las rutas."""
    paths = {s: INTERIM_DIR / f"{s}.parquet" for s in SPLIT_NAMES}
    if not force and all(p.exists() for p in paths.values()):
        return paths
    d = load_all()
    sens = sensor_features(d["telemetry"])
    grid = sens[KEYS]
    feats = sens
    for part in (error_features(grid, d["errors"]), maint_features(grid, d["maint"]),
                 static_features(grid, d["machines"])):
        feats = feats.merge(part, on=KEYS, how="left", validate="one_to_one")
    feats = feats[KEYS + ALL_FEATURES]
    labels = make_labels(grid, d["failures"])
    df = feats.merge(labels, on=KEYS, how="left", validate="one_to_one")
    df["split"] = assign_label_split(df["datetime"]).to_numpy()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    for s, p in paths.items():
        out = df.loc[df["split"] == s, KEYS + ALL_FEATURES + LABEL_COLS]
        out.to_parquet(p, index=False)
        log(f"{s:5s} {out.shape} -> {p}")
    return paths


if __name__ == "__main__":
    build_interim(force=True)
