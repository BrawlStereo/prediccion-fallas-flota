"""Regenera las cifras del reporte final desde los CSV originales.

  python reproduce.py              # pipeline + Entrega 3 (val y test con los pesos versionados) + figuras + PDF  (~10 min)
  python reproduce.py --retrain    # además reentrena los modelos de la Entrega 3 (~20 min con GPU)
  python reproduce.py --all        # además re-ejecuta los notebooks de las Entregas 1 y 2 y run_experiments.py (horas)

Todo con semillas fijas (42 en la línea base, 14-18 en deep learning). El cómputo en GPU no es bit a bit
determinista: al reentrenar, las métricas pueden variar en la tercera cifra decimal.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def sh(*args):
    print("\n$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)


def notebooks(folder, names):
    for n in names:
        sh(PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.timeout=7200", ROOT / folder / "notebooks" / f"{n}.ipynb")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="reentrenar los modelos de la Entrega 3")
    ap.add_argument("--all", action="store_true", help="re-ejecutar también las Entregas 1 y 2 completas")
    a = ap.parse_args()

    sh(PY, "-m", "src.pipeline")
    if a.all:
        notebooks("entrega1", ["01_eda", "02_maintenance", "03_labels", "04_features", "05_baseline"])
        sh(PY, "entrega2/run_experiments.py", "all", "--trials", "20")
        notebooks("entrega2", ["01_tensor", "02_architectures", "03_window_imbalance", "04_tuning_final"])
    if a.retrain or a.all:
        sh(PY, "entrega3/run_week3.py", "train")
    sh(PY, "entrega3/run_week3.py", "val")
    sh(PY, "entrega3/run_week3.py", "test")
    sh(PY, "entrega3/make_figures.py")
    sh(PY, "entrega3/reporte/build_report.py")
