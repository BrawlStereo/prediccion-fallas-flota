"""Regenera los resultados del reto Flex a partir de los dos Excel en data/raw/.

  python reproduce.py               # mapeo Q -> AB + predicción de fallas (val y test) + figuras + reporte  (~8 min)
  python reproduce.py --notebooks   # además re-ejecuta los tres notebooks (EDA y mapeo)                      (~15 min más)

Semillas fijas (14). La etapa `test` de la predicción de fallas solo aplica las decisiones congeladas en
validación (3_prediccion_fallas/results/decisions.json); si se recalculan idénticas, el archivo no cambia.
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebooks", action="store_true", help="re-ejecutar también los notebooks")
    a = ap.parse_args()
    for f in ("Clasificacion de Tickets 2021.xlsm", "Resumen Downtime Current.xlsx"):
        if not (ROOT / "data" / "raw" / f).exists():
            sys.exit(f"Falta data/raw/{f}. Ver data/raw/README.md.")
    sh(PY, "2_mapeo_q_ab/run_mapping.py")
    sh(PY, "3_prediccion_fallas/run_failure_prediction.py", "val")
    sh(PY, "3_prediccion_fallas/run_failure_prediction.py", "test")
    sh(PY, "3_prediccion_fallas/make_figures.py")
    sh(PY, "3_prediccion_fallas/reporte/build_report.py")
    if a.notebooks:
        # Los notebooks se versionan SIN salidas (muestran texto de tickets y nombres de equipos de Flex).
        # Las copias ejecutadas van a data/interim/notebooks/, que no se versiona.
        out = ROOT / "data" / "interim" / "notebooks"
        out.mkdir(parents=True, exist_ok=True)
        for nb in ("1_eda/notebooks/EDA_Flex.ipynb", "2_mapeo_q_ab/notebooks/Mapping_Q_to_AB.ipynb",
                   "2_mapeo_q_ab/notebooks/Mapping_Head_Tail.ipynb"):
            sh(PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir", out,
               "--ExecutePreprocessor.timeout=7200", "--ExecutePreprocessor.kernel_name=python3", nb)
