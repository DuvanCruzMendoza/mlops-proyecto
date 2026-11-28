"""Actividad 3: calibración exploratoria del tamaño de lote y del umbral de drift de features.

Para cada tamaño de lote (500 y 1.500) toma 10 lotes de control (nivel 0.0, semillas 0 a 9) de
2024 y calcula con Evidently la fracción de variables con drift frente al entrenamiento. Luego
cuenta cuántos lotes de control habrían generado alerta con distintos umbrales.
Guarda el detalle en data/monitoreo/calibracion.csv (no se versiona).

Ejecución (desde la raíz; tarda varios minutos):  poetry run python scripts/calibracion_drift.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.drift_features import calcular_drift_features
from scripts.features import agregar_rezago, calcular_variables
from scripts.load_data import OBJETIVO, cargar_procesados, leer_config
from scripts.monitoreo import columnas_modelo, construir_referencia

TAMANOS = [500, 1500]
SEMILLAS = range(10)
UMBRALES = [0.30, 0.40, 0.50]


def main():
    cfg = leer_config()
    df = cargar_procesados(cfg["datos"])
    referencia = construir_referencia(df, cfg)
    numericas, categoricas = columnas_modelo(cfg)
    pool = agregar_rezago(df)
    pool = pool[pool["periodo"] == cfg["division"]["anio_prueba"]]

    filas = []
    for n in TAMANOS:
        for semilla in SEMILLAS:
            lote = pool.sample(n=n, random_state=semilla)
            variables = calcular_variables(lote.drop(columns=[OBJETIVO]))
            r = calcular_drift_features(referencia, variables, numericas, categoricas, 0.5)
            filas.append({"tamano_lote": n, "semilla": semilla, "fraccion_drift": round(r["fraccion_drift"], 3)})
            print(f"lote {n}, semilla {semilla}: fracción {r['fraccion_drift']:.3f}")

    res = pd.DataFrame(filas)
    destino = Path(cfg["monitoreo"]["carpeta"]) / "calibracion.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(destino, index=False)

    print("\nResumen del lote de control (nivel 0.0):")
    for n, g in res.groupby("tamano_lote"):
        alertas = ", ".join(f"umbral {u:.2f}: {(g['fraccion_drift'] > u).sum()}/10" for u in UMBRALES)
        print(f"  {n} filas -> mínimo {g['fraccion_drift'].min():.3f}, mediana {g['fraccion_drift'].median():.3f}, "
              f"máximo {g['fraccion_drift'].max():.3f} | alertas: {alertas}")


if __name__ == "__main__":
    main()
