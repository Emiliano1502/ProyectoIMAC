"""
Paso único (NO se cronometra): convierte el archivo original de la UCI
"Gas sensor array under dynamic gas mixtures" (ethylene_CO.txt) en un CSV
estándar y marca, con una semilla fija, el 10 % de las filas como conjunto de
prueba para medir el error de predicción.

Uso
---
    python preparar_datos.py --origen ethylene_CO.txt --destino datos/gas_co.csv
    # Para probar el código sin descargar los datos (archivo sintético):
    python preparar_datos.py --sintetico 500000 --destino datos/sintetico.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SENSORES = [f"s{i:02d}" for i in range(1, 17)]
COLUMNAS = ["tiempo", "co_ppm", "etileno_ppm", *SENSORES]
SEMILLA_PRUEBA = 2026
FRACCION_PRUEBA = 0.10


def leer_original(origen: Path) -> pd.DataFrame:
    # El archivo de la UCI separa columnas con espacios y trae una línea de encabezado.
    df = pd.read_csv(origen, sep=r"\s+", skiprows=1, header=None, names=COLUMNAS)
    return df


def generar_sintetico(n: int, semilla: int = 7) -> pd.DataFrame:
    """Datos con la misma forma que el original (16 sensores positivos y correlacionados)."""
    rng = np.random.default_rng(semilla)
    t = np.arange(n) * 0.01
    co = np.clip(300 + 200 * np.sin(t / 500) + rng.normal(0, 40, n), 0, 600)
    et = np.clip(10 + 8 * np.cos(t / 700) + rng.normal(0, 2, n), 0, 20)
    base = 0.004 * co[:, None] + 0.08 * et[:, None]
    carga = rng.uniform(0.5, 1.5, size=(1, 16))
    log_s = 6 + base * carga + rng.standard_t(5, size=(n, 16)) * 0.15
    df = pd.DataFrame(np.exp(log_s), columns=SENSORES)
    df.insert(0, "etileno_ppm", et)
    df.insert(0, "co_ppm", co)
    df.insert(0, "tiempo", t)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", type=Path)
    ap.add_argument("--sintetico", type=int, default=0)
    ap.add_argument("--destino", type=Path, required=True)
    a = ap.parse_args()

    df = generar_sintetico(a.sintetico) if a.sintetico else leer_original(a.origen)
    rng = np.random.default_rng(SEMILLA_PRUEBA)
    df["prueba"] = (rng.random(len(df)) < FRACCION_PRUEBA).astype("int8")
    a.destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.destino, index=False)
    print(f"{len(df):,} filas x {df.shape[1]} columnas -> {a.destino}")


if __name__ == "__main__":
    main()
