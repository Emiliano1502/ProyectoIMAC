"""
Los dos niveles del factor "procesamiento con pandas".

Ambos producen exactamente el mismo problema de regresión:
    y = log(lectura del sensor 16)
    X = log(lecturas de los sensores 1 y 3 a 15)   -> p = 14 covariables
Pasos de limpieza comunes: descartar las primeras 20 000 filas (periodo de
estabilización, como en Chasiotis y Karlis, 2024), quitar las filas marcadas
como prueba y las filas con alguna lectura no positiva (el logaritmo no existe).

- tradicional: la forma "por defecto" en que suele escribirse el flujo:
  read_csv sin argumentos (todas las columnas, float64, motor C), filtros con
  máscaras que crean copias intermedias y conversión a NumPy al final.
- optimizado: read_csv con motor pyarrow (lectura multihilo), solo las
  columnas necesarias, tipos reducidos (float32/int8), encadenamiento de
  métodos (method chaining) sin copias nombradas y logaritmo in situ en NumPy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RESPUESTA = "s16"
COVARIABLES = ["s01"] + [f"s{i:02d}" for i in range(3, 16)]  # sin s02 (p = 14)
SENSORES_USADOS = COVARIABLES + [RESPUESTA]
FILAS_ESTABILIZACION = 20_000


def flujo_tradicional(ruta: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(ruta)
    df = df.iloc[FILAS_ESTABILIZACION:]
    df = df[df["prueba"] == 0]
    sensores = df[SENSORES_USADOS].copy()
    sensores = sensores[(sensores > 0).all(axis=1)]
    sensores_log = np.log(sensores)
    X = sensores_log[COVARIABLES].values
    y = sensores_log[RESPUESTA].values
    return X, y


def flujo_optimizado(ruta: str) -> tuple[np.ndarray, np.ndarray]:
    tipos = {c: "float32" for c in SENSORES_USADOS}
    tipos["prueba"] = "int8"
    datos = (
        pd.read_csv(ruta, engine="pyarrow", usecols=SENSORES_USADOS + ["prueba"], dtype=tipos)
        .iloc[FILAS_ESTABILIZACION:]
        .loc[lambda d: d["prueba"].eq(0), SENSORES_USADOS]
        .loc[lambda d: d.gt(0).all(axis=1)]
        .to_numpy(dtype=np.float32)
    )
    np.log(datos, out=datos)
    return datos[:, :-1], datos[:, -1]


FLUJOS = {"tradicional": flujo_tradicional, "optimizado": flujo_optimizado}


def bloques(ruta: str, prueba: int, tam: int = 250_000):
    """
    Lee el CSV por bloques (poca memoria, fuera del cronómetro) y entrega
    (X, y) en float64 con la misma limpieza que los flujos cronometrados,
    solo de las filas con la marca `prueba` indicada (0 = entrenamiento, 1 = prueba).
    """
    tipos = {c: "float64" for c in SENSORES_USADOS}
    tipos["prueba"] = "int8"
    inicio = 0
    for df in pd.read_csv(ruta, usecols=SENSORES_USADOS + ["prueba"], dtype=tipos, chunksize=tam):
        fin = inicio + len(df)
        if fin > FILAS_ESTABILIZACION:
            if inicio < FILAS_ESTABILIZACION:
                df = df.iloc[FILAS_ESTABILIZACION - inicio:]
            df = df.loc[df["prueba"].eq(prueba), SENSORES_USADOS]
            arr = df.to_numpy()
            arr = arr[(arr > 0).all(axis=1)]
            np.log(arr, out=arr)
            yield arr[:, :-1], arr[:, -1]
        inicio = fin


def datos_prueba(ruta: str) -> tuple[np.ndarray, np.ndarray]:
    """Conjunto de prueba (10 %, ~420 mil filas) para el error de predicción."""
    partes = list(bloques(ruta, prueba=1))
    return np.vstack([p[0] for p in partes]), np.concatenate([p[1] for p in partes])


def mco_por_bloques(ruta: str) -> tuple[float, np.ndarray]:
    """
    Ajuste de referencia por MCO con TODOS los datos de entrenamiento sin
    cargarlos completos: acumula Z'Z y Z'y bloque por bloque. Para mejorar el
    condicionamiento se centran las variables con medias de una primera pasada.
    """
    n, sx, sy = 0, 0.0, 0.0
    for X, y in bloques(ruta, prueba=0):
        n += len(y); sx = sx + X.sum(axis=0); sy += y.sum()
    mx, my = sx / n, sy / n
    p = len(mx)
    XtX, Xty = np.zeros((p, p)), np.zeros(p)
    for X, y in bloques(ruta, prueba=0):
        Xc, yc = X - mx, y - my
        XtX += Xc.T @ Xc
        Xty += Xc.T @ yc
    pendientes = np.linalg.solve(XtX, Xty)
    return float(my - mx @ pendientes), pendientes
