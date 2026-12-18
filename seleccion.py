"""
Métodos de selección de subdatos para regresión lineal.

Funciones
---------
- muestreo_aleatorio_simple : MAS sin reemplazo (línea base estadística).
- iboss                     : Information-Based Optimal Subdata Selection
                              (Wang, Yang y Stufken, 2019).
- d_optimo_voraz            : refinamiento voraz D-óptimo que parte de IBOSS,
                              basado en VAlg1 de Chasiotis y Karlis (2024).

Todas reciben la matriz de covariables X (n x p, sin columna de unos) y
devuelven un arreglo de índices de fila (enteros) de tamaño k.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 1. Muestreo aleatorio simple
# ---------------------------------------------------------------------------
def muestreo_aleatorio_simple(X: np.ndarray, k: int, semilla: int) -> np.ndarray:
    """Selecciona k filas sin reemplazo con probabilidad uniforme."""
    rng = np.random.default_rng(semilla)
    return rng.choice(X.shape[0], size=k, replace=False)


# ---------------------------------------------------------------------------
# 2. IBOSS (Wang et al., 2019)
# ---------------------------------------------------------------------------
def iboss(X: np.ndarray, k: int) -> np.ndarray:
    """
    Para cada covariable j = 1..p, entre los puntos aún no elegidos toma los
    r = k / (2p) con valores más pequeños y los r con valores más grandes de
    x_j. Usa np.argpartition (selección parcial, O(n)) en lugar de ordenar.

    Requiere k >= 2p (Singh y Stufken, 2023).
    """
    n, p = X.shape
    r = k // (2 * p)
    if r < 1:
        raise ValueError(f"IBOSS requiere k >= 2p (k={k}, p={p}).")
    disponible = np.ones(n, dtype=bool)
    elegidos = []
    for j in range(p):
        idx = np.flatnonzero(disponible)
        col = X[idx, j]
        bajos = idx[np.argpartition(col, r - 1)[:r]]
        altos = idx[np.argpartition(col, col.size - r)[-r:]]
        nuevos = np.unique(np.concatenate([bajos, altos]))
        disponible[nuevos] = False
        elegidos.append(nuevos)
    sel = np.concatenate(elegidos)
    # Si por empates quedaron menos de k, se completa al azar (caso raro).
    if sel.size < k:
        rng = np.random.default_rng(0)
        resto = rng.choice(np.flatnonzero(disponible), size=k - sel.size, replace=False)
        sel = np.concatenate([sel, resto])
    return sel[:k]


# ---------------------------------------------------------------------------
# 3. Refinamiento voraz D-óptimo (inspirado en VAlg1, Chasiotis y Karlis, 2024)
# ---------------------------------------------------------------------------
def _con_intercepto(A: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((A.shape[0], 1), dtype=np.float64), A.astype(np.float64)])


def d_optimo_voraz(X: np.ndarray, k: int, K: int = 20, inicial: np.ndarray | None = None,
                   tol: float = 1e-10) -> np.ndarray:
    """
    1) Parte de un subconjunto inicial S (por defecto IBOSS).
    2) Construye el conjunto de candidatos F: para cada covariable, entre los
       puntos NO seleccionados, los K/2 valores más pequeños y los K/2 más
       grandes (sin duplicados, |F| <= K p).
    3) Para cada punto s_i de S evalúa el intercambio con TODOS los candidatos
       y aplica el que más aumenta det(Z_S' Z_S), si lo aumenta (una pasada).

    El cociente det(M') / det(M) para M' = M - z z' + f f' se calcula sin
    invertir matrices nuevas, con el lema del determinante y Sherman-Morrison:
        (1 - z' M^{-1} z)(1 + f' M^{-1} f) + (f' M^{-1} z)^2
    """
    n, p = X.shape
    S = np.array(iboss(X, k) if inicial is None else inicial, dtype=np.int64)

    # --- candidatos (paso 2) ---
    mitad = max(K // 2, 1)
    disponible = np.ones(n, dtype=bool)
    disponible[S] = False
    idx_disp = np.flatnonzero(disponible)
    cand = []
    for j in range(p):
        col = X[idx_disp, j]
        cand.append(idx_disp[np.argpartition(col, mitad - 1)[:mitad]])
        cand.append(idx_disp[np.argpartition(col, col.size - mitad)[-mitad:]])
    F = np.unique(np.concatenate(cand))

    ZS = _con_intercepto(X[S])
    ZF = _con_intercepto(X[F])
    M = ZS.T @ ZS
    Minv = np.linalg.inv(M)
    activo = np.ones(F.size, dtype=bool)  # candidato aún disponible

    # --- intercambios (paso 3, una pasada como VAlg1) ---
    for i in range(k):
        z = ZS[i]
        Mz = Minv @ z
        dz = float(z @ Mz)
        G = ZF @ Minv                    # (|F| x (p+1))
        df = np.einsum("ij,ij->i", G, ZF)  # f' M^{-1} f
        c = ZF @ Mz                      # f' M^{-1} z
        ratio = (1.0 - dz) * (1.0 + df) + c ** 2
        ratio[~activo] = -np.inf
        w = int(np.argmax(ratio))
        if ratio[w] > 1.0 + tol:
            f = ZF[w].copy()
            # actualizar M y su inversa (dimensión p+1, barato)
            M = M - np.outer(z, z) + np.outer(f, f)
            Minv = np.linalg.inv(M)
            ZS[i] = f
            S[i] = F[w]
            activo[w] = False
    return S


# ---------------------------------------------------------------------------
# Métrica auxiliar
# ---------------------------------------------------------------------------
def eficiencia_d(X_sub: np.ndarray) -> float:
    """D-eficiencia relativa: det(Z'Z)^{1/(p+1)} / k (Chasiotis y Karlis, 2024)."""
    Z = _con_intercepto(X_sub)
    signo, logdet = np.linalg.slogdet(Z.T @ Z)
    return float(np.exp(logdet / Z.shape[1]) / Z.shape[0]) if signo > 0 else 0.0
