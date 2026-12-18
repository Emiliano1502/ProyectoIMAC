"""
Análisis estadístico de los resultados del experimento.

Uso
---
    python analizar.py --resultados resultados/resultados_A.csv resultados/resultados_B.csv --datos datos/gas_co.csv

Genera en la carpeta de resultados:
    resumen_combinaciones.csv / .tex  medias, DE e IC 95 % por combinación
    prueba_hipotesis.csv / .tex       prueba unilateral de reducción >= 20 % (Holm), por bloque
    anova_tiempo.txt                  ANOVA factorial sobre log(T_total)
    calidad_estadistica.csv / .tex    error de coeficientes y de predicción
    fig_tiempos.pdf / .png            distribución del tiempo total
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = ("completo", "tradicional")
UMBRAL = 0.80          # razón máxima aceptada: reducción de al menos 20 %
ALFA = 0.05
NOMBRES_SEL = {"completo": "Datos completos", "mas": "MAS", "iboss": "IBOSS", "dopt": "D-óptimo voraz"}
ORDEN_SEL = list(NOMBRES_SEL)
AZUL, NARANJA = "#257de0", "#f47230"  # paleta categórica validada (ranuras 1 y 2)


def ic_media(x: np.ndarray, nivel: float = 0.95) -> tuple[float, float]:
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.5 + nivel / 2, len(x) - 1) * se
    return m - h, m + h


def holm(p: np.ndarray) -> np.ndarray:
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajust[i] = acumulado
    return ajust


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (s, pr), g in df.groupby(["seleccion", "pandas"]):
        fila = {"seleccion": s, "pandas": pr, "n": len(g)}
        for v in ["t_total", "t_carga_prep", "t_seleccion", "t_ajuste", "ram_pico_mb", "cpu_uso"]:
            x = g[v].to_numpy()
            lo, hi = ic_media(x)
            fila |= {f"{v}_media": x.mean(), f"{v}_de": x.std(ddof=1), f"{v}_ic_inf": lo, f"{v}_ic_sup": hi}
        filas.append(fila)
    out = pd.DataFrame(filas)
    out["seleccion"] = pd.Categorical(out["seleccion"], ORDEN_SEL, ordered=True)
    return out.sort_values(["seleccion", "pandas"], ascending=[True, False]).reset_index(drop=True)


def _log_razon(g: pd.DataFrame, s: str, pr: str):
    """Diferencia de medias de log T (combinación - base) dentro de un bloque, su varianza y gl."""
    x = np.log(g[(g.seleccion == s) & (g.pandas == pr)]["t_total"].to_numpy())
    b = np.log(g[(g.seleccion == BASE[0]) & (g.pandas == BASE[1])]["t_total"].to_numpy())
    v1, v0 = x.var(ddof=1) / len(x), b.var(ddof=1) / len(b)
    gl = (v1 + v0) ** 2 / (v1 ** 2 / (len(x) - 1) + v0 ** 2 / (len(b) - 1))
    return x.mean() - b.mean(), v1 + v0, gl


def prueba_reduccion(df: pd.DataFrame) -> pd.DataFrame:
    """
    Para cada combinación j != base: H0: rho_j >= 0.80 vs H1: rho_j < 0.80, donde
    rho_j = media geométrica(T_j) / media geométrica(T_base).

    La computadora es un BLOQUE: la razón se calcula dentro de cada máquina
    (prueba t de Welch unilateral sobre log T, desplazada por log 0.80) y la
    estimación conjunta es el promedio de las log-razones de los bloques, con
    varianza sum(v_b) / B^2. Valores p ajustados por Holm sobre las 7 combinaciones.
    """
    maquinas = sorted(df["maquina"].unique())
    filas = []
    for (s, pr), _ in df.groupby(["seleccion", "pandas"]):
        if (s, pr) == BASE:
            continue
        partes = [_log_razon(df[df.maquina == m], s, pr) for m in maquinas]
        fila = {"seleccion": s, "pandas": pr}
        for m, (d, v, gl) in zip(maquinas, partes):
            fila[f"rho_{m}"] = np.exp(d)
        d = np.mean([p[0] for p in partes])
        v = np.sum([p[1] for p in partes]) / len(partes) ** 2
        gl = min(p[2] for p in partes)  # conservador
        se = np.sqrt(v)
        t = (d - np.log(UMBRAL)) / se
        q = stats.t.ppf(0.975, gl)
        fila |= {"rho": np.exp(d), "rho_ic_inf": np.exp(d - q * se), "rho_ic_sup": np.exp(d + q * se),
                 "reduccion_pct": 100 * (1 - np.exp(d)), "t": t, "gl": gl, "p": stats.t.cdf(t, gl)}
        filas.append(fila)
    out = pd.DataFrame(filas)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["rechaza_H0"] = out["p_holm"] < ALFA
    return out.sort_values("rho").reset_index(drop=True)


def anova(df: pd.DataFrame) -> str:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    d = df.assign(log_t=np.log(df["t_total"]))
    formula = "log_t ~ C(seleccion) * C(pandas)"
    if d["maquina"].nunique() > 1:
        formula += " + C(maquina)"
    modelo = smf.ols(formula, data=d).fit()
    tabla = anova_lm(modelo, typ=2)
    tabla["eta2_parcial"] = tabla["sum_sq"] / (tabla["sum_sq"] + tabla.loc["Residual", "sum_sq"])
    return f"Modelo: {formula}\n\n{tabla.to_string()}\n\nR2 = {modelo.rsquared:.4f}\n"


def calidad(df: pd.DataFrame, datos: str) -> pd.DataFrame:
    """Error de coeficientes respecto al ajuste con datos completos y RMSE en prueba."""
    import flujos
    # Lectura por bloques: funciona aun en equipos con poca RAM.
    _, ref_pendientes = flujos.mco_por_bloques(datos)
    Xp, yp = flujos.datos_prueba(datos)
    filas = []
    for _, r in df.iterrows():
        b = np.array(json.loads(r["coeficientes"]))
        pred = r["intercepto"] + Xp @ b
        filas.append({"seleccion": r["seleccion"], "pandas": r["pandas"],
                      "ecm_pendientes": float(np.sum((b - ref_pendientes) ** 2)),
                      "rmse_prueba": float(np.sqrt(np.mean((yp - pred) ** 2))),
                      "d_eficiencia": r["d_eficiencia"]})
    q = pd.DataFrame(filas)
    agg = (q.groupby(["seleccion", "pandas"])
             .agg(ecm_pendientes=("ecm_pendientes", "mean"), ecm_de=("ecm_pendientes", "std"),
                  rmse_prueba=("rmse_prueba", "mean"), rmse_de=("rmse_prueba", "std"),
                  d_eficiencia=("d_eficiencia", "mean"))
             .reset_index())
    sub = q[q.seleccion.isin(["mas", "iboss", "dopt"])]
    kw_b = stats.kruskal(*[g["ecm_pendientes"] for _, g in sub.groupby("seleccion")])
    kw_r = stats.kruskal(*[g["rmse_prueba"] for _, g in sub.groupby("seleccion")])
    agg.attrs["kruskal"] = (f"Kruskal-Wallis (MAS, IBOSS, D-óptimo; mismo k)\n"
                            f"  ECM pendientes: H = {kw_b.statistic:.3f}, p = {kw_b.pvalue:.4g}\n"
                            f"  RMSE prueba:    H = {kw_r.statistic:.3f}, p = {kw_r.pvalue:.4g}\n")
    return agg


def figura(df: pd.DataFrame, carpeta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ancho = 0.34
    for j, (pr, color) in enumerate([("tradicional", AZUL), ("optimizado", NARANJA)]):
        datos = [df[(df.seleccion == s) & (df.pandas == pr)]["t_total"].to_numpy() for s in ORDEN_SEL]
        pos = np.arange(len(ORDEN_SEL)) + (j - 0.5) * (ancho + 0.04)
        bp = ax.boxplot(datos, positions=pos, widths=ancho, patch_artist=True, showfliers=True,
                        medianprops={"color": "#1a1a1a", "linewidth": 1.5},
                        whiskerprops={"color": "#6b6b6b"}, capprops={"color": "#6b6b6b"},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": color,
                                    "markeredgecolor": "none"})
        for caja in bp["boxes"]:
            caja.set(facecolor=color, edgecolor="white", linewidth=1.0, alpha=0.9)
        ax.plot([], [], "s", color=color, label=f"pandas {pr}")
    base = df[(df.seleccion == BASE[0]) & (df.pandas == BASE[1])]["t_total"].median()
    ax.axhline(UMBRAL * base, color="#6b6b6b", linestyle="--", linewidth=1)
    ax.text(len(ORDEN_SEL) - 0.55, UMBRAL * base, " 80 % del caso base", va="bottom", ha="right",
            fontsize=8, color="#4a4a4a")
    ax.set_yscale("log")
    ax.set_xticks(range(len(ORDEN_SEL)), [NOMBRES_SEL[s] for s in ORDEN_SEL])
    ax.set_ylabel("Tiempo total de ejecución (s, escala log)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(carpeta / f"fig_tiempos.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", type=Path, nargs="+", required=True)
    ap.add_argument("--datos", required=True)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(r) for r in a.resultados], ignore_index=True)
    carpeta = a.resultados[0].parent

    res = resumen(df)
    res.to_csv(carpeta / "resumen_combinaciones.csv", index=False)
    tabla = res[["seleccion", "pandas", "n", "t_total_media", "t_total_ic_inf", "t_total_ic_sup",
                 "ram_pico_mb_media", "cpu_uso_media"]].copy()
    tabla["seleccion"] = tabla["seleccion"].map(NOMBRES_SEL)
    tabla.to_latex(carpeta / "resumen_combinaciones.tex", index=False, float_format="%.2f")

    ph = prueba_reduccion(df)
    ph.to_csv(carpeta / "prueba_hipotesis.csv", index=False)
    ph.assign(seleccion=ph.seleccion.map(NOMBRES_SEL)).to_latex(
        carpeta / "prueba_hipotesis.tex", index=False, float_format="%.3f",
        columns=["seleccion", "pandas", "rho", "rho_ic_inf", "rho_ic_sup", "reduccion_pct", "p_holm"])

    (carpeta / "anova_tiempo.txt").write_text(anova(df), encoding="utf-8")

    cal = calidad(df, a.datos)
    cal.to_csv(carpeta / "calidad_estadistica.csv", index=False)
    cal.assign(seleccion=cal.seleccion.map(NOMBRES_SEL)).to_latex(
        carpeta / "calidad_estadistica.tex", index=False, float_format="%.4g")
    (carpeta / "anova_tiempo.txt").open("a", encoding="utf-8").write("\n" + cal.attrs["kruskal"])

    figura(df, carpeta)
    print(ph.to_string(index=False))
    print((carpeta / "anova_tiempo.txt").read_text(encoding="utf-8"))
    print(cal.to_string(index=False))


if __name__ == "__main__":
    main()