"""
Experimento factorial 4 x 2 (selección de subdatos x procesamiento con pandas).

Cada ejecución corre en un proceso NUEVO de Python, para que la memoria y las
cachés de una corrida no contaminen la siguiente. El orden de las corridas se
aleatoriza con una semilla fija y los resultados se agregan a un CSV (si se
interrumpe, al volver a lanzar el comando se reanuda donde se quedó).

Uso
---
    python experimento.py correr --datos datos/gas_co.csv --maquina A --reps 25
    python experimento.py una --datos datos/gas_co.csv --seleccion iboss --pandas optimizado --rep 1
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SELECCIONES = ["completo", "mas", "iboss", "dopt"]
PROCESAMIENTOS = ["tradicional", "optimizado"]
K_DEFECTO = 1008      # tamaño de subdatos: 2 * p * r con p = 14, r = 36
K_POOL_DEFECTO = 20   # parámetro K del refinamiento D-óptimo (10 a 25 sugerido)


# ---------------------------------------------------------------------------
# Medición de memoria y CPU del proceso actual
# ---------------------------------------------------------------------------
class Monitor:
    """Registra el pico de memoria residente (RSS) muestreando cada 5 ms."""

    def __init__(self, intervalo: float = 0.005):
        import psutil
        self.proc = psutil.Process(os.getpid())
        self.intervalo = intervalo
        self.pico = self.proc.memory_info().rss
        self.base = self.pico
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._muestrear, daemon=True)

    def _muestrear(self):
        while not self._parar.is_set():
            rss = self.proc.memory_info().rss
            if rss > self.pico:
                self.pico = rss
            time.sleep(self.intervalo)

    def __enter__(self):
        self.cpu0 = self.proc.cpu_times()
        self._hilo.start()
        return self

    def __exit__(self, *exc):
        self._parar.set()
        self._hilo.join()
        info = self.proc.memory_info()
        # En Windows psutil expone el pico real del sistema operativo.
        pico_so = getattr(info, "peak_wset", 0)
        self.pico = max(self.pico, info.rss, pico_so)
        c1 = self.proc.cpu_times()
        self.cpu_seg = (c1.user - self.cpu0.user) + (c1.system - self.cpu0.system)


# ---------------------------------------------------------------------------
# Una ejecución (se llama dentro de un subproceso)
# ---------------------------------------------------------------------------
def ejecutar_una(datos: str, seleccion: str, pandas_: str, rep: int, k: int, K: int) -> dict:
    from sklearn.linear_model import LinearRegression

    import flujos
    import seleccion as sel

    t = {}
    with Monitor() as mon:
        t0 = time.perf_counter()
        X, y = flujos.FLUJOS[pandas_](datos)
        t1 = time.perf_counter()
        if seleccion == "completo":
            idx = None
        elif seleccion == "mas":
            idx = sel.muestreo_aleatorio_simple(X, k, semilla=1000 + rep)
        elif seleccion == "iboss":
            idx = sel.iboss(X, k)
        elif seleccion == "dopt":
            idx = sel.d_optimo_voraz(X, k, K=K)
        else:
            raise ValueError(seleccion)
        Xs, ys = (X, y) if idx is None else (X[idx], y[idx])
        t2 = time.perf_counter()
        modelo = LinearRegression().fit(Xs, ys)
        t3 = time.perf_counter()

    return {
        "seleccion": seleccion,
        "pandas": pandas_,
        "rep": rep,
        "k": int(Xs.shape[0]),
        "n_entrenamiento": int(X.shape[0]),
        "p": int(X.shape[1]),
        "t_carga_prep": t1 - t0,
        "t_seleccion": t2 - t1,
        "t_ajuste": t3 - t2,
        "t_total": t3 - t0,
        "ram_pico_mb": mon.pico / 2**20,
        "ram_incremento_mb": (mon.pico - mon.base) / 2**20,
        "cpu_seg": mon.cpu_seg,
        "cpu_uso": mon.cpu_seg / (t3 - t0),  # 1.0 = un núcleo al 100 %
        "d_eficiencia": sel.eficiencia_d(Xs) if idx is not None else float("nan"),
        "intercepto": float(modelo.intercept_),
        "coeficientes": json.dumps([float(b) for b in modelo.coef_]),
    }


# ---------------------------------------------------------------------------
# Orquestador
# ---------------------------------------------------------------------------
def info_maquina() -> dict:
    import pandas, sklearn, psutil
    return {
        "so": platform.platform(),
        "procesador": platform.processor() or platform.machine(),
        "nucleos_logicos": psutil.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
    }


def correr(datos: str, maquina: str, reps: int, salida: Path, k: int, K: int, semilla: int) -> None:
    import csv

    salida.parent.mkdir(parents=True, exist_ok=True)
    (salida.parent / f"maquina_{maquina}.json").write_text(
        json.dumps(info_maquina(), indent=2, ensure_ascii=False), encoding="utf-8")

    plan = [(s, pr, r) for s in SELECCIONES for pr in PROCESAMIENTOS for r in range(1, reps + 1)]
    rng = np.random.default_rng(semilla)
    plan = [plan[i] for i in rng.permutation(len(plan))]

    hechos = set()
    if salida.exists():
        with salida.open(encoding="utf-8") as fh:
            for fila in csv.DictReader(fh):
                if fila["maquina"] == maquina:
                    hechos.add((fila["seleccion"], fila["pandas"], int(fila["rep"])))

    aqui = Path(__file__).resolve().parent
    # Corrida de calentamiento (se descarta): carga bibliotecas y caché de disco.
    if not hechos:
        subprocess.run([sys.executable, str(aqui / "experimento.py"), "una", "--datos", datos,
                        "--seleccion", "completo", "--pandas", "tradicional", "--rep", "0"],
                       check=True, capture_output=True, cwd=aqui)

    for n, (s, pr, r) in enumerate(plan, 1):
        if (s, pr, r) in hechos:
            continue
        res = subprocess.run(
            [sys.executable, str(aqui / "experimento.py"), "una", "--datos", datos,
             "--seleccion", s, "--pandas", pr, "--rep", str(r), "--k", str(k), "--K", str(K)],
            check=True, capture_output=True, text=True, cwd=aqui)
        fila = json.loads(res.stdout.strip().splitlines()[-1])
        fila = {"maquina": maquina, "orden": n, **fila}
        nuevo = not salida.exists()
        with salida.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fila))
            if nuevo:
                w.writeheader()
            w.writerow(fila)
        print(f"[{n}/{len(plan)}] {s:9s} {pr:11s} rep={r:2d}  T={fila['t_total']:.2f}s  "
              f"RAM={fila['ram_pico_mb']:.0f}MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("una")
    u.add_argument("--datos", required=True)
    u.add_argument("--seleccion", choices=SELECCIONES, required=True)
    u.add_argument("--pandas", choices=PROCESAMIENTOS, required=True)
    u.add_argument("--rep", type=int, default=1)
    u.add_argument("--k", type=int, default=K_DEFECTO)
    u.add_argument("--K", type=int, default=K_POOL_DEFECTO)
    c = sub.add_parser("correr")
    c.add_argument("--datos", required=True)
    c.add_argument("--maquina", required=True)
    c.add_argument("--reps", type=int, default=25)
    c.add_argument("--salida", type=Path, default=Path("resultados/resultados.csv"))
    c.add_argument("--k", type=int, default=K_DEFECTO)
    c.add_argument("--K", type=int, default=K_POOL_DEFECTO)
    c.add_argument("--semilla", type=int, default=20261206)
    a = ap.parse_args()

    if a.cmd == "una":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        print(json.dumps(ejecutar_una(a.datos, a.seleccion, a.pandas, a.rep, a.k, a.K)))
    else:
        correr(str(Path(a.datos).resolve()), a.maquina, a.reps, a.salida.resolve(), a.k, a.K, a.semilla)


if __name__ == "__main__":
    main()
