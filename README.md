# Código del Proyecto Integrador IMAC

Experimento factorial 4 × 2 sobre el tiempo y la memoria de un flujo de regresión
lineal en Python:

- **Selección de subdatos** (4 niveles): datos completos, muestreo aleatorio simple
  (MAS), IBOSS y refinamiento D-óptimo voraz (VAlg1) que parte de IBOSS.
- **Procesamiento con pandas** (2 niveles): tradicional y optimizado.

## 1. Instalar (una vez por máquina)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Preparar los datos (una vez, no se cronometra)

1. Descarguen *Gas sensor array under dynamic gas mixtures* del UCI Machine
   Learning Repository (https://archive.ics.uci.edu/dataset/322) y descompriman
   `ethylene_CO.txt`.
2. Conviértanlo a CSV y marquen el 10 % de prueba:

```bash
python preparar_datos.py --origen ethylene_CO.txt --destino datos/gas_co.csv
```

Para probar todo sin los datos reales: `python preparar_datos.py --sintetico 500000 --destino datos/sintetico.csv`
(los resultados sintéticos **no** se reportan en el artículo).

## 3. Correr el experimento (en cada computadora)

Cierren navegadores y programas pesados, conecten la laptop a la corriente y usen
siempre el mismo plan de energía. Luego:

```bash
python experimento.py correr --datos datos/gas_co.csv --maquina A --reps 25 --salida resultados/resultados_A.csv
```

En la segunda computadora usen `--maquina B` y `resultados_B.csv`. Son 8 combinaciones × 25
repeticiones = 200 corridas por máquina, en orden aleatorio; cada corrida es un proceso nuevo
de Python. Si se interrumpe, vuelvan a lanzar el mismo comando y continúa donde se quedó.
Se guarda también `maquina_A.json` con el hardware y las versiones de software.

## 4. Analizar

```bash
python analizar.py --resultados resultados/resultados_A.csv resultados/resultados_B.csv --datos datos/gas_co.csv
```

Genera las tablas (`.csv` y `.tex` para pegar en Overleaf), la ANOVA, la prueba de la
hipótesis con corrección de Holm y la figura `fig_tiempos.pdf`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `preparar_datos.py` | Convierte el `.txt` de la UCI a CSV y marca el conjunto de prueba |
| `flujos.py` | Flujo pandas tradicional y optimizado (mismo problema de regresión) |
| `seleccion.py` | MAS, IBOSS, D-óptimo voraz y D-eficiencia |
| `experimento.py` | Ejecuta y mide (tiempo por etapa, RAM pico, CPU) cada corrida |
| `analizar.py` | Estadística y figura |
"# ProyectoIMAC" 
