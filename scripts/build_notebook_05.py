#!/usr/bin/env python3
"""Construye la notebook 05 del laboratorio táctico."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05_laboratorio_tactico_y_datos_ft.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# 05. Laboratorio táctico y datos FT

Esta notebook convierte el motor limpio en un **laboratorio configurable**. El objetivo es estudiar agresividad versus freno sin reescribir el pipeline:

- conectar el caché FT en solo lectura, con fallback a los datos locales del repo;
- desacoplar la frecuencia del canario y la del rebalanceo;
- comparar señales, transiciones y mangas defensivas;
- medir costos, IS/OOS y timing luck.

Nada de esto recalibra parámetros para vencer al benchmark.
"""),
        code("""
from pathlib import Path
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "src" / "qbaa").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from qbaa.config import QBAAConfig
from qbaa.data import load_market_data
from qbaa.experiments import run_experiment_grid, timing_luck_sensitivity
from qbaa.ft_data import ft_data_available, list_ft_tickers, resolve_ft_data_dir
from qbaa.tactical import run_tactical

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
"""),
        md("""
## 1. Conectar `FT_DATA_DIR` sin duplicar archivos

El adaptador lee `FT/data/<TICKER>/df_1d.parquet` y, si existe, `dividends.parquet`. No importa código de FT y no escribe en ese directorio.

En Windows un ejemplo de ruta es:

```python
FT_DATA_DIR = r"C:\\Users\\Usuario\\Documents\\Git\\FT\\data"
```

Si la variable no está definida, o la ruta no existe, el motor usa `Data/prices.csv` y `Data/adj_close_supplement.csv`. Por eso esta notebook corre offline.
"""),
        code("""
ejemplo_windows = r"C:\\Users\\Usuario\\Documents\\Git\\FT\\data"
ft_dir = resolve_ft_data_dir(os.environ.get("FT_DATA_DIR"))
print("Ejemplo de ruta del autor:", ejemplo_windows)
print("FT_DATA_DIR resuelto:", ft_dir)
print("Caché FT disponible:", ft_data_available(ft_dir))
if ft_dir is not None:
    print("Tickers FT:", list_ft_tickers(ft_dir)[:20], "...")
else:
    print("Fallback activo: se usarán los precios locales del repositorio.")

config = QBAAConfig()
data = load_market_data(config)
print("Fuente de precios:", data.diagnostics["price_source"])
print("FT usado:", data.diagnostics["ft_used"])
print("Tickers auxiliares (ETF/caja):", [t for t in data.diagnostics.get("aux_tickers", []) if t in {"SPY", "BIL", "IEF", "TIP", "GLD", "DBC"}])
print("Universo invertible:", len(data.diagnostics["investable_tickers"]))
"""),
        md("""
## 2. Retorno total

El `close` de FT está ajustado por splits, **no** por dividendos. Para BIL, IEF, TIP, TLT o SPY eso importa. El adaptador reconstruye

\\[
r_t = \\frac{\\text{close}_t + \\text{div}_t}{\\text{close}_{t-1}} - 1
\\]

y compone un precio de retorno total. En el fallback local, `Adj Close` ya es retorno total.
"""),
        code("""
from qbaa.ft_data import reconstruct_total_return

demo_close = pd.Series([100.0, 100.0, 101.0], index=pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"]))
demo_div = pd.Series([0.0, 1.0, 0.0], index=demo_close.index)
demo_tr = reconstruct_total_return(demo_close, demo_div)
display(pd.DataFrame({"close_split_adj": demo_close, "dividendo": demo_div, "total_return_price": demo_tr}))
print("El 5 de enero el close no cambia, pero el precio de retorno total sí: se reinvirtió el dividendo.")
"""),
        md("""
## 3. Frecuencias desacopladas

- `regime_freq`: cada cuánto se lee el canario (`2W`, `1M`, `2M`, `3M`, `6M`).
- `rebalance_freq`: cada cuánto se rehace la selección de activos.

Así se puede mirar el canario cada mes y cambiar los nombres ofensivos solo cada semestre. `2W` avanza 10 sesiones; el resto se ancla al primer día hábil del mes correspondiente.
"""),
        code("""
from qbaa.schedule import schedule_dates

start = pd.Timestamp(config.start_date) + pd.DateOffset(months=config.warmup_months)
for freq in ["2W", "1M", "2M", "3M", "6M"]:
    dates = schedule_dates(data.prices.index, freq, start, data.prices.index.max())
    print(f"{freq}: {len(dates)} fechas | primera={dates[0].date()} | última={dates[-1].date()}")
"""),
        md("""
## 4. Rejilla de experimentos

La rejilla siguiente no es una búsqueda del máximo CAGR. Es un mapa de sensibilidad:

1. frecuencia de régimen, con rebalanceo semestral fijo;
2. señal canario;
3. transición binaria versus escalonada;
4. manga defensiva.

`sector_rotation` usa GLD, DBC, XLE, UUP, XLP, XLU, XLV, SHY cuando esos tickers existen en FT. En el fallback local casi no están, así que la manga cae a BIL/caja. `tactical_bonds` sí puede usar IEF, TIP y BIL del suplemento local.
"""),
        code("""
base = QBAAConfig(
    regime_freq="6M",
    rebalance_freq="6M",
    canary_signal="ret12",
    transition_mode="binary",
    defensive_sleeve="low_beta_equities",
    cost_bps=10.0,
    slippage_bps=0.0,
    tax_rate=0.0,
    in_sample_end="2018-12-31",
)

freq_grid = run_experiment_grid(
    {"regime_freq": ["2W", "1M", "2M", "3M", "6M"], "rebalance_freq": ["6M"]},
    base_config=base,
    data=data,
)
signal_grid = run_experiment_grid(
    {"canary_signal": ["13612W", "13612U", "ret12"]},
    base_config=base,
    data=data,
)
transition_grid = run_experiment_grid(
    {"transition_mode": ["binary", "stepped"]},
    base_config=base,
    data=data,
)
sleeve_grid = run_experiment_grid(
    {"defensive_sleeve": ["cash", "low_beta_equities", "tactical_bonds", "sector_rotation"]},
    base_config=base,
    data=data,
)

cols = ["experiment", "CAGR", "Volatility", "Sharpe", "Sortino", "MaxDD", "Turnover", "PctTimeDefensive", "IS_CAGR", "OOS_CAGR"]
print("Frecuencias de régimen, rebalanceo 6M")
display(freq_grid[cols].round(4))
print("Señales canario")
display(signal_grid[cols].round(4))
print("Transición binaria vs escalonada")
display(transition_grid[cols].round(4))
print("Mangas defensivas")
display(sleeve_grid[cols].round(4))
"""),
        md("""
## 5. Costos, slippage e impuesto simplificado

`2W` puede verse mejor en bruto y peor después de fricción. `cost_bps` y `slippage_bps` se cobran sobre el turnover. `tax_rate` aplica un arrastre anual simplificado sobre la ganancia realizada positiva. No es un motor fiscal completo: sirve para ver si una cadencia frecuente sobrevive a la fricción.
"""),
        code("""
# Casos representativos, no el producto cartesiano completo: 2W es la cadencia
# más cara y 6M la más lenta. Así se ve la fricción sin repetir la rejilla entera.
friction_rows = []
for freq, slip, tax in [
    ("2W", 0.0, 0.0),
    ("2W", 5.0, 0.15),
    ("1M", 0.0, 0.0),
    ("1M", 5.0, 0.15),
    ("6M", 0.0, 0.0),
    ("6M", 5.0, 0.15),
]:
    part = run_experiment_grid(
        {
            "regime_freq": [freq],
            "rebalance_freq": ["6M"],
            "slippage_bps": [slip],
            "tax_rate": [tax],
        },
        base_config=base,
        data=data,
    )
    friction_rows.append(part)
friction_grid = pd.concat(friction_rows, ignore_index=True)
display(friction_grid[["experiment", "CAGR", "Sharpe", "Turnover", "TotalCosts", "TotalTaxes", "OOS_CAGR"]].round(4))
"""),
        md("""
## 6. Timing luck

Si el resultado cambia mucho al desplazar el calendario 3, 5 o 10 días hábiles, la “ventaja” depende de la fecha de rebalanceo, no solo de la regla.
"""),
        code("""
luck = timing_luck_sensitivity(base, data=data, offsets=(0, 3, 5, 10))
display(luck[["schedule_offset_days", "CAGR", "Sharpe", "Sortino", "MaxDD", "Turnover", "IS_CAGR", "OOS_CAGR"]].round(4))

fig, ax = plt.subplots()
ax.plot(luck["schedule_offset_days"], luck["CAGR"], marker="o")
ax.set_xlabel("Desplazamiento en días hábiles")
ax.set_ylabel("CAGR")
ax.set_title("Sensibilidad a timing luck")
plt.show()
"""),
        md("""
## 7. Cómo leer el laboratorio

- Una frecuencia más alta no es automáticamente mejor: sube el turnover y el tiempo en defensivo puede cambiar.
- `stepped` evita el salto 0/100 y deja una exposición intermedia cuando solo una parte del canario está sana.
- `13612W` y `13612U` reaccionan antes que `ret12`; eso puede frenar antes o sobreoperar.
- IS y OOS se reportan juntos. Si IS es fuerte y OOS se cae, la regla no viajó bien fuera de muestra.
- El sesgo de supervivencia del universo FactSet sigue vigente.

El default del motor original no se cambia porque una celda de esta rejilla haya ganado.
"""),
        code("""
run = run_tactical(base, data)
print(run.backtest.diagnostics)
display(run.is_oos.round(4))
print("Fin del laboratorio. FT se lee solo si FT_DATA_DIR existe; si no, el fallback local basta para reproducir esta notebook.")
"""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
