#!/usr/bin/env python3
"""Construye las notebooks guiadas en español."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


SETUP = '''
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "src" / "qbaa").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from qbaa.config import QBAAConfig
from qbaa.data import load_market_data

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True

config = QBAAConfig()
print("Raíz del proyecto:", ROOT)
print("Rezago de publicación (días):", config.publication_lag_days)
'''


def notebook_01():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# 01. Datos y universo

Esta notebook abre el pipeline QBAA por el principio: **qué datos hay, qué se limpia y qué sesgos quedan**.

Objetivos:

- Cargar precios de **retorno total** (`Adj Close`) desde archivos locales.
- Leer los fundamentales FactSet y construir fechas de disponibilidad *point-in-time*.
- Medir cobertura de tickers.
- Dejar explícitos el **sesgo de supervivencia** y el **rezago de publicación**.
"""),
        md("""
## 1. Por qué no usamos el pickle legado

El archivo `legacy/prices_close_unadjusted.pkl` guardaba la columna `Close` de Yahoo. Esa serie no incorpora dividendos. El CSV `Data/prices.csv` sí trae `Adj Close`. Mezclar ambas fuentes distorsiona momentum, beta y el backtest.

Además, el motor viejo podía rellenar hacia atrás (`bfill`), lo que introduce precios futuros en fechas tempranas. Aquí solo se permite `ffill`: el último precio **ya conocido**.
"""),
        code(SETUP),
        code("""
data = load_market_data(config)
diag = data.diagnostics

print("Tickers con precio ajustado:", diag["n_price_tickers"])
print("Tickers con fundamentales:", len(diag["fundamental_tickers"]))
print("Universo invertible (precio ∩ fundamentales):", len(diag["investable_tickers"]))
print("Precios sin fundamentales:", diag["prices_without_fundamentals"])
print("Fundamentales sin precio:", diag["fundamentals_without_adj_close"])
print("Rango de precios:", data.prices.index.min().date(), "→", data.prices.index.max().date())
print("Días hábiles:", len(data.prices), "| fines de semana:", diag["weekend_rows"])
print("Mercado / benchmark:", diag["market_source"])
print("Caja BIL disponible:", diag["cash_available"])
"""),
        md("""
## 2. Cobertura y nombres que no entran

Los Excel de FactSet no cubren a varios financieros (JPM, GS, BAC, WFC, C, MS, y otros). El código viejo podía meterlos al cálculo de beta si estaban en el pickle, y luego fallar o imputar en la selección fundamental. La regla limpia es: **si no hay precio ajustado y fundamental, el nombre no es invertible**.
"""),
        code("""
coverage = data.fundamentals.coverage.copy()
coverage["first_period"] = pd.to_datetime(coverage["first_period"])
coverage["last_period"] = pd.to_datetime(coverage["last_period"])
display(coverage.head(10))
print("Primer periodo mínimo:", coverage["first_period"].min().date())
print("Último periodo máximo:", coverage["last_period"].max().date())

first_price = data.prices[diag["investable_tickers"]].apply(lambda s: s.first_valid_index())
late = first_price[first_price > pd.Timestamp("2006-01-01")].sort_values()
print("\\nNombres invertibles que empiezan después de 2006 (IPO o cobertura tardía):")
display(late.to_frame("primera_fecha"))
"""),
        md("""
## 3. Sesgo de supervivencia

El universo no es el S&P 500 histórico. Es una foto de nombres que **seguían existiendo y cubiertos por FactSet hacia 2024**. Quiebras, adquisiciones y exclusiones anteriores no aparecen. Eso infla cualquier backtest de acciones individuales.

No hay forma honesta de “arreglar” ese sesgo con estos archivos. Lo que sí se puede hacer es no esconderlo.
"""),
        code("""
print(diag["survivorship_note"])

# Comparación didáctica Close legado vs Adj Close, solo para AAPL, sin usar el pickle en el motor.
legacy_note = ROOT / "legacy" / "prices_close_unadjusted.pkl"
if legacy_note.exists():
    legacy = pd.read_pickle(legacy_note)
    aapl_close = legacy["AAPL"].copy()
    aapl_close.index = pd.to_datetime(aapl_close.index)
    aapl_adj = data.prices["AAPL"].dropna()
    common = aapl_close.index.intersection(aapl_adj.index)
    ratio = (aapl_close.loc[common] / aapl_adj.loc[common]).dropna()
    print("AAPL Close/AdjClose al inicio de la muestra:", round(float(ratio.iloc[0]), 4))
    print("AAPL Close/AdjClose al final de la muestra:", round(float(ratio.iloc[-1]), 4))
    print("Si el ratio cambia en el tiempo, Close y Adj Close no son intercambiables.")
"""),
        md("""
## 4. Rezago de publicación *point-in-time*

FactSet etiqueta cada columna con el **cierre del periodo** (`MAR '20`, `JUN '20`, …). Ese día el mercado todavía no tiene el 10-Q. El motor espera `publication_lag_days` (90 por defecto) antes de usar el dato.

Ejemplo: un trimestre que cierra el 31 de marzo de 2020 solo puede usarse a partir del 29 de junio de 2020.
"""),
        code("""
from qbaa.piotroski import latest_two_reports

ticker = "AAPL"
for fecha in ["2020-04-15", "2020-06-01", "2020-07-15"]:
    current, prior, period_end, available = latest_two_reports(
        data.fundamentals, ticker, pd.Timestamp(fecha)
    )
    print(f"Decisión {fecha}: periodo usado={None if period_end is None else period_end.date()} "
          f"| disponible={None if available is None else available.date()} "
          f"| periodo previo={None if prior is None else pd.Timestamp(prior.name).date()}")
"""),
        md("""
## 5. Diagnóstico visual de precios

Se grafican SPY y un nombre invertible. La serie de SPY vive en `Data/adj_close_supplement.csv` para que el benchmark no dependa de internet.
"""),
        code("""
fig, ax = plt.subplots()
spy = data.market / data.market.iloc[0]
aapl = data.prices["AAPL"] / data.prices["AAPL"].dropna().iloc[0]
ax.plot(spy.index, spy, label="SPY Adj Close (base 1)")
ax.plot(aapl.index, aapl, label="AAPL Adj Close (base 1)", alpha=0.8)
ax.set_title("Precios de retorno total, base 1")
ax.legend()
plt.show()

print("Siguiente notebook: 02_senal_canario_y_momentum.ipynb")
"""),
    ]
    return nb


def notebook_02():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# 02. Señal canario y momentum

El código legado calculaba la beta de cada acción contra SPY **con toda la muestra 2005–2024** y usaba esa etiqueta desde 2006. Eso es look-ahead: en 2006 nadie conocía la beta de 2020.

Aquí la beta es **rolling y causal**. El universo canario queda unificado: nombres con beta causal `>= 0.90` en la fecha de decisión.
"""),
        code(SETUP + """
from qbaa.universe import rolling_beta, classify_universes, beta_asof, eligible_on_date
from qbaa.momentum import score_universe, decide_regime
from qbaa.strategy import decision_dates
"""),
        code("""
data = load_market_data(config)
investable = data.diagnostics["investable_tickers"]
asset_rets = data.prices[investable].pct_change(fill_method=None)
market_rets = data.market.pct_change(fill_method=None)
betas = rolling_beta(asset_rets, market_rets, config.beta_window, config.beta_min_obs)
print("Panel de betas:", betas.shape)
print("Primera fecha con beta:", betas.dropna(how="all").index.min().date())
"""),
        md("""
## 1. Beta rolling, no beta de muestra completa

Para cada día `t`, la beta usa solo los últimos 252 días hábiles hasta `t`. Si mañana cambia el futuro, la beta de hoy no se mueve.
"""),
        code("""
ejemplo = ["AAPL", "JNJ", "DUK", "NVDA"]
fig, ax = plt.subplots()
for ticker in ejemplo:
    if ticker in betas.columns:
        ax.plot(betas.index, betas[ticker], label=ticker, alpha=0.85)
ax.axhline(config.defensive_beta_max, color="green", ls="--", label="umbral defensivo 0.60")
ax.axhline(config.canary_beta_min, color="red", ls="--", label="umbral canario 0.90")
ax.set_title("Beta rolling 252d contra SPY")
ax.legend(ncol=2)
plt.show()
"""),
        md("""
## 2. Clasificación en cada fecha de decisión

En cada rebalanceo se reconstruyen tres listas:

- **Defensivo:** beta `<= 0.60`
- **Ofensivo:** beta `> 0.60`
- **Canario:** beta `>= 0.90` (termómetro, no cartera)
"""),
        code("""
rows = []
for date in decision_dates(data.prices.index, config):
    eligible = eligible_on_date(data.prices, date, investable, config.beta_min_obs)
    universes = classify_universes(beta_asof(betas, date), eligible, config)
    rows.append({
        "Date": date,
        "n_eligible": len(eligible),
        "n_offensive": len(universes["offensive"]),
        "n_defensive": len(universes["defensive"]),
        "n_canary": len(universes["canary"]),
        "canary": ", ".join(universes["canary"][:8]) + ("..." if len(universes["canary"]) > 8 else ""),
    })
univ = pd.DataFrame(rows)
display(univ.head(8))

fig, ax = plt.subplots()
ax.plot(univ["Date"], univ["n_offensive"], label="ofensivo")
ax.plot(univ["Date"], univ["n_defensive"], label="defensivo")
ax.plot(univ["Date"], univ["n_canary"], label="canario")
ax.set_title("Tamaño de universos con beta causal")
ax.legend()
plt.show()
"""),
        md("""
## 3. Tres momentos, una sola pregunta

El canario responde: ¿el mercado está lo bastante sano para ir a ofensivo?

| Medida | Definición | Origen |
|---|---|---|
| `ret12` | media de los últimos 12 retornos mensuales | código QBAA original |
| `sma12` | `p0 / media(p0...p12) - 1` | Keller, momentum lento |
| `13612w` | `12*r1 + 4*r3 + 2*r6 + r12` | Keller BAA, momentum rápido |

Y dos reglas de régimen:

- `average`: ofensivo si el promedio del canario es `> 0` (QBAA original).
- `breadth_b1`: ofensivo solo si **ningún** canario es negativo (Keller BAA).
"""),
        code("""
fechas = decision_dates(data.prices.index, config)
comp = []
for date in fechas:
    eligible = eligible_on_date(data.prices, date, investable, config.beta_min_obs)
    canary = classify_universes(beta_asof(betas, date), eligible, config)["canary"]
    row = {"Date": date, "n_canary": len(canary)}
    for method in ["ret12", "sma12", "13612w"]:
        scores = score_universe(data.prices, canary, date, method)
        for rule in ["average", "breadth_b1"]:
            regime, detail = decide_regime(scores, rule)
            row[f"{method}|{rule}"] = regime
            row[f"{method}|avg"] = detail["average"]
            row[f"{method}|neg"] = detail["n_negative"]
    comp.append(row)
comp = pd.DataFrame(comp)
display(comp[["Date", "ret12|average", "sma12|average", "13612w|average", "13612w|breadth_b1"]].head(12))

print("Fracción de fechas en Defensive:")
for col in ["ret12|average", "sma12|average", "13612w|average", "ret12|breadth_b1", "13612w|breadth_b1"]:
    print(f"  {col:22s} {(comp[col]=='Defensive').mean():.1%}")
"""),
        md("""
## 4. Lectura

`13612W` reacciona antes porque el último mes pesa 12. La regla `B=1` es mucho más severa: con un canario de decenas de acciones, casi siempre habrá alguna con momentum negativo. Por eso Keller usaba **cuatro ETFs**, no 60 acciones. Unificar el canario no obliga a copiar BAA; obliga a no cambiar la definición entre notebooks.

La configuración por defecto del motor conserva `ret12` + `average`, que es la regla del código original, ahora con beta causal.
"""),
        code("""
fig, ax = plt.subplots()
ax.plot(comp["Date"], comp["ret12|avg"], label="promedio ret12")
ax.plot(comp["Date"], comp["sma12|avg"], label="promedio sma12")
ax.plot(comp["Date"], comp["13612w|avg"], label="promedio 13612w")
ax.axhline(0, color="black", lw=1)
ax.set_title("Momentum promedio del canario causal")
ax.legend()
plt.show()
print("Siguiente notebook: 03_seleccion_fundamental_piotroski.ipynb")
"""),
    ]
    return nb


def notebook_03():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# 03. Selección fundamental con Piotroski

En régimen ofensivo, QBAA no compra todo el universo de beta alta. Rankea por **Piotroski F-Score** y se queda con 8 nombres.

El código legado tenía cuatro fallos graves:

1. `np.roll` sobre un ratio escalar: la “mejora vs el trimestre previo” **nunca** se evaluaba de verdad.
2. El criterio de Current Ratio estaba comentado.
3. `P/E < 15` sumaba 2 puntos no estándar.
4. El fundamental se usaba el mismo mes del cierre de periodo, sin rezago de publicación.

Esta notebook reconstruye el F-Score clásico de 9 puntos, con comparación intertemporal real.
"""),
        code(SETUP + """
from qbaa.piotroski import rank_piotroski, score_ticker, CRITERIA
from qbaa.strategy import decision_dates
from qbaa.universe import rolling_beta, beta_asof, classify_universes, eligible_on_date
"""),
        md("""
## 1. Los 9 criterios

Cada criterio vale 1 punto. Si falta el dato, el criterio **no se imputa**.

1. ROA > 0  
2. Cash Flow per Share > 0  
3. ΔROA > 0  
4. Cash Flow per Share > EPS (calidad del beneficio)  
5. Baja el apalancamiento (`LT Debt/Total Assets`)  
6. Sube el Current Ratio  
7. No aumenta el número de acciones  
8. Sube el Gross Margin  
9. Sube el Asset Turnover  

Desempate determinista: F-Score descendente, ROA descendente, ticker ascendente.
"""),
        code("""
# Demostración de que np.roll no sirve sobre un escalar.
valor_actual = 1.25
print("np.roll(escalar) =", np.roll(valor_actual, shift=1))
print("El legado comparaba el ratio consigo mismo; la mejora intertemporal no disparaba.")
"""),
        code("""
data = load_market_data(config)
# Una fecha ofensiva típica, ya con rezago de 90 días.
fecha = pd.Timestamp("2019-09-03")
investable = data.diagnostics["investable_tickers"]
betas = rolling_beta(
    data.prices[investable].pct_change(fill_method=None),
    data.market.pct_change(fill_method=None),
    config.beta_window,
    config.beta_min_obs,
)
eligible = eligible_on_date(data.prices, fecha, investable, config.beta_min_obs)
universes = classify_universes(beta_asof(betas, fecha), eligible, config)
print("Fecha", fecha.date(), "| ofensivo", len(universes["offensive"]), "| defensivo", len(universes["defensive"]))

ranking = rank_piotroski(
    data.fundamentals,
    universes["offensive"],
    fecha,
    top_n=config.offensive_top_n,
    min_criteria=config.min_piotroski_criteria,
)
cols = ["rank", "ticker", "f_score", "n_available", "roa", "period_end", "available_date", "selected"]
display(ranking[cols].head(15))
print("Seleccionados:", ranking.loc[ranking["selected"], "ticker"].tolist())
"""),
        md("""
## 2. Auditoría de un nombre

Se abre el detalle de criterios del primer seleccionado y se verifica que el periodo usado ya estaba publicado en la fecha de decisión.
"""),
        code("""
top = ranking.iloc[0]["ticker"]
detalle = score_ticker(data.fundamentals, top, fecha, min_criteria=config.min_piotroski_criteria)
print("Ticker:", detalle.ticker)
print("Periodo:", detalle.period_end.date(), "| disponible:", detalle.available_date.date())
print("Periodo previo:", detalle.prior_period_end.date())
print("Score:", detalle.score, "/", detalle.n_available)
display(pd.Series(detalle.criteria, name="punto"))
assert detalle.available_date <= fecha
print("OK: el fundamental usado ya estaba disponible en la fecha de decisión.")
"""),
        md("""
## 3. Qué pasa si se quita el rezago

Con rezago 0, el mismo 15 de abril de 2020 ya usaría el trimestre de marzo. Eso es look-ahead de fundamentales.
"""),
        code("""
from qbaa.piotroski import latest_two_reports
from qbaa.data import load_fundamentals

fund_lag0 = load_fundamentals(config.resolved_financials_dir(), publication_lag_days=0)
for lag_panel, label in [(data.fundamentals, "lag 90"), (fund_lag0, "lag 0")]:
    _, _, period_end, available = latest_two_reports(lag_panel, "AAPL", pd.Timestamp("2020-04-15"))
    print(label, "→ periodo", None if period_end is None else period_end.date(),
          "disponible", None if available is None else available.date())
"""),
        md("""
## 4. Estabilidad de la selección ofensiva

Se recorre cada fecha de decisión, se fuerza el ranking ofensivo (aunque el canario hubiera mandado a defensivo) y se anota qué 8 nombres entrarían. Así se audita el F-Score sin mezclarlo con el régimen.
"""),
        code("""
hist = []
for date in decision_dates(data.prices.index, config):
    eligible = eligible_on_date(data.prices, date, investable, config.beta_min_obs)
    offensive = classify_universes(beta_asof(betas, date), eligible, config)["offensive"]
    ranked = rank_piotroski(
        data.fundamentals, offensive, date,
        top_n=config.offensive_top_n, min_criteria=config.min_piotroski_criteria,
    )
    selected = ranked.loc[ranked["selected"], "ticker"].tolist() if not ranked.empty else []
    hist.append({"Date": date, "n_ranked": 0 if ranked.empty else len(ranked), "selected": selected})
hist = pd.DataFrame(hist)
display(hist.head(8))

from collections import Counter
freq = Counter([t for row in hist["selected"] for t in row])
freq = pd.Series(freq).sort_values(ascending=False)
print("Nombres más veces seleccionados por F-Score:")
display(freq.head(15).to_frame("veces_top8"))
print("Siguiente notebook: 04_optimizacion_y_backtest_limpio.ipynb")
"""),
    ]
    return nb


def notebook_04():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# 04. Optimización y backtest limpio

Esta notebook cierra el pipeline:

- Sortino y semivarianza sobre la **serie de retornos de la cartera**, no sobre medias de activos por separado.
- Backtest en **días hábiles**.
- Pesos que **derivan** entre rebalanceos.
- Costos en puntos básicos sobre el turnover.
- Métricas honestas contra SPY, sin recalibrar parámetros para ganar.
"""),
        code(SETUP + """
from qbaa.optimize import (
    downside_deviation, portfolio_sortino, portfolio_semivariance, sortino_weights, estimation_returns
)
from qbaa.strategy import run_qbaa
from qbaa.metrics import summarize
"""),
        md("""
## 1. Por qué el Sortino viejo estaba mal

El legado calculaba

```text
downside_std = sqrt( sum_i ( media(retornos negativos del activo i) * w_i )^2 )
```

Eso ignora covarianzas y no es la desviación a la baja de la cartera. Dos activos que se compensan pueden tener riesgo conjunto casi nulo y, aun así, el código viejo les asignaba downside positivo.

La definición correcta usa la serie `r_p,t = w · r_t`:

```text
DD = sqrt( mean( min(r_p,t - MAR, 0)^2 ) )
Sortino = (mean(r_p) - MAR) / DD
```
"""),
        code("""
idx = pd.bdate_range("2021-01-01", periods=80)
a = pd.Series(np.where(np.arange(80) % 2 == 0, 0.02, -0.02), index=idx)
rets = pd.DataFrame({"A": a, "B": -a})
w = np.array([0.5, 0.5])
port = rets.to_numpy() @ w
legacy = np.sqrt(np.sum((rets[rets < 0].fillna(0.0).mean().to_numpy() * w) ** 2))
print("DD correcto 50/50:", downside_deviation(port))
print("Fórmula legada 50/50:", legacy)
print("Sortino correcto 50/50:", portfolio_sortino(rets, w))
print("Semivarianza correcta 50/50:", portfolio_semivariance(rets, w))
"""),
        md("""
## 2. Backtest por defecto

Parámetros: beta causal, canario `ret12` + promedio, Piotroski top 8, rebalanceo semestral, 10 bps, rezago 90 días. **No se tocan para mejorar el resultado.**
"""),
        code("""
run = run_qbaa(config)
bt = run.backtest
display(run.decisions[["Date", "chosen_universe", "n_offensive", "n_defensive", "n_canary", "canary_average", "selected_stocks"]])
print("\\nMétricas")
display(bt.metrics.round(4))
print("Diagnóstico:", bt.diagnostics)
print(run.data.diagnostics["survivorship_note"])
"""),
        code("""
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(bt.equity.index, bt.equity / bt.equity.iloc[0], label="QBAA limpio")
ax.plot(bt.benchmark.index, bt.benchmark / bt.benchmark.iloc[0], label="SPY")
ax.set_title("Crecimiento de 1 unidad (días hábiles, con costos)")
ax.legend()
plt.show()

dd = bt.equity / bt.equity.cummax() - 1
dd_b = bt.benchmark / bt.benchmark.cummax() - 1
fig, ax = plt.subplots()
ax.plot(dd.index, dd, label="QBAA")
ax.plot(dd_b.index, dd_b, label="SPY")
ax.set_title("Drawdown")
ax.legend()
plt.show()
"""),
        md("""
## 3. Costos y sensibilidad

Se comparan, sin elegir el ganador como nueva verdad:

- costos 0 / 10 / 25 bps
- momentum canario `ret12` vs `13612w`
- regla `average` vs `breadth_b1`

Si una variante gana, se reporta. No se cambia el default por haber ganado.
"""),
        code("""
from dataclasses import replace

escenarios = [
    ("base_10bps", config),
    ("costos_0bps", replace(config, cost_bps=0.0)),
    ("costos_25bps", replace(config, cost_bps=25.0)),
    ("canary_13612w", replace(config, canary_momentum="13612w")),
    ("regla_breadth_b1", replace(config, canary_rule="breadth_b1")),
    ("caja_en_defensivo", replace(config, include_cash_in_defensive=True)),
]

filas = []
for nombre, cfg in escenarios:
    r = run if cfg is config else run_qbaa(cfg, run.data)
    m = r.backtest.metrics["QBAA"]
    filas.append({
        "escenario": nombre,
        "CAGR": m["CAGR"],
        "Vol": m["Volatility"],
        "Sharpe": m["Sharpe"],
        "Sortino": m["Sortino"],
        "MaxDD": m["MaxDrawdown"],
        "costos": r.backtest.diagnostics["total_costs"],
        "pct_defensive": (r.decisions["chosen_universe"] == "Defensive").mean(),
    })
sens = pd.DataFrame(filas).set_index("escenario")
display(sens.round(4))
print("Benchmark SPY CAGR:", round(float(bt.metrics.loc["CAGR", "Benchmark"]), 4))
"""),
        md("""
## 4. Cómo leer el resultado

- Un CAGR superior a SPY **no** demuestra habilidad: el universo tiene sesgo de supervivencia y el periodo 2006–2024 fue favorable a large caps de calidad que sobrevivieron.
- El rebalanceo semestral puede no reaccionar a un crash intra-semestre.
- `breadth_b1` con un canario amplio suele mandar a defensivo casi siempre; eso es un hallazgo de diseño, no un fallo del código.
- La caja BIL es un interruptor opcional. BAA la usaba; QBAA original no.

El siguiente paso de investigación, si se retoma Keller después de BAA, está en `docs/estudio_keller_despues_de_baa.md`: HAA simplifica el canario a TIP y baja el tiempo en defensivo. Eso sería un experimento nuevo, no un ajuste silencioso de estos parámetros.
"""),
        code("""
print("Turnover medio:", round(bt.diagnostics["mean_turnover"], 3))
print("Costos totales:", round(bt.diagnostics["total_costs"], 2))
print("Rebalanceos:", bt.diagnostics["n_rebalances"])
print("Fin de la guía. El motor vive en src/qbaa y las pruebas en tests/.")
"""),
    ]
    return nb


def main():
    OUT.mkdir(exist_ok=True)
    mapping = {
        "01_datos_y_universo.ipynb": notebook_01(),
        "02_senal_canario_y_momentum.ipynb": notebook_02(),
        "03_seleccion_fundamental_piotroski.ipynb": notebook_03(),
        "04_optimizacion_y_backtest_limpio.ipynb": notebook_04(),
    }
    for name, nb in mapping.items():
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        path = OUT / name
        nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
