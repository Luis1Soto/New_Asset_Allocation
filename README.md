# Quantum Bold Asset Allocation (QBAA) — versión limpia

Motor causal y reproducible de la estrategia **Quantum Bold Asset Allocation**, una adaptación de *Bold Asset Allocation* (Keller, 2022) que combina:

1. un universo **canario** para decidir el régimen de mercado,
2. clasificación **ofensiva / defensiva** por beta,
3. selección fundamental con **Piotroski F-Score**,
4. ponderación por **Sortino** (ofensivo) o **semivarianza** (defensivo).

Esta versión elimina el look-ahead y los errores del código legado (`legacy/Functions1.py`) y deja el pipeline en el paquete `src/qbaa`.

## Cómo estudiar el proceso

Sigue las notebooks en orden. Todas corren **sin internet**, con los datos locales del repositorio:

| Notebook | Contenido |
|---|---|
| [`notebooks/01_datos_y_universo.ipynb`](notebooks/01_datos_y_universo.ipynb) | Precios ajustados, FactSet, cobertura, sesgo de supervivencia y rezago de publicación |
| [`notebooks/02_senal_canario_y_momentum.ipynb`](notebooks/02_senal_canario_y_momentum.ipynb) | Beta rolling causal, canario unificado, `ret12` vs `SMA12` vs `13612W` |
| [`notebooks/03_seleccion_fundamental_piotroski.ipynb`](notebooks/03_seleccion_fundamental_piotroski.ipynb) | F-Score point-in-time, empates y auditoría de selección |
| [`notebooks/04_optimizacion_y_backtest_limpio.ipynb`](notebooks/04_optimizacion_y_backtest_limpio.ipynb) | Sortino / semivarianza reales, costos, deriva de pesos y métricas honestas |
| [`notebooks/05_laboratorio_tactico_y_datos_ft.ipynb`](notebooks/05_laboratorio_tactico_y_datos_ft.ipynb) | Caché FT de solo lectura, frecuencias desacopladas, rejilla táctica, IS/OOS y timing luck |
| [`notebooks/06_contrato_estrategia_y_exportacion.ipynb`](notebooks/06_contrato_estrategia_y_exportacion.ipynb) | Contrato `estrategia(precios, params)`, diagnósticos separados y paquete de pesos |

Documento de estudio sobre Keller después de BAA: [`docs/estudio_keller_despues_de_baa.md`](docs/estudio_keller_despues_de_baa.md) y [`docs/estudio_keller_despues_de_baa.pdf`](docs/estudio_keller_despues_de_baa.pdf).

## Arquitectura

```
src/qbaa/
  config.py       parámetros explícitos
  data.py         Adj Close local + fundamentales FactSet point-in-time
  ft_data.py      lector de solo lectura del caché FT y retorno total
  universe.py     beta rolling y clasificación causal
  momentum.py     ret12, SMA12, 13612W y 13612U
  piotroski.py    F-Score de 9 puntos con rezago de publicación
  optimize.py     Sortino y semivarianza de la serie de cartera
  backtest.py     días hábiles, deriva de pesos, costos en bps
  schedule.py     frecuencias 2W/1M/2M/3M/6M alineadas a días hábiles
  sleeves.py      mangas cash, bonos tácticos, low-beta y sector rotation
  tactical.py     laboratorio con régimen y rebalanceo desacoplados
  experiments.py  rejilla, IS/OOS y timing luck
  metrics.py      CAGR, Sharpe, Sortino, drawdown, beta, alpha
  strategy.py     orquestación semestral original
  estrategia.py   contrato puro pesos = estrategia(precios, params)
  proveedor.py    panel largo, FactSetSnapshotProvider y FTEdgarProvider
  edgar.py        lectura point-in-time de fundamentals_edgar.parquet
  tickers.py      alias BRK.B/BRK-B y ETF reservados
```

## Contrato para un laboratorio externo

El laboratorio FT (u otro) importa QBAA sin depender de su código:

```python
from qbaa import FTEdgarProvider, crear_qbaa

# Por defecto, con FT_DATA_DIR definido:
proveedor = FTEdgarProvider("/ruta/a/FT/data")
estrategia = crear_qbaa(proveedor, modo="tactico", universo=acciones, mercado="SPY")
pesos = estrategia(precios, params)          # fecha de decisión x ticker (+ CASH)
diagnostico = estrategia.diagnosticos(precios, params)
```

- `params` contiene solo hiperparámetros de estrategia.
- El universo de acciones se declara aparte de SPY, BIL, IEF, TIP, GLD, DBC, XLE, UUP, XLP, XLU, XLV y SHY.
- Cada fila es una cartera completa: pesos >= 0 y suma 1. Se admite 100% `CASH` o un solo activo.
- La estrategia no lee disco y no muta `precios`.
- `run_qbaa` y `run_tactical` consumen este mismo generador de pesos.

El proveedor devuelve formato largo `ticker, ratio, period_end, available_date, value`
(también acepta `metric` en lugar de `ratio`).
La estrategia solo usa filas con `available_date <= fecha de decisión`.

- `FTEdgarProvider` es el proveedor por defecto cuando hay `FT_DATA_DIR`. Lee
  `fundamentals_edgar.parquet` en solo lectura. La regla point-in-time es
  `filed <= D` y, entre versiones, la `filed` más reciente. `available_date = filed`.
  Los flujos se pasan a TTM si hay cuatro trimestres; los deltas se comparan
  con el mismo trimestre del año anterior. Las filas Yahoo sin `filed` se
  excluyen, salvo `yahoo_lag_days`.
- `FactSetSnapshotProvider` lee solo los Excel ya guardados en `Stocks_financials/`.
  Es un snapshot congelado de 2024 para reproducir el histórico y las pruebas
  de paridad. No es una fuente viva y no es el default cuando existe caché FT.
  Usa `available_date = period_end + 90 días`.

Ambos descartan reportes más viejos que `max_report_age_days` (450 por defecto).

## Convención común de comparación

Para que las curvas coincidan con otro backtester:

- costos two-way: `cost_rate * (bruto comprado + bruto vendido)`;
- `slippage_bps` se cobra aparte sobre el mismo importe negociado;
- ejecución por defecto al cierre siguiente (`siguiente_cierre`): se decide en `t` y se negocia en `t+1`;
- `CASH` rinde `cash_rf_annual` (0% en paridad);
- cada ticker sale de una sola fuente, parquet FT **o** CSV local, nunca mezclado fecha a fecha con `combine_first`;
- si FT no trae dividendos, se avisa; no se asume en silencio que el activo no paga;
- entre decisiones los pesos derivan con los retornos.

La convención anterior se reproduce solo de forma explícita:

```python
QBAAConfig(ejecucion="mismo_cierre", cost_convention="one_way")
```

## Paquete de exportación

```bash
# Producción: precios FT y fundamentales EDGAR
FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py

# Referencia histórica opcional, no comparable con el motor FT
PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py --legacy-csv

# Qué falta en el caché FT
FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/verificar_cobertura_ft.py
```

## Cobertura FT observada por el autor

Una revisión en la máquina del autor encontró precios FT para 253 tickers, pero
faltan mangas `BIL`, `IEF`, `TIP`, `DBC`, `XLE`, `UUP`, `XLP`, `XLU`, `XLV`, `SHY`
(`GLD` y `SPY` sí están) y 45 acciones: ABNB, ACN, ADI, ADM, ADP, ADSK, AMAT,
ANET, APH, BKNG, BMY, BRK-B, BSX, BX, CB, CI, CSCO, CTAS, DE, DELL, ELV, FI,
GOOG, HCA, IBM, ICE, KKR, KLAC, LRCX, MCO, MDLZ, MMC, MO, MU, PGR, PLTR, PM,
SPGI, SYK, T, TJX, TT, VZ, ZBH. Fundamentales EDGAR solo aparecían para AAPL,
JPM, NEM y XOM. El alias `BRKB` / `BRK-B` / `BRK.B` se normaliza. Hasta completar
esa cobertura, el camino de producción falla a propósito.

## Manga defensiva configurable

La estrategia base no cambia. Los defaults siguen siendo `low_beta_equities`,
fallback a BIL cuando existe, y `cash_explicito=False`. El laboratorio puede
variar, sin tocar esos defaults:

- `defensive_sleeve`: `cash`, `cash_etf`, `tactical_bonds`, `low_beta_equities`, `sector_rotation`
- `bond_universe`, `sector_universe`, `cash_etf_universe`
- `cash_explicito`: si es verdadero, la manga cash usa `CASH` aunque exista BIL
- `fallback_defensivo`: `legacy` (comportamiento actual) o `cash`
- `cash_rf_annual`: tasa de `CASH` en el backtest, 0% en paridad

## Universo point-in-time

`UniverseProvider` devuelve el universo invertible en cada fecha de decisión.
`StaticUniverseProvider` reproduce la lista fija y conserva el sesgo de
supervivencia. `MembershipUniverseProvider` lee una tabla
`ticker, start_date, end_date`. El repositorio **no** incluye esa tabla: no se
inventó membresía histórica.

Fuentes posibles, todavía no conectadas:

| Fuente | Costo | Límite |
|---|---|---|
| Wikipedia / cambios públicos del S&P 500 | gratis | incompleto, fechas aproximadas, sin delistings limpios |
| SEC y listas de exclusión de índices | gratis | hay que reconstruir la membresía a mano |
| Norgate, CRSP, Compustat, FactSet | de pago | mejor cobertura de bajas, con licencia |
| Universo actual de FT | gratis para el autor | solo nombres vivos: sesgo de supervivencia |

Auditoría del código heredado: [`docs/AUDITORIA_CODIGO_HEREDADO.md`](docs/AUDITORIA_CODIGO_HEREDADO.md).

Escribe `exports/qbaa_paquete/` con `pesos_base.parquet`, `pesos_tactico.parquet`,
`diagnosticos.parquet`, `config.json` y `LEEME.md` para replicar los pesos en otro motor.

## Datos FT de solo lectura

El autor puede apuntar al caché local de FT sin copiar archivos al repo:

```bash
# Windows
set FT_DATA_DIR=C:\Users\Usuario\Documents\Git\FT\data
# Linux / macOS
export FT_DATA_DIR=/ruta/a/FT/data
```

El camino de producción **exige** `FT_DATA_DIR` o `QBAAConfig(ft_data_dir=...)`.
Si falta el directorio o un `df_1d.parquet`, el motor falla y lista los tickers.
No hay fallback silencioso a `Data/prices.csv`. Esos CSV, junto con el snapshot
FactSet, solo se usan con `QBAAConfig(fuente_datos="legacy_csv")` para reproducir
el histórico.

El lector FT:

- abre solo `df_1d.parquet`, `dividends.parquet` y `splits.parquet`;
- normaliza timestamps mixtos a fecha de sesión `America/New_York`;
- trata `close` como precio ajustado por split, **no** por dividendo;
- reconstruye retorno total reinvirtiendo `Dividend_Amount` en la fecha ex;
- si `FT_DATA_DIR` no existe, el camino principal falla. Los tests offline usan fixtures sintéticos en `tests/fixtures/`.

## Laboratorio táctico

`run_tactical` y `run_experiment_grid` permiten variar, sin spaghetti:

- `regime_freq` y `rebalance_freq`: `2W`, `1M`, `2M`, `3M`, `6M`
- señal canario: `13612W`, `13612U`, `sma12`, `ret12`
- transición: `binary` o `stepped` (100% / 50% / 0%)
- manga defensiva: `cash`, `tactical_bonds`, `low_beta_equities`, `sector_rotation`
- fricción: `cost_bps`, `slippage_bps`, `tax_rate`
- diagnóstico: `in_sample_end` y `timing_luck_sensitivity`

```python
from qbaa import QBAAConfig, run_experiment_grid

grid = run_experiment_grid({
    "regime_freq": ["1M", "6M"],
    "transition_mode": ["binary", "stepped"],
    "defensive_sleeve": ["cash", "low_beta_equities"],
})
```


## Supuestos principales

- Precios de producción: parquet FT (`df_1d` + dividendos), una sola fuente por ticker. `Data/prices.csv` y `Data/adj_close_supplement.csv` quedan solo para `fuente_datos="legacy_csv"`. El pickle legado `legacy/prices_close_unadjusted.pkl` guardaba `Close` sin dividendos y **no se usa**.
- Benchmark y mercado para beta: **SPY** ajustado, guardado en local.
- Fundamentales en producción: SEC EDGAR dentro del caché FT (`FT_DATA_DIR`), con fecha real de presentación.
- Fundamentales de paridad offline: snapshot FactSet congelado en `Stocks_financials/`, con rezago aproximado de 90 días. No es un feed vivo.
- Universo invertible: intersección de tickers con precio ajustado **y** fundamentales. Los financieros sin Excel (JPM, GS, BAC, etc.) quedan fuera.
- Beta: ventana rolling de 252 días hábiles, mínimo 126 observaciones, calculada solo con historia hasta la fecha de decisión.
- Umbrales: defensivo `beta <= 0.60`, ofensivo `beta > 0.60`, canario `beta >= 0.90`. El canario se recalcula en cada rebalanceo.
- Canario por defecto: momentum `ret12` (media de 12 retornos mensuales) y regla de **promedio > 0**, que es la regla del código original. Las notebooks comparan `SMA12` y `13612W`, y la regla de amplitud `B=1` de Keller.
- Rebalanceo: cada 6 meses, tras 12 meses de calentamiento. Días hábiles únicamente.
- Costos por defecto: 10 bps two-way sobre comprado + vendido, más slippage aparte. La opción `cost_convention="one_way"` conserva el cobro legado. Entre rebalanceos los pesos **derivan** con los precios.
- Ejecución por defecto: decisión al cierre `t` y negociación al cierre `t+1`. `ejecucion="mismo_cierre"` reproduce el motor anterior.
- Piotroski: 9 criterios clásicos, comparación trimestre contra trimestre, desempate F-Score → ROA → ticker. Se eliminó la media armónica (mezclaba unidades incompatibles) y el `P/E < 15` que sumaba 2 puntos no estándar.
- Caja opcional: `include_cash_in_defensive=True` añade `CASH` con la serie ajustada de BIL.

## Limitaciones conocidas

- **Sesgo de supervivencia.** El universo FactSet es estático y refleja nombres que seguían cubiertos hacia 2024. No incluye empresas quebradas, adquiridas o excluidas. Cualquier CAGR hay que leerlo con esa advertencia.
- El rebalanceo semestral puede llegar tarde a un crash (por ejemplo marzo 2020).
- Algunos emisores (REIT, financieras, holdings) no reportan Current Ratio, ROA o Gross Margin. Si hay menos de 6 criterios computables, el nombre no entra al ranking ofensivo.
- BIL empieza en 2007; la caja es opcional y no forma parte del backtest por defecto.
- Los resultados **no** se calibraron para vencer al benchmark.

## Instalación y pruebas

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
python3 -m pytest -q
```

Ejecutar las notebooks:

```bash
jupyter nbconvert --execute --inplace notebooks/01_datos_y_universo.ipynb
jupyter nbconvert --execute --inplace notebooks/02_senal_canario_y_momentum.ipynb
jupyter nbconvert --execute --inplace notebooks/03_seleccion_fundamental_piotroski.ipynb
jupyter nbconvert --execute --inplace notebooks/04_optimizacion_y_backtest_limpio.ipynb
jupyter nbconvert --execute --inplace notebooks/05_laboratorio_tactico_y_datos_ft.ipynb
jupyter nbconvert --execute --inplace notebooks/06_contrato_estrategia_y_exportacion.ipynb
```

Correr el backtest limpio:

```bash
PYTHONPATH=src python3 scripts/run_clean_backtest.py
PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py
```

## Qué se corrigió respecto del legado

| Problema legado | Corrección |
|---|---|
| Beta de 2005–2024 usada para clasificar desde 2006 | Beta rolling causal en cada fecha |
| Canario distinto en cada notebook | Definición única por beta causal `>= 0.90` |
| `np.roll` sobre un ratio escalar | Comparación real trimestre vs trimestre previo |
| Fundamentales usables el mismo día del cierre de periodo | Rezago configurable (90 días por defecto) |
| Sortino ignoraba covarianzas | Sortino de la serie de retornos de cartera |
| Semivarianza incompleta / calendario con fines de semana | Semivarianza de cartera y solo días hábiles |
| `bfill` y `Close` sin dividendos | Sin `bfill`; Adj Close local |
| Sin costos ni deriva de pesos | Costos en bps y buy-and-hold entre rebalanceos |
| `os==3.11.7`, `sklearn` | `requirements.txt` válido |

El código y las notebooks antiguas quedan en `legacy/` solo como referencia histórica.
