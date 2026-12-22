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

Documento de estudio sobre Keller después de BAA: [`docs/estudio_keller_despues_de_baa.md`](docs/estudio_keller_despues_de_baa.md) y [`docs/estudio_keller_despues_de_baa.pdf`](docs/estudio_keller_despues_de_baa.pdf).

## Arquitectura

```
src/qbaa/
  config.py       parámetros explícitos
  data.py         Adj Close local + fundamentales FactSet point-in-time
  universe.py     beta rolling y clasificación causal
  momentum.py     ret12, SMA12 de Keller y 13612W
  piotroski.py    F-Score de 9 puntos con rezago de publicación
  optimize.py     Sortino y semivarianza de la serie de cartera
  backtest.py     días hábiles, deriva de pesos, costos en bps
  metrics.py      CAGR, Sharpe, Sortino, drawdown, beta, alpha
  strategy.py     orquestación semestral
```

## Supuestos principales

- Precios: **Adj Close** (retorno total). `Data/prices.csv` es la fuente primaria. `Data/adj_close_supplement.csv` completa SPY, BIL y tickers que faltaban en el CSV. El pickle legado `legacy/prices_close_unadjusted.pkl` guardaba `Close` sin dividendos y **no se usa**.
- Benchmark y mercado para beta: **SPY** ajustado, guardado en local.
- Fundamentales: Excel FactSet en `Stocks_financials/`. Un ratio de periodo `t` solo está disponible en `period_end + 90 días` (configurable).
- Universo invertible: intersección de tickers con precio ajustado **y** fundamentales. Los financieros sin Excel (JPM, GS, BAC, etc.) quedan fuera.
- Beta: ventana rolling de 252 días hábiles, mínimo 126 observaciones, calculada solo con historia hasta la fecha de decisión.
- Umbrales: defensivo `beta <= 0.60`, ofensivo `beta > 0.60`, canario `beta >= 0.90`. El canario se recalcula en cada rebalanceo.
- Canario por defecto: momentum `ret12` (media de 12 retornos mensuales) y regla de **promedio > 0**, que es la regla del código original. Las notebooks comparan `SMA12` y `13612W`, y la regla de amplitud `B=1` de Keller.
- Rebalanceo: cada 6 meses, tras 12 meses de calentamiento. Días hábiles únicamente.
- Costos: 10 bps sobre el turnover one-way. Entre rebalanceos los pesos **derivan** con los precios.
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
```

Correr el backtest limpio:

```bash
PYTHONPATH=src python3 scripts/run_clean_backtest.py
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
