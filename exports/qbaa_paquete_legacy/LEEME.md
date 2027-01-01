# Paquete de pesos QBAA

Este directorio permite replicar la estrategia en otro backtester. El juez es
el motor de destino: aquí solo se entregan pesos objetivo y la convención.

Proveedor de fundamentales: `FactSetSnapshotProvider`.
Fuente de precios: `CSV locales, solo referencia histórica` (`legacy_csv`).

El snapshot FactSet es un corte congelado de 2024, no un feed vivo. Para
regenerar el paquete con EDGAR y precios FT en la máquina del autor:

```bash
FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py
```

## Archivos

- `pesos_base.parquet`: pesos del modo base, índice = fecha de decisión, columnas = tickers + `CASH`.
- `pesos_tactico.parquet`: pesos del modo táctico con la misma forma.
- `diagnosticos.parquet`: régimen, exposición ofensiva, selección, betas y scores, alineados por fecha. No forman parte de los pesos.
- `config.json`: hiperparámetros, universo, ETF de mangas, costos, ejecución, caja, fuente de precio por ticker, rango de fechas y commit `48af7aeb15c51132cae2f04e40d8bab06c139f6e`.

## Cómo replicar

1. Cargar precios de retorno total con **una sola fuente por ticker** (parquet FT o CSV local, nunca `combine_first` fecha a fecha).
2. En cada fecha de `pesos_*.parquet`, leer la fila como cartera objetivo. Cada fila suma 1, no tiene pesos negativos y puede ser 100% `CASH` o un solo activo.
3. Decidir al cierre `t` y negociar al cierre `t+1` (`ejecucion=siguiente_cierre`). Los retornos posteriores a la ejecución pertenecen a la cartera nueva. El retorno del día de ejecución todavía lo gana la cartera anterior, marcada al cierre de negociación.
4. Cobrar `cost_bps/10000 * (bruto comprado + bruto vendido)` y, aparte, `slippage_bps/10000` sobre el mismo importe negociado.
5. `CASH` rinde `cash_rf_annual` (0% en las corridas de paridad).
6. Entre fechas de decisión no rellenar pesos objetivo: dejar que deriven con los retornos.
7. Para reproducir el motor anterior usar `ejecucion=mismo_cierre` y `cost_convention=one_way`.

## Métricas esperadas (corrida por defecto, datos locales)

Convención común (`siguiente_cierre`, costos two-way, caja 0%):

- Base CAGR: 0.142135
- Base Sharpe: 0.687461
- Base MaxDD: -0.410526
- Táctico CAGR: 0.142135

Convención legada (`mismo_cierre`, costos one-way):

- Base CAGR: 0.150192
- Base Sharpe: 0.718295

Estas cifras usan el universo FactSet estático del repositorio y tienen sesgo
de supervivencia. El rezago de 90 días es una aproximación a la fecha real de
publicación.
