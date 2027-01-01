#!/usr/bin/env python3
"""Exporta el paquete de pesos QBAA para replicarlo en otro backtester.

Genera ``exports/qbaa_paquete/`` con pesos, diagnósticos, configuración y un
LEEME. Usa solo datos locales del repositorio. No importa código de FT.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qbaa.config import QBAAConfig
from qbaa.data import load_market_data
from qbaa.estrategia import crear_qbaa
from qbaa.metrics import summarize
from qbaa.ft_data import resolve_ft_data_dir
from qbaa.proveedor import FTEdgarProvider, FactSetSnapshotProvider
from qbaa.strategy import panel_para_estrategia, run_qbaa, universo_desde_datos
from qbaa.tactical import ensure_cash_series, run_tactical

OUT = ROOT / "exports" / "qbaa_paquete"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "desconocido"


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def _diagnosticos_planos(diag: pd.DataFrame, modo: str) -> pd.DataFrame:
    out = diag.copy()
    if "modo" not in out.columns:
        out.insert(0, "modo", modo)
    else:
        out["modo"] = modo
    for col in out.columns:
        if out[col].map(lambda v: isinstance(v, (list, dict))).any():
            out[col] = out[col].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    out = out.reset_index()
    return out


def _pesos_con_cash(pesos: pd.DataFrame) -> pd.DataFrame:
    out = pesos.copy()
    if "CASH" not in out.columns:
        out["CASH"] = 0.0
    cols = [c for c in out.columns if c != "CASH"]
    return out[sorted(cols) + ["CASH"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta pesos QBAA para otro backtester.")
    parser.add_argument(
        "--legacy-csv",
        action="store_true",
        help="Referencia histórica opcional: CSV locales y snapshot FactSet. No es el paquete de producción.",
    )
    args = parser.parse_args()

    if args.legacy_csv:
        out_dir = ROOT / "exports" / "qbaa_paquete_legacy"
        config = QBAAConfig(fuente_datos="legacy_csv", ft_data_dir="")
        data = load_market_data(config)
        provider = FactSetSnapshotProvider(config.resolved_financials_dir(), config.publication_lag_days)
        provider_name = "FactSetSnapshotProvider"
        price_note = "CSV locales, solo referencia histórica"
    else:
        out_dir = OUT
        ft_dir = resolve_ft_data_dir(None)
        if ft_dir is None:
            raise SystemExit(
                "El paquete de producción exige FT_DATA_DIR. "
                "Ejemplo: FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py. "
                "La referencia histórica opcional es --legacy-csv."
            )
        config = QBAAConfig(ft_data_dir=ft_dir, fuente_datos="ft")
        data = load_market_data(config)
        provider = FTEdgarProvider(ft_dir)
        provider_name = "FTEdgarProvider"
        price_note = "parquet FT, una fuente por ticker"
    out_dir.mkdir(parents=True, exist_ok=True)
    universo = universo_desde_datos(data, config)
    params = config.strategy_params()

    panel_base = panel_para_estrategia(data, config)
    estrategia_base = crear_qbaa(
        provider,
        modo="base",
        universo=universo,
        mercado=config.market_ticker,
        benchmark=config.benchmark_ticker,
        tickers_manga=tuple(config.bond_universe) + tuple(config.sector_universe),
    )
    pesos_base, diag_base = estrategia_base.generar_pesos(panel_base, params)

    panel_tac = ensure_cash_series(panel_base, data.cash, config)
    estrategia_tac = crear_qbaa(
        provider,
        modo="tactico",
        universo=universo,
        mercado=config.market_ticker,
        benchmark=config.benchmark_ticker,
        tickers_manga=tuple(config.bond_universe) + tuple(config.sector_universe),
    )
    pesos_tac, diag_tac = estrategia_tac.generar_pesos(panel_tac, params)

    pesos_base_out = _pesos_con_cash(pesos_base)
    pesos_tac_out = _pesos_con_cash(pesos_tac)
    pesos_base_out.to_parquet(out_dir / "pesos_base.parquet")
    pesos_tac_out.to_parquet(out_dir / "pesos_tactico.parquet")
    diagnosticos = pd.concat(
        [_diagnosticos_planos(diag_base, "base"), _diagnosticos_planos(diag_tac, "tactico")],
        ignore_index=True,
    )
    diagnosticos.to_parquet(out_dir / "diagnosticos.parquet")

    # Métricas bajo la convención común (default) y bajo la convención legada.
    comun = run_qbaa(config, data)
    legado_cfg = QBAAConfig(ejecucion="mismo_cierre", cost_convention="one_way", cash_rf_annual=0.0)
    legado = run_qbaa(legado_cfg, data)
    tactico = run_tactical(config, data)

    fuentes = data.diagnostics.get("price_source_by_ticker", {})
    payload = {
        "git_commit": _git_commit(),
        "fundamentals_provider": provider_name,
        "fundamentals_note": (
            "Snapshot FactSet congelado de 2024 en Stocks_financials/. No es una fuente viva."
            if provider_name == "FactSetSnapshotProvider"
            else "Fundamentales EDGAR leídos de FT_DATA_DIR, available_date = filed."
        ),
        "price_source": data.diagnostics.get("price_source"),
        "price_source_note": price_note,
        "regenerar_con_edgar": (
            "FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py"
        ),
        "modo_exportado": ["base", "tactico"],
        "strategy_params": _jsonable(params),
        "execution_params": _jsonable(config.execution_params()),
        "path_params": _jsonable(config.path_params()),
        "universo": universo,
        "tickers_manga": list(config.bond_universe) + list(config.sector_universe),
        "tickers_reservados": ["SPY", "BIL", "IEF", "TIP", "GLD", "DBC", "XLE", "UUP", "XLP", "XLU", "XLV", "SHY", "CASH"],
        "mercado": config.market_ticker,
        "benchmark": config.benchmark_ticker,
        "cost_convention": config.cost_convention,
        "ejecucion": config.ejecucion,
        "cost_bps": config.cost_bps,
        "slippage_bps": config.slippage_bps,
        "cash_rf_annual": config.cash_rf_annual,
        "price_source_by_ticker": fuentes,
        "price_convention": data.diagnostics.get("price_convention"),
        "date_range": {
            "start": str(data.prices.index.min().date()),
            "end": str(data.prices.index.max().date()),
            "decision_start_base": str(pesos_base.index.min().date()) if len(pesos_base) else None,
            "decision_end_base": str(pesos_base.index.max().date()) if len(pesos_base) else None,
        },
        "metrics_common_convention": {
            "base": summarize(comun.backtest.equity, comun.backtest.benchmark, config.trading_days),
            "tactico": summarize(tactico.backtest.equity, tactico.backtest.benchmark, config.trading_days),
        },
        "metrics_legacy_convention": {
            "base": summarize(legado.backtest.equity, legado.backtest.benchmark, legado_cfg.trading_days),
        },
        "contract": {
            "call": "pesos = estrategia(precios, params) -> DataFrame(fecha x ticker)",
            "index": "solo fechas de decision, presentes en el indice de precios",
            "cash_column": "CASH",
            "weights": "no negativos, suma 1",
        },
    }
    (out_dir / "config.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    leeme = f"""# Paquete de pesos QBAA

Este directorio permite replicar la estrategia en otro backtester. El juez es
el motor de destino: aquí solo se entregan pesos objetivo y la convención.

Proveedor de fundamentales: `{provider_name}`.
Fuente de precios: `{price_note}` (`{data.diagnostics.get("price_source")}`).

El snapshot FactSet es un corte congelado de 2024, no un feed vivo. Para
regenerar el paquete con EDGAR y precios FT en la máquina del autor:

```bash
FT_DATA_DIR=/ruta/a/FT/data PYTHONPATH=src python3 scripts/exportar_paquete_pesos.py
```

## Archivos

- `pesos_base.parquet`: pesos del modo base, índice = fecha de decisión, columnas = tickers + `CASH`.
- `pesos_tactico.parquet`: pesos del modo táctico con la misma forma.
- `diagnosticos.parquet`: régimen, exposición ofensiva, selección, betas y scores, alineados por fecha. No forman parte de los pesos.
- `config.json`: hiperparámetros, universo, ETF de mangas, costos, ejecución, caja, fuente de precio por ticker, rango de fechas y commit `{payload["git_commit"]}`.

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

- Base CAGR: {payload["metrics_common_convention"]["base"]["CAGR"]:.6f}
- Base Sharpe: {payload["metrics_common_convention"]["base"]["Sharpe"]:.6f}
- Base MaxDD: {payload["metrics_common_convention"]["base"]["MaxDrawdown"]:.6f}
- Táctico CAGR: {payload["metrics_common_convention"]["tactico"]["CAGR"]:.6f}

Convención legada (`mismo_cierre`, costos one-way):

- Base CAGR: {payload["metrics_legacy_convention"]["base"]["CAGR"]:.6f}
- Base Sharpe: {payload["metrics_legacy_convention"]["base"]["Sharpe"]:.6f}

Estas cifras usan el universo FactSet estático del repositorio y tienen sesgo
de supervivencia. El rezago de 90 días es una aproximación a la fecha real de
publicación.
"""
    (out_dir / "LEEME.md").write_text(leeme, encoding="utf-8")
    print(f"Paquete escrito en {out_dir}")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
