#!/usr/bin/env python3
"""Ejecuta el backtest QBAA limpio e imprime métricas honestas."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qbaa.config import QBAAConfig
from qbaa.strategy import run_qbaa


def main() -> None:
    config = QBAAConfig()
    run = run_qbaa(config)
    print("Decisiones:", len(run.decisions))
    print(run.decisions[["Date", "chosen_universe", "n_canary", "canary_average"]].to_string(index=False))
    print("\nMétricas")
    print(run.backtest.metrics.to_string())
    print("\nDiagnóstico")
    for key, value in run.backtest.diagnostics.items():
        print(f"  {key}: {value}")
    print("\nAdvertencia:", run.data.diagnostics["survivorship_note"])


if __name__ == "__main__":
    main()
