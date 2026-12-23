"""Parámetros explícitos y reproducibles del motor QBAA."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def project_root() -> Path:
    """Raíz del repositorio (dos niveles arriba de este archivo)."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class QBAAConfig:
    """Configuración causal del pipeline QBAA.

    Todos los umbrales quedan documentados aquí para que un backtest
    no dependa de constantes escondidas en notebooks.
    """

    root: Path = field(default_factory=project_root)
    prices_csv: Path | None = None
    supplement_csv: Path | None = None
    financials_dir: Path | None = None
    ft_data_dir: Path | str | None = None
    total_return: bool = True

    start_date: str = "2005-09-01"
    end_date: str | None = "2024-10-25"

    publication_lag_days: int = 90
    beta_window: int = 252
    beta_min_obs: int = 126
    defensive_beta_max: float = 0.60
    canary_beta_min: float = 0.90

    # Momentum del canario: "ret12" (media de 12 retornos mensuales, regla
    # original del código QBAA), "sma12" (Keller SMA12) o "13612w" (Keller BAA).
    canary_momentum: str = "ret12"
    # "average": ofensivo si el promedio del canario es > 0 (código original).
    # "breadth_b1": ofensivo solo si ningún canario tiene momentum negativo (Keller BAA).
    canary_rule: str = "average"

    warmup_months: int = 12
    rebalance_months: int = 6
    offensive_top_n: int = 8
    min_piotroski_criteria: int = 6

    estimation_window: int = 252
    min_weight: float = 0.05
    max_weight: float = 1.0
    mar_daily: float = 0.0
    cost_bps: float = 10.0
    include_cash_in_defensive: bool = False
    cash_ticker: str = "CASH"
    initial_capital: float = 1_000_000.0
    trading_days: int = 252
    market_ticker: str = "SPY"
    benchmark_ticker: str = "SPY"

    # Laboratorio táctico. Los defaults conservan el backtest semestral original.
    regime_freq: str = "6M"
    rebalance_freq: str = "6M"
    canary_signal: str = "ret12"
    transition_mode: str = "binary"
    defensive_sleeve: str = "low_beta_equities"
    sleeve_top_n: int = 3
    require_positive_abs_momentum: bool = True
    bond_universe: tuple[str, ...] = ("IEF", "TIP", "BIL")
    sector_universe: tuple[str, ...] = (
        "GLD",
        "DBC",
        "XLE",
        "UUP",
        "XLP",
        "XLU",
        "XLV",
        "SHY",
    )
    cash_proxy: str = "BIL"
    cash_rf_annual: float = 0.0
    slippage_bps: float = 0.0
    tax_rate: float = 0.0
    in_sample_end: str | None = "2018-12-31"
    timing_luck_offsets: tuple[int, ...] = (0, 3, 5, 10)
    schedule_offset_days: int = 0

    def resolved_prices_csv(self) -> Path:
        return self.prices_csv or (self.root / "Data" / "prices.csv")

    def resolved_supplement_csv(self) -> Path:
        return self.supplement_csv or (self.root / "Data" / "adj_close_supplement.csv")

    def resolved_financials_dir(self) -> Path:
        return self.financials_dir or (self.root / "Stocks_financials")
