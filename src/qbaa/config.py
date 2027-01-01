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
    # "ft": único camino de producción. "legacy_csv": solo reproducción histórica.
    fuente_datos: str = "ft"

    start_date: str = "2005-09-01"
    end_date: str | None = "2024-10-25"

    publication_lag_days: int = 90
    # Edad máxima del último periodo usable, medida desde ``period_end``
    # hasta la fecha de decisión. 450 días cubre un anual atrasado; en el
    # panel FactSet local la edad observada no supera ~184 días, así que
    # el default no altera las selecciones históricas.
    max_report_age_days: int = 450
    # None: las filas Yahoo sin ``filed`` se excluyen. Un entero activa
    # available_date = period_end + yahoo_lag_days, rezago conservador explícito.
    yahoo_lag_days: int | None = None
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
    # Defaults que reproducen la manga actual. El laboratorio FT podrá
    # cambiarlos después sin alterar esta corrida de referencia.
    # cash_explicito=False: la manga cash sigue prefiriendo BIL si existe.
    # fallback_defensivo="legacy": si falla el momentum absoluto, se usa BIL/CASH
    # como hasta ahora. "cash" manda el residual a CASH.
    cash_explicito: bool = False
    fallback_defensivo: str = "legacy"
    cash_etf_universe: tuple[str, ...] = ("BIL", "SHY")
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

    # Convención de ejecución y costos. El default nuevo es el comparable
    # con el laboratorio FT. ``mismo_cierre`` + ``one_way`` reproduce el
    # motor anterior.
    ejecucion: str = "siguiente_cierre"
    cost_convention: str = "two_way"

    def resolved_prices_csv(self) -> Path:
        return self.prices_csv or (self.root / "Data" / "prices.csv")

    def resolved_supplement_csv(self) -> Path:
        return self.supplement_csv or (self.root / "Data" / "adj_close_supplement.csv")

    def resolved_financials_dir(self) -> Path:
        return self.financials_dir or (self.root / "Stocks_financials")

    def strategy_params(self) -> dict:
        """Hiperparámetros de estrategia (los que un Optuna podría tunear)."""
        return {
            "publication_lag_days": self.publication_lag_days,
            "max_report_age_days": self.max_report_age_days,
            "beta_window": self.beta_window,
            "beta_min_obs": self.beta_min_obs,
            "defensive_beta_max": self.defensive_beta_max,
            "canary_beta_min": self.canary_beta_min,
            "canary_momentum": self.canary_momentum,
            "canary_rule": self.canary_rule,
            "warmup_months": self.warmup_months,
            "rebalance_months": self.rebalance_months,
            "offensive_top_n": self.offensive_top_n,
            "min_piotroski_criteria": self.min_piotroski_criteria,
            "estimation_window": self.estimation_window,
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
            "mar_daily": self.mar_daily,
            "include_cash_in_defensive": self.include_cash_in_defensive,
            "regime_freq": self.regime_freq,
            "rebalance_freq": self.rebalance_freq,
            "canary_signal": self.canary_signal,
            "transition_mode": self.transition_mode,
            "defensive_sleeve": self.defensive_sleeve,
            "sleeve_top_n": self.sleeve_top_n,
            "require_positive_abs_momentum": self.require_positive_abs_momentum,
            "bond_universe": self.bond_universe,
            "sector_universe": self.sector_universe,
            "cash_explicito": self.cash_explicito,
            "fallback_defensivo": self.fallback_defensivo,
            "cash_etf_universe": self.cash_etf_universe,
            "schedule_offset_days": self.schedule_offset_days,
            "start_date": self.start_date,
        }

    def execution_params(self) -> dict:
        """Parámetros de ejecución y fricción. No entran en ``params`` de la estrategia."""
        return {
            "cost_bps": self.cost_bps,
            "slippage_bps": self.slippage_bps,
            "tax_rate": self.tax_rate,
            "cost_convention": self.cost_convention,
            "ejecucion": self.ejecucion,
            "cash_rf_annual": self.cash_rf_annual,
            "initial_capital": self.initial_capital,
            "trading_days": self.trading_days,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "cash_ticker": self.cash_ticker,
            "cash_proxy": self.cash_proxy,
        }

    def path_params(self) -> dict:
        """Rutas de datos. La estrategia no las lee."""
        return {
            "root": str(self.root),
            "prices_csv": str(self.resolved_prices_csv()),
            "supplement_csv": str(self.resolved_supplement_csv()),
            "financials_dir": str(self.resolved_financials_dir()),
            "ft_data_dir": None if self.ft_data_dir is None else str(self.ft_data_dir),
        }
