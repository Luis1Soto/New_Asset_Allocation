"""FTEdgarProvider: point-in-time, restatements, Yahoo sin filed y conceptos faltantes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from qbaa.edgar import hechos_conocidos, quarterly_a_edgar_like
from qbaa.piotroski import latest_two_reports, score_ticker
from qbaa.proveedor import FTEdgarProvider, proveedor_por_defecto


def _hecho(concept, period_end, value, filed, fiscal_period="Q4", form="10-Q", period_start=None):
    return {
        "concept": concept,
        "period_end": pd.Timestamp(period_end),
        "period_start": pd.Timestamp(period_start) if period_start else pd.Timestamp(period_end) - pd.Timedelta(days=90),
        "fiscal_year": pd.Timestamp(period_end).year,
        "fiscal_period": fiscal_period,
        "form": form,
        "accn": f"{concept}-{period_end}-{filed}",
        "tag": concept,
        "cik": 1,
        "value": value,
        "unit": "USD",
        "filed": pd.Timestamp(filed),
        "retrieved": pd.Timestamp(filed),
    }


def _trimestre_completo(period_end, filed, ni, assets=100.0, ocf=None, ltd=20.0, shares=50.0, revenue=40.0, gross=16.0, ca=30.0, cl=15.0):
    ocf = ni + 1.0 if ocf is None else ocf
    rows = [
        _hecho("net_income", period_end, ni, filed),
        _hecho("total_assets", period_end, assets, filed),
        _hecho("ocf", period_end, ocf, filed),
        _hecho("long_term_debt", period_end, ltd, filed),
        _hecho("shares_diluted", period_end, shares, filed),
        _hecho("revenue", period_end, revenue, filed),
        _hecho("gross_profit", period_end, gross, filed),
        _hecho("current_assets", period_end, ca, filed),
        _hecho("current_liabilities", period_end, cl, filed),
    ]
    return rows


def _escribir(root: Path, ticker: str, rows: list[dict], quarterly: pd.DataFrame | None = None):
    folder = root / ticker
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(folder / "fundamentals_edgar.parquet")
    if quarterly is not None:
        quarterly.to_parquet(folder / "fundamentals_quarterly.parquet")
    return folder


def _historia_yoy():
    """Ocho trimestres para poder armar TTM actual y TTM de hace un año."""
    rows = []
    periods = pd.period_range("2019Q1", "2020Q4", freq="Q")
    for i, period in enumerate(periods):
        end = period.end_time.normalize()
        filed = end + pd.Timedelta(days=40)
        # Mejora gradual: NI y márgenes suben en 2020.
        ni = 2.0 + 0.2 * i
        rows.extend(
            _trimestre_completo(
                end,
                filed,
                ni=ni,
                assets=100.0 + i,
                ltd=25.0 - 0.3 * i,
                shares=50.0,
                revenue=30.0 + i,
                gross=10.0 + 0.4 * i,
                ca=20.0 + 0.2 * i,
                cl=12.0,
            )
        )
    return rows


def test_filed_posterior_no_entra_antes_de_publicarse(tmp_path: Path):
    rows = _historia_yoy()
    # Restatement tardío del último trimestre: NI pasa de ~3.4 a 99, filed en 2021-06-01.
    last_end = pd.Timestamp("2020-12-31")
    rows.append(_hecho("net_income", last_end, 99.0, "2021-06-01", fiscal_period="Q4"))
    _escribir(tmp_path, "AAA", rows)
    provider = FTEdgarProvider(tmp_path, tickers=["AAA"])
    panel = provider.panel()

    antes = panel.long[
        (panel.long["ratio"] == "Return on Assets")
        & (panel.long["period_end"] == last_end)
        & (panel.long["available_date"] <= pd.Timestamp("2021-03-01"))
    ]
    despues = panel.long[
        (panel.long["ratio"] == "Return on Assets")
        & (panel.long["period_end"] == last_end)
        & (panel.long["available_date"] <= pd.Timestamp("2021-06-01"))
    ]
    assert not antes.empty
    assert float(antes.sort_values("available_date").iloc[-1]["value"]) < 1.0
    assert float(despues.sort_values("available_date").iloc[-1]["value"]) > 0.5

    current, _, period_end, available = latest_two_reports(
        panel, "AAA", pd.Timestamp("2021-03-01"), max_report_age_days=450
    )
    assert period_end == last_end
    assert available <= pd.Timestamp("2021-03-01")
    assert float(current["Return on Assets"]) < 1.0

    current2, _, _, available2 = latest_two_reports(
        panel, "AAA", pd.Timestamp("2021-06-01"), max_report_age_days=450
    )
    assert available2 == pd.Timestamp("2021-06-01")
    assert float(current2["Return on Assets"]) > float(current["Return on Assets"])


def test_hechos_conocidos_elige_ultima_filed():
    frame = pd.DataFrame(
        [
            _hecho("net_income", "2020-03-31", 1.0, "2020-05-01"),
            _hecho("net_income", "2020-03-31", 1.5, "2020-08-01"),
            _hecho("net_income", "2020-03-31", 9.0, "2021-01-01"),
        ]
    )
    known = hechos_conocidos(frame, pd.Timestamp("2020-09-01"))
    assert len(known) == 1
    assert float(known.iloc[0]["value"]) == 1.5


def test_yahoo_sin_filed_se_excluye_salvo_rezago_explicito():
    quarterly = pd.DataFrame(
        [
            {
                "period_end": pd.Timestamp("2020-03-31"),
                "fiscal_year": 2020,
                "fiscal_period": "Q1",
                "metric": "net_income",
                "value": 3.0,
                "unit": "USD",
                "source": "Yahoo",
                "form": None,
                "filed": pd.NaT,
                "derived": False,
            },
            {
                "period_end": pd.Timestamp("2020-03-31"),
                "fiscal_year": 2020,
                "fiscal_period": "Q1",
                "metric": "revenue",
                "value": 10.0,
                "unit": "USD",
                "source": "EDGAR",
                "form": "10-Q",
                "filed": pd.Timestamp("2020-05-10"),
                "derived": False,
            },
        ]
    )
    cerrado = quarterly_a_edgar_like(quarterly, yahoo_lag_days=None)
    assert set(cerrado["concept"]) == {"revenue"}
    abierto = quarterly_a_edgar_like(quarterly, yahoo_lag_days=90)
    yahoo = abierto.loc[abierto["concept"] == "net_income"].iloc[0]
    assert pd.Timestamp(yahoo["filed"]) == pd.Timestamp("2020-03-31") + pd.Timedelta(days=90)


def test_conceptos_faltantes_no_imputan_y_el_score_sigue(tmp_path: Path):
    rows = _historia_yoy()
    # REIT sin current assets/liabilities ni gross profit.
    rows = [r for r in rows if r["concept"] not in {"current_assets", "current_liabilities", "gross_profit", "cost_of_revenue"}]
    _escribir(tmp_path, "REIT", rows)
    provider = FTEdgarProvider(tmp_path, tickers=["REIT"])
    result = score_ticker(provider.panel(), "REIT", pd.Timestamp("2021-03-15"), min_criteria=6)
    assert result is not None
    assert result.criteria["delta_current_ratio_positive"] is None
    assert result.criteria["delta_gross_margin_positive"] is None
    assert result.n_available >= 6
    assert result.criteria["roa_positive"] == 1.0


def test_ttm_suma_cuatro_trimestres(tmp_path: Path):
    rows = []
    periods = [
        ("2019-03-31", "2019-05-10", 1.0),
        ("2019-06-30", "2019-08-10", 2.0),
        ("2019-09-30", "2019-11-10", 3.0),
        ("2019-12-31", "2020-02-10", 4.0),
    ]
    for end, filed, ni in periods:
        rows.extend(_trimestre_completo(end, filed, ni=ni, assets=100.0, revenue=10.0, gross=4.0))
    _escribir(tmp_path, "TTT", rows)
    panel = FTEdgarProvider(tmp_path, tickers=["TTT"]).panel()
    roa = panel.long[
        (panel.long["ratio"] == "Return on Assets") & (panel.long["period_end"] == pd.Timestamp("2019-12-31"))
    ]
    # TTM NI = 1+2+3+4 = 10; assets = 100; ROA = 0.10. No usa solo el trimestre 4.
    assert float(roa.sort_values("available_date").iloc[-1]["value"]) == pytest.approx(0.10)


def test_proveedor_por_defecto_prefiere_edgar_si_hay_ft(tmp_path: Path, monkeypatch):
    _escribir(tmp_path, "AAA", _historia_yoy())
    monkeypatch.delenv("FT_DATA_DIR", raising=False)
    provider = proveedor_por_defecto(ft_data_dir=tmp_path, financials_dir=tmp_path / "no_factset")
    assert isinstance(provider, FTEdgarProvider)
    assert provider.panel().comparison == "yoy"


def test_lectura_edgar_es_solo_lectura(tmp_path: Path):
    _escribir(tmp_path, "AAA", _historia_yoy())
    before = {p: p.stat().st_mtime for p in tmp_path.rglob("*") if p.is_file()}
    FTEdgarProvider(tmp_path, tickers=["AAA"]).panel()
    after = {p: p.stat().st_mtime for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
