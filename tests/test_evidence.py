from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amv import metrics
from amv.evidence import (
    EQUITY_SHARES, drawdown_episodes, episode_table, equity_share_table, example_value_krw,
    fixed_weight_net_returns, fixed_weight_paths_and_delays,
)
from amv.strategies import FixedWeights


ASSETS = ["kr_equity", "kr_bond", "us_equity", "us_bond", "gold"]


@pytest.mark.parametrize("equity", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
def test_fixed_weight_allocations(equity):
    history = pd.DataFrame(0.0, columns=ASSETS, index=pd.to_datetime(["2020-01-31"]))
    bond = 1 - equity
    for domestic, expected in [
        (0.5, [equity / 2, bond / 2, equity / 2, bond / 2, 0]),
        (1.0, [equity, bond, 0, 0, 0]),
    ]:
        strategy = FixedWeights(equity_share=equity, domestic_share=domestic)
        np.testing.assert_allclose(strategy(history, history.index[0]).loc[ASSETS], expected)


@pytest.mark.parametrize("domestic", [0.5, 1.0])
def test_net_returns_use_named_assets_and_entry_cost(domestic):
    dates = pd.to_datetime(["2011-10-20", "2011-10-21", "2011-10-24", "2011-10-25"])
    panel = pd.DataFrame(0.0, index=dates, columns=ASSETS)
    panel.loc[dates[-1], ["kr_equity", "us_equity"]] = [0.10, -0.04]
    net = fixed_weight_net_returns(panel, domestic_share=domestic)
    assert tuple(net.columns) == EQUITY_SHARES == (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    assert net.index.equals(dates[1:])
    for equity, returns in net.items():
        # 첫 결정 후 다음 종가에서 10bp를 내고, 그 다음 날부터 주식 보유분의 수익을 받는다.
        expected = equity * (domestic * 0.10 + (1 - domestic) * -0.04)
        np.testing.assert_allclose(returns, [0.0, -0.001, expected])


def test_evidence_matches_metrics_on_the_same_net_returns():
    dates = pd.bdate_range("2019-01-02", "2020-08-31")
    base = pd.Timestamp("2018-12-28")
    nav = pd.Series(1.0, index=dates.insert(0, base))
    nav.loc["2019-02-01":"2019-02-28"] = 1.25
    nav.loc["2020-02-03":"2020-02-28"] = 0.75
    nav.loc["2020-06-01":] = 1.30
    returns = nav.pct_change().iloc[1:]
    row = equity_share_table(returns.to_frame(0.4), previous_date=base).loc[0.4]

    dd = metrics.max_drawdown(returns, previous_date=base)
    rec = metrics.recovery_period(returns, previous_date=base)
    worst = metrics.worst_year(returns, previous_date=base)
    assert row.net_mdd == pytest.approx(dd.value)
    assert (row.mdd_peak, row.mdd_trough, row.recovery_date) == (dd.peak, dd.trough, dd.recovery)
    assert row.peak_to_recovery_days == rec.peak_days
    assert row.peak_to_recovery_months == pytest.approx(rec.peak_days / (365.25 / 12))
    assert row.trough_to_recovery_days == rec.trough_days
    assert row.recovery_status == rec.status == "회복"
    assert pd.isna(row.peak_elapsed_days) and pd.isna(row.trough_elapsed_days)
    assert row.worst_year_return == pytest.approx(worst.value)
    assert (row.worst_year_start, row.worst_year_end) == (worst.start, worst.end)
    assert row.negative_year_fraction == pytest.approx(metrics.negative_year_fraction(returns, previous_date=base))
    assert row.net_cagr == pytest.approx(metrics.cagr(returns, previous_date=base))
    assert row.net_volatility == pytest.approx(metrics.annualized_volatility(returns, previous_date=base))
    # 두 경로 모두 기준 NAV 1.25에서 0.75로 떨어졌으므로 1억 원의 평가액은 6천만 원이다.
    assert row.mdd_value_krw == row.worst_year_value_krw == 60_000_000


def test_example_value_uses_raw_rate_and_rounds_to_nearest_won():
    assert example_value_krw(-0.234567894) == 76_543_211
    assert example_value_krw(-0.123456785) == 87_654_322
    assert example_value_krw(0.031) == 103_100_000


def test_episode_drawdown_uses_only_closes_inside_episode():
    dates = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-21", "2020-03-19",
                            "2020-04-29", "2020-05-04"])
    nav = pd.Series([200, 100, 120, 90, 105, 50], index=dates)
    returns = nav.pct_change().iloc[1:].to_frame(0.6)
    episodes = {"covid": ("코로나 충격", "2020-02-01", "2020-04-30")}
    row = episode_table(returns, episodes=episodes).loc[0.6]
    # 내부 고점 120 → 저점 90, 전체 수익률에는 첫날 200 → 100의 손실도 들어간다.
    assert row.covid_mdd == pytest.approx(-0.25)
    assert row.covid_return == pytest.approx(105 / 200 - 1)


def test_unrecovered_drawdown_keeps_elapsed_days_out_of_recovery_period(monkeypatch):
    dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-19", "2024-01-22"])
    net = pd.DataFrame({0.3: [0.10, -0.05, -0.20, 0.01]}, index=dates)
    summary = equity_share_table(net, previous_date="2024-01-04")
    row = summary.loc[0.3]
    # 고점 금요일부터 표본 끝 월요일까지 17일, 저점 금요일부터는 3일이다.
    assert row.recovery_status == "진행 중(저점 2024-01-19, 표본 끝 2024-01-22)"
    assert (row.peak_elapsed_days, row.trough_elapsed_days) == (17, 3)
    assert all(pd.isna(x) for x in (row.recovery_date, row.peak_to_recovery_days,
                                     row.peak_to_recovery_months, row.trough_to_recovery_days))
    assert pd.isna(row.worst_year_return) and pd.isna(row.worst_year_value_krw)
    assert pd.isna(row.recovered_depth)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_evidence import evidence_markdown

    rendered = evidence_markdown(summary)
    assert row.recovery_status in rendered and "없음" in rendered
    assert "경과" not in rendered


def test_drawdown_episodes_and_deepest_completed_use_calendar_days():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08", "2024-01-12",
                            "2024-01-15", "2024-01-22", "2024-01-23", "2024-01-26", "2024-01-29"])
    nav = pd.Series([1, 1, 0.875, 0.875, 1, 0.75, 1.125, 1.125, 0.5625, 0.703125], index=dates)
    episodes = drawdown_episodes(nav)
    # 같은 고점 중 마지막 날, 같은 저점 중 첫날. 이전 고점과 같아진 날도 회복일이다.
    np.testing.assert_allclose(episodes.depth, [-0.125, -0.25, -0.50])
    assert episodes.peak.tolist() == list(dates[[1, 4, 7]])
    assert episodes.trough.tolist() == list(dates[[2, 5, 8]])
    assert episodes.recovery_date.iloc[:2].tolist() == list(dates[[4, 6]])
    assert episodes.peak_to_recovery_days.iloc[:2].tolist() == [9, 10]
    assert episodes.trough_to_recovery_days.iloc[:2].tolist() == [7, 7]
    assert episodes.loc[2, ["recovery_date", "peak_to_recovery_days",
                            "peak_to_recovery_months", "trough_to_recovery_days"]].isna().all()

    row = equity_share_table(nav.pct_change().iloc[1:].to_frame(0.4), previous_date=dates[0]).loc[0.4]
    assert row.net_mdd == pytest.approx(-0.50)
    assert row.recovery_status == "진행 중(저점 2024-01-26, 표본 끝 2024-01-29)"
    assert (row.recovered_depth, row.recovered_peak, row.recovered_trough,
            row.recovered_recovery_date) == (-0.25, dates[4], dates[5], dates[6])
    assert (row.recovered_peak_to_recovery_days, row.recovered_trough_to_recovery_days) == (10, 7)
    assert row.recovered_peak_to_recovery_months == pytest.approx(10 / (365.25 / 12))


def test_no_drawdown_has_no_completed_episode():
    nav = pd.Series([1.0, 1.0, 1.125], index=pd.bdate_range("2024-01-02", periods=3))
    assert drawdown_episodes(nav).empty
    row = equity_share_table(nav.pct_change().iloc[1:].to_frame(0.4), previous_date=nav.index[0]).loc[0.4]
    assert row.recovery_status == "낙폭 없음"
    assert pd.isna(row.recovered_depth)


def test_domestic_multiple_deferred_days_count_as_one_order_per_share():
    dates = pd.bdate_range("2011-10-21", periods=5)
    panel = pd.DataFrame(0.0, index=dates, columns=ASSETS)
    panel.loc[dates[1:3], "gold"] = np.nan
    _, delays = fixed_weight_paths_and_delays(panel, domestic_share=1.0)
    assert list(delays.index) == [(share, dates[0]) for share in EQUITY_SHARES]
    assert delays.deferred_dates.tolist() == [tuple(dates[1:3])] * len(EQUITY_SHARES)
    assert delays.execution_date.eq(dates[3]).all()
