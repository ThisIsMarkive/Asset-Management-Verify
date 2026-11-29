import numpy as np
import pandas as pd
import pytest

from amv.engine import fixed_weights, run_backtest
from amv.metrics import (
    annualized_volatility, best_year, cagr, calmar_ratio, estimate_periods_per_year,
    max_drawdown, negative_year_fraction, recovery_period, sharpe_ratio, sortino_ratio,
    stationary_bootstrap_sharpe_difference, summarize, summarize_backtest, worst_year,
)


def returns_from_nav(nav):
    # 경로의 첫 값은 첫 수익률을 받기 직전 자산이다.
    return nav.pct_change().iloc[1:]


def test_constant_returns_use_elapsed_calendar_days():
    dates = pd.bdate_range("2024-01-08", periods=13)
    r = pd.Series(0.001, index=dates)
    # 월요일 시작, 이전 평가일 미지정 시 직전 평일인 금요일을 쓴다.
    days = (dates[-1] - pd.Timestamp("2024-01-05")).days
    assert cagr(r) == pytest.approx((1.001 ** len(r)) ** (365.25 / days) - 1)
    assert annualized_volatility(r) == 0
    assert np.isnan(sharpe_ratio(r))
    assert np.isnan(sortino_ratio(r))
    assert np.isnan(calmar_ratio(r))
    assert recovery_period(r).trough_days == 0
    assert np.isnan(annualized_volatility(r.iloc[:1]))


def test_drawdown_dates_and_both_recovery_clocks():
    dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-12", "2024-01-15"])
    r = returns_from_nav(pd.Series([1, 1.2, 0.9, 1, 1.25], index=dates))
    dd = max_drawdown(r, previous_date=dates[0])
    assert dd.value == pytest.approx(-0.25)
    assert (dd.peak, dd.trough, dd.recovery) == (dates[1], dates[2], dates[4])
    period = recovery_period(r, previous_date=dates[0])
    assert (period.trough_days, period.trough_rows) == (6, 2)
    assert (period.peak_days, period.peak_rows) == (7, 3)
    assert period.status == "회복"
    assert calmar_ratio(r, previous_date=dates[0]) == pytest.approx((1.25 ** (365.25 / 10) - 1) / 0.25)


def test_initial_nav_is_a_peak_and_unrecovered_until_exact_recovery():
    dates = pd.bdate_range("2024-02-01", periods=5)
    r = pd.Series([-0.5, 0.25, 0.6, 0.01], index=dates[1:])
    dd = max_drawdown(r.iloc[:2], previous_date=dates[0])
    assert (dd.value, dd.peak, dd.trough) == (-0.5, dates[0], dates[1])
    assert pd.isna(dd.recovery)
    period = recovery_period(r.iloc[:2], previous_date=dates[0])
    assert period.status == "미회복"
    assert all(np.isnan(x) for x in (period.trough_days, period.trough_rows, period.peak_days, period.peak_rows))
    # 이전 고점과 같아진 날이 회복일이다.
    assert max_drawdown(r, previous_date=dates[0]).recovery == dates[3]


def test_one_year_windows_use_last_date_on_or_before_365_days_ago():
    dates = pd.bdate_range("2021-01-04", "2022-12-30")
    base = pd.Timestamp("2020-12-31")
    nav = pd.Series(1.0, index=dates.insert(0, base))
    nav.loc["2021-01-08"] = 2
    nav.loc["2022-01-10"] = 0.5
    nav.loc["2022-06-01"] = 1.5
    r = returns_from_nav(nav)
    # 2022-01-10에서 365일 전은 일요일이다. 직전 금요일 NAV 2가 분모다.
    worst = worst_year(r, previous_date=base)
    assert worst.value == pytest.approx(0.5 / 2 - 1)
    assert (worst.start, worst.end) == (pd.Timestamp("2021-01-08"), pd.Timestamp("2022-01-10"))
    best = best_year(r, previous_date=base)
    assert best.value == pytest.approx(0.5)
    assert (best.start, best.end) == (pd.Timestamp("2021-06-01"), pd.Timestamp("2022-06-01"))
    # 2021-12-31에는 기초 NAV로 첫 365일 창이 완성된다. 음수인 종점은 단 하루다.
    assert negative_year_fraction(r, previous_date=base) == pytest.approx(1 / len(nav.loc["2021-12-31":]))
    short = r.loc[:"2021-12-30"]
    for window in (worst_year(short, previous_date=base), best_year(short, previous_date=base)):
        assert np.isnan(window.value) and pd.isna(window.start) and pd.isna(window.end)
    assert np.isnan(negative_year_fraction(short, previous_date=base))


def test_calendar_estimate_with_245_rows_and_explicit_override():
    dates = pd.bdate_range("2021-01-01", "2021-12-31").delete(range(3, 19))
    r = pd.Series(np.linspace(-0.01, 0.01, 245), index=dates)
    base = pd.Timestamp("2020-12-31")
    ppy = estimate_periods_per_year(r, previous_date=base)
    assert ppy == pytest.approx(245 * 365.25 / 365)
    assert ppy == pytest.approx(245, abs=0.2)
    assert annualized_volatility(r, previous_date=base) == pytest.approx(r.std() * np.sqrt(ppy))
    assert annualized_volatility(r, periods_per_year=250) == pytest.approx(r.std() * np.sqrt(250))


@pytest.mark.parametrize("daily_rf", [False, True])
def test_sharpe_and_sortino_with_risk_free_returns(daily_rf):
    dates = pd.bdate_range("2024-03-01", periods=4)
    r = pd.Series([0.03, -0.01, 0.04, 0.02], index=dates)
    # ppy=4, 연 실효금리 (1.01)^4−1이면 평가행당 금리는 1%다.
    rf = pd.Series([0.01, 0.02, 0.0, 0.01], index=dates) if daily_rf else 1.01 ** 4 - 1
    excess = np.array([0.02, -0.03, 0.04, 0.01] if daily_rf else [0.02, -0.02, 0.03, 0.01])
    mean = sum(excess) / 4
    sample_sd = np.sqrt(sum((excess - mean) ** 2) / 3)
    downside = np.sqrt(excess[1] ** 2 / 4)
    assert sharpe_ratio(r, rf=rf, periods_per_year=4) == pytest.approx(mean * 4 / (sample_sd * 2))
    assert sortino_ratio(r, rf=rf, periods_per_year=4) == pytest.approx(mean * 4 / (downside * 2))
    with pytest.raises(ValueError):
        sharpe_ratio(r, rf=pd.Series(0.0, index=dates[:-1]))


@pytest.fixture
def costed_result():
    dates = pd.to_datetime(["2018-10-01", "2018-11-01", "2018-12-28", "2019-01-02",
                            "2019-02-01", "2019-03-05"])
    panel = pd.DataFrame({"a": [0, 0, 0.1, -0.02, 0.04, 0.01]}, index=dates)
    return run_backtest(panel, fixed_weights({"a": 0.6}), rebalance=[dates[2]],
                        cost_bps=10, start_date=dates[0], split_date="2019-01-01")


def test_annual_cost_in_both_units_and_turnover(costed_result):
    daily = costed_result.daily
    base = pd.Timestamp("2018-09-28")
    out = summarize(daily, previous_date=base, periods_per_year=100)
    years = (daily.index[-1] - base).days / 365.25
    gross = (1 + daily["gross_return"]).prod() ** (1 / years) - 1
    net = daily["nav"].iloc[-1] ** (1 / years) - 1
    assert gross > net
    assert out["gross_cagr"] == pytest.approx(gross)
    assert out["net_cagr"] == pytest.approx(net)
    assert out["annual_cost_drag"] == pytest.approx(gross - net)
    assert out["annual_cost_sum"] == pytest.approx(daily["cost"].sum() / years)
    assert out["annual_turnover"] == pytest.approx(daily["turnover"].sum() / years)
    assert out["periods_per_year"] == 100
    for side in ("net", "gross"):
        r = daily[f"{side}_return"]
        assert out[f"{side}_volatility"] == pytest.approx(r.std() * 10)
        assert out[f"{side}_sharpe"] == pytest.approx(r.mean() * 10 / r.std())
        assert out[f"{side}_mdd"] == pytest.approx(max_drawdown(r, previous_date=base).value)


def test_evaluation_cagr_matches_restarted_engine_nav(costed_result):
    evaluation = costed_result.sample("out_of_sample")
    assert evaluation["cost"].iloc[0] > 0
    out = summarize_backtest(costed_result, "out_of_sample")
    years = (evaluation.index[-1] - pd.Timestamp("2018-12-28")).days / 365.25
    assert out["previous_date"] == pd.Timestamp("2018-12-28")
    assert out["net_cagr"] == pytest.approx(evaluation["nav"].iloc[-1] ** (1 / years) - 1)
    assert out["periods_per_year"] == pytest.approx(len(evaluation) / years)


@pytest.fixture
def paired_returns():
    rng = np.random.default_rng(182)
    dates = pd.bdate_range("2020-01-02", periods=400)
    benchmark = pd.Series(rng.normal(0.0002, 0.012, len(dates)), index=dates)
    strategy = 0.8 * benchmark + rng.normal(0.0003, 0.003, len(dates))
    return strategy, benchmark


def test_stationary_bootstrap_identical_returns_have_zero_interval(paired_returns):
    strategy, _ = paired_returns
    assert stationary_bootstrap_sharpe_difference(strategy, strategy) == (0.0, 0.0, 0.0)


def test_stationary_bootstrap_seed_and_calendar_sharpe(paired_returns):
    strategy, benchmark = paired_returns
    base = pd.Timestamp("2019-12-30")
    options = dict(seed=819, previous_date=base, repetitions=250)
    first = stationary_bootstrap_sharpe_difference(strategy, benchmark, **options)
    assert first == stationary_bootstrap_sharpe_difference(strategy, benchmark, **options)
    assert first.estimate == pytest.approx(sharpe_ratio(strategy, previous_date=base)
                                           - sharpe_ratio(benchmark, previous_date=base))
    assert first.lower < first.upper


def test_stationary_bootstrap_unit_blocks_match_paired_iid(paired_returns):
    strategy, benchmark = paired_returns
    options = dict(mean_block_length=1, periods_per_year=245)
    result = stationary_bootstrap_sharpe_difference(strategy, benchmark, **options)
    # 길이 1이면 모든 행이 새 블록이다. 독립 구현의 i.i.d. 백분위와 비교한다.
    indices = np.random.default_rng(261).integers(len(strategy), size=(4000, len(strategy)))
    left, right = strategy.to_numpy()[indices], benchmark.to_numpy()[indices]
    iid = np.sqrt(245) * (left.mean(axis=1) / left.std(axis=1, ddof=1)
                          - right.mean(axis=1) / right.std(axis=1, ddof=1))
    np.testing.assert_allclose(result[1:], np.quantile(iid, [0.025, 0.975]), atol=0.045, rtol=0)
    # 한 번 재표집한 구간의 양끝은 그 표본의 샤프 차이다. 시드별 평균을 점추정과 대조한다.
    draws = [stationary_bootstrap_sharpe_difference(strategy, benchmark, repetitions=1, seed=i,
                                                    **options).lower for i in range(200)]
    assert np.mean(draws) == pytest.approx(result.estimate, abs=0.05)


def test_stationary_bootstrap_circular_blocks_share_indices(paired_returns):
    strategy, benchmark = (s.iloc[:12] for s in paired_returns)
    # 스칼라 재귀로 재시작과 순환을 대조한다. 위치별 난수 순서는 벡터 구현과 같다.
    rng = np.random.default_rng(56)
    differences = []
    for _ in range(60):
        starts = rng.integers(len(strategy), size=len(strategy))
        restart = rng.random(len(strategy)) < 1 / 4
        indices = [starts[0]]
        for t in range(1, len(strategy)):
            indices.append(starts[t] if restart[t] else (indices[-1] + 1) % len(strategy))
        a, b = strategy.to_numpy()[indices], benchmark.to_numpy()[indices]
        differences.append(np.sqrt(245) * (a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)))
    result = stationary_bootstrap_sharpe_difference(strategy, benchmark, periods_per_year=245,
                                                    mean_block_length=4, repetitions=60, seed=56)
    np.testing.assert_allclose(result[1:], np.quantile(differences, [0.025, 0.975]))


def test_stationary_bootstrap_rejects_misaligned_pairs(paired_returns):
    strategy, benchmark = paired_returns
    with pytest.raises(ValueError, match="평가일"):
        stationary_bootstrap_sharpe_difference(strategy, benchmark.shift(freq="D"))
