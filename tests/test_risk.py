import numpy as np
import pandas as pd
import pytest

from amv.engine import fixed_weights, run_backtest
from amv.metrics import estimate_periods_per_year
from amv.risk import (
    annualized_covariance, daily_contributions, group_prc, realized_risk,
    risk_decomposition, rolling_covariance,
)


def two_asset_cov(s1, s2, rho):
    cross = rho * s1 * s2
    return pd.DataFrame([[s1**2, cross], [cross, s2**2]], index=["a", "b"], columns=["a", "b"])


def test_two_asset_closed_form_and_euler_sums():
    s1, s2, rho, a, b = 0.2, 0.1, 0.25, 0.4, 0.6
    sigma = np.sqrt((a * s1)**2 + (b * s2)**2 + 2 * a * b * rho * s1 * s2)
    marginal = np.array([a * s1**2 + b * rho * s1 * s2, b * s2**2 + a * rho * s1 * s2]) / sigma
    rc = np.array([a, b]) * marginal
    # 비중과 행·열의 순서가 달라도 같은 자산의 이름으로 곱한다.
    cov = two_asset_cov(s1, s2, rho).loc[["b", "a"]]
    result = risk_decomposition(pd.Series({"b": b, "a": a}), cov)
    assert result.volatility == pytest.approx(sigma)
    np.testing.assert_allclose(result.mrc.loc[["a", "b"]], marginal)
    np.testing.assert_allclose(result.rc.loc[["a", "b"]], rc)
    np.testing.assert_allclose(result.prc.loc[["a", "b"]], rc / sigma)
    assert result.rc.sum() == pytest.approx(sigma)
    assert result.prc.sum() == pytest.approx(1)


def test_identical_uncorrelated_assets():
    weights = pd.Series({"a": 0.5, "b": 0.5})
    result = risk_decomposition(weights, two_asset_cov(0.2, 0.2, 0))
    np.testing.assert_allclose(result.prc, [0.5, 0.5])


def test_negative_contribution():
    weights = pd.Series({"a": 0.8, "b": 0.2})
    result = risk_decomposition(weights, two_asset_cov(0.2, 0.1, -0.8))
    assert result.prc["b"] < 0
    assert result.prc["a"] > 1
    assert result.prc.sum() == pytest.approx(1)


def test_cash_scales_portfolio_volatility():
    cov = two_asset_cov(0.2, 0.1, 0)
    invested = pd.Series({"a": 0.5, "b": 0.5})
    result = risk_decomposition(invested * 0.6, cov)
    assert result.volatility == pytest.approx(np.hypot(0.3 * 0.2, 0.3 * 0.1))
    np.testing.assert_allclose(result.prc, [0.8, 0.2])
    np.testing.assert_allclose(result.rc, 0.6 * risk_decomposition(invested, cov).rc)


def test_asset_groups_sum_signed_prc():
    prc = pd.Series({"us_bond": -0.05, "kr_equity": 0.4, "gold": 0.1,
                     "us_equity": 0.3, "kr_bond": 0.25})
    expected = pd.Series({"equity": 0.7, "bond": 0.2, "gold": 0.1})
    pd.testing.assert_series_equal(group_prc(prc), expected)


def test_realized_equals_ex_ante_with_same_sample_and_fixed_weights():
    days = pd.bdate_range("2020-01-03", periods=6)
    base = pd.Timestamp("2019-12-30")
    r = pd.DataFrame({"a": [.02, -.01, .04, -.03, .05, .01],
                      "b": [-.01, .02, np.nan, -.02, .01, .03]}, index=days)
    w = pd.Series({"a": 0.35, "b": 0.25})
    ppy = len(r) * 365.25 / (days[-1] - base).days
    covariance = annualized_covariance(r, previous_date=base)
    np.testing.assert_allclose(covariance, np.cov(r.dropna().T, ddof=1) * ppy)
    model = risk_decomposition(w, covariance)
    realized = realized_risk(r.mul(w), previous_date=base)
    assert realized.volatility == pytest.approx(model.volatility, abs=1e-10, rel=0)
    np.testing.assert_allclose(realized.rc, model.rc, atol=1e-10, rtol=0)
    np.testing.assert_allclose(realized.prc, model.prc, atol=1e-10, rtol=0)


def test_rolling_uses_only_preceding_valuation_rows():
    days = pd.bdate_range("2020-01-01", periods=10)
    r = pd.DataFrame({"a": np.arange(10)**2 / 1000, "b": np.arange(10) / 100}, index=days)
    r.iloc[5, 1] = np.nan
    # 기준일(행 7) 직전 네 행은 3~6번이다. 결측행 5를 더 오래된 행으로 보충하지 않는다.
    expected = np.cov(r.iloc[[3, 4, 6]].T) * estimate_periods_per_year(r.a.iloc[3:7], previous_date=days[2])
    cov = rolling_covariance(r, days[7], window=4)
    np.testing.assert_allclose(cov, expected)
    r.iloc[7:] = -0.9
    r.iloc[:3] = 0.8
    pd.testing.assert_frame_equal(rolling_covariance(r, days[7], window=4), cov)
    with pytest.raises(ValueError):
        rolling_covariance(r, days[3], window=4)


def test_realized_daily_alignment_across_split_and_deferred_execution():
    days = pd.bdate_range("2019-01-02", periods=7)
    r = pd.DataFrame({"a": [0, .2, -.1, .05, -.12, .03, .01],
                      "b": [0, -.1, .1, np.nan, .15, -.08, .02]}, index=days)
    result = run_backtest(r, fixed_weights({"a": .4, "b": .2}), rebalance=[days[2]],
                          split_date=days[2], cost_bps=10)
    daily = daily_contributions(r.loc[days[2]:], result)
    np.testing.assert_allclose(daily.iloc[0], [-.04, .02])
    assert pd.isna(daily.loc[days[3], "b"])
    completed = daily.dropna()
    np.testing.assert_allclose(completed.sum(axis=1), result.daily.loc[completed.index, "gross_return"])
    assert result.events.loc[days[2], "execution_date"] == days[4]
    np.testing.assert_allclose(daily.loc[days[5]], [.4 * .03, .2 * -.08])
