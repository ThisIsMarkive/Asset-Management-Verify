"""고정비중 보유금액 장부와 가격·환율·월별 금리로 계산한 독립 대조값."""

import numpy as np
import pandas as pd
import pytest


BALANCED = {"kr_equity": 0.3, "kr_bond": 0.2, "us_equity": 0.3, "us_bond": 0.2, "gold": 0.0}
EQUAL = dict.fromkeys(BALANCED, 0.2)


def ledger_nav(returns: pd.DataFrame, target: dict[str, float], cost_bps: float) -> pd.Series:
    """초기 현금 1에서 시작해 각 자산의 보유금액과 무이자 현금을 기록한다."""
    weights = np.array([target[asset] for asset in returns.columns])
    holdings = np.zeros(len(weights))
    cash = 1.0
    pending = False
    nav = []
    months = returns.index.to_period("M")
    for i, daily in enumerate(returns.to_numpy()):
        # 시작일 결정은 두 번째 평가일부터, 월말 결정은 새 달 첫 평가일부터 체결 가능하다.
        if i == 1 or (i > 0 and months[i] != months[i - 1]):
            pending = True
        quoted = ~np.isnan(daily)
        holdings[quoted] *= 1 + daily[quoted]
        wealth = cash + holdings.sum()
        if pending and quoted.all():
            # 비용은 체결 직전 순자산으로 산출한 위험자산 매수·매도 금액에 부과한다.
            traded_amount = np.abs(wealth * weights - holdings).sum()
            wealth -= traded_amount * cost_bps / 10_000
            holdings = wealth * weights
            cash = wealth - holdings.sum()
            pending = False
        nav.append(wealth)
    return pd.Series(nav, index=returns.index, name="nav")


def reference_hedge_panel(prices: pd.DataFrame, monthly: pd.DataFrame, ratio: float) -> pd.DataFrame:
    """각 자산의 직전 유효 가격·환율을 보관하고 미평가 기간의 CIP를 누적한다."""
    dates = prices.index
    steps = np.zeros(len(dates))
    if ratio > 0:
        for i in range(1, len(dates)):
            day = dates[i]
            previous_month = day.replace(day=1) - pd.DateOffset(months=1)
            spread = monthly.at[previous_month, "krw"] - monthly.at[previous_month, "usd"]
            steps[i] = spread / 100 * (day - dates[i - 1]).days / 365

    result = pd.DataFrame(np.nan, index=dates, columns=prices.columns.drop("usdkrw"))
    fx_rates = prices["usdkrw"].to_numpy()
    for asset in result.columns:
        foreign = asset in ("us_equity", "us_bond", "gold")
        needs_fx = foreign and ratio < 1
        last_price = last_fx = np.nan
        carry = 0.0
        values = np.full(len(dates), np.nan)
        for i, (price, fx) in enumerate(zip(prices[asset], fx_rates)):
            carry += steps[i]
            if np.isnan(price) or (needs_fx and np.isnan(fx)):
                continue
            if not np.isnan(last_price):
                growth = price / last_price
                daily = growth - 1
                if foreign:
                    daily += carry
                    if needs_fx:
                        unhedged = growth * (fx / last_fx) - 1
                        daily = ratio * daily + (1 - ratio) * unhedged
                values[i] = daily
            last_price, last_fx = price, fx
            carry = 0.0
        result[asset] = values
    return result


@pytest.mark.parametrize("target", [
    pytest.param(BALANCED, id="60-40"),
    pytest.param(EQUAL, id="equal"),
    pytest.param({asset: 0.7 * weight for asset, weight in BALANCED.items()}, id="30pct-cash"),
])
def test_monthly_nav_matches_holdings_ledger(target):
    from amv.engine import fixed_weights, run_backtest

    days = pd.bdate_range("2022-01-03", "2023-12-29")
    rng = np.random.default_rng(193)
    returns = pd.DataFrame(rng.normal(0.0002, 0.012, (len(days), 5)), index=days, columns=BALANCED)
    returns.loc["2022-02-01":"2022-02-02", "gold"] = np.nan
    returns.loc["2022-10-17", "us_equity"] = np.nan
    returns.loc["2023-05-01", "kr_bond"] = np.nan

    expected = ledger_nav(returns, target, cost_bps=10)
    result = run_backtest(returns, fixed_weights(target), rebalance="M", cost_bps=10, start_date=days[0])
    assert result.events.at[pd.Timestamp("2022-01-31"), "execution_date"] == pd.Timestamp("2022-02-03")
    actual = result.daily["nav"]
    pd.testing.assert_series_equal(actual, expected, check_exact=False, rtol=0, atol=1e-12)
    print(f"NAV max abs diff = {(actual - expected).abs().max():.6e}")


@pytest.mark.parametrize("ratio", [0, 0.5, 1])
def test_cip_panel_matches_price_and_rate_loop(ratio):
    from amv.hedge import hedged_panel
    from amv.rates import align_rates

    days = pd.bdate_range("2024-01-25", "2024-03-06")
    rng = np.random.default_rng(274)
    columns = [*BALANCED, "usdkrw"]
    changes = rng.normal(0.0001, 0.009, (len(days), len(columns)))
    prices = pd.DataFrame((1 + changes).cumprod(axis=0), index=days, columns=columns)
    prices *= [100, 80, 125, 85, 42, 1250]
    prices.loc["2024-01-30":"2024-02-02", "gold"] = np.nan
    prices.loc["2024-01-31":"2024-02-01", "usdkrw"] = np.nan
    prices.loc["2024-02-06", "kr_equity"] = np.nan
    prices.loc["2024-02-29":"2024-03-01", "us_bond"] = np.nan
    monthly = pd.DataFrame({"krw": [2.0, 4.0, 3.5], "usd": [5.0, 3.0, 4.5]},
                           index=pd.date_range("2023-12-01", periods=3, freq="MS"))

    expected = reference_hedge_panel(prices, monthly, ratio)
    actual = hedged_panel(prices, align_rates(monthly, days), ratio, cost="cip")
    pd.testing.assert_frame_equal(actual.isna(), expected.isna())
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-12)
    print(f"h={ratio} panel max abs diff = {(actual - expected).abs().max().max():.6e}")
