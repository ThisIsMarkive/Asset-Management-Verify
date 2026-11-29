import numpy as np
import pandas as pd
import pytest

from amv.data import STUDY_START
from amv.engine import fixed_weights, run_backtest


def panel(**assets):
    days = pd.bdate_range("2024-01-02", periods=len(next(iter(assets.values()))))
    return pd.DataFrame(assets, index=days, dtype=float)


def test_single_asset_and_first_purchase():
    r = panel(a=[0.5, 0.4, -0.2, 0.1])
    result = run_backtest(r, fixed_weights({"a": 1}), rebalance=[], cost_bps=0)
    np.testing.assert_allclose(result.daily["net_return"], [0, 0, -0.2, 0.1])
    np.testing.assert_allclose(result.daily["nav"], [1, 1, 0.8, 0.88])
    np.testing.assert_allclose(result.daily["turnover"], [0, 1, 0, 0])
    assert result.events.index.tolist() == [r.index[0]]
    assert result.events["execution_date"].tolist() == [r.index[1]]


@pytest.mark.parametrize(("rate", "first_cost", "second_cost"), [
    (100, 0.01, (1 / 9) * 0.01),
    ({"b": 200, "a": 50}, 0.0125, (1 / 18) * 0.025),
])
def test_drift_turnover_and_cost_by_hand(rate, first_cost, second_cost):
    r = panel(a=[0, 0.8, 0.25, 0, 0], b=[0, 0.4, 0, 0, 0.2])
    days = r.index
    result = run_backtest(r, fixed_weights({"b": 0.5, "a": 0.5}),
                          rebalance=[days[2]], cost_bps=rate)
    # 첫 매수 후 a=0.625, b=0.5이므로 비중은 5/9, 4/9. 양쪽에서 각각 1/18 거래한다.
    for day in days[2:4]:
        np.testing.assert_allclose(result.weights_pre.loc[day], [5 / 9, 4 / 9, 0])
    np.testing.assert_allclose(result.weights_post.loc[days[3]], [0.5, 0.5, 0])
    np.testing.assert_allclose(result.daily["gross_return"], [0, 0, 0.125, 0, 0.1])
    np.testing.assert_allclose(result.daily["turnover"], [0, 1, 0, 1 / 9, 0])
    np.testing.assert_allclose(result.daily["cost"], [0, first_cost, 0, second_cost, 0])
    np.testing.assert_allclose(result.daily["net_return"], [0, -first_cost, 0.125, -second_cost, 0.1])
    expected_nav = (1 - first_cost) * 1.125 * (1 - second_cost) * 1.1
    assert result.daily["nav"].iloc[-1] == pytest.approx(expected_nav)
    order = result.events.loc[days[2]]
    assert order["execution_date"] == days[3]
    assert order["turnover"] == pytest.approx(1 / 9)
    assert order["cost"] == pytest.approx(second_cost)
    np.testing.assert_allclose(order["drift_weights"], [5 / 9, 4 / 9, 0])
    np.testing.assert_allclose(order["target_weights"], [0.5, 0.5, 0])


def test_switch_uses_old_asset_on_execution_day():
    r = panel(a=[0, 0, 0.1, 0.5, 0.3], b=[0, 0, -0.4, -0.5, -0.6])

    def switch(history, day):
        return pd.Series([1, 0] if day == r.index[0] else [0, 1], index=history.columns)

    result = run_backtest(r, switch, rebalance=[r.index[2]], cost_bps=10)
    # A가 50% 오른 뒤 전량 매도하고 B를 매수한다. 비용은 체결 직전 자산의 0.2%다.
    day = r.index[3]
    assert result.daily.at[day, "cost"] == 0.002
    np.testing.assert_allclose(result.daily["net_return"], [0, -0.001, 0.1, 0.497, -0.6])
    expected_nav = (0.999 * 1.1) * 1.5 * (1 - 0.002)
    assert result.daily.at[day, "nav"] == pytest.approx(expected_nav, rel=0, abs=1e-15)


def test_history_excludes_pre_start_and_future_shock():
    r = panel(a=[999, 0, 0.1, -0.1, 0.1, 0.1])
    r.index = pd.bdate_range(end=STUDY_START + pd.Timedelta(days=6), periods=len(r))
    days = r.index
    assert days[1] == STUDY_START
    decisions = days[[1, 3, 5]]
    observed = []

    def momentum(history, day):
        observed.append((day, history.copy()))
        return pd.Series({"a": float(history["a"].mean() >= 0)})

    base = run_backtest(r, momentum, rebalance=decisions, cost_bps=10)
    shocked = r.copy()
    shocked.iloc[-1] = 1e6
    changed = run_backtest(shocked, momentum, rebalance=decisions, cost_bps=10)
    assert [day for day, _ in observed] == list(decisions) * 2
    for (day, history), source in zip(observed, [r] * 3 + [shocked] * 3):
        pd.testing.assert_frame_equal(history, source.loc[STUDY_START:day])
    pd.testing.assert_frame_equal(base.daily.iloc[:-1], changed.daily.iloc[:-1])
    for day in decisions[:-1]:
        pd.testing.assert_series_equal(base.events.at[day, "target_weights"],
                                       changed.events.at[day, "target_weights"])


def test_missing_quote_defers_twice_and_preserves_wealth():
    r = panel(a=[0, 0, 0, np.nan, np.nan, 0.4, 0], b=[0, 0, 0, 0.2, 0, 0, 0])
    days = r.index
    result = run_backtest(r, fixed_weights({"a": 0.5, "b": 0.5}), rebalance=[days[2]], cost_bps=0)
    order = result.events.loc[days[2]]
    assert order["scheduled_date"] == days[3]
    assert order["deferred_dates"] == tuple(days[3:5])
    assert order["delay_count"] == 2
    assert order["execution_date"] == days[5]
    np.testing.assert_allclose(result.weights_post.loc[days[3]], [5 / 11, 6 / 11, 0])
    np.testing.assert_allclose(result.weights_pre.loc[days[5]], [7 / 13, 6 / 13, 0])
    np.testing.assert_allclose(result.daily["nav"], [1, 1, 1, 1.1, 1.1, 1.3, 1.3])
    np.testing.assert_allclose(result.daily["turnover"], [0, 1, 0, 0, 0, 1 / 13, 0])


def test_absent_quote_even_for_unheld_asset_and_overlapping_orders():
    r = panel(a=[0, 0.1, 0.2, 0.3], b=[0, np.nan, 0, np.nan])
    days = r.index

    def switch(history, day):
        return pd.Series({"a": float(day == days[0]), "b": float(day != days[0])})

    result = run_backtest(r, switch, rebalance=days, cost_bps=10)
    # 두 주문 모두 최초 유효 종가에 결정 순서대로 체결. 마지막 두 주문은 표본 내 미체결.
    assert result.events["execution_date"].iloc[:2].tolist() == [days[2], days[2]]
    assert result.events["execution_date"].iloc[2:].isna().all()
    assert pd.isna(result.events.at[days[-1], "scheduled_date"])
    assert result.events.at[days[2], "deferred_dates"] == (days[3],)
    np.testing.assert_allclose(result.events["turnover"].iloc[:2], [1, 2])
    np.testing.assert_allclose(result.events.at[days[1], "drift_weights"], [1, 0, 0])
    np.testing.assert_allclose(result.daily["net_return"], [0, 0, -0.003, 0])
    np.testing.assert_allclose(result.weights_pre.loc[days[2]], [0, 0, 1])
    np.testing.assert_allclose(result.weights_post.loc[days[2]], [0, 1, 0])


def test_buy_and_hold_nav_matches_fixed_share_counts():
    r = panel(a=[0, 0, 0.2, -0.5, 1], b=[0, 0, -0.1, 1, -0.5])
    result = run_backtest(r, fixed_weights({"a": 0.6, "b": 0.4}), rebalance=[], cost_bps=0)
    # 체결 시점 두 보유액 0.6, 0.4에 이후 각 자산의 누적 가격비를 곱해 더한다.
    np.testing.assert_allclose(result.daily["nav"], [1, 1, 0.72 + 0.36, 0.36 + 0.72, 0.72 + 0.36])


def test_cash_earns_supplied_daily_return_even_before_first_purchase():
    r = panel(a=[0.5, 0.5, 0.1, 0])
    cash = pd.Series([0.01, 0.02, 0.05, 0.02], index=r.index)
    result = run_backtest(r, fixed_weights({"a": 0.6}), rebalance=[], cash_returns=cash, cost_bps=0)
    np.testing.assert_allclose(result.daily["gross_return"], [0.01, 0.02, 0.08, (0.42 / 1.08) * 0.02])
    np.testing.assert_allclose(result.weights_pre.iloc[2], [0.66 / 1.08, 0.42 / 1.08])
    assert result.daily["nav"].iloc[0] == pytest.approx(1.01)
    with pytest.raises(ValueError, match="cash_returns"):
        run_backtest(r, fixed_weights({"a": 0.6}), cash_returns=cash.iloc[1:])


@pytest.mark.parametrize("weights", [
    {"a": -0.1, "b": 0.6}, {"a": 0.5, "b": 0.51}, {"a": 0.6},
    {"a": np.nan, "b": 0.5}, {"a": pd.NA, "b": 0.5}, {"a": np.inf, "b": 0.5},
    {"a": 0.2 + 0.1j, "b": 0.5}, {"a": 0.2, "b": 0.1, "c": 0.1},
])
def test_invalid_target_weights(weights):
    with pytest.raises(ValueError):
        run_backtest(panel(a=[0, 0], b=[0, 0]), fixed_weights(weights))


def test_optimizer_roundoff_is_corrected_once_per_decision():
    r = panel(a=[0] * 4, b=[0] * 4, c=[0] * 4)
    days = r.index
    proposals = {
        days[0]: [-1e-12, 0.75, 0.25 + 2e-10],  # 음수와 초과 합을 함께 조정한다.
        days[1]: [0, 0.75, 0.25 - 2e-10],  # 합이 1 미만이면 잔액은 현금이다.
        days[3]: [-1e-9, 0.5, 0],  # 마지막 미체결 결정의 조정도 센다.
    }

    def strategy(history, day):
        return pd.Series(proposals[day], index=history.columns)

    result = run_backtest(r, strategy, rebalance=list(proposals), cost_bps=0)
    assert result.settings["weight_tol"] == 1e-9
    assert result.settings["adjusted_weight_decisions"] == 2
    expected = [0, 0.75 / (1 + 2e-10), (0.25 + 2e-10) / (1 + 2e-10), 0]
    np.testing.assert_allclose(result.weights_post.loc[days[1]], expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(result.weights_post.loc[days[2]].iloc[:3], proposals[days[1]])
    assert result.weights_post.at[days[2], "cash"] == pytest.approx(2e-10, rel=0, abs=1e-16)
    np.testing.assert_array_equal(result.events.at[days[3], "target_weights"], [0, 0.5, 0, 0.5])


def test_weight_tol_includes_its_endpoints_and_rejects_values_just_beyond():
    r = panel(a=[0, 0], b=[0, 0])
    tol = 1e-6
    weights = {"a": -tol, "b": 1 + tol}
    result = run_backtest(r, fixed_weights(weights), rebalance=[], weight_tol=tol)
    np.testing.assert_array_equal(result.weights_post.iloc[-1], [0, 1, 0])
    assert result.settings["adjusted_weight_decisions"] == 1
    for invalid in [dict(weights, a=np.nextafter(-tol, -np.inf)),
                    dict(weights, b=np.nextafter(1 + tol, np.inf))]:
        with pytest.raises(ValueError, match="목표비중"):
            run_backtest(r, fixed_weights(invalid), weight_tol=tol)
    with pytest.raises(ValueError, match="목표비중"):
        run_backtest(r, fixed_weights({"a": -1e-12, "b": 1}), weight_tol=0)


@pytest.mark.parametrize("tol", [-1e-9, np.nan, np.inf])
def test_invalid_weight_tol(tol):
    with pytest.raises(ValueError, match="weight_tol"):
        run_backtest(panel(a=[0, 0]), fixed_weights({"a": 1}), weight_tol=tol)


def test_weight_tol_does_not_allow_negative_cost_bps():
    with pytest.raises(ValueError, match="cost_bps"):
        run_backtest(panel(a=[0, 0]), fixed_weights({"a": 1}), cost_bps=-1e-12)


@pytest.mark.parametrize(("freq", "positions"), [
    ("M", [0, 1, 2, 3, 4, 6, 7]), ("Q", [0, 3, 4, 6, 7]), ("A", [0, 6, 7]),
])
def test_period_decisions_on_observed_calendar(freq, positions):
    days = pd.to_datetime(["2023-01-03", "2023-01-27", "2023-02-24", "2023-03-30",
                           "2023-06-29", "2023-12-27", "2023-12-28", "2024-01-04"])
    r = pd.DataFrame({"a": 0.0}, index=days)
    result = run_backtest(r, fixed_weights({"a": 1}), rebalance=freq)
    assert result.events.index.tolist() == days[positions].tolist()
    assert pd.isna(result.events["execution_date"].iloc[-1])


@pytest.mark.parametrize("fit", [False, True])
def test_split_restarts_before_first_out_of_sample_return_and_freezes_history(fit):
    r = panel(a=[0, 0, 0.1, 0.2, -0.25])
    days = r.index
    seen = []

    def spy(history, day):
        seen.append((day, history.index[-1]))
        return pd.Series({"a": 1.0})

    result = run_backtest(r, spy, rebalance=[days[2], days[4]], split_date=days[3],
                          fit_until_split=fit, cost_bps=100)
    assert seen == [(days[0], days[0]), (days[2], days[2]), (days[4], days[2] if fit else days[4])]
    assert result.daily["sample"].tolist() == ["in_sample"] * 3 + ["out_of_sample"] * 2
    np.testing.assert_allclose(result.sample("in_sample")["nav"], [1, 0.99, 0.99 * 1.1])
    np.testing.assert_allclose(result.sample("out_of_sample")["nav"], [1.2, 0.9])
    assert result.daily["nav"].iloc[-1] == pytest.approx(0.99 * 1.1 * 0.9)


def test_trade_cost_belongs_to_execution_sample():
    r = panel(a=[0, 0.5, 0.2])
    result = run_backtest(r, fixed_weights({"a": 1}), rebalance=[], split_date=r.index[1], cost_bps=10)
    np.testing.assert_allclose(result.sample("out_of_sample")["nav"], [0.999, 0.999 * 1.2])
