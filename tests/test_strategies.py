import numpy as np
import pandas as pd
import pytest
from cvxpy.error import SolverError
from pypfopt import EfficientCVaR, EfficientFrontier
from scipy.optimize import minimize

from amv.engine import run_backtest
from amv.strategies import (
    EqualWeight, FixedWeights, InverseVolatility, MaxSharpe, MinCVaR, MinVariance,
    VolTarget, inverse_vol_weights, max_sharpe_uncorrelated, min_cvar_lp, min_variance_two_assets,
    target_vol_from_training,
)


ASSETS = ["kr_equity", "kr_bond", "us_equity", "us_bond", "gold"]


def panel(values, columns=ASSETS):
    return pd.DataFrame(values, columns=columns, index=pd.bdate_range("2018-01-02", periods=len(values)))


def uncorrelated_panel(n=320):
    # 중심화한 뒤 QR 분해하여 유한 표본에서도 정확히 대각인 표본 공분산을 만든다.
    draws = np.random.default_rng(42).normal(size=(n, 5))
    q, _ = np.linalg.qr(draws - draws.mean(axis=0))
    sigmas = np.array([0.012, 0.004, 0.016, 0.007, 0.014])
    means = np.array([0.0006, 0.0002, 0.0008, 0.0003, 0.0004])
    return panel(q * np.sqrt(n - 1) * sigmas + means)


@pytest.fixture
def correlated_returns():
    rng = np.random.default_rng(2026)
    common = rng.normal(size=(321, 1)) * np.array([0.006, 0.002, 0.005, 0.003, -0.002])
    shocks = common + rng.normal(size=(321, 5)) * [0.012, 0.004, 0.016, 0.007, 0.014]
    return panel(shocks - shocks.mean(axis=0) + [0.0006, 0.0002, 0.0008, 0.0003, 0.0004])


def assert_fully_invested(weights, columns):
    assert weights.index.tolist() == list(columns)
    assert weights.between(0, 1).all()
    assert weights.sum() == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("loading", [0.12, 0.8])
def test_two_asset_min_variance_matches_clipped_closed_form(loading):
    r = uncorrelated_panel().iloc[:, :2].copy()
    r.iloc[:, 1] += loading * r.iloc[:, 0]
    cov = r.cov().to_numpy()
    w1 = min_variance_two_assets(cov)
    manual = (cov[1, 1] - cov[0, 1]) / (cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    assert w1 == pytest.approx(max(0, min(1, manual)))
    w = MinVariance()(r, r.index[-1])
    assert_fully_invested(w, r.columns)
    np.testing.assert_allclose(w, [w1, 1 - w1], rtol=0, atol=1e-6)


@pytest.mark.parametrize("rf", [0.0, 0.02])
def test_uncorrelated_max_sharpe_matches_closed_form(rf):
    r = uncorrelated_panel()
    mu = r.mean().to_numpy() * 252
    variance = r.var().to_numpy() * 252
    expected = max_sharpe_uncorrelated(mu, variance, risk_free_rate=rf)
    scores = (mu - rf) / variance
    np.testing.assert_allclose(expected, scores / scores.sum())
    strategy = MaxSharpe(risk_free_rate=rf)
    w = strategy(r, r.index[-1])
    assert_fully_invested(w, r.columns)
    assert not strategy.diagnostics.at[r.index[-1], "fallback"]
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-6)


def test_inverse_vol_matches_closed_form():
    r = uncorrelated_panel()
    expected = inverse_vol_weights(r.std().to_numpy())
    scores = 1 / r.std()
    np.testing.assert_allclose(expected, scores / scores.sum())
    w = InverseVolatility()(r, r.index[-1])
    assert_fully_invested(w, r.columns)
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("cls", [MinVariance, MaxSharpe])
def test_correlated_objective_matches_slsqp(correlated_returns, cls):
    r = correlated_returns
    scenarios = r.to_numpy()
    cov = np.cov(scenarios, rowvar=False) * 252
    mu = scenarios.mean(axis=0) * 252
    rf = 0.02

    def objective(w):
        variance = w @ cov @ w
        if cls is MinVariance:
            return variance
        return -(w @ mu - rf) / np.sqrt(variance)

    n = len(r.columns)
    reference = minimize(objective, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                         constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                         options={"ftol": 1e-14, "maxiter": 500})
    assert reference.success, reference.message
    strategy = cls() if cls is MinVariance else cls(risk_free_rate=rf)
    day = r.index[-1]
    weights = strategy(r, day)
    assert_fully_invested(weights, r.columns)
    assert not strategy.diagnostics.loc[day, ["warmup", "fallback"]].any()
    # 같은 목적값을 주는 비중이 여럿일 수 있어 비중 차이는 참고용으로만 남긴다.
    weight_diff = np.max(np.abs(weights.to_numpy() - reference.x))
    assert objective(weights.to_numpy()) == pytest.approx(reference.fun, rel=1e-8, abs=0), weight_diff


def test_correlated_cvar_matches_highs_lp(correlated_returns):
    r = correlated_returns
    beta = 0.95
    reference_weights, reference_cvar = min_cvar_lp(r, beta)
    strategy = MinCVaR(beta=beta)
    day = r.index[-1]
    weights = strategy(r, day)
    assert_fully_invested(weights, r.columns)
    assert not strategy.diagnostics.loc[day, ["warmup", "fallback"]].any()
    # 321일의 5%는 16.05일이다. 경계 시나리오도 해당 비율만큼 손실에 반영한다.
    losses = -(r.to_numpy() @ weights.to_numpy())
    alpha = np.quantile(losses, beta, method="inverted_cdf")
    cvar = alpha + np.maximum(losses - alpha, 0).mean() / (1 - beta)
    weight_diff = np.max(np.abs(weights.to_numpy() - reference_weights))
    assert cvar == pytest.approx(reference_cvar, rel=1e-8, abs=0), weight_diff


@pytest.mark.parametrize("cls", [MinVariance, MaxSharpe])
def test_ledoit_wolf_changes_weights(cls):
    r = uncorrelated_panel(80)
    sample = cls(min_obs=40)(r, r.index[-1])
    shrunk = cls(min_obs=40, cov_method="ledoit_wolf")(r, r.index[-1])
    assert_fully_invested(shrunk, r.columns)
    assert np.abs(shrunk - sample).max() > 1e-3


def test_min_cvar_prefers_smaller_tail_loss_even_with_lower_mean():
    values = np.tile([0.02, 0], (300, 1))
    values[::10] = [-0.09, -0.002]
    r = panel(values, ["risk", "safe"])
    assert r["risk"].mean() > r["safe"].mean()
    strategy = MinCVaR()
    w = strategy(r, r.index[-1])
    assert_fully_invested(w, r.columns)
    assert not strategy.diagnostics.at[r.index[-1], "fallback"]
    assert w["safe"] > 0.99


@pytest.mark.parametrize(("strategy", "expected"), [
    (FixedWeights(), [0.3, 0.2, 0.3, 0.2, 0]),
    (EqualWeight(), [0.2] * 5),
])
def test_baselines_apply_their_weights_from_first_observation(strategy, expected):
    r = panel([[0.01] * 5])
    day = r.index[0]
    np.testing.assert_allclose(strategy(r, day), expected)
    diag = strategy.diagnostics.loc[day]
    assert diag["n_obs"] == 1
    assert not diag["warmup"] and not diag["fallback"] and not diag["reason"]


@pytest.mark.parametrize("strategy", [InverseVolatility(), MinVariance(), MaxSharpe(), MinCVaR()])
def test_estimation_warmup_is_equal_and_recorded(strategy):
    r = uncorrelated_panel()
    for n in [1, 251]:
        day = r.index[n - 1]
        np.testing.assert_allclose(strategy(r.iloc[:n], day), np.full(5, 0.2))
        diag = strategy.diagnostics.loc[day]
        assert diag["n_obs"] == n
        assert diag["warmup"] and not diag["fallback"] and diag["reason"]
    strategy(r, r.index[251])
    assert not strategy.diagnostics.at[r.index[251], "warmup"]


@pytest.mark.parametrize("method", ["sample", "ledoit_wolf"])
def test_negative_means_trigger_matching_min_variance(method):
    r = uncorrelated_panel() - 0.01
    day = r.index[-1]
    strategy = MaxSharpe(cov_method=method)
    actual = strategy(r, day)
    np.testing.assert_allclose(actual, MinVariance(cov_method=method)(r, day), rtol=0, atol=1e-6)
    diag = strategy.diagnostics.loc[day]
    assert diag["fallback"] and not diag["warmup"] and "무위험" in diag["reason"]


def test_cvar_solver_error_falls_back_to_min_variance(monkeypatch):
    def fail(self):
        raise SolverError("forced failure")

    monkeypatch.setattr(EfficientCVaR, "min_cvar", fail)
    r = uncorrelated_panel()
    day = r.index[-1]
    strategy = MinCVaR()
    np.testing.assert_allclose(strategy(r, day), MinVariance()(r, day), rtol=0, atol=1e-6)
    diag = strategy.diagnostics.loc[day]
    assert diag["fallback"] and "forced failure" in diag["reason"]


def test_failed_min_variance_retry_leaves_diagnostic(monkeypatch):
    def fail(self):
        raise SolverError("both solvers failed")

    monkeypatch.setattr(EfficientFrontier, "min_volatility", fail)
    r = uncorrelated_panel()
    strategy = MinVariance()
    with pytest.raises(RuntimeError, match="최소분산"):
        strategy(r, r.index[-1])
    diag = strategy.diagnostics.loc[r.index[-1]]
    assert diag["fallback"] and "both solvers failed" in diag["reason"]


def test_lookback_precedes_dropna_and_never_includes_future():
    r = uncorrelated_panel(80)
    r.iloc[[60, 69], 1] = np.nan
    r.iloc[70:, 0] = 20
    day = r.index[69]
    strategy = InverseVolatility(lookback=20, min_obs=10)
    expected = 1 / r.iloc[50:70].dropna().std()
    np.testing.assert_allclose(strategy(r, day), expected / expected.sum())
    assert strategy.diagnostics.at[day, "n_obs"] == 18


@pytest.mark.parametrize(("multiple", "scale"), [(2, 0.5), (0.5, 1), (0, 1)])
def test_vol_target_caps_risk_and_engine_holds_residual_cash(multiple, scale):
    target = 0.12
    r = uncorrelated_panel()
    pattern = np.arange(63, dtype=float) - 31
    pattern *= multiple * target / (np.std(pattern, ddof=1) * np.sqrt(252))
    r.iloc[-65:-2, :] = pattern[:, None] * np.ones((1, 5))
    day = r.index[-3]
    strategy = VolTarget(target_vol=target)
    result = run_backtest(r, strategy, rebalance=[day])
    w = result.events.at[day, "target_weights"]
    np.testing.assert_allclose(w[ASSETS], scale * np.array([0.3, 0.2, 0.3, 0.2, 0]), atol=1e-12)
    assert w["cash"] == pytest.approx(1 - scale)
    assert strategy.diagnostics.at[day, "vol_n_obs"] == 63


def test_vol_target_short_window_preserves_missing_evaluation_rows():
    r = uncorrelated_panel()
    r.iloc[-2, 3] = np.nan
    r.iloc[-65:-63] = 10
    base = FixedWeights().base_weights
    target = 0.002
    expected_vol = (r.tail(63).dropna() @ base).std() * np.sqrt(252)
    strategy = VolTarget(target_vol=target)
    np.testing.assert_allclose(strategy(r, r.index[-1]), base * (target / expected_vol))
    assert strategy.diagnostics.at[r.index[-1], "vol_n_obs"] == 62


def test_vol_target_insufficient_observations_keep_custom_base():
    r = uncorrelated_panel()
    r.iloc[-2, 0] = np.nan
    base = FixedWeights(equity_share=0.8).base_weights
    strategy = VolTarget(0.02, vol_window=2, split_date=r.index[100], base_weights=base)
    for day in [r.index[0], r.index[-1]]:
        pd.testing.assert_series_equal(strategy(r, day), base)
        diag = strategy.diagnostics.loc[day]
        assert diag["vol_n_obs"] == 1 and diag["scale"] == 1
        assert diag["warmup"] and not diag["fallback"] and "단기" in diag["reason"]
    assert "학습 목표" in strategy.diagnostics.at[r.index[0], "reason"]


def test_vol_target_scales_before_common_min_obs():
    r = panel([[0.0] * 5, [0.02] * 5])
    base = FixedWeights().base_weights
    realized = (r @ base).std() * np.sqrt(252)
    strategy = VolTarget(realized / 2)
    day = r.index[-1]
    np.testing.assert_allclose(strategy(r, day), 0.5 * base)
    diag = strategy.diagnostics.loc[day]
    assert diag["vol_n_obs"] == 2 and diag["scale"] == pytest.approx(0.5)
    assert not diag["warmup"] and not diag["fallback"]


def test_training_target_excludes_split_day_and_every_later_row():
    r = uncorrelated_panel()
    r.iloc[4, 2] = np.nan
    split = r.index[280]
    base = FixedWeights().base_weights
    expected = (r.iloc[:280].dropna() @ base).std() * np.sqrt(252)
    assert target_vol_from_training(r, split, base) == pytest.approx(expected)
    r.loc[split:] = 5
    assert target_vol_from_training(r, split, base) == pytest.approx(expected)
    with pytest.raises(ValueError):
        target_vol_from_training(r, r.index[1], base)


def test_vol_target_training_decisions_are_causal_and_evaluation_target_is_fixed():
    r = uncorrelated_panel()
    split, day = r.index[300], r.index[260]
    changed = r.copy()
    changed.loc[r.index[261]:r.index[299]] *= 5
    base = FixedWeights().base_weights
    actual = []
    for history in [r, changed]:
        target = target_vol_from_training(history, split, base)
        strategy = VolTarget(target_vol=target, split_date=split)
        actual.append(strategy(history, day))
        assert strategy.diagnostics.at[day, "target_vol"] == pytest.approx(
            (r.loc[:day] @ base).std() * np.sqrt(252))
        strategy(history, split)
        strategy(history, history.index[-1])
        np.testing.assert_allclose(strategy.diagnostics.loc[split:, "target_vol"], target)
    pd.testing.assert_series_equal(*actual)


def test_fixed_weights_parameters_and_asset_labels():
    r = uncorrelated_panel()[ASSETS[::-1]]
    w = FixedWeights(equity_share=0.8, domestic_share=0.25)(r, r.index[-1])
    assert_fully_invested(w, r.columns)
    np.testing.assert_allclose(w[ASSETS], [0.2, 0.05, 0.6, 0.15, 0])


@pytest.mark.parametrize("strategy", [MinVariance(), MaxSharpe(), MinCVaR(),
                                       MinVariance(cov_method="ledoit_wolf"),
                                       MaxSharpe(cov_method="ledoit_wolf")])
def test_repeated_optimization_is_deterministic(strategy):
    r = uncorrelated_panel()
    w = strategy(r, r.index[-1])
    pd.testing.assert_series_equal(w, strategy(r, r.index[-1]), check_exact=True)
    assert strategy.diagnostics.index.tolist() == [r.index[-1]]
