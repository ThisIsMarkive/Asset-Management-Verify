"""한국 평가일 종가에 결정하고 다음 유효 종가에 체결하는 자산배분 엔진."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import fsum

import numpy as np
import pandas as pd

from amv.data import STUDY_START


WeightsFn = Callable[[pd.DataFrame, pd.Timestamp], pd.Series]
Schedule = str | Sequence[str | pd.Timestamp] | pd.DatetimeIndex


@dataclass
class BacktestResult:
    """daily와 두 비중표의 행은 평가일, events의 행은 결정일이다."""

    daily: pd.DataFrame
    weights_pre: pd.DataFrame
    weights_post: pd.DataFrame
    events: pd.DataFrame
    settings: dict

    def sample(self, name: str) -> pd.DataFrame:
        """구간 첫 수익률을 받기 직전의 자산을 1로 두고 일별 결과를 잘라 준다."""
        if name not in ("in_sample", "out_of_sample"):
            raise ValueError("구간은 in_sample 또는 out_of_sample이어야 합니다.")
        part = self.daily.loc[self.daily["sample"] == name].copy()
        # 구간 NAV_t = 1 × ∏(1 + 순수익률_s). 경계일 수익률과 체결 비용도 포함한다.
        part["nav"] = (1 + part["net_return"]).cumprod()
        return part


@dataclass
class _Order:
    decision_date: pd.Timestamp
    scheduled_date: pd.Timestamp
    target_weights: pd.Series
    deferred_dates: list[pd.Timestamp] = field(default_factory=list)
    execution_date: pd.Timestamp = pd.NaT
    drift_weights: pd.Series | None = None
    turnover: float = np.nan
    cost: float = np.nan


def fixed_weights(weights: dict) -> WeightsFn:
    """매 결정일 같은 목표비중을 반환한다. 보유하지 않을 자산도 0으로 명시한다."""
    target = pd.Series(weights)

    def weights_fn(history: pd.DataFrame, decision_date: pd.Timestamp) -> pd.Series:
        return target.copy()

    return weights_fn


def _decision_dates(days: pd.DatetimeIndex, rebalance: Schedule) -> pd.DatetimeIndex:
    if isinstance(rebalance, str):
        if rebalance not in ("M", "Q", "A"):
            raise ValueError("rebalance는 M, Q, A 또는 평가일 목록이어야 합니다.")
        # 각 월·분기·연도의 마지막 관측 행을 택하므로 휴장일에도 달력 말일을 가정하지 않는다.
        periods = days.to_period("Y" if rebalance == "A" else rebalance)
        selected = days[~periods.duplicated(keep="last")]
    else:
        selected = pd.DatetimeIndex(rebalance)
        if selected.tz is not None or selected.hasnans:
            raise ValueError("결정일은 시간대 없는 날짜여야 합니다.")
        selected = selected[(selected >= days[0]) & (selected <= days[-1])]
        if not selected.isin(days).all():
            raise ValueError("구간 안의 명시적 결정일은 평가 달력에 있어야 합니다.")
    # 첫 결정은 주기와 관계없이 시작일 이후 첫 평가일에 정확히 한 번 한다.
    return days[:1].union(selected.unique()).sort_values()


def _asset_vector(values: pd.Series, assets: pd.Index, label: str, *, minimum: float = 0.0) -> np.ndarray:
    if (not isinstance(values, pd.Series) or not values.index.is_unique
            or len(values) != len(assets) or not assets.isin(values.index).all()):
        raise ValueError(f"{label}: 패널의 자산별로 값을 하나씩 지정하세요.")
    numeric = pd.to_numeric(values.reindex(assets), errors="raise")
    if np.iscomplexobj(numeric):
        raise ValueError(f"{label}: 비중과 비용률은 실수여야 합니다.")
    vector = numeric.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(vector).all() or (vector < minimum).any():
        raise ValueError(f"{label}: {minimum:g} 이상의 유한한 값만 허용합니다.")
    return vector


def _date(value: str | pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tz is not None or day != day.normalize():
        raise ValueError("시작일과 분할일은 시간대 없는 날짜여야 합니다.")
    return day


def run_backtest(
    returns: pd.DataFrame,
    weights_fn: WeightsFn,
    *,
    rebalance: Schedule = "M",
    cost_bps: float | Mapping[str, float] = 10.0,
    start_date: str | pd.Timestamp = STUDY_START,
    split_date: str | pd.Timestamp | None = None,
    cash_returns: pd.Series | None = None,
    fit_until_split: bool = False,
    weight_tol: float = 1e-9,
) -> BacktestResult:
    """일별 단순수익률과 결정일 비중 함수로 종가 기준 백테스트를 한 번 실행한다.

    예를 들어 2024-01-05(금) 종가에 결정하면 01-08(월) 수익률은 기존 비중으로 받고
    월요일 종가에 체결·비용 차감한다. 새 비중은 01-09(화) 수익률부터 적용한다.
    체결에 필요한 가격이 비면 주문은 다음 유효 종가까지 대기한다. 동시에 밀린
    주문은 결정 순서대로 체결하며 마지막 평가일의 미체결 주문도 events에 남긴다.

    daily["cost"]는 당일 수익을 받은 뒤 체결 직전 자산 대비 비용률이다.
    순수익률은 (1 + gross_return) × (1 − cost) − 1이다.
    목표비중 중 [-weight_tol, 0)인 값은 0으로 바꾸고, 그 뒤 합이 (1, 1 + weight_tol]
    범위이면 비례 조정한다. 조정한 결정일 수는 settings["adjusted_weight_decisions"]에 기록한다.

    history는 시작 후 결정일 당일까지의 원래 수익률이다. 체결이 불가능한 결정일에는
    마지막 행에도 NaN이 있을 수 있다. 전략은 history의 NaN을 직접 처리해야 한다
    (예: 공분산 추정 시 dropna() 또는 0 대체). fit_until_split이면 split_date 전날까지만
    제공한다. 전략에 전달하는 decision_date는 실제 결정일이다.
    split_date를 생략하면 전 구간을 in_sample로 표시한다.
    """
    start = _date(start_date)
    split = None if split_date is None else _date(split_date)
    if fit_until_split and split is None:
        raise ValueError("fit_until_split에는 split_date가 필요합니다.")
    if not np.isfinite(weight_tol) or weight_tol < 0:
        raise ValueError("weight_tol은 0 이상의 유한한 값이어야 합니다.")
    dates = returns.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or dates.hasnans
            or not dates.equals(dates.normalize()) or not dates.is_monotonic_increasing
            or not dates.is_unique):
        raise ValueError("returns는 날짜순이고 중복 없는 일별 평가 달력이어야 합니다.")
    panel = returns.loc[start:].astype(float)
    assets, days = panel.columns, panel.index
    if panel.empty or not assets.is_unique or "cash" in assets:
        raise ValueError("시작일 이후 평가행과 고유한 위험자산 열이 필요합니다. cash는 현금 전용입니다.")
    decisions = _decision_dates(days, rebalance)
    labels = assets.insert(len(assets), "cash")
    rates = pd.Series(cost_bps) if isinstance(cost_bps, Mapping) else pd.Series(cost_bps, index=assets)
    # 자산별 비용률 c_i = bp_i / 10,000.
    cost_rates = _asset_vector(rates, assets, "cost_bps") / 10_000

    cash = np.zeros(len(days))
    if cash_returns is not None:
        if not isinstance(cash_returns, pd.Series) or not cash_returns.index.is_unique:
            raise ValueError("cash_returns는 평가일별 수익률 Series여야 합니다.")
        cash = cash_returns.reindex(days).to_numpy(dtype=float)
        if not np.isfinite(cash).all() or (cash < -1).any():
            raise ValueError("cash_returns는 모든 평가일에 -1 이상의 유한한 값이 필요합니다.")
    risky = panel.to_numpy()
    if np.isinf(risky).any() or (risky < -1).any():
        raise ValueError("자산 단순수익률은 -1 이상이어야 하며 무한대는 허용하지 않습니다.")
    # 체결 가능 여부는 원자료로 판정한다. 평가할 때만 결측 수익률을 0(가격 유지)으로 둔다.
    tradable = ~np.isnan(risky).any(axis=1)
    daily_returns = np.column_stack((np.nan_to_num(risky, nan=0.0), cash))
    history_limit = days.searchsorted(split, side="left") if fit_until_split else len(days)

    # 첫 체결 전 위험자산 비중은 0, 현금 비중은 1이다.
    weights = np.zeros(len(labels))
    weights[-1] = 1.0
    pre = np.empty_like(daily_returns)
    post = np.empty_like(daily_returns)
    gross = np.zeros(len(days))
    turnover = np.zeros(len(days))
    cost = np.zeros(len(days))
    orders: list[_Order] = []
    pending: list[_Order] = []
    adjusted_weight_decisions = 0

    for i, day in enumerate(days):
        # r_p = Σ w_i(전일 종가) × r_i(당일). 마지막 항은 현금 비중 × 현금 수익률이다.
        gross[i] = weights @ daily_returns[i]
        if 1 + gross[i] <= 0:
            raise ValueError(f"{day.date()}: 평가액이 0 이하라 체결 전 비중을 구할 수 없습니다.")
        # 체결 전 w_i = 전일 w_i × (1 + r_i) / (1 + r_p). 현금도 같은 식으로 드리프트한다.
        weights = weights * (1 + daily_returns[i]) / (1 + gross[i])
        pre[i] = weights

        for order in pending:
            if not tradable[i]:
                order.deferred_dates.append(day)
                continue
            target = order.target_weights.to_numpy()
            # 회전율 = Σ |목표 - 체결 직전 비중|. 현금을 빼고 매수·매도 각각을 한 번 센다.
            traded = np.abs(target[:-1] - weights[:-1])
            order.turnover = traded.sum()
            # 체결 직전 자산 대비 비용률 = Σ |Δw_i| × c_i. 같은 종가의 주문 비용률은 합산한다.
            order.cost = traded @ cost_rates
            order.execution_date = day
            order.drift_weights = pd.Series(weights, index=labels)
            turnover[i] += order.turnover
            cost[i] += order.cost
            weights = target
        if tradable[i]:
            pending.clear()
        post[i] = weights

        if day in decisions:
            # 날짜 i를 포함하는 이력만 복사한다. 학습 고정 시 분할일의 첫 행부터 제외한다.
            history = panel.iloc[:min(i + 1, history_limit)].copy()
            proposed = _asset_vector(weights_fn(history, day), assets, f"{day.date()} 목표비중",
                                     minimum=-weight_tol)
            target_risky = np.maximum(proposed, 0.0)
            invested = fsum(target_risky)
            if invested > 1 + weight_tol:
                raise ValueError(f"{day.date()}: 위험자산 목표비중의 합은 1 이하여야 합니다.")
            if (proposed < 0).any() or invested > 1:
                adjusted_weight_decisions += 1
            if invested > 1:
                target_risky /= invested
                invested = 1.0
            # 목표 현금 비중 = 1 - 위험자산 비중의 합. 오늘 결정한 주문은 다음 평가일부터 처리한다.
            target_weights = pd.Series(np.append(target_risky, 1 - invested), index=labels)
            scheduled = days[i + 1] if i + 1 < len(days) else pd.NaT
            order = _Order(day, scheduled, target_weights)
            orders.append(order)
            pending.append(order)

    # 체결 직전 자산 V_pre = V_{t−1}(1+gross), 비용 = V_pre × cost, 체결 후 V_t = V_pre(1−cost).
    net = (1 + gross) * (1 - cost) - 1
    if (1 + net <= 0).any():
        raise ValueError("비용 차감 후 자산이 0 이하가 되는 평가일이 있습니다.")
    daily = pd.DataFrame({"gross_return": gross, "cost": cost, "net_return": net,
                          "nav": (1 + net).cumprod(), "turnover": turnover}, index=days)
    daily["sample"] = "in_sample"
    if split is not None:
        daily.loc[split:, "sample"] = "out_of_sample"
    events = pd.DataFrame([vars(order) for order in orders]).set_index("decision_date")
    events["deferred_dates"] = events["deferred_dates"].map(tuple)
    events["delay_count"] = events["deferred_dates"].map(len)
    settings = {"rebalance": rebalance if isinstance(rebalance, str) else tuple(rebalance),
                "cost_bps": dict(cost_bps) if isinstance(cost_bps, Mapping) else cost_bps,
                "weight_tol": weight_tol, "adjusted_weight_decisions": adjusted_weight_decisions,
                "start_date": start, "split_date": split, "fit_until_split": fit_until_split}
    return BacktestResult(daily, pd.DataFrame(pre, index=days, columns=labels),
                          pd.DataFrame(post, index=days, columns=labels), events, settings)
