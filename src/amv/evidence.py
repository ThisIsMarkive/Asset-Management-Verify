"""주식 비중별 비용 차감 후 원화 수익률, 낙폭·회복 및 금액 예시."""

from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise

import numpy as np
import pandas as pd

from amv import metrics
from amv.data import STUDY_START
from amv.engine import run_backtest
from amv.strategies import FixedWeights


EQUITY_SHARES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
PRINCIPAL_KRW = 100_000_000
EPISODES = {
    # 코로나 확산 초기 급락과 4월 말까지의 반등을 함께 본다.
    "covid": ("코로나 충격", "2020-02-01", "2020-04-30"),
    # 금리가 빠르게 오른 해의 주식·채권 혼합 포트폴리오를 본다.
    "rates": ("금리 급등", "2022-01-01", "2022-12-31"),
    # 성과지표에서 확인한 표본 끝 하락을 마지막 평가일까지 관측한다.
    "sample_end": ("표본 끝 하락", "2026-06-01", "2026-11-18"),
}


def fixed_weight_paths_and_delays(
    krw_panel: pd.DataFrame, *, domestic_share: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """각 비중의 순수익률과 한 번 이상 밀린 주문의 결정일·연기일·체결일을 반환한다."""
    paths, delays = {}, {}
    for equity in EQUITY_SHARES:
        strategy = FixedWeights(equity_share=equity, domestic_share=domestic_share)
        result = run_backtest(krw_panel, strategy, start_date=STUDY_START, rebalance="M", cost_bps=10)
        paths[equity] = result.daily["net_return"]
        events = result.events
        delays[equity] = events.loc[events.delay_count > 0, ["deferred_dates", "execution_date"]]
    return pd.DataFrame(paths), pd.concat(delays, names=["equity_share", "decision_date"])


def fixed_weight_net_returns(krw_panel: pd.DataFrame, *, domestic_share: float = 0.5) -> pd.DataFrame:
    """5자산 원화 패널로 각 비중을 연구 시작일부터 한 번씩 운용한다. 열은 주식 비중이다."""
    paths, _ = fixed_weight_paths_and_delays(krw_panel, domestic_share=domestic_share)
    return paths


def ongoing_status(trough: pd.Timestamp, end: pd.Timestamp) -> str:
    return f"진행 중(저점 {trough:%Y-%m-%d}, 표본 끝 {end:%Y-%m-%d})"


def drawdown_episodes(nav: pd.Series) -> pd.DataFrame:
    """기초 평가액을 포함한 일별 NAV에서 낙폭 국면을 발생 순서대로 반환한다."""
    metrics._calendar(nav, None)
    values = metrics._values(nav, minimum=0.0)
    if values[0] <= 0:
        raise ValueError("기초 NAV는 양수여야 합니다.")

    highs = np.flatnonzero(values == np.maximum.accumulate(values))
    rows = []
    # 국면은 이전 고점을 회복하는 날 끝난다. 마지막 고점 뒤에는 표본 끝까지 살핀다.
    for start, stop in pairwise([*highs, len(nav)]):
        if stop == start + 1:
            continue
        low = start + 1 + values[start + 1:stop].argmin()
        peak, trough = nav.index[start], nav.index[low]
        recovery = nav.index[stop] if stop < len(nav) else pd.NaT
        peak_days = (recovery - peak).days
        rows.append((values[low] / values[start] - 1, peak, trough, recovery, peak_days,
                     peak_days / (metrics.DAYS_PER_YEAR / 12), (recovery - trough).days))
    columns = ["depth", "peak", "trough", "recovery_date", "peak_to_recovery_days",
               "peak_to_recovery_months", "trough_to_recovery_days"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.astype({"depth": float, "peak_to_recovery_days": "Int64",
                         "peak_to_recovery_months": float, "trough_to_recovery_days": "Int64"})


def drawdowns_by_share(net_returns: pd.DataFrame, *, previous_date: metrics.Date) -> pd.DataFrame:
    episodes = {equity: drawdown_episodes(metrics._nav(returns, previous_date))
                for equity, returns in net_returns.items()}
    return pd.concat(episodes, names=["equity_share"]).droplevel(-1).reset_index()


def example_value_krw(rate: float) -> int | None:
    """기준일의 1억 원에 반올림 전 수익률을 적용한 평가액(원). 유효한 창이 없으면 결측이다."""
    if pd.isna(rate):
        return None
    # 평가액 = 1억 원 × (1 + 낙폭 또는 수익률). 0.5원은 올림한다.
    amount = PRINCIPAL_KRW * (1 + Decimal(str(rate)))
    return int(amount.to_integral_value(rounding=ROUND_HALF_UP))


def equity_share_table(net_returns: pd.DataFrame, *, previous_date: metrics.Date) -> pd.DataFrame:
    """열별 순수익률을 주식 비중 한 행으로 요약한다. previous_date는 구간 직전 평가일이다."""
    rows = []
    for equity, returns in net_returns.items():
        dd = metrics.max_drawdown(returns, previous_date=previous_date)
        rec = metrics.recovery_period(returns, previous_date=previous_date)
        worst = metrics.worst_year(returns, previous_date=previous_date)
        status = rec.status
        peak_elapsed = trough_elapsed = None
        if pd.isna(dd.recovery):
            # 미회복이면 확정 회복기간은 비워 두고, 각 기준일부터 마지막 관측일까지의 날짜 차만 센다.
            last = returns.index[-1]
            peak_elapsed = (last - dd.peak).days
            trough_elapsed = (last - dd.trough).days
            status = ongoing_status(dd.trough, last)
        rows.append({
            "equity_share": equity,
            "net_cagr": metrics.cagr(returns, previous_date=previous_date),
            "net_volatility": metrics.annualized_volatility(returns, previous_date=previous_date),
            "net_mdd": dd.value, "mdd_peak": dd.peak, "mdd_trough": dd.trough,
            "recovery_status": status, "recovery_date": dd.recovery,
            "peak_to_recovery_days": rec.peak_days,
            # 평균 한 달 = 365.25 / 12일. 실제 날짜 차이에서 개월 수를 환산한다.
            "peak_to_recovery_months": rec.peak_days / (metrics.DAYS_PER_YEAR / 12),
            "trough_to_recovery_days": rec.trough_days,
            "peak_elapsed_days": peak_elapsed, "trough_elapsed_days": trough_elapsed,
            "worst_year_return": worst.value, "worst_year_start": worst.start, "worst_year_end": worst.end,
            "negative_year_fraction": metrics.negative_year_fraction(returns, previous_date=previous_date),
            "mdd_value_krw": example_value_krw(dd.value),
            "worst_year_value_krw": example_value_krw(worst.value),
        })
    frame = pd.DataFrame(rows).set_index("equity_share")
    episodes = drawdowns_by_share(net_returns, previous_date=previous_date)
    completed = episodes.dropna(subset=["recovery_date"]).sort_values("depth", kind="stable")
    deepest = completed.drop_duplicates("equity_share").set_index("equity_share")
    frame = frame.join(deepest.add_prefix("recovered_"))
    integer_columns = ["peak_to_recovery_days", "trough_to_recovery_days", "peak_elapsed_days",
                       "trough_elapsed_days", "mdd_value_krw", "worst_year_value_krw"]
    return frame.astype(dict.fromkeys(integer_columns, "Int64"))


def episode_table(net_returns: pd.DataFrame, *, episodes=EPISODES) -> pd.DataFrame:
    """주식 비중별로 각 국면의 내부 종가 MDD와 첫 평가일 수익을 포함한 전체 수익률을 낸다."""
    columns = {}
    for key, (label, start, end) in episodes.items():
        window = net_returns.loc[start:end]
        if window.empty or window.isna().any().any():
            raise ValueError(f"{label} 국면의 평가일별 순수익률이 필요합니다.")
        # 국면 첫 종가가 낙폭의 기초 NAV다. 이후 수익률만 누적해야 직전 국면의 고점이 섞이지 않는다.
        mdd = {}
        for equity, returns in window.items():
            mdd[equity] = (metrics.max_drawdown(returns.iloc[1:], previous_date=window.index[0]).value
                           if len(window) > 1 else 0.0)
        columns[f"{key}_mdd"] = pd.Series(mdd)
        # 국면 전체 수익률 = ∏(1 + 당일 순수익률) − 1. 첫 평가일의 수익·비용도 포함한다.
        columns[f"{key}_return"] = (1 + window).prod() - 1
    return pd.DataFrame(columns).rename_axis("equity_share")
