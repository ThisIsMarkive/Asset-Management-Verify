"""한국 평가일의 일별 단순수익률로 계산하는 구간 성과지표."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from amv.engine import BacktestResult


Date = str | pd.Timestamp | None
RiskFree = float | pd.Series
DAYS_PER_YEAR = 365.25


class Drawdown(NamedTuple):
    value: float
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp


class RecoveryPeriod(NamedTuple):
    trough_days: float
    trough_rows: float
    peak_days: float
    peak_rows: float
    status: str


class YearWindow(NamedTuple):
    value: float
    start: pd.Timestamp
    end: pd.Timestamp


class SharpeDifference(NamedTuple):
    estimate: float
    lower: float
    upper: float


def _calendar(series: pd.Series, previous_date: Date) -> tuple[pd.Timestamp, float]:
    dates = series.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.hasnans
            or dates.tz is not None or not dates.equals(dates.normalize())
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError("날짜순이고 중복 없는 일별 평가일 인덱스가 필요합니다.")
    base = dates[0] - pd.offsets.BDay(1) if previous_date is None else pd.Timestamp(previous_date)
    if pd.isna(base) or base.tz is not None or base != base.normalize() or base >= dates[0]:
        raise ValueError("previous_date는 첫 평가일 이전의 날짜여야 합니다.")
    # 연수 = (마지막 평가일 − 첫 수익률 직전 평가일)의 달력일 수 / 365.25.
    return base, (dates[-1] - base).days / DAYS_PER_YEAR


def estimate_periods_per_year(returns: pd.Series, *, previous_date: Date = None) -> float:
    """ppy = 평가행 수 / [(마지막일 − 직전 평가일)의 달력일 수 / 365.25].

    previous_date는 첫 수익률 직전의 실제 평가일이다. 알 수 없으면 첫날 직전의
    월~금 평일을 쓰며 한국 공휴일은 별도로 추정하지 않는다. 기초 NAV는 행 수에서 뺀다.
    """
    _, years = _calendar(returns, previous_date)
    return len(returns) / years


def _frequency(returns: pd.Series, previous_date: Date, periods_per_year: float | None) -> float:
    estimated = estimate_periods_per_year(returns, previous_date=previous_date)
    if periods_per_year is None:
        return estimated
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year는 양의 유한한 값이어야 합니다.")
    return float(periods_per_year)


def _values(series: pd.Series, minimum: float = -1.0) -> np.ndarray:
    if np.iscomplexobj(series):
        raise ValueError("실수 시계열이 필요합니다.")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < minimum).any():
        raise ValueError(f"모든 평가행에 {minimum:g} 이상의 유한한 값이 필요합니다.")
    return values


def _nav(returns: pd.Series, previous_date: Date) -> pd.Series:
    base, _ = _calendar(returns, previous_date)
    # NAV_0 = 1, NAV_t = ∏(1 + r_s). 첫날 손실과 분할일 수익도 포함한다.
    wealth = np.r_[1.0, np.cumprod(1.0 + _values(returns))]
    return pd.Series(wealth, index=returns.index.insert(0, base))


def _cagr(nav: pd.Series) -> float:
    # CAGR = (NAV_T / 1)^(365.25 / 달력일 수) − 1.
    return float(nav.iat[-1] ** (DAYS_PER_YEAR / (nav.index[-1] - nav.index[0]).days) - 1)


def cagr(returns: pd.Series, *, previous_date: Date = None) -> float:
    """직전 평가일부터 마지막 평가일까지의 달력 기준 CAGR. 직전일 미지정 시 직전 평일을 쓴다."""
    return _cagr(_nav(returns, previous_date))


def _std(values: np.ndarray) -> float:
    # 표본 표준편차의 분모는 n−1이다. 상수열은 평균의 부동소수점 오차 없이 0으로 둔다.
    if len(values) < 2:
        return np.nan
    return 0.0 if np.all(values == values[0]) else float(np.std(values, ddof=1))


def annualized_volatility(returns: pd.Series, *, previous_date: Date = None,
                          periods_per_year: float | None = None) -> float:
    """일별 표본 표준편차를 연율화한다. 한 행이면 NaN이다."""
    ppy = _frequency(returns, previous_date, periods_per_year)
    # 연 변동성 = 일별 표준편차 × √ppy.
    return _std(_values(returns)) * np.sqrt(ppy)


def _excess(returns: pd.Series, rf: RiskFree, ppy: float) -> np.ndarray:
    if isinstance(rf, pd.Series):
        if not isinstance(rf.index, pd.DatetimeIndex) or not rf.index.is_unique:
            raise ValueError("일별 무위험수익률은 고유한 날짜로 지정하세요.")
        daily_rf = _values(rf.reindex(returns.index))
    else:
        if not np.isfinite(rf) or rf <= -1:
            raise ValueError("연 실효 무위험수익률은 −1보다 큰 유한한 값이어야 합니다.")
        # 연 실효금리를 행당 등가 복리로 환산한다. rf_d = (1 + rf_연)^(1/ppy) − 1.
        daily_rf = np.expm1(np.log1p(rf) / ppy)
    # 평가일별 초과수익 e_t = r_t − rf_t.
    return _values(returns) - daily_rf


def _ratio(numerator: float, denominator: float) -> float:
    return np.nan if denominator == 0 else numerator / denominator


def _sharpe(excess: np.ndarray, ppy: float) -> float:
    # 샤프 = 평균(e) × ppy / [표본 표준편차(e) × √ppy].
    return _ratio(excess.mean() * ppy, _std(excess) * np.sqrt(ppy))


def sharpe_ratio(returns: pd.Series, *, rf: RiskFree = 0.0, previous_date: Date = None,
                 periods_per_year: float | None = None) -> float:
    """rf는 연 실효금리 또는 날짜별 일 수익률이다. 분모가 0이거나 미정이면 NaN이다."""
    ppy = _frequency(returns, previous_date, periods_per_year)
    return _sharpe(_excess(returns, rf, ppy), ppy)


def stationary_bootstrap_sharpe_difference(
    strategy: pd.Series, benchmark: pd.Series, *, mean_block_length: float = 21,
    repetitions: int = 2000, seed: int = 42, previous_date: Date = None,
    periods_per_year: float | None = None, rf: RiskFree = 0.0,
) -> SharpeDifference:
    """같은 평가일 순수익률 쌍의 샤프 차이(전략 − 기준)와 95% 백분위 구간.

    블록 안의 연속 평가행을 유지해 수익률의 자기상관과 변동성 군집을 반영한다.
    연율화에는 원표본의 ppy를 고정한다. 샤프가 정의되는 반복만 분위수에 사용하며
    점추정 또는 모든 반복이 미정이면 구간 양끝은 NaN이다.
    """
    if not strategy.index.equals(benchmark.index):
        raise ValueError("전략과 기준의 평가일이 일치해야 합니다.")
    if not np.isfinite(mean_block_length) or mean_block_length < 1:
        raise ValueError("평균 블록 길이는 1 이상의 유한한 값이어야 합니다.")
    if not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError("반복 횟수는 양의 정수여야 합니다.")
    ppy = _frequency(strategy, previous_date, periods_per_year)
    left, right = _excess(strategy, rf, ppy), _excess(benchmark, rf, ppy)
    estimate = _sharpe(left, ppy) - _sharpe(right, ppy)
    if not np.isfinite(estimate):
        return SharpeDifference(estimate, np.nan, np.nan)

    rng = np.random.default_rng(seed)
    n = len(left)
    positions = np.arange(n)
    differences = np.empty(repetitions)
    for i in range(repetitions):
        # 매 행에서 확률 1/L로 새 균등 시작점을 택한다. 블록 길이는 평균 L인 기하분포다.
        starts = rng.integers(n, size=n)
        restart = rng.random(n) < 1 / mean_block_length
        last_restart = np.maximum.accumulate(np.where(restart, positions, 0))
        # 첫 행도 균등하게 시작하고, 이어지는 행은 표본 끝에서 처음으로 순환한다.
        indices = (starts[last_restart] + positions - last_restart) % n
        differences[i] = _sharpe(left[indices], ppy) - _sharpe(right[indices], ppy)

    valid = differences[np.isfinite(differences)]
    lower, upper = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
    return SharpeDifference(estimate, lower, upper)


def sortino_ratio(returns: pd.Series, *, rf: RiskFree = 0.0, previous_date: Date = None,
                  periods_per_year: float | None = None) -> float:
    """하방편차의 평균에는 양의 초과수익이 난 날도 포함한다. 분모가 0이면 NaN이다."""
    ppy = _frequency(returns, previous_date, periods_per_year)
    excess = _excess(returns, rf, ppy)
    # 연 하방편차 = √[Σ min(e_t, 0)² / 전체 행 수] × √ppy.
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)) * np.sqrt(ppy)
    # 소르티노 = 연 산술평균 초과수익 / 연 하방편차.
    return _ratio(excess.mean() * ppy, downside)


def _drawdown(nav: pd.Series) -> Drawdown:
    # DD_t = NAV_t / max(NAV_0, …, NAV_t) − 1. 가장 깊은 첫 저점을 택한다.
    high = nav.cummax()
    drawdowns = nav / high - 1
    trough = drawdowns.idxmin()
    level = high.at[trough]
    at_high = nav.loc[:trough]
    peak = at_high.index[at_high == level][-1]
    # 저점에서 이전 고점 이상으로 돌아온 첫 평가일. 낙폭 0이면 기초일에 기간 0이다.
    since_trough = nav.loc[trough:]
    recovered = since_trough.index[since_trough >= level]
    return Drawdown(drawdowns.at[trough], peak, trough, recovered[0] if len(recovered) else pd.NaT)


def max_drawdown(returns: pd.Series, *, previous_date: Date = None) -> Drawdown:
    """기초 NAV를 포함한 최대낙폭과 고점·저점·회복일. 동률 고점은 저점 직전의 마지막 고점이다."""
    return _drawdown(_nav(returns, previous_date))


def _recovery(dates: pd.DatetimeIndex, dd: Drawdown) -> RecoveryPeriod:
    if pd.isna(dd.recovery):
        return RecoveryPeriod(np.nan, np.nan, np.nan, np.nan, "미회복")
    peak, trough, recovery = dates.get_indexer([dd.peak, dd.trough, dd.recovery])
    # 시작점 제외·회복일 포함. 날짜 차이는 달력일, 인덱스 위치 차이는 평가행 수다.
    return RecoveryPeriod((dd.recovery - dd.trough).days, recovery - trough,
                          (dd.recovery - dd.peak).days, recovery - peak,
                          "낙폭 없음" if dd.value == 0 else "회복")


def recovery_period(returns: pd.Series, *, previous_date: Date = None) -> RecoveryPeriod:
    """최대낙폭의 저점→회복 및 고점→회복 기간을 달력일·평가행으로 반환한다."""
    nav = _nav(returns, previous_date)
    return _recovery(nav.index, _drawdown(nav))


def _year_windows(nav: pd.Series) -> pd.DataFrame:
    ends = nav.index[1:]
    # t−365달력일 이하의 마지막 평가점을 잡는다. 기초 NAV보다 앞선 창은 제외한다.
    starts = nav.index.get_indexer(ends - pd.Timedelta(days=365), method="pad")
    eligible = starts >= 0
    ends, starts = ends[eligible], starts[eligible]
    base = nav.iloc[starts].to_numpy()
    # 1년 수익률 = NAV_t / NAV_asof − 1. 기초자산이 0인 창에는 수익률이 정의되지 않는다.
    positive = base > 0
    return pd.DataFrame({"start": nav.index[starts[positive]],
                         "return": nav.loc[ends[positive]].to_numpy() / base[positive] - 1},
                        index=ends[positive])


def _extreme(windows: pd.DataFrame, *, best: bool) -> YearWindow:
    if windows.empty:
        return YearWindow(np.nan, pd.NaT, pd.NaT)
    values = windows["return"]
    end = values.idxmax() if best else values.idxmin()
    return YearWindow(values.at[end], windows.at[end, "start"], end)


def worst_year(returns: pd.Series, *, previous_date: Date = None) -> YearWindow:
    """최저 365일 as-of 수익률과 실제 시작·종료일. 동률이면 첫 종료일을 쓴다."""
    return _extreme(_year_windows(_nav(returns, previous_date)), best=False)


def best_year(returns: pd.Series, *, previous_date: Date = None) -> YearWindow:
    """최고 365일 as-of 수익률과 실제 시작·종료일. 동률이면 첫 종료일을 쓴다."""
    return _extreme(_year_windows(_nav(returns, previous_date)), best=True)


def _negative_fraction(windows: pd.DataFrame) -> float:
    # 음수 비율 = 음수인 1년 창 수 / 유효 1년 창 수. 빈 표의 평균은 NaN이다.
    return (windows["return"] < 0).mean()


def negative_year_fraction(returns: pd.Series, *, previous_date: Date = None) -> float:
    """평가일마다 겹쳐 잡은 유효 1년 창 중 손실로 끝난 창의 비율."""
    return _negative_fraction(_year_windows(_nav(returns, previous_date)))


def calmar_ratio(returns: pd.Series, *, previous_date: Date = None) -> float:
    nav = _nav(returns, previous_date)
    # 칼마 = 구간 CAGR / |같은 구간 MDD|. 낙폭이 없으면 NaN이다.
    return _ratio(_cagr(nav), abs(_drawdown(nav).value))


def annualized_sum(series: pd.Series, *, previous_date: Date = None) -> float:
    """일별 회전율 또는 비용률의 합을 구간의 달력 연수로 나눈다."""
    _, years = _calendar(series, previous_date)
    # 연 회전율 = Σturnover / 연수, 연 비용률 합 = Σcost / 연수.
    return _values(series, minimum=0.0).sum() / years


def summarize(daily: pd.DataFrame, *, previous_date: Date = None,
              periods_per_year: float | None = None, rf: RiskFree = 0.0) -> dict:
    """엔진의 일별 네 열로 한 구간을 요약한다. 주 지표는 net_return 기준이다.

    NAV는 구간 직전 평가일의 1에서 시작한다. periods_per_year를 지정하면 변동성,
    샤프·소르티노 및 연 rf의 일 환산에 적용한다. CAGR·비용·회전율은 실제 달력 기준이다.
    """
    net, gross = daily["net_return"], daily["gross_return"]
    nav, gross_nav = _nav(net, previous_date), _nav(gross, previous_date)
    base = nav.index[0]
    ppy = _frequency(net, base, periods_per_year)
    risk_args = {"previous_date": base, "periods_per_year": ppy}
    net_cagr, gross_cagr = _cagr(nav), _cagr(gross_nav)
    dd = _drawdown(nav)
    recovery = _recovery(nav.index, dd)
    windows = _year_windows(nav)
    worst, best = _extreme(windows, best=False), _extreme(windows, best=True)
    return {
        "net_cagr": net_cagr, "gross_cagr": gross_cagr,
        "net_volatility": annualized_volatility(net, **risk_args),
        "net_sharpe": sharpe_ratio(net, rf=rf, **risk_args),
        "net_sortino": sortino_ratio(net, rf=rf, **risk_args),
        "net_mdd": dd.value, "mdd_peak": dd.peak, "mdd_trough": dd.trough,
        "recovery_days": recovery.trough_days, "worst_year_return": worst.value,
        "negative_year_fraction": _negative_fraction(windows),
        "calmar": _ratio(net_cagr, abs(dd.value)),
        "annual_turnover": annualized_sum(daily["turnover"], previous_date=base),
        # 복리 기준 연 비용 차감 폭 = 비용 전 CAGR − 비용 후 CAGR (%p의 원값).
        "annual_cost_drag": gross_cagr - net_cagr,
        "annual_cost_sum": annualized_sum(daily["cost"], previous_date=base),
        "periods_per_year": ppy,
        "gross_volatility": annualized_volatility(gross, **risk_args),
        "gross_sharpe": sharpe_ratio(gross, rf=rf, **risk_args),
        "gross_mdd": _drawdown(gross_nav).value,
        "recovery_date": dd.recovery, "recovery_rows": recovery.trough_rows,
        "peak_to_recovery_days": recovery.peak_days, "peak_to_recovery_rows": recovery.peak_rows,
        "recovery_status": recovery.status,
        "worst_year_start": worst.start, "worst_year_end": worst.end,
        "best_year_return": best.value, "best_year_start": best.start, "best_year_end": best.end,
        "year_window_count": len(windows), "previous_date": base, "first_date": net.index[0],
        "last_date": net.index[-1], "row_count": len(net), "calendar_days": (net.index[-1] - base).days,
    }


def summarize_backtest(result: BacktestResult, sample: str = "full", *, previous_date: Date = None,
                       periods_per_year: float | None = None, rf: RiskFree = 0.0) -> dict:
    """구간 NAV를 재시작한다. 결과 첫 행의 직전일만 외부 달력에서 지정할 수 있다."""
    daily = result.daily if sample == "full" else result.sample(sample)
    if daily.empty:
        raise ValueError(f"{sample} 구간에 평가행이 없습니다.")
    first = result.daily.index.get_loc(daily.index[0])
    base = result.daily.index[first - 1] if first else previous_date
    return summarize(daily, previous_date=base, periods_per_year=periods_per_year, rf=rf)
