"""원화 단순수익률의 표본 공분산으로 연 변동성을 위험자산별로 분해한다."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from amv.engine import BacktestResult
from amv.metrics import Date, estimate_periods_per_year


LOOKBACK = 756


class RiskDecomposition(NamedTuple):
    volatility: float
    mrc: pd.Series
    rc: pd.Series
    prc: pd.Series


class RealizedRisk(NamedTuple):
    volatility: float
    rc: pd.Series
    prc: pd.Series


def _sample(frame: pd.DataFrame, previous_date: Date) -> tuple[pd.DataFrame, float]:
    if frame.shape[1] == 0 or not frame.columns.is_unique:
        raise ValueError("중복 없는 자산 열이 필요합니다.")
    # ppy = 구간의 전체 평가행 수 / 경과 연수. 결측 제외 전의 성과지표의 평가 달력을 쓴다.
    ppy = estimate_periods_per_year(frame.iloc[:, 0], previous_date=previous_date)
    clean = frame.dropna()
    if len(clean) < 2 or not np.isfinite(clean.to_numpy()).all():
        raise ValueError("공분산에는 모든 자산이 유한한 완전 관측이 2행 이상 필요합니다.")
    return clean, ppy


def annualized_covariance(returns: pd.DataFrame, *, previous_date: Date = None) -> pd.DataFrame:
    """공통 완전 관측으로 추정한 연율 표본 공분산. previous_date는 구간 직전 평가일이다."""
    clean, ppy = _sample(returns, previous_date)
    # Σ = ppy × Σₜ(rₜ − 평균)(rₜ − 평균)ᵀ / (n − 1). 모든 자산 쌍의 표본이 같다.
    return clean.cov(ddof=1) * ppy


def rolling_covariance(returns: pd.DataFrame, as_of: str | pd.Timestamp, *, window: int = LOOKBACK) -> pd.DataFrame:
    """기준일 미포함 직전 window개 평가행. 창이 찬 후 결측행을 제외하며 과거 행으로 보충하지 않는다."""
    days = returns.index
    if not isinstance(days, pd.DatetimeIndex) or not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("중복 없이 날짜순으로 정렬된 평가 달력이 필요합니다.")
    day = pd.Timestamp(as_of)
    if pd.isna(day) or day.tz is not None or day != day.normalize():
        raise ValueError("기준일은 시간대 없는 날짜여야 합니다.")
    # 창 = [t − window, t). 먼저 평가행 수로 자르고, 직전 평가일은 ppy의 기초일로만 쓴다.
    stop = days.searchsorted(day, side="left")
    start = stop - window
    if window < 2 or start < 0:
        raise ValueError("기준일 전 평가행이 지정한 공분산 창을 채워야 합니다.")
    base = days[start - 1] if start else None
    return annualized_covariance(returns.iloc[start:stop], previous_date=base)


def risk_decomposition(weights: pd.Series, covariance: pd.DataFrame) -> RiskDecomposition:
    """연율 Σ와 현금을 제외한 원래 비중 w로 σ_p, MRC, RC, PRC를 구한다.

    현금의 기여는 0이다. 위험자산 비중의 합이 1 미만이어도 재정규화하지 않는다.
    음의 공분산으로 (Σw)ᵢ가 음수이면 양의 비중에서도 PRCᵢ가 음수가 될 수 있다.
    σ_p = 0이면 나눗셈으로 정의되는 MRC·RC·PRC는 NaN이다.
    """
    assets = covariance.columns
    if (not assets.is_unique or not covariance.index.is_unique or not weights.index.is_unique
            or set(assets) != set(covariance.index) or set(assets) != set(weights.index)):
        raise ValueError("비중과 공분산의 행·열에는 같은 위험자산 이름이 하나씩 필요합니다.")
    w = weights.loc[assets]
    cov = covariance.loc[assets, assets]
    if not np.isfinite(w).all() or not np.isfinite(cov.to_numpy()).all():
        raise ValueError("비중과 공분산의 모든 값은 유한해야 합니다.")
    # (Σw)ᵢ = Cov(rᵢ, r_p). σ_p = √(wᵀΣw)는 현금을 포함한 총자산 기준이다.
    marginal_cov = cov @ w
    variance = float(w @ marginal_cov)
    if variance < 0:
        raise ValueError("포트폴리오 분산은 음수일 수 없습니다.")
    sigma = float(np.sqrt(variance))
    # MRCᵢ = ∂σ_p/∂wᵢ = (Σw)ᵢ/σ_p. 변동성이 0이면 도함수가 정의되지 않는다.
    denominator = sigma if sigma > 0 else np.nan
    mrc = marginal_cov / denominator
    # RCᵢ = wᵢ MRCᵢ, Σᵢ RCᵢ = σ_p (오일러 분해).
    rc = w * mrc
    # PRCᵢ = RCᵢ/σ_p = wᵢ(Σw)ᵢ/(wᵀΣw). 공통 연율화 계수 ppy는 분자·분모에서 소거된다.
    return RiskDecomposition(sigma, mrc, rc, rc / denominator)


def group_prc(prc: pd.Series) -> pd.Series:
    """5개 위험자산의 부호 있는 PRC를 자산군별로 합산한다."""
    # PRC_g = Σᵢ∈g PRCᵢ. 금은 단일 자산군이다.
    return pd.Series({"equity": prc["kr_equity"] + prc["us_equity"],
                      "bond": prc["kr_bond"] + prc["us_bond"], "gold": prc["gold"]})


def daily_contributions(returns: pd.DataFrame, result: BacktestResult) -> pd.DataFrame:
    """종가 체결 및 드리프트를 반영한 비용 전 일별 자산 기여. 현금 수익률은 0으로 가정한다."""
    # cᵢ,ₜ = wᵢ,ₜ₋₁(종가 체결 후) × rᵢ,ₜ. 전체 경로에서 시차를 적용한 뒤 평가 구간을 선택한다.
    # 엔진 첫날의 전일 위험자산 보유분은 0이다. 수익률 결측은 공분산의 공통 표본 선정 때 제외한다.
    held = result.weights_post.loc[:, returns.columns].shift(1, fill_value=0.0)
    return held.loc[returns.index] * returns


def realized_risk(contributions: pd.DataFrame, *, previous_date: Date = None) -> RealizedRisk:
    """실현 기여 cᵢ,ₜ로 사후 분해한다. 같은 표본·고정비중에서는 사전 RC·PRC의 검산식이다."""
    clean, ppy = _sample(contributions, previous_date)
    # r_p,ₜ = Σᵢ cᵢ,ₜ. σ_p = sd(r_p, ddof=1) × √ppy로 실현 연 변동성을 구한다.
    portfolio = clean.sum(axis=1)
    sigma = float(portfolio.std(ddof=1) * np.sqrt(ppy)) if portfolio.nunique() > 1 else 0.0
    denominator = sigma if sigma > 0 else np.nan
    # RCᵢ = ppy × Cov(cᵢ, r_p)/σ_p. 고정 w에서는 분자가 wᵢ(Σw)ᵢ와 같다.
    rc = clean.apply(lambda asset: asset.cov(portfolio, ddof=1)) * ppy / denominator
    # PRCᵢ = RCᵢ/σ_p. 일별 기여의 합이 총수익률이므로 PRC의 합은 1이다(σ_p > 0).
    return RealizedRisk(sigma, rc, rc / denominator)
