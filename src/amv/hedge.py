"""원화 투자자의 미국 자산 환헤지 비율별 단순수익률."""

import numpy as np
import pandas as pd

from amv.data import USD_ASSETS, return_panels


def hedged_panel(
    aligned: pd.DataFrame, rates: pd.DataFrame | None, hedge_ratio: float, cost: str = "cip",
) -> pd.DataFrame:
    """rates는 평가일별 krw·usd 연율(%). 완전 헤지의 CIP 근사는 달러 수익률 + 금리차×일수/365."""
    if hedge_ratio not in (0, 0.5, 1) or cost not in ("cip", "none"):
        raise ValueError("hedge_ratio는 0, 0.5, 1이고 cost는 cip 또는 none이어야 합니다.")
    dates = aligned.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.tz is not None
            or dates.hasnans or not dates.equals(dates.normalize())
            or not dates.is_monotonic_increasing or not dates.is_unique):
        raise ValueError("중복 없는 오름차순 평가일이 필요합니다.")
    krw, local = return_panels(aligned)
    if hedge_ratio == 0:
        return krw
    if hedge_ratio == 1 and cost == "none":
        return local

    assets = list(USD_ASSETS)
    prices = aligned[assets]
    hedged = local[assets].copy()
    if hedge_ratio == 0.5:
        # 환율만 빠진 날도 혼합 포지션 전체의 평가를 이연한다. 두 다리의 기준일을 맞춘다.
        prices = prices.where(aligned["usdkrw"].notna(), axis="index")
        hedged = prices / prices.ffill().shift() - 1
    if cost == "cip":
        if rates is None:
            raise ValueError("CIP 계산에는 평가일별 연율 금리가 필요합니다.")
        annual = rates[["krw", "usd"]].reindex(dates)
        missing = ~np.isfinite(annual.iloc[1:]).all(axis=1)
        if missing.any():
            raise ValueError(f"{missing[missing].index[0].date()}: 평가일의 직전 월 금리가 없습니다.")
        # 구간 종료 평가일의 금리차를 적용한다. 주말·휴장일도 실제 경과일에 포함한다.
        carry = (annual.krw - annual.usd) / 100 * dates.to_series().diff().dt.days / 365
        carry.iloc[0] = 0.0
        cumulative = carry.cumsum()
        for asset in assets:
            # 직전 유효 가격일 이후의 금리차 합. 가격 결측 중 바뀐 금리도 각각 반영한다.
            last = cumulative.where(prices[asset].notna()).ffill().shift()
            hedged[asset] += cumulative - last

    result = local.copy()
    if hedge_ratio == 0.5:
        hedged = hedge_ratio * hedged + (1 - hedge_ratio) * krw[assets]
    result[assets] = hedged
    return result
