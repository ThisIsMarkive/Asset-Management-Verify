"""FRED의 한·미 월간 단기금리(연율 %)를 저장하고 한국 평가일에 정렬한다."""

from pathlib import Path

import FinanceDataReader as fdr
import numpy as np
import pandas as pd

from amv.data import last_complete_day, write_daily_csv


FRED_SERIES = {"IR3TIB01KRM156N": "krw", "TB3MS": "usd"}


def fetch_rates(
    start: str = "2011-01-01", end: str | None = None, raw_dir: Path = Path("data/raw"),
    *, force: bool = False,
) -> pd.DataFrame:
    """평가 기간에 필요한 직전 월 관측치만 받아 원천 ID로 캐시한다. 반환 단위는 연율 %다."""
    first = pd.Timestamp(start)
    latest = last_complete_day()
    last = latest if end is None else pd.Timestamp(end)
    for day in (first, last):
        if pd.isna(day) or day.tz is not None or day != day.normalize():
            raise ValueError("평가 시작일과 종료일은 시간대 없는 날짜여야 합니다.")
    if not first <= last <= latest:
        raise ValueError(f"시작일 ≤ 종료일 ≤ {latest.date()}여야 합니다.")
    months = pd.period_range(first, last, freq="M") - 1
    expected = months.to_timestamp().rename("Date")
    left, right = str(expected[0].date()), str(expected[-1].date())
    path = Path(raw_dir) / f"{left}_{right}" / "fred_3m_rates.csv"
    cached = path.is_file() and not force
    if cached:
        frame = pd.read_csv(path, index_col="Date", parse_dates=["Date"], float_precision="round_trip")
    else:
        frame = fdr.DataReader("FRED:" + ",".join(FRED_SERIES), left, right)
    if frame is None or not set(FRED_SERIES).issubset(frame.columns):
        raise ValueError(f"FRED 월별 금리 열이 필요합니다: {list(FRED_SERIES)}")
    # 금리는 음수도 허용한다. 불완전한 갱신으로 기존의 정상 캐시를 교체하지 않는다.
    frame = frame[list(FRED_SERIES)].sort_index().loc[left:right].astype(float)
    if not frame.index.equals(expected) or not np.isfinite(frame).all().all():
        raise ValueError(f"FRED 월별 금리 누락 또는 날짜 오류: {left} ~ {right}")
    frame.index = pd.DatetimeIndex(frame.index.to_numpy(), name="Date")
    if not cached:
        write_daily_csv(frame, path)
    return frame.rename(columns=FRED_SERIES)


def align_rates(monthly: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """평가월 m의 모든 평가일에 m−1월 값을 대응시킨다. 직전 월 자료가 없으면 NaN이다."""
    # 월초 라벨은 관측월을 뜻한다. 해당 월이 끝나기 전에 그 월의 금리를 쓰지 않는다.
    observed = monthly[["krw", "usd"]].set_axis(monthly.index.to_period("M"))
    return observed.reindex(dates.to_period("M") - 1).set_axis(dates)
