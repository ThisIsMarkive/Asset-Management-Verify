"""시장 원자료를 한국 종가 기준의 일별 가격과 단순수익률로 변환한다."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import FinanceDataReader as fdr
import numpy as np
import pandas as pd


# 각 ETF의 표시통화 기준 조정종가에는 공급자가 기록한 분배금 조정이 들어 있다.
# USD/KRW의 단위는 원/달러다. 일봉 종가의 확정 시각이 불명확해 시가를 택한다.
ASSETS = {
    "kr_equity": ("YAHOO:069500.KS", "Adj Close"),
    "kr_bond": ("YAHOO:148070.KS", "Adj Close"),
    "us_equity": ("YAHOO:SPY", "Adj Close"),
    "us_bond": ("YAHOO:IEF", "Adj Close"),
    "gold": ("YAHOO:GLD", "Adj Close"),
    "usdkrw": ("USD/KRW", "Open"),
}
USD_ASSETS = ("us_equity", "us_bond", "gold")
KRW_ASSETS = ("kr_equity", "kr_bond")
NAVER_SOURCES = {"kr_equity_naver": ("069500", "Close"), "kr_bond_naver": ("148070", "Close")}
ONE_DAY = pd.Timedelta(days=1)
# 국고채 ETF의 첫 가격은 2011-10-20이며, 다음 평가일에 5자산 수익률이 처음 갖춰진다.
STUDY_START = pd.Timestamp("2011-10-21")
DEFAULT_MAX_GAP_ROWS = 5


def last_complete_day() -> pd.Timestamp:
    """진행 중인 일봉을 캐시에 넣지 않도록 종료일을 UTC 어제로 제한한다."""
    return pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - ONE_DAY


def _daily_series(values: pd.Series, name: str) -> pd.Series:
    dates = values.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None
            or dates.hasnans or not dates.equals(dates.normalize()) or dates.has_duplicates):
        raise ValueError(f"{name}: 날짜 인덱스는 중복 없는 일 단위여야 합니다.")
    prices = pd.to_numeric(values, errors="raise").astype(float).sort_index()
    if (prices <= 0).any() or np.isinf(prices).any():
        raise ValueError(f"{name}: 가격은 유한한 양수여야 합니다.")
    # CSV에는 빈도 정보가 없으므로 다운로드와 캐시 읽기의 인덱스 형식을 통일한다.
    prices.index = pd.DatetimeIndex(prices.index.to_numpy(), name="Date")
    return prices.rename(name)


def write_daily_csv(frame: pd.DataFrame, path: Path) -> None:
    """일별 스냅샷을 같은 폴더에 완성한 뒤 원자적으로 교체한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False, mode="w",
                              encoding="utf-8", newline="")
    try:
        with temp:
            frame.to_csv(temp, date_format="%Y-%m-%d")
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def fetch_asset(
    asset: str,
    start: str = "2011-01-01",
    end: str | None = None,
    raw_dir: Path = Path("data/raw"),
    *,
    force: bool = False,
) -> pd.Series:
    """양 끝을 포함한 원천 일봉 전체를 CSV로 보관하고 계산에 쓸 한 열을 반환한다.

    캐시 키는 자산과 요청 기간이다. 같은 요청은 네트워크 없이 재현한다.
    기간 변경이나 강제 갱신 시에는 과거 배당 조정계수도 바뀔 수 있어 기간 전체를
    다시 받는다. 검증과 쓰기를 마친 파일만 원자적으로 교체한다.
    """
    symbol, field = (ASSETS | NAVER_SOURCES)[asset]
    left = pd.Timestamp(start)
    latest = last_complete_day()
    right = latest if end is None else pd.Timestamp(end)
    for day in (left, right):
        if pd.isna(day) or day.tz is not None or day != day.normalize():
            raise ValueError("시작일과 종료일은 시간대 없는 날짜로 지정하세요.")
    if left > right or right > latest:
        raise ValueError(f"기간은 시작일 ≤ 종료일 ≤ {latest.date()}여야 합니다.")
    path = Path(raw_dir) / f"{left.date()}_{right.date()}" / f"{asset}.csv"
    cached = path.is_file() and not force
    if cached:
        frame = pd.read_csv(path, index_col="Date", parse_dates=["Date"], float_precision="round_trip")
        if frame.empty:
            frame.index = pd.DatetimeIndex([], name="Date")
    else:
        # Yahoo의 period2는 배타적이고 FDR은 호스트 현지 자정으로 변환한다.
        # 양쪽 경계를 넉넉히 요청한 다음 원천 날짜로 정확히 자른다.
        frame = fdr.DataReader(symbol, str((left - ONE_DAY).date()), str((right + 2 * ONE_DAY).date()))
    if frame is None or field not in frame:
        raise ValueError(f"{asset} ({symbol}): 필수 열 {field!r}을 받을 수 없습니다.")
    frame = frame.sort_index().loc[left:right].rename_axis("Date")
    prices = _daily_series(frame[field], asset)
    # 요청이 네이버 이력보다 이르면 빈 보조 시계열을 허용한다.
    if not prices.notna().any() and not (asset in NAVER_SOURCES and prices.empty):
        raise ValueError(f"{asset} ({symbol}): {left.date()} ~ {right.date()} 구간에 유효 가격이 없습니다.")

    if not cached:
        write_daily_csv(frame, path)
    return prices


def fx_start_kst(labels: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """FDR의 UTC 날짜를 그 날짜에 시작한 런던 일봉의 한국 시각으로 복원한다."""
    london = ZoneInfo("Europe/London")
    same = labels.tz_localize(london)
    following = (labels + ONE_DAY).tz_localize(london)
    # 3월 전환 일요일에는 두 자정이 같은 UTC 날짜다. FX 월요일 봉은 뒤의 자정이다.
    next_matches = following.tz_convert("UTC").tz_localize(None).normalize() == labels
    starts = same.where(~next_matches, following)
    if not starts.tz_convert("UTC").tz_localize(None).normalize().equals(labels):
        raise ValueError("런던 자정에 해당하지 않는 USD/KRW UTC 날짜입니다.")
    return starts.tz_convert(ZoneInfo("Asia/Seoul"))


def prepare_domestic_prices(
    raw: Mapping[str, pd.Series], naver: Mapping[str, pd.Series], *, tolerance_bp: float = 3.0,
) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """네이버 거래일·수익률로 국내 가격을 보완한 원자료와 평가일별 국내 출처를 반환한다.

    두 네이버 이력이 겹치는 기간에는 네이버 거래일이나 유효 Yahoo 가격이 있는 날을
    채택한다. 그 밖에서는 Yahoo 행을 보존한다. 연속 공백의 양끝 공통 가격 사이
    수익률과 그 앞뒤의 인접 공통 관측 수익률이 각각 tolerance_bp 이내일 때만 연결한다.
    """
    if not np.isfinite(tolerance_bp) or tolerance_bp < 0:
        raise ValueError("tolerance_bp는 유한한 음이 아닌 수여야 합니다.")
    yahoo = pd.concat([_daily_series(raw[k], k) for k in KRW_ASSETS], axis=1).sort_index()
    refs = [_daily_series(naver[k], k) for k in KRW_ASSETS]
    reference = pd.concat(refs, axis=1).sort_index()
    days = yahoo.index.union(reference.index)
    if all(not s.empty for s in refs):
        left = max(s.index[0] for s in refs)
        right = min(s.index[-1] for s in refs)
        supported = reference.index.union(yahoo.dropna(how="all").index)
        days = days[(days < left) | (days > right) | days.isin(supported)]
    domestic = yahoo.reindex(days)
    sources = pd.DataFrame(np.where(domestic.notna(), "yahoo", "missing"),
                           index=days, columns=domestic.columns)
    for key in KRW_ASSETS:
        prices = domestic[key].copy()
        ref = reference[key].reindex(days)
        common = pd.DataFrame({"yahoo": prices, "naver": ref}).dropna()
        # 공통 관측일 사이의 수익률 차이. 각 공백을 독립적으로 원 Yahoo 값과 대조한다.
        changes = common.pct_change(fill_method=None)
        agrees = (changes["yahoo"] - changes["naver"]).abs() <= tolerance_bp / 10_000
        missing = prices.isna()
        for _, gap in prices[missing].groupby(prices.notna().cumsum()):
            first, last = days.get_indexer([gap.index[0], gap.index[-1]])
            if first == 0 or last + 1 == len(days) or ref.loc[gap.index].isna().any():
                continue
            before, after = days[first - 1], days[last + 1]
            if before not in common.index or after not in common.index:
                continue
            pos = common.index.get_loc(after)
            if pos < 2 or pos + 1 >= len(common) or not agrees.iloc[pos - 1:pos + 2].all():
                continue
            prices.loc[gap.index] = prices.at[before] * (ref.loc[gap.index] / ref.at[before])
            sources.loc[gap.index, key] = "naver"
        domestic[key] = prices
    return {**raw, **dict(domestic.items())}, sources


def align_prices(
    raw: Mapping[str, pd.Series], *, max_age_days: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """국내 입력의 날짜 합집합을 한국 장 마감 평가 달력으로 쓴다.

    prepare_domestic_prices의 결과를 넣으면 네이버로 확인한 거래일을 포함한다.
    국내는 D일 가격, 미국은 D보다 이른 최근 미국 거래일 종가를 쓴다.
    환율은 런던 자정을 한국 시각으로 복원한 뒤 D일 08:00(BST) 또는 09:00(GMT)
    시가를 쓴다. 당일 봉이 없으면 최근 봉을 쓴다. 미국은 거래일, 환율은 한국
    시작일부터 D까지 최대 max_age_days 달력일 이내여야 한다.

    미국 3종의 행 날짜 합집합에서 한 종목만 빠지거나 원천 값이 NaN이면
    그 공백을 보존한다. 상장 전 역채움과 기한 초과 이월도 하지 않는다.
    두 번째 반환값은 자산별 fresh(국내·환율 당일/미국 전일), carried(더 과거에서
    이월), missing(평가 불가) 행 수다. 세 수의 합은 달력의 길이다.
    """
    if not isinstance(max_age_days, int) or max_age_days < 1:
        raise ValueError("max_age_days는 1 이상의 정수여야 합니다.")
    series = {key: _daily_series(raw[key], key) for key in ASSETS}
    kr_days = series["kr_equity"].index.union(series["kr_bond"].index).sort_values()
    us_days = series["us_equity"].index.union(series["us_bond"].index).union(series["gold"].index)
    panel = pd.DataFrame(index=kr_days)
    counts = {}
    for key, prices in series.items():
        carried = 0
        if key in KRW_ASSETS:
            panel[key] = prices.reindex(kr_days)
        else:
            if key in USD_ASSETS:
                prices = prices.reindex(us_days)
                target = kr_days - ONE_DAY
                tolerance = (max_age_days - 1) * ONE_DAY
            else:
                prices.index = fx_start_kst(prices.index).tz_localize(None).normalize()
                target = kr_days
                tolerance = max_age_days * ONE_DAY
            # 행 단위 as-of 정렬은 새 행의 명시적 NaN을 이전 가격으로 덮지 않는다.
            obs = prices.to_frame("price").assign(source_day=prices.index)
            matched = obs.reindex(target, method="ffill", tolerance=tolerance)
            carried = int((matched["price"].notna() & (matched["source_day"] < target)).sum())
            panel[key] = matched["price"].to_numpy()
        missing = int(panel[key].isna().sum())
        counts[key] = {"fresh": len(kr_days) - carried - missing, "carried": carried, "missing": missing}
    return panel, pd.DataFrame.from_dict(counts, orient="index").rename_axis("asset")


def to_krw(aligned: pd.DataFrame) -> pd.DataFrame:
    """원화 평가가격 = 달러 표시 조정가격 × 원/달러 환율. 국내 종목은 원화 그대로다."""
    values = aligned.loc[:, [*KRW_ASSETS, *USD_ASSETS]].copy()
    for key in USD_ASSETS:
        values[key] = aligned[key] * aligned["usdkrw"]
    return values


def _returns(prices: pd.DataFrame, max_gap_rows: int) -> pd.DataFrame:
    for key, values in prices.items():
        valid = values.notna()
        # 상장 전에는 기준가격이 없다. 첫 가격 이후에는 아직 끝나지 않은 공백도 검사한다.
        gaps = (~valid).groupby(valid.cumsum()).cumsum()
        excessive = (gaps > max_gap_rows) & valid.cummax()
        if excessive.any():
            day = excessive[excessive].index[0]
            raise ValueError(f"{key} {day.date()}: 가격 공백이 max_gap_rows={max_gap_rows} 초과")
    return prices / prices.ffill().shift(1) - 1


def return_panels(
    aligned: pd.DataFrame, *, max_gap_rows: int = DEFAULT_MAX_GAP_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(원화 비헤지, 현지통화) 순서로 5개 투자자산의 단순수익률을 반환한다.

    현지통화 패널에서 국내 자산은 원화이고 미국 자산은 달러다(환헤지 근사).
    결측 당일은 NaN이며 다음 유효일에는 직전 유효 가격 대비 수익률을 기록한다.
    원화 가격은 환산 후 유효일을 판정한다. 첫 가격 이후 연속 결측 평가행이
    max_gap_rows개를 넘으면 ValueError를 낸다. 상장 전 행은 세지 않는다.
    """
    if not isinstance(max_gap_rows, int) or max_gap_rows < 0:
        raise ValueError("max_gap_rows는 0 이상의 정수여야 합니다.")
    krw = to_krw(aligned)
    local = aligned.loc[:, krw.columns]
    return _returns(krw, max_gap_rows), _returns(local, max_gap_rows)
