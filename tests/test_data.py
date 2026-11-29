from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from amv.data import KRW_ASSETS, USD_ASSETS, align_prices, fetch_asset, fx_start_kst
from amv.data import prepare_domestic_prices, return_panels, to_krw


def series(days, values):
    return pd.Series(values, index=pd.to_datetime(days), dtype=float)


@pytest.fixture
def prices():
    domestic = series(["2024-01-04", "2024-01-05"], [200, 204])
    overseas = series(["2024-01-03", "2024-01-04"], [100, 110])
    return {
        "kr_equity": domestic,
        "kr_bond": domestic * 2,
        "us_equity": overseas,
        "us_bond": overseas * 2,
        "gold": overseas * 3,
        "usdkrw": series(["2024-01-04", "2024-01-05"], [1000, 1050]),
    }


def test_foreign_and_domestic_returns(prices):
    aligned, _ = align_prices(prices)
    krw, local = return_panels(aligned)
    foreign = ["us_equity", "us_bond", "gold"]
    expected = (1 + 0.10) * (1 + 0.05) - 1
    np.testing.assert_allclose(krw.iloc[1][foreign], expected)
    np.testing.assert_allclose(local.iloc[1][foreign], 0.10)
    np.testing.assert_allclose(krw.iloc[1][["kr_equity", "kr_bond"]], 0.02)
    pd.testing.assert_frame_equal(krw[["kr_equity", "kr_bond"]], local[["kr_equity", "kr_bond"]])
    assert list(krw.columns) == list(local.columns) == ["kr_equity", "kr_bond", *foreign]
    assert krw.iloc[0].isna().all()


def test_us_friday_close_and_sunday_fx_open_at_korean_monday_close(prices):
    prices["kr_equity"] = series(["2024-06-07", "2024-06-10"], [200, 201])
    prices["kr_bond"] = prices["kr_equity"]
    for key in ("us_equity", "us_bond", "gold"):
        prices[key] = series(["2024-06-06", "2024-06-07", "2024-06-10"], [98, 100, 999])
    prices["usdkrw"] = series(["2024-06-06", "2024-06-09", "2024-06-10"], [1200, 1300, 9000])
    aligned, _ = align_prices(prices)
    assert list(to_krw(aligned)["us_equity"]) == [98 * 1200, 100 * 1300]


def test_fx_start_kst_at_both_london_clock_changes():
    labels = pd.to_datetime(["2024-03-29", "2024-03-31", "2024-04-01",
                             "2024-10-24", "2024-10-28", "2024-10-29"])
    expected = pd.to_datetime(["2024-03-29 09:00", "2024-04-01 08:00", "2024-04-02 08:00",
                               "2024-10-25 08:00", "2024-10-28 09:00", "2024-10-29 09:00"])
    pd.testing.assert_index_equal(fx_start_kst(labels), expected.tz_localize(ZoneInfo("Asia/Seoul")))
    with pytest.raises(ValueError, match="UTC"):
        fx_start_kst(pd.to_datetime(["2024-10-27"]))  # 이날 UTC 날짜에 해당하는 런던 자정이 없다.


def test_fx_alignment_and_age_across_transitions(prices):
    days = ["2024-03-29", "2024-04-01", "2024-04-02", "2024-04-05",
            "2024-04-08", "2024-10-25", "2024-10-28", "2024-10-29"]
    for key in KRW_ASSETS:
        prices[key] = series(days, [200] * len(days))
    prices["usdkrw"] = series(["2024-03-28", "2024-03-29", "2024-03-31",
                               "2024-10-24", "2024-10-28", "2024-10-29"], [1, 2, 3, 4, 5, 6])
    aligned, report = align_prices(prices)
    np.testing.assert_allclose(aligned["usdkrw"], [2, 3, 3, 3, np.nan, 4, 5, 6])
    assert report.loc["usdkrw"].tolist() == [5, 2, 1]


def test_fresh_fx_and_regular_us_close_lag_throughout_year(prices):
    days = pd.bdate_range("2024-01-01", "2024-12-31")
    # 휴장·주말 이월이 없는 화~금 정규장 관측의 시차만 비교한다.
    days = days[days.weekday > 0]
    previous = days - pd.Timedelta(days=1)
    closes = (previous + pd.Timedelta(hours=16)).tz_localize(ZoneInfo("America/New_York"))
    labels = days.tz_localize(ZoneInfo("Europe/London")).tz_convert("UTC").tz_localize(None).normalize()
    ids = np.arange(1, len(days) + 1)
    for key in KRW_ASSETS:
        prices[key] = series(days, ids)
    for key in USD_ASSETS:
        prices[key] = series(previous, ids)
    prices["usdkrw"] = series(labels, ids)
    aligned, _ = align_prices(prices)
    np.testing.assert_array_equal(aligned["us_equity"], ids)
    np.testing.assert_array_equal(aligned["usdkrw"], ids)
    hours = (fx_start_kst(labels) - closes) / pd.Timedelta(hours=1)
    assert set(hours) == {3, 4}


def test_mixed_holidays_listing_and_four_calendar_day_limit(prices):
    kr_days = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-10",
                              "2024-01-11", "2024-01-12", "2024-01-15", "2024-01-16"])
    prices["kr_equity"] = series(kr_days, range(100, 108))
    prices["kr_bond"] = prices["kr_equity"].iloc[2:]
    us = series(["2024-01-04", "2024-01-09", "2024-01-15"], [10, 20, 30])
    for key in ("us_equity", "us_bond", "gold", "usdkrw"):
        prices[key] = us
    aligned, report = align_prices(prices)
    assert list(aligned.index) == list(kr_days)
    # 8일은 4일 시세를 허용하고, 15일은 6일 지난 9일 시세를 거부한다.
    np.testing.assert_allclose(aligned["us_equity"], [np.nan, 10, 10, 20, 20, 20, np.nan, 30])
    assert aligned["kr_bond"].isna().tolist() == [True, True] + [False] * 6
    assert report.loc["us_equity", ["carried", "missing"]].tolist() == [3, 2]
    assert report.loc["kr_bond", "missing"] == 2
    krw, local = return_panels(aligned)
    assert pd.isna(krw.at["2024-01-15", "us_equity"])
    assert krw.at["2024-01-16", "us_equity"] == pytest.approx(30 * 30 / (20 * 20) - 1)
    assert local.at["2024-01-16", "us_equity"] == pytest.approx(30 / 20 - 1)


@pytest.mark.parametrize("remove_row", [True, False])
def test_us_peer_session_gap_and_explicit_null_are_preserved(prices, remove_row):
    s = prices["us_equity"].copy()
    s.iloc[-1] = np.nan
    prices["us_equity"] = s.dropna() if remove_row else s
    aligned, _ = align_prices(prices)
    assert pd.isna(aligned.at["2024-01-05", "us_equity"])
    assert aligned.at["2024-01-05", "us_bond"] == 220


def test_missing_fx_only_invalidates_unhedged_foreign_returns(prices):
    prices["usdkrw"].iloc[-1] = np.nan
    aligned, report = align_prices(prices)
    krw, local = return_panels(aligned)
    assert report.at["usdkrw", "missing"] == 1
    assert pd.isna(krw.at["2024-01-05", "gold"])
    assert local.at["2024-01-05", "gold"] == pytest.approx(0.10)
    assert krw.at["2024-01-05", "kr_equity"] == pytest.approx(0.02)


def test_gap_returns_preserve_price_ratio_in_both_currencies(prices):
    days = pd.bdate_range("2024-01-04", periods=6)
    aligned = pd.DataFrame({k: np.arange(100., 106.) for k in prices}, index=days)
    aligned.loc[days[1:3], "kr_equity"] = np.nan
    aligned.loc[days[1], "usdkrw"] = np.nan
    aligned.loc[days[2], "gold"] = np.nan
    krw, local = return_panels(aligned, max_gap_rows=2)
    assert krw.loc[days[1:3], ["kr_equity", "gold"]].isna().all().all()
    assert krw.at[days[3], "kr_equity"] == pytest.approx(103 / 100 - 1)
    assert krw.at[days[3], "gold"] == pytest.approx((103 / 100) ** 2 - 1)
    assert local.at[days[3], "gold"] == pytest.approx(103 / 101 - 1)
    for returns, levels in [(krw, to_krw(aligned)), (local, aligned[local.columns])]:
        np.testing.assert_allclose((1 + returns).prod(), levels.iloc[-1] / levels.iloc[0])


@pytest.mark.parametrize("trailing", [False, True])
def test_gap_limit_counts_evaluation_rows_after_listing(prices, trailing):
    days = pd.bdate_range("2024-01-04", periods=8)
    aligned = pd.DataFrame(100., columns=list(prices), index=days)
    aligned.loc[days[:3], "kr_bond"] = np.nan
    aligned.loc[days[4:7], "kr_bond"] = np.nan
    if trailing:
        aligned = aligned.iloc[:-1]
    with pytest.raises(ValueError, match=r"kr_bond .*max_gap_rows=2"):
        return_panels(aligned, max_gap_rows=2)
    krw, _ = return_panels(aligned, max_gap_rows=3)
    assert krw["kr_bond"].notna().sum() == (0 if trailing else 1)


def test_naver_gap_link_calendar_and_row_sources(tmp_path):
    days = pd.bdate_range("2024-01-02", periods=9)
    base = series(days, [100, 101, 102, 103, 104, 105, 106, 107, 108])
    # 3번 행은 휴장, 4번은 Yahoo 행 누락, 5번은 Yahoo 가격 결측이다.
    yahoo = base.drop(days[4])
    yahoo.loc[days[[0, 3, 5]]] = np.nan
    raw = {k: yahoo.copy() for k in KRW_ASSETS}
    naver_response = (2 * base).drop(days[[0, 3]]).to_frame("Close")
    with patch("amv.data.fdr.DataReader", return_value=naver_response) as reader:
        naver = {k: fetch_asset(f"{k}_naver", str(days[0].date()), str(days[-1].date()), tmp_path)
                 for k in KRW_ASSETS}
        assert [c.args[0] for c in reader.call_args_list] == ["069500", "148070"]
    prepared, sources = prepare_domestic_prices(raw, naver)
    for key in KRW_ASSETS:
        assert days[3] not in prepared[key].index
        assert pd.isna(prepared[key].at[days[0]])  # 네이버 시작 전 Yahoo 결측 행 보존
        assert prepared[key].loc[days[4:6]].tolist() == pytest.approx([104, 105])
        assert sources[key].tolist() == ["missing", "yahoo", "yahoo", "naver", "naver",
                                         "yahoo", "yahoo", "yahoo"]
        assert pd.isna(raw[key].at[days[5]])


@pytest.mark.parametrize("bad_day", [0, 1, 3, 4])
def test_naver_link_rejects_incompatible_or_missing_reference(bad_day):
    days = pd.bdate_range("2024-01-02", periods=5)
    yahoo = series(days, [100, 100, np.nan, 100, 100])
    raw = {k: yahoo for k in KRW_ASSETS}
    naver = {k: series(days, [90, 90, 91, 90, 90]) for k in KRW_ASSETS}
    naver["kr_equity"].iloc[bad_day] = 95
    naver["kr_bond"].iloc[2] = np.nan
    prepared, sources = prepare_domestic_prices(raw, naver)
    assert sources.loc[days[2]].tolist() == ["missing", "missing"]
    for key in KRW_ASSETS:
        assert pd.isna(prepared[key].at[days[2]])


def test_request_before_naver_history_roundtrips_empty_reference(tmp_path, prices):
    empty = pd.DataFrame({"Close": []}, index=pd.DatetimeIndex([], name="Date"))
    with patch("amv.data.fdr.DataReader", return_value=empty) as reader:
        args = ("kr_equity_naver", "2012-01-01", "2012-01-31", tmp_path)
        reference = fetch_asset(*args)
        pd.testing.assert_series_equal(fetch_asset(*args), reference)
        assert reader.call_count == 1
    prepared, sources = prepare_domestic_prices(prices, dict.fromkeys(KRW_ASSETS, reference))
    for key in KRW_ASSETS:
        pd.testing.assert_series_equal(prepared[key], prices[key], check_names=False)
        assert sources[key].eq("yahoo").all()


@pytest.mark.parametrize(("asset", "symbol", "column"), [
    ("kr_equity", "YAHOO:069500.KS", "Adj Close"),
    ("kr_bond", "YAHOO:148070.KS", "Adj Close"),
    ("us_equity", "YAHOO:SPY", "Adj Close"),
    ("us_bond", "YAHOO:IEF", "Adj Close"),
    ("gold", "YAHOO:GLD", "Adj Close"),
    ("usdkrw", "USD/KRW", "Open"),
    ("kr_equity_naver", "069500", "Close"),
    ("kr_bond_naver", "148070", "Close"),
])
def test_cache_roundtrip_refresh_and_date_bounds(tmp_path, asset, symbol, column):
    frame = pd.DataFrame({"Open": [80, 90, 99], "Close": [100, 101, 102],
                          "Adj Close": [60, 70, 75]}, index=pd.date_range("2024-01-03", periods=3))
    args = (asset, "2024-01-03", "2024-01-04", tmp_path)
    with patch("amv.data.fdr.DataReader", return_value=frame) as reader:
        first = fetch_asset(*args)
        pd.testing.assert_series_equal(first, fetch_asset(*args))
        assert reader.call_count == 1
        assert reader.call_args.args[0] == symbol
        assert list(first) == frame[column].iloc[:2].tolist()
        reader.return_value = frame * 2
        pd.testing.assert_series_equal(fetch_asset(*args, force=True), first * 2)
        assert reader.call_count == 2
        other = fetch_asset(asset, "2024-01-04", "2024-01-05", tmp_path)
        assert list(other) == (frame[column].iloc[1:] * 2).tolist()
        assert reader.call_count == 3
    assert len(list(tmp_path.rglob("*.csv"))) == 2


def test_failed_refresh_keeps_prior_adjusted_prices(tmp_path):
    args = ("us_equity", "2024-01-03", "2024-01-04", tmp_path)
    frame = pd.DataFrame({"Adj Close": [40, 41]}, index=pd.date_range("2024-01-03", periods=2))
    with patch("amv.data.fdr.DataReader", return_value=frame) as reader:
        previous = fetch_asset(*args)
        reader.return_value = frame.rename(columns={"Adj Close": "Close"})
        with pytest.raises(ValueError, match="Adj Close"):
            fetch_asset(*args, force=True)
        pd.testing.assert_series_equal(fetch_asset(*args), previous)
