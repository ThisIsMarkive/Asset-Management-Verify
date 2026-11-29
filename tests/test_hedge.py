from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from amv.data import KRW_ASSETS, USD_ASSETS, return_panels
from amv.hedge import hedged_panel
from amv.rates import align_rates, fetch_rates


@pytest.fixture
def aligned():
    dates = pd.to_datetime(["2023-01-27", "2023-01-30", "2023-01-31", "2023-02-01", "2023-02-02"])
    return pd.DataFrame({
        "kr_equity": [80, 81, np.nan, 82, 84], "kr_bond": [100, 99, 98, 99, 100],
        "us_equity": [100, 105, 110, 115, 120], "us_bond": [80, 79, 80, np.nan, 85],
        "gold": [40, 41, 40, 42, 41], "usdkrw": [1210, 1200, np.nan, 1230, 1225],
    }, index=dates, dtype=float)


def test_zero_cost_full_hedge_equals_local_panel(aligned):
    _, local = return_panels(aligned)
    pd.testing.assert_frame_equal(hedged_panel(aligned, None, 1, cost="none"), local, check_exact=True)


@pytest.mark.parametrize("cost", ["cip", "none"])
def test_zero_hedge_equals_krw_panel(aligned, cost):
    krw, _ = return_panels(aligned)
    pd.testing.assert_frame_equal(hedged_panel(aligned, None, 0, cost=cost), krw, check_exact=True)


def test_one_year_cip_uses_calendar_days_and_catches_up_after_missing_price():
    dates = pd.bdate_range("2022-01-03", "2023-01-03")
    prices = pd.DataFrame(100.0, index=dates, columns=[*KRW_ASSETS, *USD_ASSETS, "usdkrw"])
    prices.loc["2022-01-07", "gold"] = np.nan
    rates = pd.DataFrame({"krw": 1.0, "usd": 3.0}, index=dates)
    result = hedged_panel(prices, rates, 1)
    # 금요일 가격이 없으면 목~월의 4일분. 다른 종목은 금~월의 3일분이다.
    assert np.isnan(result.at["2022-01-07", "gold"])
    assert result.at["2022-01-10", "gold"] == pytest.approx(-0.02 * 4 / 365)
    assert result.at["2022-01-10", "us_equity"] == pytest.approx(-0.02 * 3 / 365)
    np.testing.assert_allclose(result[list(USD_ASSETS)].sum(), -0.02)
    np.testing.assert_allclose(result[list(KRW_ASSETS)].iloc[1:], 0)


def test_rate_alignment_uses_previous_calendar_month_without_lookahead():
    monthly = pd.DataFrame({"krw": [1., 2., 9.], "usd": [3., 4., 8.]},
                           index=pd.to_datetime(["2022-12-01", "2023-01-01", "2023-03-01"]))
    days = pd.to_datetime(["2022-12-30", "2023-01-02", "2023-01-31", "2023-02-01",
                           "2023-02-24", "2023-03-02", "2023-04-03"])
    expected = pd.DataFrame({"krw": [np.nan, 1, 1, 2, 2, np.nan, 9],
                             "usd": [np.nan, 3, 3, 4, 4, np.nan, 8]}, index=days)
    pd.testing.assert_frame_equal(align_rates(monthly, days), expected)


@pytest.mark.parametrize("cost", ["cip", "none"])
def test_half_hedge_is_linear_over_same_valuation_interval(aligned, cost):
    rates = pd.DataFrame({"krw": 3., "usd": 5.}, index=aligned.index)
    rates.iloc[-2:, 0] = 6.
    mixed = hedged_panel(aligned, rates, 0.5, cost=cost)
    krw, local = return_panels(aligned)
    full = hedged_panel(aligned, rates, 1, cost=cost)
    # 환율·달러 가격이 연속으로 있는 종목과 날짜에서는 두 끝점의 산술평균이다.
    np.testing.assert_allclose(mixed.iloc[1], (krw.iloc[1] + full.iloc[1]) / 2)
    pd.testing.assert_frame_equal(mixed[list(KRW_ASSETS)], local[list(KRW_ASSETS)])
    pd.testing.assert_frame_equal(mixed.isna(), krw.isna())
    # 1/31 환율 결측. 2/1에는 두 다리 모두 1/30부터의 수익과 각 구간 금리차를 사용한다.
    carry = (-0.02 + 0.01) / 365 if cost == "cip" else 0.0
    expected = 0.5 * ((115 / 105 - 1) + carry) + 0.5 * (115 * 1230 / (105 * 1200) - 1)
    assert mixed.at["2023-02-01", "us_equity"] == pytest.approx(expected)


def test_missing_cip_rate_fails_instead_of_postponing_or_waiving_cost(aligned):
    rates = pd.DataFrame({"krw": 1., "usd": 3.}, index=aligned.index).drop(aligned.index[2])
    with pytest.raises(ValueError, match="2023-01-31"):
        hedged_panel(aligned, rates, 1)


def test_fred_download_and_cache_without_network(tmp_path):
    ids = ["IR3TIB01KRM156N", "TB3MS"]
    dates = pd.date_range("2022-12-01", periods=2, freq="MS", name="DATE")
    raw = pd.DataFrame([[1.25, 3.], [1.5, 3.5]], index=dates, columns=ids)
    with patch("amv.rates.fdr.DataReader", return_value=raw) as reader:
        first = fetch_rates("2023-01-02", "2023-02-28", raw_dir=tmp_path)
        second = fetch_rates("2023-01-02", "2023-02-28", raw_dir=tmp_path)
    reader.assert_called_once_with("FRED:" + ",".join(ids), "2022-12-01", "2023-01-01")
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert list(first.columns) == ["krw", "usd"]
    np.testing.assert_allclose(first, raw)
    with patch("amv.rates.fdr.DataReader", return_value=raw.iloc[:1]):
        with pytest.raises(ValueError):
            fetch_rates("2023-01-02", "2023-02-28", raw_dir=tmp_path, force=True)
    pd.testing.assert_frame_equal(fetch_rates("2023-01-02", "2023-02-28", raw_dir=tmp_path), first)
