"""고정 가격·금리 캐시로 일별 NAV와 평가 구간 CIP 순 CAGR을 독립 장부와 대조한다."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from amv.data import STUDY_START, return_panels
from amv.engine import run_backtest
from amv.hedge import hedged_panel
from amv.metrics import summarize_backtest
from amv.rates import FRED_SERIES, align_rates
from amv.strategies import EqualWeight, FixedWeights
from run_engine_check import CACHE, cached_aligned_prices
from run_strategies import SPLIT

# 합성 테스트의 독립 장부와 헤지 루프를 실데이터에도 그대로 사용한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_crosscheck import BALANCED, EQUAL, ledger_nav, reference_hedge_panel


def main() -> None:
    prices = cached_aligned_prices()
    rate_file = CACHE.parent / "2010-12-01_2026-10-01" / "fred_3m_rates.csv"
    monthly = pd.read_csv(rate_file, index_col="Date", parse_dates=["Date"],
                          float_precision="round_trip").rename(columns=FRED_SERIES)
    unhedged, _ = return_panels(prices)
    reference = reference_hedge_panel(prices, monthly, 0).loc[STUDY_START:]
    differences = []
    print("| 대조 대상 | 평가일 수 | 엔진 | 독립 장부 | 최대 절대차 |")
    print("|---|---:|---:|---:|---:|")
    for label, strategy, weights in [("60/40", FixedWeights(), BALANCED), ("동일가중", EqualWeight(), EQUAL)]:
        actual = run_backtest(unhedged, strategy, rebalance="M", cost_bps=10).daily["nav"]
        expected = ledger_nav(reference, weights, cost_bps=10)
        pd.testing.assert_index_equal(actual.index, expected.index)
        diff = np.max(np.abs(actual.to_numpy() - expected.to_numpy()))
        differences.append(diff)
        print(f"| {label} 비헤지 일별 NAV | {len(expected)} | {actual.iloc[-1]:.12f} | "
              f"{expected.iloc[-1]:.12f} | {diff:.6e} |")

    full_cip = hedged_panel(prices, align_rates(monthly, prices.index), 1, cost="cip")
    result = run_backtest(full_cip, FixedWeights(), rebalance="M", cost_bps=10, split_date=SPLIT)
    stats = summarize_backtest(result, "out_of_sample")
    reference_cip = reference_hedge_panel(prices, monthly, 1)
    nav = ledger_nav(reference_cip.loc[STUDY_START:], BALANCED, cost_bps=10)
    base = nav.index[nav.index < SPLIT][-1]
    evaluation = nav.loc[SPLIT:]
    growth = evaluation.iloc[-1] / nav.at[base]
    expected_cagr = growth ** (365.25 / (evaluation.index[-1] - base).days) - 1
    actual_cagr = stats["net_cagr"]
    diff = abs(actual_cagr - expected_cagr)
    differences.append(diff)
    print(f"| 주식 60% · 100% CIP 평가 구간 순 CAGR | {len(evaluation)} | {actual_cagr:.12%} | "
          f"{expected_cagr:.12%} | {diff:.6e} |")
    if not all(value <= 1e-12 for value in differences):
        raise SystemExit("교차검증 실패. 최대 절대차의 허용치는 1e-12입니다.")


if __name__ == "__main__":
    main()
