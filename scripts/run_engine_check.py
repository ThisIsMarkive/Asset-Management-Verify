"""저장된 원자료 캐시로 월간 백테스트를 재현하고 Markdown 표를 출력한다."""

from pathlib import Path

import pandas as pd

from amv.data import ASSETS, KRW_ASSETS, NAVER_SOURCES, align_prices, prepare_domestic_prices, return_panels
from amv.engine import fixed_weights, run_backtest


CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "2011-01-01_2026-11-18"


def cached_aligned_prices() -> pd.DataFrame:
    # 고정 스냅샷의 필요한 열만 읽는다. 파일이 없으면 해당 경로에서 FileNotFoundError가 난다.
    series = {}
    for key, (_, column) in (ASSETS | NAVER_SOURCES).items():
        frame = pd.read_csv(CACHE / f"{key}.csv", usecols=["Date", column], index_col="Date",
                            parse_dates=["Date"], float_precision="round_trip")
        series[key] = frame[column]
    domestic = {key: series[f"{key}_naver"] for key in KRW_ASSETS}
    prepared, _ = prepare_domestic_prices({key: series[key] for key in ASSETS}, domestic)
    aligned, _ = align_prices(prepared)
    return aligned


def cached_krw_returns() -> pd.DataFrame:
    krw, _ = return_panels(cached_aligned_prices())
    return krw


def main() -> None:
    returns = cached_krw_returns()
    balanced = dict.fromkeys(returns.columns, 0.0)
    balanced.update(kr_equity=0.6, kr_bond=0.4)
    equal = dict.fromkeys(returns.columns, 1 / len(returns.columns))
    print("| 월간 배분 | 비용률 | 전체 최종 NAV | 학습 최종 NAV | 평가 최종 NAV | "
          "총 회전율 | 총 비용 | 체결 횟수 | 미룬 체결 수 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, weights, bps in [("국내 60/40", balanced, 0), ("국내 60/40", balanced, 10),
                               ("5자산 동일가중", equal, 10)]:
        result = run_backtest(returns, fixed_weights(weights), rebalance="M", cost_bps=bps,
                              split_date="2019-01-01")
        daily = result.daily
        train_nav = result.sample("in_sample")["nav"].iloc[-1]
        test_nav = result.sample("out_of_sample")["nav"].iloc[-1]
        filled = result.events["execution_date"].notna().sum()
        delayed = (result.events["delay_count"] > 0).sum()
        print(f"| {name} | {bps} bp | {daily['nav'].iloc[-1]:.6f} | {train_nav:.6f} | {test_nav:.6f} | "
              f"{daily['turnover'].sum():.4%} | {daily['cost'].sum():.4%} | {filled} | {delayed} |")


if __name__ == "__main__":
    main()
