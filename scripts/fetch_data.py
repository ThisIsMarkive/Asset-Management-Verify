"""자산 가격과 국내 보조 시세를 수집하고 평가일별 출처 및 결측을 보고한다."""

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from amv.data import (
    ASSETS, DEFAULT_MAX_GAP_ROWS, KRW_ASSETS, STUDY_START, align_prices, fetch_asset, last_complete_day,
    prepare_domestic_prices, return_panels, to_krw, write_daily_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2011-01-01", help="시작일 (포함)")
    parser.add_argument("--end", default=str(last_complete_day().date()), help="종료일 (포함, 기본 UTC 어제)")
    parser.add_argument("--force", action="store_true", help="같은 기간의 캐시도 다시 수집")
    parser.add_argument("--max-gap-rows", type=int, default=DEFAULT_MAX_GAP_ROWS,
                        help="허용할 연속 결측 평가행 수 (기본 %(default)s)")
    args = parser.parse_args()
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw = {}
    print(f"요청 기간 {args.start} ~ {args.end}")
    print("| 자산 | FDR 심볼 | 가격 열 | 첫 유효일 | 마지막 유효일 | 원천 행 | 가격 결측 |")
    print("|---|---|---|---|---|---:|---:|")
    for key, (symbol, field) in ASSETS.items():
        start = args.start
        if key == "usdkrw":
            # 요청 첫날이 BST이면 당일 시가의 FDR 표기가 조회 범위 앞에 있다.
            london_open = pd.Timestamp(start).tz_localize(ZoneInfo("Europe/London"))
            start = str(london_open.tz_convert("UTC").date())
        s = fetch_asset(key, start, args.end, raw_dir, force=args.force)
        raw[key] = s
        print(f"| {key} | {symbol} | {field} | {s.first_valid_index().date()} | "
              f"{s.last_valid_index().date()} | {len(s)} | {s.isna().sum()} |", flush=True)
    naver = {k: fetch_asset(f"{k}_naver", args.start, args.end, raw_dir, force=args.force)
             for k in KRW_ASSETS}
    prepared, sources = prepare_domestic_prices(raw, naver)
    panel, report = align_prices(prepared)
    krw, _ = return_panels(panel, max_gap_rows=args.max_gap_rows)
    period = f"{pd.Timestamp(args.start).date()}_{pd.Timestamp(args.end).date()}"
    write_daily_csv(sources, raw_dir.parent / "cache" / period / "domestic_sources.csv")
    print(f"\n한국 평가일 {len(panel)}행")
    print(report.to_string())
    bridged = (krw.notna() & to_krw(panel).shift().isna()).loc[STUDY_START:]
    filled = sources.loc[STUDY_START:].eq("naver")
    print(f"\n{STUDY_START.date()} 이후 원화 5자산 기준")
    print(f"NaN 수익률 행 수 {krw.loc[STUDY_START:].isna().any(axis=1).sum()}")
    print(f"공백 가로지른 수익률 행 수 {bridged.any(axis=1).sum()}")
    print(f"네이버 보충 행 수 {filled.any(axis=1).sum()} (종목·날짜 {filled.sum().sum()}건)")


if __name__ == "__main__":
    main()
