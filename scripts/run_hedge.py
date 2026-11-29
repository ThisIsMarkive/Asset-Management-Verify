"""고정 가격 스냅샷과 직전 월 한·미 금리로 환헤지 비교표를 생성한다."""

from pathlib import Path

import pandas as pd

from amv import metrics
from amv.data import STUDY_START, return_panels
from amv.engine import run_backtest
from amv.hedge import hedged_panel
from amv.rates import align_rates, fetch_rates
from amv.strategies import FixedWeights
from run_engine_check import CACHE, cached_aligned_prices
from run_strategies import SPLIT, run_strategies


ROOT = Path(__file__).resolve().parents[1]
PANELS = {"unhedged_krw": (0, "none"), "half_cip": (0.5, "cip"),
          "full_cip": (1, "cip"), "full_no_cost": (1, "none")}
SAMPLES = {"out_of_sample": SPLIT, "full": STUDY_START}
FIELDS = ["first_date", "last_date", "previous_date", "row_count", "net_cagr", "net_volatility",
          "net_sharpe", "net_mdd", "mdd_peak", "mdd_trough", "recovery_date", "worst_year_return",
          "worst_year_start", "worst_year_end"]


def portfolio_tables(aligned, rates):
    rows = {sample: [] for sample in SAMPLES}
    base = aligned.index[aligned.index < STUDY_START][-1]
    for key, (ratio, cost) in PANELS.items():
        panel = hedged_panel(aligned, rates, ratio, cost)
        # FixedWeights의 기본 주식 비중은 60%다. 추가하는 독립 경로는 40% 하나다.
        fixed40 = run_backtest(panel, FixedWeights(equity_share=0.4), split_date=SPLIT,
                               rebalance="M", cost_bps=10)
        results = {"FixedWeights40": fixed40}
        for name, result, _ in run_strategies(panel, include_lw=False):
            results[name] = result
        for name, result in results.items():
            for sample, records in rows.items():
                stats = metrics.summarize_backtest(result, sample, previous_date=base, rf=0)
                records.append({"strategy": name, "panel": key, **{k: stats[k] for k in FIELDS}})
        print(f"{key}  {len(results)}개 전략 완료", flush=True)
    return {s: pd.DataFrame(records).sort_values("strategy", kind="stable", ignore_index=True)
            for s, records in rows.items()}


def annual_costs(monthly, first, last):
    # 각 연도의 관측 가능한 달력일에 연율 금리차를 평균한다. 마지막 해는 종료일까지다.
    calendar = pd.date_range(first, last, freq="D")
    rates = align_rates(monthly, calendar)
    if rates.isna().any().any():
        raise ValueError("연평균 계산에 필요한 직전 월 금리가 없습니다.")
    grouped = rates.groupby(calendar.year)
    means = grouped.mean().rename(columns={"krw": "krw_pct", "usd": "usd_pct"})
    means["cost_pp"] = means["usd_pct"] - means["krw_pct"]
    means["calendar_days"] = grouped.size()
    return means.rename_axis("year").reset_index()


def market_tables(aligned):
    krw, local = return_panels(aligned)
    # 한 평가행 길이의 주가·환율 변화율이 모두 측정된 쌍만 상관과 하위 분위수에 쓴다.
    paired = aligned[["kr_equity", "usdkrw"]].pct_change(fill_method=None).dropna()
    fx_rows, spy_rows = [], []
    for sample, start in SAMPLES.items():
        obs = paired.loc[start:]
        cutoff = obs.kr_equity.quantile(0.05)
        tail = obs.loc[obs.kr_equity <= cutoff]
        fx_rows.append({"sample": sample, "pair_count": len(obs), "correlation": obs.kr_equity.corr(obs.usdkrw),
                        "equity_q05": cutoff, "tail_count": len(tail), "tail_mean_fx_return": tail.usdkrw.mean()})
        base = aligned.index[aligned.index < start][-1]
        for currency, panel in (("KRW", krw), ("USD", local)):
            # 단일자산 지표와 같이 공백일 NAV는 유지하고 다음 평가 가능일에 누적 변동을 잡는다.
            spy = panel.loc[start:, "us_equity"].fillna(0.0)
            dd = metrics.max_drawdown(spy, previous_date=base)
            spy_rows.append({"sample": sample, "currency": currency,
                             "volatility": metrics.annualized_volatility(spy, previous_date=base),
                             "mdd": dd.value, "peak": dd.peak, "trough": dd.trough, "recovery": dd.recovery})
    return pd.DataFrame(fx_rows), pd.DataFrame(spy_rows)


def markdown_table(frame, fields):
    # CSV는 원정밀도, 문서만 지정한 단위와 소수 자릿수로 표시한다.
    display = {}
    for key, label, fmt in fields:
        display[label] = [format(v, fmt) if pd.notna(v) else "—" for v in frame[key]]
    return pd.DataFrame(display).to_markdown(index=False, disable_numparse=True)


def write_tables(portfolios, costs, fx, spy):
    sections = ["# 환헤지 비교표", "[금리 출처·패널·지표 정의](hedge_notes.md)"]
    for sample, title in (("out_of_sample", "평가 구간"), ("full", "전체 구간 · 참고")):
        frame = portfolios[sample]
        sections.extend([f"## {title}", f"{frame.first_date.iloc[0]:%Y-%m-%d} ~ "
                         f"{frame.last_date.iloc[0]:%Y-%m-%d} · {frame.row_count.iloc[0]:,}개 평가일",
                         markdown_table(frame, [
                             ("strategy", "대상", ""), ("panel", "패널", ""), ("net_cagr", "순 CAGR", ".2%"),
                             ("net_volatility", "연 변동성", ".2%"), ("net_sharpe", "샤프", ".3f"),
                             ("net_mdd", "MDD", ".2%"), ("mdd_peak", "고점", "%Y-%m-%d"),
                             ("mdd_trough", "저점", "%Y-%m-%d"), ("recovery_date", "회복", "%Y-%m-%d"),
                             ("worst_year_return", "최악 1년", ".2%")])])
    sections.extend(["## 연도별 적용 금리와 헤지 비용", markdown_table(costs, [
        ("year", "연도", "d"), ("krw_pct", "원화(%)", ".3f"), ("usd_pct", "달러(%)", ".3f"),
        ("cost_pp", "연평균 헤지 비용(%p)", "+.3f"), ("calendar_days", "달력일", "d")]),
        "## 원/달러와 국내주식", markdown_table(fx, [
            ("sample", "구간", ""), ("pair_count", "공통 일수", "d"), ("correlation", "상관", ".4f"),
            ("equity_q05", "국내주식 5% 경계", ".3%"), ("tail_count", "하위 일수", "d"),
            ("tail_mean_fx_return", "하위일 평균 환율 변화", "+.3%")]),
        "## SPY 표시통화별 위험", markdown_table(spy, [
            ("sample", "구간", ""), ("currency", "표시통화", ""), ("volatility", "연 변동성", ".2%"),
            ("mdd", "MDD", ".2%"), ("peak", "고점", "%Y-%m-%d"), ("trough", "저점", "%Y-%m-%d"),
            ("recovery", "회복", "%Y-%m-%d")])])
    (ROOT / "docs" / "hedge_tables.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    aligned = cached_aligned_prices()
    first, last = CACHE.name.split("_")
    monthly = fetch_rates(first, last, raw_dir=CACHE.parent)
    portfolios = portfolio_tables(aligned, align_rates(monthly, aligned.index))
    costs = annual_costs(monthly, first, last)
    fx, spy = market_tables(aligned)
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    for key, frame in {**portfolios, "annual_cost": costs, "fx_equity": fx, "spy": spy}.items():
        frame.to_csv(destination / f"hedge_{key}.csv", index=False, date_format="%Y-%m-%d")
    write_tables(portfolios, costs, fx, spy)


if __name__ == "__main__":
    main()
