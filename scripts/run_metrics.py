"""고정 원화 캐시를 사용해 구간별 지표 CSV와 성과지표 문서를 재생성한다."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from amv.data import STUDY_START
from amv.metrics import (annualized_volatility, cagr, max_drawdown, sharpe_ratio,
                         stationary_bootstrap_sharpe_difference, summarize, summarize_backtest, worst_year)
from run_engine_check import CACHE, cached_krw_returns
from run_strategies import SPLIT, run_strategies


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {"out_of_sample": "평가", "in_sample": "학습", "full": "전체"}
END_DATES = ("2025-12-31", "2026-06-19")
ASSET_NAMES = {"kr_equity": "국내주식 (069500)", "kr_bond": "국내채권 (148070)",
               "us_equity": "미국주식 (SPY)", "us_bond": "미국채권 (IEF)", "gold": "금 (GLD)"}


def date_pair(row, start, end):
    if pd.isna(row[start]) or pd.isna(row[end]):
        return "—"
    return f"{row[start]:%Y-%m-%d} → {row[end]:%Y-%m-%d}"


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def comparison(frame, label):
    rows = []
    for name, row in frame.iterrows():
        recovered = row["recovery_status"] != "미회복"
        rows.append({
            label: ASSET_NAMES.get(name, name),
            "CAGR 순": f"{row.net_cagr:.2%}", "CAGR 총": f"{row.gross_cagr:.2%}",
            "변동성": f"{row.net_volatility:.2%}", "샤프": f"{row.net_sharpe:.3f}",
            "소르티노": f"{row.net_sortino:.3f}", "MDD": f"{row.net_mdd:.2%}",
            "고점 → 저점": date_pair(row, "mdd_peak", "mdd_trough"),
            "저점→회복(일)": f"{row.recovery_days:.0f}" if recovered else "미회복",
            "최악 1년": f"{row.worst_year_return:.2%}", "음수 1년 비율": f"{row.negative_year_fraction:.2%}",
            "칼마": f"{row.calmar:.3f}", "연 회전율": f"{row.annual_turnover:.2%}",
            "연 비용 차(%p)": f"{100 * row.annual_cost_drag:.3f}",
            "연 비용 합": f"{row.annual_cost_sum:.3%}", "ppy": f"{row.periods_per_year:.3f}",
        })
    return table(rows)


def detail_table(frame):
    rows = []
    for name, row in frame.iterrows():
        rows.append({
            "전략": name, "총 변동성": f"{row.gross_volatility:.2%}",
            "총 샤프": f"{row.gross_sharpe:.3f}", "총 MDD": f"{row.gross_mdd:.2%}",
            "회복일": "미회복" if pd.isna(row.recovery_date) else f"{row.recovery_date:%Y-%m-%d}",
            "저점→회복(행)": f"{row.recovery_rows:.0f}" if pd.notna(row.recovery_rows) else "—",
            "고점→회복(일/행)": (f"{row.peak_to_recovery_days:.0f} / {row.peak_to_recovery_rows:.0f}"
                             if pd.notna(row.peak_to_recovery_days) else "—"),
            "최악 1년 구간": date_pair(row, "worst_year_start", "worst_year_end"),
            "최고 1년": f"{row.best_year_return:.2%}",
            "최고 1년 구간": date_pair(row, "best_year_start", "best_year_end"),
        })
    return table(rows)


DEFINITIONS = """## 계산 규칙

- **기간과 연율화.** 각 구간에서 첫 수익률 직전 평가일을 기초일 B, 마지막 평가일을 T로 둔다. D = (T − B)의 달력일 수, Y = D / 365.25, ppy = 평가행 수 / Y다. 모든 구간에 실제 직전 평가일을 제공했다. 독립 시계열에서 B를 생략하면 첫날 직전 월~금 평일을 사용한다. 이 대체 규칙은 한국 공휴일을 추정하지 않는다. ppy 인자는 변동성, 비율 및 연 금리의 일 환산에 적용한다.
- **NAV와 CAGR.** B일 NAV는 1이고 NAVₜ = ∏(1 + rₛ)다. CAGR = NAV_T^(365.25 / D) − 1이다. 순수익률은 (1 + 총수익률) × (1 − 체결 비용률) − 1이다. 각 구간의 첫 수익률과 당일 비용을 포함한다. 고점·회복·1년 창은 구간마다 새로 산출한다.
- **변동성·샤프·소르티노.** 연 변동성은 일별 수익률의 표본 표준편차(ddof=1) × √ppy다. 일별 초과수익 eₜ = rₜ − rfₜ, 샤프 = mean(e) × ppy / [sd(e, ddof=1) × √ppy]다. 소르티노의 분자는 샤프와 같고 분모는 √mean(min(eₜ, 0)²) × √ppy다. 하방편차 평균에는 구간의 모든 평가행을 포함한다. 분모가 0이거나 표본 표준편차가 미정이면 해당 비율은 NaN이다.
- **무위험수익률.** 표의 기본 rf는 0이다. 한국 단기금리를 연 1~3.5%의 양의 상수로 두고 차감하면 같은 수익률의 샤프는 낮아진다. 연 실효금리 상수는 (1 + rf)^(1/ppy) − 1로 환산한다. 일별 Series는 평가일별로 정렬해 그대로 차감한다.
- **최대낙폭·회복.** MDD = minₜ[NAVₜ / maxₛ≤ₜ(NAVₛ) − 1]이다. 기초 NAV를 포함하고, 최저 낙폭이 여러 번이면 첫 저점과 거기까지의 마지막 동일 고점을 쓴다. 회복일은 저점 이후 이전 고점 NAV 이상이 된 첫 평가일이다. 두 기간(저점→회복, 고점→회복)의 달력일은 날짜 차이, 평가행 수는 행 위치 차이다. 시작점은 제외하고 회복일은 포함한다. 미회복은 회복일 NaT, 기간 NaN, 상태 ‘미회복’으로 기록한다. 낙폭이 0이면 세 날짜는 기초일, 기간은 0이다.
- **롤링 1년.** 각 평가일 t에 대해 t − 365달력일 이하의 가장 최근 평가일 s를 기초 NAV 날짜까지 찾아 Rₜ = NAVₜ / NAVₛ − 1을 계산한다. s가 없거나 시작 NAV가 0인 창은 제외한다. 최악·최고는 유효 Rₜ의 최솟값·최댓값과 실제 s, t다. 동률은 종료일이 빠른 창을 택한다. 음수 비율은 Rₜ < 0인 창 수 / 유효 창 수다. 겹친 창도 각각 한 번 세며, 1년 미만 등 유효 창이 없으면 세 지표는 NaN이다.
- **칼마.** 순 CAGR / |순 MDD|이며 MDD가 0이면 NaN이다.
- **회전율·비용.** 연 회전율 = Σturnover / Y다. turnover는 엔진의 위험자산별 절대 매수·매도 비중 변화 합이다. 연 비용 차는 총 CAGR − 순 CAGR이며 표의 단위는 %p다. 연 비용 합은 체결 직전 평가액 기준 일별 비용률의 합 Σcost / Y이며 표의 단위는 %다.
- **전략 내부 연율화.** 전략 모듈의 252는 역변동성 비중과 목표변동성 배율에서는 상쇄되고, 최적화에는 전략 내부의 일관된 연율화 단위로 쓰인다.

CSV는 UTF-8이며 반올림 전 비율을 십진수로 저장한다. 날짜·수치의 결측은 빈 칸이며 회복 여부는 `recovery_status` 열에 있다. 표에서 ‘순’은 비용 차감 후, ‘총’은 차감 전이다. 변동성부터 칼마까지의 주 지표는 순수익률 기준이다."""


def net_metrics(returns, base):
    return {
        "net_cagr": cagr(returns, previous_date=base),
        "net_volatility": annualized_volatility(returns, previous_date=base),
        "net_sharpe": sharpe_ratio(returns, previous_date=base),
        "net_mdd": max_drawdown(returns, previous_date=base).value,
        "worst_year_return": worst_year(returns, previous_date=base).value,
    }


def review_tables(net_returns, base):
    sensitivity = {}
    for end in END_DATES:
        truncated = net_returns.loc[:end]
        rows = {name: net_metrics(returns, base) for name, returns in truncated.items()}
        frame = pd.DataFrame.from_dict(rows, orient="index").rename_axis("strategy")
        frame["last_date"] = truncated.index[-1]
        sensitivity[end] = frame

    benchmark = net_returns["FixedWeights"]
    differences = []
    for name, returns in net_returns.drop(columns="FixedWeights").items():
        diff = stationary_bootstrap_sharpe_difference(returns, benchmark, previous_date=base)
        contains_zero = "—"
        if np.isfinite(diff.lower) and np.isfinite(diff.upper):
            contains_zero = "예" if diff.lower <= 0 <= diff.upper else "아니오"
        differences.append({"전략": name, "샤프 차이": f"{diff.estimate:+.3f}",
                            "95% 하한": f"{diff.lower:+.3f}", "95% 상한": f"{diff.upper:+.3f}",
                            "0 포함": contains_zero})
    return sensitivity, differences


def write_notes(frames, assets, missing, sensitivity, differences):
    calendars = []
    for key, name in SAMPLES.items():
        row = frames[key].iloc[0]
        calendars.append({"구간": name, "기초일(B)": f"{row.previous_date:%Y-%m-%d}",
                          "첫 평가일": f"{row.first_date:%Y-%m-%d}", "마지막 평가일": f"{row.last_date:%Y-%m-%d}",
                          "평가행": row.row_count, "달력일(D)": row.calendar_days,
                          "ppy": f"{row.periods_per_year:.6f}", "유효 1년 창": row.year_window_count})
    gaps = ", ".join(f"{ASSET_NAMES[k]} {v}행" for k, v in missing.items())
    review = ["### 평가 종료일 민감도"]
    for end, frame in sensitivity.items():
        rows = [{"전략": name, "순 CAGR": f"{row.net_cagr:.2%}", "변동성": f"{row.net_volatility:.2%}",
                 "샤프": f"{row.net_sharpe:.3f}", "MDD": f"{row.net_mdd:.2%}",
                 "최악 1년": f"{row.worst_year_return:.2%}"} for name, row in frame.iterrows()]
        review.extend([f"종료일 {end} · 마지막 평가일 {frame.last_date.iloc[0]:%Y-%m-%d}", table(rows)])
    review.extend(["### FixedWeights(60/40) 대비 평가 구간 샤프 차이",
                   "전략 − 60/40, 순수익률, rf 0. 같은 평가행 쌍을 쓰는 정상 블록 부트스트랩. "
                   "평균 블록 길이 21행, 2,000회, 시드 42. 95% 구간은 2.5·97.5 백분위수다.",
                   table(differences)])
    sections = [
        "# 원화 자산배분 성과지표",
        f"원자료는 `data/raw/{CACHE.name}`의 고정 스냅샷이다. 한국 평가일의 원화 비헤지 "
        f"5자산 패널로 월말에 결정하고 다음 유효 종가에 체결했다. 거래 비용은 10bp, "
        f"학습·평가 분할일은 {SPLIT:%Y-%m-%d}이다. LW 두 행은 Ledoit–Wolf 공분산 참고 설정이다.",
        "## 평가 구간 · 본 결과", comparison(frames["out_of_sample"], "전략"),
        "### 단일자산 비교 기준",
        "각 자산은 평가 첫 수익률 직전부터 100% 보유하며 회전율과 비용은 0이다. "
        "원화 패널의 가격 공백일은 직전 가격으로 평가해 일 수익률을 0으로 둔다. 다음 유효일에는 "
        f"공백 동안의 가격 변동이 반영된다. 평가 구간의 자산별 공백은 {gaps}이다.",
        comparison(assets, "자산"), "### 평가 전략의 비용 전 지표와 회복·1년 구간",
        detail_table(frames["out_of_sample"]), *review, "## 구간별 평가 달력", table(calendars), DEFINITIONS,
        "## 학습 구간 · 참고", comparison(frames["in_sample"], "전략"),
        "## 전체 구간 · 참고", comparison(frames["full"], "전략"),
        "프로젝트 루트에서 `.venv/Scripts/python.exe scripts/run_metrics.py`를 실행하면 "
        "`results/metrics_*.csv` 여섯 개와 이 문서를 다시 생성한다. "
        "기존 구간별 CSV와 전략 실행 결과의 평가 NAV(`*.npz`)가 있으면 "
        "`scripts/run_metrics.py --oos-nav-dir <NAV 폴더>`로 종료일별 CSV 두 개와 이 문서를 갱신할 수 있다. "
        "이 경로는 기초 NAV 1에서 시작해 전일 대비 순수익률을 복원하고 전체 평가 구간의 다섯 지표를 기존 CSV와 대조한다.",
    ]
    (ROOT / "docs" / "metrics_notes.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def calculate_results(panel):
    # 원자료의 평가 달력에서 첫 수익률 전의 실제 기초일을 가져온다.
    study_base = panel.index[panel.index < STUDY_START][-1]
    rows = {sample: {} for sample in SAMPLES}
    net_returns = {}
    for name, result, _ in run_strategies(panel):
        net_returns[name] = result.daily.loc[SPLIT:, "net_return"]
        for sample in SAMPLES:
            rows[sample][name] = summarize_backtest(result, sample, previous_date=study_base)
    frames = {key: pd.DataFrame.from_dict(group, orient="index").rename_axis("strategy")
              for key, group in rows.items()}

    evaluation = panel.loc[SPLIT:]
    evaluation_base = panel.index[panel.index < SPLIT][-1]
    asset_rows = {}
    for asset, returns in evaluation.items():
        # 단일자산은 기초부터 보유한다. 결측일은 엔진의 시가평가처럼 가격을 유지한다.
        daily = returns.fillna(0.0).to_frame("net_return")
        daily = daily.assign(gross_return=daily.net_return, turnover=0.0, cost=0.0)
        asset_rows[asset] = summarize(daily, previous_date=evaluation_base)
    assets = pd.DataFrame.from_dict(asset_rows, orient="index").rename_axis("asset")

    return frames, assets, pd.DataFrame(net_returns)


def read_cached_returns(directory, reference, dates, base):
    net_returns = {}
    for name, row in reference.iterrows():
        strategy, _, variant = name.partition(" ")
        method = ""
        if variant == "(LW, 참고)":
            method = "ledoit_wolf"
        elif strategy in {"MinVariance", "MaxSharpe", "MinCVaR"}:
            method = "sample"
        with np.load(directory / f"{strategy}-{method}.npz", allow_pickle=False) as saved:
            nav = pd.Series(saved["nav"], index=pd.DatetimeIndex(saved["dates"]))
        if not nav.index.equals(dates):
            raise ValueError(f"{name}: 저장된 NAV의 평가일이 원화 패널과 다릅니다.")
        returns = nav / nav.shift(fill_value=1.0) - 1
        full = pd.Series(net_metrics(returns, base))
        if not np.allclose(full, row[full.index].to_numpy(dtype=float), rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name}: 저장된 NAV와 기존 평가 구간 지표가 다릅니다.")
        net_returns[name] = returns
    return pd.DataFrame(net_returns)


def main(oos_nav_dir: Path | None = None) -> None:
    panel = cached_krw_returns()
    evaluation = panel.loc[SPLIT:]
    base = panel.index[panel.index < SPLIT][-1]
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    if oos_nav_dir is None:
        frames, assets, net_returns = calculate_results(panel)
        for sample, frame in {**frames, "assets_out_of_sample": assets}.items():
            frame.to_csv(destination / f"metrics_{sample}.csv", encoding="utf-8", date_format="%Y-%m-%d")
    else:
        date_columns = ["previous_date", "first_date", "last_date", "mdd_peak", "mdd_trough", "recovery_date",
                        "worst_year_start", "worst_year_end", "best_year_start", "best_year_end"]
        frames = {key: pd.read_csv(destination / f"metrics_{key}.csv", index_col=0, parse_dates=date_columns,
                                   float_precision="round_trip") for key in (*SAMPLES, "assets_out_of_sample")}
        assets = frames.pop("assets_out_of_sample")
        net_returns = read_cached_returns(oos_nav_dir, frames["out_of_sample"], evaluation.index, base)
    sensitivity, differences = review_tables(net_returns, base)
    for end, frame in sensitivity.items():
        frame.to_csv(destination / f"metrics_oos_end_{end}.csv", encoding="utf-8", date_format="%Y-%m-%d")
    write_notes(frames, assets, evaluation.isna().sum(), sensitivity, differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oos-nav-dir", type=Path, help="기존 구간별 CSV와 함께 사용할 전략별 평가 NAV 폴더")
    main(parser.parse_args().oos_nav_dir)
