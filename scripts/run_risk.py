"""고정 원화 캐시로 위험기여 표와 계산 정의를 재생성한다."""

from pathlib import Path

import numpy as np
import pandas as pd

from amv.data import STUDY_START
from amv.evidence import EQUITY_SHARES
from amv.metrics import estimate_periods_per_year
from amv.risk import (
    LOOKBACK, annualized_covariance, daily_contributions, group_prc, realized_risk,
    risk_decomposition, rolling_covariance,
)
from amv.strategies import FixedWeights
from run_engine_check import cached_krw_returns
from run_strategies import SPLIT, run_strategies


ROOT = Path(__file__).resolve().parents[1]
ASSETS = {"kr_equity": "국내주식", "us_equity": "미국주식", "kr_bond": "국내채권",
          "us_bond": "미국채권", "gold": "금"}
GROUPS = {"equity": "주식", "bond": "채권", "gold": "금"}
FIXED_LABELS = {"equity_share": "주식 비중", "bond_share": "채권 비중", "volatility": "연 변동성",
                "equity_prc": "주식 PRC", "bond_prc": "채권 PRC",
                **{f"{k}_prc": f"{v} PRC" for k, v in ASSETS.items()}}


def fixed_table(covariance, domestic_share):
    rows = []
    for equity in EQUITY_SHARES:
        weights = FixedWeights(equity, domestic_share=domestic_share).base_weights
        risk = risk_decomposition(weights, covariance)
        groups = group_prc(risk.prc)
        rows.append({"equity_share": equity, "bond_share": 1 - equity, "volatility": risk.volatility,
                     "equity_prc": groups.equity, "bond_prc": groups.bond,
                     **{f"{k}_prc": risk.prc[k] for k in ASSETS}})
    return pd.DataFrame(rows)


def rolling_table(panel):
    study_days = panel.loc[STUDY_START:].index
    months = study_days.to_period("M")
    # 다음 달 관측이 있는 달의 최종 평가일만 월말이다. 표본 끝 2026-11-18은 월중이다.
    ends = study_days[(~months.duplicated(keep="last")) & (months < months[-1])]
    weights = {f"equity_prc_{e}": FixedWeights(e / 100).base_weights for e in (60, 40)}
    rows = []
    for day in ends[ends >= study_days[LOOKBACK]]:
        cov = rolling_covariance(panel, day)
        rows.append({"date": day, **{key: group_prc(risk_decomposition(w, cov).prc).equity
                                     for key, w in weights.items()}})
    return pd.DataFrame(rows).set_index("date")


def strategy_table(panel):
    evaluation = panel.loc[SPLIT:]
    base = panel.index[panel.index < SPLIT][-1]
    rows, covariances = [], {}
    for name, result, _ in run_strategies(panel):
        # 체결일 집합은 실제 execution_date에서 얻는다. 같은 날 여러 주문이면 마지막 종가 비중 한 번이다.
        days = evaluation.index.intersection(result.events["execution_date"].dropna())
        observations = []
        for day in days:
            if day not in covariances:
                covariances[day] = rolling_covariance(panel, day)
            w = result.weights_post.loc[day, panel.columns]
            observations.append(risk_decomposition(w, covariances[day]).prc)
        # 사전 평균 = Σ체결일 PRC / 체결일 수. 정의되지 않은 자산·체결일을 건너뛰지 않는다.
        mean = pd.DataFrame(observations, index=days).mean(skipna=False)
        contributions = daily_contributions(evaluation, result)
        complete = contributions.dropna()
        # Σᵢ cᵢ,ₜ = 엔진의 비용 전 r_p,ₜ. 수익률이 모두 관측된 같은 행에서 체결 시차를 검산한다.
        np.testing.assert_allclose(complete.sum(axis=1), result.daily.loc[complete.index, "gross_return"],
                                   atol=1e-12, rtol=0)
        realized = realized_risk(contributions, previous_date=base)
        row = {"strategy": name, "execution_days": len(days), "realized_rows": len(complete)}
        for label, prc in (("mean", mean), ("realized", realized.prc)):
            row.update({f"{label}_{k}_prc": prc[k] for k in ASSETS})
            row.update({f"{label}_group_{k}_prc": v for k, v in group_prc(prc).items()})
        # 범위 = maxᵢ(평균 PRCᵢ) − minᵢ(평균 PRCᵢ). 미보유 자산도 포함한 위험자산 5개 기준이다.
        row["mean_asset_prc_range"] = mean.max(skipna=False) - mean.min(skipna=False)
        rows.append(row)
        print(f"{name} | {len(days)} fills | {len(complete)} daily rows", flush=True)
    return pd.DataFrame(rows).set_index("strategy")


def percent_table(frame, *, index=True):
    # 문서에서만 비율을 %로 환산해 반올림한다. CSV는 원래 정밀도의 십진 비율이다.
    return frame.map(lambda x: f"{100 * x:z.2f}").to_markdown(index=index, disable_numparse=True)


def write_notes(fixed, samples, rolling, strategies):
    sections = [
        "# 원화 포트폴리오 위험기여도",
        "비중·연 변동성·위험기여 비율(PRC)의 표 단위는 %이고, 표 4의 차이는 %p다. "
        "CSV는 반올림 전 십진 비율이다. 원자료는 원화 비헤지 5자산 고정 캐시다.",
        "## 계산 정의",
        "- 일별 단순수익률의 연 공분산 Σ = ppy × 표본 공분산(ddof=1). 먼저 기간을 정하고 "
        "5개 자산 중 하나라도 NaN인 평가행 전체를 제외한다. ppy는 성과지표 모듈의 함수로 계산한 "
        "전체 평가행 수 × 365.25 / (마지막 평가일 − 첫 행 직전 평가일의 달력일 수)다.\n"
        "- σ_p = √(wᵀΣw), MRCᵢ = (Σw)ᵢ/σ_p, RCᵢ = wᵢ MRCᵢ, Σᵢ RCᵢ = σ_p. "
        "PRCᵢ = RCᵢ/σ_p = wᵢ(Σw)ᵢ/(wᵀΣw)이며 σ_p > 0에서 합은 100%다. "
        "음의 공분산은 음의 PRC를 만들 수 있다. PRC에서 ppy는 소거된다.\n"
        "- 주식 PRC = 국내주식 + 미국주식, 채권 PRC = 국내채권 + 미국채권, 금 PRC = 금. "
        "현금 수익률과 현금 기여는 0이며, VolTarget의 위험자산 비중은 총자산 대비 비중을 그대로 쓴다.",
        "## 표 1. 주식 비중별 위험기여",
        "FixedWeights(e, domestic_share=d)의 고정 비중과 구간 공분산으로 계산한다. "
        "주식·채권에서 국내 비율 d는 각각 0.5 또는 1.0이며 금 비중은 0이다.",
        pd.DataFrame(samples).to_markdown(index=False, disable_numparse=True),
    ]
    for (sample, allocation), frame in fixed.items():
        sections.extend([f"### {sample} · {allocation}",
                         percent_table(frame.rename(columns=FIXED_LABELS), index=False)])

    year_ends = rolling.loc[rolling.index.month == 12]
    last = rolling.iloc[-1]
    cols = {"equity_prc_60": "주식 60%의 주식 PRC", "equity_prc_40": "주식 40%의 주식 PRC"}
    extremes = []
    for column, series in rolling.items():
        extremes.append({"배분": cols[column].split("의")[0], "최솟값": f"{series.min():.2%}",
                         "최소 월말": f"{series.idxmin():%Y-%m-%d}", "최댓값": f"{series.max():.2%}",
                         "최대 월말": f"{series.idxmax():%Y-%m-%d}"})
    sections.extend([
        "## 표 2. 월말 주식 위험기여 비율",
        f"국내·미국 절반씩 배분. 각 월 마지막 평가일 미포함 직전 {LOOKBACK}평가행을 사용한다. "
        f"연구 시작 이후 창이 찬 {rolling.index[0]:%Y-%m-%d}부터 {last.name:%Y-%m-%d}까지 "
        f"{len(rolling)}개월이며, 연말은 12월 마지막 평가일이다.",
        percent_table(year_ends.rename(columns=cols).rename_axis("연말 평가일").rename(index=lambda d: d.date())),
        f"2026년 마지막 관측 월말({last.name:%Y-%m-%d})의 주식 PRC는 "
        f"주식 60% 배분 {last.equity_prc_60:.2%}, 주식 40% 배분 {last.equity_prc_40:.2%}다.",
        pd.DataFrame(extremes).to_markdown(index=False, disable_numparse=True),
        "## 표 3. 전략별 평가 구간 위험기여 비율",
        "전략 7개와 Ledoit–Wolf(LW) 2개. 원화 패널, 월간 결정, 다음 유효 종가 체결, "
        "거래비용 10bp, 분할일 2019-01-01. LW는 전략의 비중 추정에 적용한다. "
        "모든 전략의 위험기여 측정에는 같은 표본 공분산 정의를 쓴다.",
        "사전은 평가 구간의 실제 체결일마다 그날 종가 체결 후 위험자산 비중과 체결일 미포함 "
        "직전 756평가행 공분산으로 계산한 PRC의 단순평균이다. 사후는 평가일 t의 "
        "cᵢ,ₜ = 전일 종가 체결 후 비중 × 당일 수익률, r_p,ₜ = Σᵢ cᵢ,ₜ를 쓰는 비용 전 분해다. "
        "사후 RCᵢ = ppy × Cov(cᵢ, r_p) / σ_p, 사후 PRCᵢ = Cov(cᵢ, r_p) / Var(r_p). "
        "분할 직전 종가 보유분을 평가 첫날에 적용하며 공분산에는 평가 구간의 완전 관측일만 넣는다.",
        "체결일 사이의 비중 드리프트와 기간별 공분산 변화로 체결일 평균 PRC와 일별 실현 PRC는 달라질 수 있다.",
    ])
    for label, title in (("mean", "체결일 사전 평균"), ("realized", "일별 사후 실현")):
        columns = {f"{label}_{k}_prc": v for k, v in ASSETS.items()}
        columns.update({f"{label}_group_{k}_prc": f"{v} 합" for k, v in GROUPS.items() if k != "gold"})
        count = strategies["execution_days" if label == "mean" else "realized_rows"]
        display = strategies.loc[:, list(columns)].rename(columns=columns)
        display = display.map(lambda x: f"{x:z.2%}")
        display.insert(0, "체결일 수" if label == "mean" else "실현 표본 수", count)
        sections.extend([f"### {title}", display.rename_axis("전략").to_markdown(disable_numparse=True)])
    sections.extend([
        "## 표 4. 전략별 평균 자산 PRC의 최대−최소 차이",
        "위험자산 5개의 체결일 평균 PRC 중 최댓값 − 최솟값(%p). InverseVolatility의 비중은 "
        "wᵢ ∝ 1/σᵢ이고, 동일 위험기여 리스크패리티의 조건은 PRCᵢ = 1/N이다.",
        percent_table(strategies[["mean_asset_prc_range"]].rename(
            columns={"mean_asset_prc_range": "최대−최소 (%p)"}).rename_axis("전략")),
    ])
    (ROOT / "docs" / "risk_notes.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    panel = cached_krw_returns()
    destination = ROOT / "results"
    fixed, samples = {}, []
    for sample, key, start in (("전체", "full", STUDY_START), ("평가", "out_of_sample", SPLIT)):
        period = panel.loc[start:]
        base = panel.index[panel.index < start][-1]
        cov = annualized_covariance(period, previous_date=base)
        w = FixedWeights().base_weights
        # 같은 표본·고정 60/40 비중에서 두 독립식의 RCᵢ 최대 절대차를 검산한다.
        model = risk_decomposition(w, cov)
        realized = realized_risk(period.mul(w), previous_date=base)
        error = (model.rc - realized.rc).abs().max()
        np.testing.assert_allclose(model.rc, realized.rc, atol=1e-10, rtol=0)
        ppy = estimate_periods_per_year(period.iloc[:, 0], previous_date=base)
        samples.append({"구간": sample, "첫 평가일": period.index[0].date(), "끝 평가일": period.index[-1].date(),
                        "평가행": len(period), "완전 관측": len(period.dropna()), "ppy": f"{ppy:.6f}",
                        "고정 60/40 RC 최대 절대차 (연율 소수)": f"{error:.2e}"})
        for d, allocation, scope in ((0.5, "국내·미국", "mixed"), (1.0, "국내 전용", "domestic")):
            frame = fixed_table(cov, d)
            fixed[sample, allocation] = frame
            frame.to_csv(destination / f"risk_equity_share_{scope}_{key}.csv", index=False)
    rolling = rolling_table(panel)
    rolling.to_csv(destination / "risk_rolling.csv", date_format="%Y-%m-%d")
    strategies = strategy_table(panel)
    strategies.to_csv(destination / "risk_strategies.csv")
    write_notes(fixed, samples, rolling, strategies)


if __name__ == "__main__":
    main()
