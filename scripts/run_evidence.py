"""로컬 원자료 캐시로 주식 비중별 근거표 CSV와 상담용 Markdown을 생성한다."""

from pathlib import Path

import pandas as pd

from amv.data import STUDY_START
from amv.evidence import (EPISODES, drawdowns_by_share, episode_table, equity_share_table,
                          fixed_weight_net_returns, fixed_weight_paths_and_delays, ongoing_status)
from run_engine_check import cached_krw_returns
from run_metrics import date_pair, table
from run_strategies import SPLIT


ROOT = Path(__file__).resolve().parents[1]


def thousand_won(won: int) -> str:
    # CSV의 정수 원 금액을 1,000으로 나누어 가장 가까운 천 원으로 표시한다(500원은 올림).
    return "—" if pd.isna(won) else f"{(won + 500) // 1000:,}"


def peak_clock(days, months) -> str:
    return "—" if pd.isna(days) else f"{days}일 ({months:.1f}개월)"


def day_clock(days) -> str:
    return "—" if pd.isna(days) else f"{days}일"


def evidence_markdown(frame: pd.DataFrame) -> str:
    risk, yearly = [], []
    for equity, row in frame.iterrows():
        recovery = (f"{row.recovery_date:%Y-%m-%d}" if row.recovery_status == "회복"
                    else row.recovery_status)
        risk.append({
            "주식": f"{equity:.0%}", "순 CAGR": f"{row.net_cagr:.1%}", "연 변동성": f"{row.net_volatility:.1%}",
            "MDD": f"{row.net_mdd:.2%}", "고점 → 저점": date_pair(row, "mdd_peak", "mdd_trough"),
            "MDD 회복일·상태": recovery,
            "MDD 고점→회복": peak_clock(row.peak_to_recovery_days, row.peak_to_recovery_months),
            "MDD 저점→회복": day_clock(row.trough_to_recovery_days),
            "저점 평가액(천 원)": thousand_won(row.mdd_value_krw),
            "회복 완료 낙폭 중 최대": "없음" if pd.isna(row.recovered_depth) else f"{row.recovered_depth:.2%}",
            "완료 국면 고점 → 저점": date_pair(row, "recovered_peak", "recovered_trough"),
            "완료 국면 회복일": ("—" if pd.isna(row.recovered_recovery_date)
                            else f"{row.recovered_recovery_date:%Y-%m-%d}"),
            "완료 고점→회복": peak_clock(row.recovered_peak_to_recovery_days, row.recovered_peak_to_recovery_months),
            "완료 저점→회복": day_clock(row.recovered_trough_to_recovery_days),
        })
        yearly.append({
            "주식": f"{equity:.0%}", "최악의 1년": f"{row.worst_year_return:.1%}",
            "1년 시작일 → 종료일": date_pair(row, "worst_year_start", "worst_year_end"),
            "음수 1년 비율": f"{row.negative_year_fraction:.1%}",
            "1년 뒤 평가액(천 원)": thousand_won(row.worst_year_value_krw),
        })
    return table(risk) + "\n\n" + table(yearly)


def episode_markdown(frame: pd.DataFrame) -> str:
    rows = []
    for equity, row in frame.iterrows():
        cells = {"주식": f"{equity:.0%}"}
        for key, (label, _, _) in EPISODES.items():
            cells[f"{label} MDD"] = f"{row[f'{key}_mdd']:.1%}"
            cells[f"{label} 수익률"] = f"{row[f'{key}_return']:.1%}"
        rows.append(cells)
    return table(rows)


def drawdown_markdown(frame: pd.DataFrame) -> str:
    selected = frame.loc[frame.equity_share.isin([0.2, 0.4, 0.6, 0.8])]
    rows = []
    for row in selected.groupby("equity_share").head(5).itertuples():
        rows.append({
            "주식": f"{row.equity_share:.0%}", "낙폭": f"{row.depth:.2%}",
            "고점": f"{row.peak:%Y-%m-%d}", "저점": f"{row.trough:%Y-%m-%d}",
            "회복일·상태": (row.recovery_status if pd.isna(row.recovery_date)
                       else f"{row.recovery_date:%Y-%m-%d}"),
            "고점→회복": peak_clock(row.peak_to_recovery_days, row.peak_to_recovery_months),
            "저점→회복": day_clock(row.trough_to_recovery_days),
        })
    return table(rows) if rows else "없음"


def domestic_delay_note(delays: pd.DataFrame) -> str:
    note = f"국내 전용 체결 연기는 모든 비중 합계 {len(delays)}건이다."
    if delays.empty:
        return note
    orders = delays.reset_index().groupby(["decision_date", "deferred_dates", "execution_date"], dropna=False)
    details = []
    for (decision, deferred, execution), count in orders.size().items():
        days = "·".join(f"{day:%Y-%m-%d}" for day in deferred)
        fill = "표본 끝까지 미체결" if pd.isna(execution) else f"{execution:%Y-%m-%d} 체결"
        details.append(f"{decision:%Y-%m-%d} 결정 {count}건({days} 연기 → {fill})")
    return note + " " + ", ".join(details) + "."


def main() -> None:
    panel = cached_krw_returns()
    mixed = fixed_weight_net_returns(panel)
    domestic, delays = fixed_weight_paths_and_delays(panel, domestic_share=1.0)
    # 전체 운용 경로에서 2019년 이후 행을 잘라 보유 비중과 경계일 수익·비용을 이어받는다.
    evaluation = mixed.loc[SPLIT:]
    study_base = panel.index[panel.index < STUDY_START][-1]
    evaluation_base = mixed.index[mixed.index < SPLIT][-1]
    full = equity_share_table(mixed, previous_date=study_base)
    oos = equity_share_table(evaluation, previous_date=evaluation_base)
    episodes = episode_table(mixed)
    domestic_full = equity_share_table(domestic, previous_date=study_base)
    end = mixed.index[-1]
    drawdowns = drawdowns_by_share(mixed, previous_date=study_base)
    drawdowns = drawdowns.loc[drawdowns.depth <= -0.05].sort_values(["equity_share", "depth", "peak"])
    drawdowns["recovery_status"] = [
        ongoing_status(row.trough, end) if pd.isna(row.recovery_date) else "회복" for row in drawdowns.itertuples()
    ]
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    for name, frame in [
        ("evidence_equity_share", full), ("evidence_equity_share_out_of_sample", oos),
        ("evidence_episodes", episodes), ("evidence_equity_share_domestic", domestic_full),
        ("evidence_drawdowns", drawdowns.set_index("equity_share")),
    ]:
        frame.to_csv(destination / f"{name}.csv", encoding="utf-8", date_format="%Y-%m-%d")

    periods = "\n".join(f"- {label} · {start} ~ {stop}" for label, start, stop in EPISODES.values())
    notes = f"""# 주식 비중별 낙폭·회복기간·최악의 1년

주식 목표비중은 20%부터 80%까지 10%p 간격이며 나머지는 채권이다. 표 1·2·4는 주식과 채권을 각각 국내·미국에 절반씩 배분한다. 국내 주식은 KODEX 200(069500), 국내 채권은 KIWOOM 국고채10년(148070), 미국 주식은 SPY, 미국 채권은 IEF다. 표 3은 같은 주식 비중을 국내 두 ETF로만 구성한다. 모든 표에서 금 목표비중은 0%다.

고정비중에는 추정할 모수가 없어 전체 구간을 본 결과로 사용하고, 전략별 성과지표와 비교할 수 있도록 2019년 이후 평가 구간도 함께 제시한다.

연구 시작일과 각 월의 마지막 평가일 종가에 목표비중을 결정하고 다음 유효 종가에 체결한다. 체결 전까지 기존 비중을 유지하며 실제 매수·매도 금액에 각각 거래비용 10bp(0.1%)를 적용한다. 국내 전용도 같은 5자산 패널의 체결 가능일을 따른다. 원화 비헤지·세전·별도 자문 및 운용보수 차감 전이며 ETF 자체 보수는 가격에 반영돼 있다. 과거 성과는 미래 성과를 보장하지 않는다. [원화 평가 규칙](data_notes.md) · [체결 및 비용](engine_notes.md)

## 표 1. 국내·미국 분산, 전체 구간

{mixed.index[0]:%Y-%m-%d} ~ {end:%Y-%m-%d} · 한국 평가일 {len(mixed):,}일. 저점 평가액은 고점에 1억 원, 1년 뒤 평가액은 최악의 1년 시작일에 1억 원이 있었을 때의 금액이다.

{evidence_markdown(full)}

## 표 1 참고. 국내·미국 분산, 평가 구간

{evaluation.index[0]:%Y-%m-%d} ~ {end:%Y-%m-%d} · 한국 평가일 {len(evaluation):,}일. 기존 보유분을 이어가며 직전 평가일({evaluation_base:%Y-%m-%d})의 평가액을 1로 두고 구간 지표를 다시 계산했다.

{evidence_markdown(oos)}

## 표 2. 하락 국면별 내부 최대낙폭과 국면 전체 수익률

{periods}

MDD는 국면 안의 첫 종가부터 각 평가일까지 관측한 최고 종가 대비 최대 하락률이다. 전체 수익률은 첫 평가일 수익까지 포함해 국면 직전 평가일 종가부터 마지막 평가일 종가까지 계산한다. 세 국면은 가격 경로가 알려진 뒤 사후적으로 선정했으므로, 표에서 하락 국면의 발생 빈도를 추정할 수 없다.

{episode_markdown(episodes)}

## 표 3. 국내 주식·국내 채권, 전체 구간

{mixed.index[0]:%Y-%m-%d} ~ {end:%Y-%m-%d} · 한국 평가일 {len(domestic):,}일.

{domestic_delay_note(delays)}

{evidence_markdown(domestic_full)}

## 표 4. 국내·미국 분산, 전체 구간의 5% 이상 낙폭 국면

전체 구간에서 고점 대비 5% 이상 하락한 국면을 세었다. [전체 목록 CSV](../results/evidence_drawdowns.csv)에는 7개 비중의 {len(drawdowns)}개 국면을 담았다. 아래에는 주식 20·40·60·80%에서 각각 깊은 순으로 최대 5개를 표시한다. 진행 중인 국면도 포함한다.

{drawdown_markdown(drawdowns)}

## 열의 정의와 표기

- **순 CAGR과 연 변동성**은 거래비용 차감 후 일별 순수익률로 계산한다. CAGR은 구간 순자산가치(NAV)의 연복리 증가율이다. 연수는 실제 경과일 ÷ 365.25이며, 연 변동성은 일별 표본 표준편차 × √(평가일 수 ÷ 연수)다. 전체 구간의 기초일은 {study_base:%Y-%m-%d}이다.
- **최대낙폭(MDD)**은 매일의 NAV를 그날까지의 최고 NAV로 나눈 뒤 1을 뺀 값 중 최솟값이다. 표 1·3은 기초 NAV도 포함한다. 같은 최대낙폭이 여러 번이면 첫 저점과 그때까지의 마지막 동일 고점을 기록한다.
- **회복일과 회복기간**은 저점 이후 NAV가 이전 고점에 처음 도달하거나 이를 넘은 날을 기준으로 한다. 고점·저점 각각에서 회복일까지의 달력일을 표시하고, 고점 기준 일수를 평균 한 달(365.25 ÷ 12일)로 나누어 개월로도 표시한다. 표본 끝까지 진행 중이면 저점일과 표본 끝 날짜를 명시하고, 회복일·회복기간은 비워 둔다.
- **회복 완료 낙폭 중 최대**는 해당 구간에서 이전 고점을 회복한 국면 중 가장 깊은 낙폭이다. 회복일은 새 국면의 고점이 될 수 있다. 깊이가 같으면 먼저 발생한 국면을 택하고, 회복 완료 국면이 없으면 ‘없음’으로 표시한다. 표 1·3·4의 낙폭은 소수점 둘째 자리까지 표시하며, 표 4의 5% 기준과 순위는 반올림 전 깊이로 정한다.
- **최악의 1년**은 각 평가일에서 365달력일 전 또는 그 이전의 가장 가까운 평가일까지 거슬러 계산한 수익률 중 최솟값이다. 날짜는 실제 시작·종료 평가일이며, 동률이면 가장 이른 종료일을 쓴다. **음수 1년 비율**은 손실로 끝난 1년 구간 수를 유효한 전체 1년 구간 수로 나눈 값이다. 서로 겹치는 구간도 센다. [지표 계산 규칙](metrics_notes.md#계산-규칙)
- **1억 원 금액 예시**는 각각 1억 원 × (1 + MDD), 1억 원 × (1 + 최악의 1년 수익률)이다. 반올림 전 비율로 계산한 금액을 원 단위에서 반올림해 CSV에 저장한다. 문서의 금액은 가장 가까운 천 원으로 표시한다.

프로젝트 루트에서 `.venv/Scripts/python.exe scripts/run_evidence.py`를 실행하면 저장된 원자료 캐시(`data/raw/2011-01-01_2026-11-18`)로 표와 문서를 다시 생성한다.
"""
    (ROOT / "docs" / "evidence_notes.md").write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    main()
