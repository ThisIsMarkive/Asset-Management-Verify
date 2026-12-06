# Asset-Management-Verify

[English](README.en.md) · 한국어

자산배분 모형을 같은 조건에서 비교하고 그 계산을 검산하는 Python 백테스트 엔진.

> 평균-분산 최적화나 변동성 관리가 1/N, 60/40보다 표본 밖에서 나은가?
> 그 차이는 통계적으로 의미가 있는가?
> 주식 비중을 바꾸면 낙폭과 위험은 어떻게 달라지는가?

이 질문에 원화 투자자 기준으로 답함.
1. **전략 비교**: 고정비중·1/N·역변동성·최소분산·최대샤프·최소 CVaR·목표변동성을 같은 체결·비용 규칙으로 돌리고, 60/40 대비 샤프 차이를 블록 부트스트랩으로 검정.
2. **위험 분해**: 주식 비중별 낙폭·회복기간과 자산별 위험기여도, 달러 자산 환헤지 여부에 따른 차이 계산.

## 결과 예시: 평가 구간 (2019-01-02 ~ 2026-11-18)

원화 기준, 환헤지 없음, 거래비용 차감 후.

| 전략 | CAGR | 변동성 | 샤프 | MDD | 연 회전율 |
|---|---:|---:|---:|---:|---:|
| 고정비중 60/40 | 12.40% | 10.85% | 1.13 | -21.81% | 36% |
| 동일가중 1/N | 12.21% | 8.82% | 1.35 | -19.46% | 36% |
| 역변동성 | 8.35% | 6.50% | 1.27 | -11.12% | 32% |
| 최소분산 | 3.64% | 5.41% | 0.69 | -15.22% | 30% |
| 최대샤프 | 11.80% | 10.48% | 1.12 | -22.75% | 191% |
| 최소 CVaR | 4.45% | 5.54% | 0.81 | -13.52% | 53% |
| 목표변동성 | 9.44% | 7.89% | 1.18 | -16.45% | 90% |

- 60/40 대비 샤프 차이의 95% 부트스트랩 구간은 공분산 축소추정 참고 설정 2개를 포함한 **8개 비교 모두 0을 포함**.

주식 비중별 고정배분 (전체 구간 2011-10-21 ~ 2026-11-18, 주식·채권은 각각 국내·미국 절반씩)

| 주식 비중 | MDD | 최악의 1년 | 주식의 위험기여 비율 |
|---:|---:|---:|---:|
| 20% | -11.97% | -11.11% | 24.0% |
| 40% | -16.74% | -12.98% | 70.9% |
| 60% | -21.81% | -14.93% | 93.1% |
| 80% | -26.73% | -16.94% | 99.2% |

## 구성
| 부분 | 내용 |
|---|---|
| `src/amv/data.py` | 가격 수집, 국내 가격 공백 보충, 평가 시점 정렬과 원화 환산 |
| `src/amv/engine.py` | 월말 결정 → 다음 거래일 체결, 비중 드리프트, 거래비용, 일별 평가액 |
| `src/amv/strategies.py` | 7개 전략의 목표비중 계산 |
| `src/amv/metrics.py` | 성과지표, 샤프 차이 정상 블록 부트스트랩 |
| `src/amv/evidence.py` | 주식 비중별 낙폭·회복기간 |
| `src/amv/risk.py` | 위험기여도 오일러 분해 |
| `src/amv/rates.py`, `hedge.py` | 한·미 단기금리, 커버드 금리평가(CIP) 환헤지 수익률 |
| `scripts/` | 데이터 수집과 분석별 실행 스크립트 |
| `tests/` | 합성 데이터·독립 계산·미래 정보 차단 테스트 |
| `docs/`, `results/` | 계산 정의와 상세 결과, 결과 CSV |

## 실행
Python 3.12, Windows PowerShell 기준.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip install -e .
& $python -m pytest -q                                          # 합성 데이터 테스트
& $python scripts/fetch_data.py --start 2011-01-01 --end 2026-11-18   # 가격·환율·금리 수집
```

```powershell
& $python scripts/run_strategies.py   # 7개 전략 실행
& $python scripts/run_metrics.py      # 성과지표, 샤프 차이 검정
& $python scripts/run_evidence.py     # 주식 비중별 낙폭·회복
& $python scripts/run_risk.py         # 위험기여도
& $python scripts/run_hedge.py        # 환헤지 비교
```

원하는 비중은 `scripts` 폴더에서 직접 실행 가능. 보유하지 않는 자산도 0으로 입력.

```python
from amv.engine import fixed_weights, run_backtest
from amv.metrics import summarize_backtest
from run_engine_check import cached_krw_returns

weights = fixed_weights({"kr_equity": 0.2, "us_equity": 0.3,
                         "kr_bond": 0.2, "us_bond": 0.2, "gold": 0.1})
result = run_backtest(cached_krw_returns(), weights, rebalance="M", cost_bps=10, split_date="2019-01-01")
m = summarize_backtest(result, "out_of_sample")
print(f"CAGR {m['net_cagr']:.2%} | 샤프 {m['net_sharpe']:.2f} | MDD {m['net_mdd']:.2%}")
```

결과는 2026-11-18까지 받은 아래 데이터로 계산. 공급원이 과거 값을 수정하면 다시 받은 데이터로는 결과가 조금 달라질 수 있음.
- 가격: FinanceDataReader를 통한 Yahoo Finance 조정종가. 국내 ETF 가격 공백은 네이버 금융 시세로 보충
- 환율: FinanceDataReader 원/달러 일봉 시가
- 금리: FRED `IR3TIB01KRM156N`(한국 3개월 은행간), `TB3MS`(미국 3개월 국채)

## 방법
**자산과 체결**

| 자산군 | 상품 | 티커 |
|---|---|---|
| 국내 주식 | KODEX 200 | `069500.KS` |
| 국내 채권 | KIWOOM 국고채10년 | `148070.KS` |
| 미국 주식 | SPDR S&P 500 | `SPY` |
| 미국 채권 | iShares 7-10년 국채 | `IEF` |
| 금 | SPDR Gold Shares | `GLD` |

조정종가(배당 재투자 반영)를 원화로 환산한 일별 수익률 사용. 매월 말 종가에 목표비중을 정하고 다음 거래일 종가에 체결하며, 매수·매도 금액에 각각 10bp 차감. 2011-10-21 ~ 2018-12-28은 학습, 2019-01-02 ~ 2026-11-18은 평가 구간.

**전략**

| 전략 | 규칙 | 근거 |
|---|---|---|
| 고정비중 60/40 | 주식 60%·채권 40%를 국내·미국 절반씩 (비교 기준) | — |
| 동일가중 | `wᵢ = 1/N` | DeMiguel·Garlappi·Uppal (2009) |
| 역변동성 | `wᵢ ∝ 1/σᵢ` | — |
| 최소분산 | `min wᵀΣw` | Markowitz (1952) |
| 최대샤프 | `max wᵀμ / √(wᵀΣw)` | Markowitz (1952) |
| 최소 CVaR | 최악 5% 일별 손실의 평균 최소화, 선형계획 | Rockafellar·Uryasev (2000) |
| 목표변동성 | `w = min(1, 목표변동성 / 최근 63일 변동성) × 60/40`, 나머지 현금 | Moreira·Muir (2017) |

최적화 전략은 결정일까지의 최근 756거래일로 평균·공분산 추정. 최소분산·최대샤프는 공분산 축소추정(Ledoit·Wolf, 2004)을 쓴 참고 설정도 함께 실행. 수식·추정 창·예외 처리는 [`docs/strategy_notes.md`](docs/strategy_notes.md) 참고.

## 검증 요약
| 항목 | 결과 |
|---|---|
| 일별 평가액 | 보유금액을 직접 굴리는 별도 장부와 대조. 실데이터 3,705일 최대 차이 1e-13 이내 |
| 최소분산·최대샤프 | SciPy SLSQP로 따로 풀어 목적함수 상대오차 1e-8 이내 |
| 최소 CVaR | 선형계획을 직접 구성해 HiGHS로 풀어 상대오차 1e-8 이내 |
| 위험기여도 | 공분산으로 구한 사전 기여와 일별 손익으로 구한 사후 기여 일치 |
| 환헤지 수익률 | 달러 가격·환율·금리로 별도 재구성해 결측 위치와 값까지 일치 |
| 미래 정보 차단 | 결정일 이후 수익률을 바꿔도 이전 결정이 그대로인지 확인 |
| 테스트 | 145개 통과 |

전체 정의와 대조 기록은 [`docs/`](docs/) 참고.

## 미비점
- 하나의 시장 경로만 분석. 표본은 2026년 6월부터 이어진 하락이 회복되기 전에 끝나며, 종료일을 앞당긴 결과는 [`docs/metrics_notes.md`](docs/metrics_notes.md) 참고.
- 지금 존재하는 ETF 5개를 사후에 선택.
- 샤프는 무위험수익률 0으로 계산했으며, 세금과 운용·자문보수는 반영하지 않음.
- 환헤지 수익률은 한·미 금리차로 근사했으며 통화 베이시스와 헤지 거래비용은 제외.

## 참고
- Markowitz (1952), *Portfolio Selection*, Journal of Finance
- Rockafellar & Uryasev (2000), *Optimization of Conditional Value-at-Risk*, Journal of Risk
- Ledoit & Wolf (2004), *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*, Journal of Multivariate Analysis
- DeMiguel, Garlappi & Uppal (2009), *Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?*, Review of Financial Studies
- Moreira & Muir (2017), *Volatility-Managed Portfolios*, Journal of Finance
- Politis & Romano (1994), *The Stationary Bootstrap*, Journal of the American Statistical Association

본 저장소는 연구·학습 목적이며 투자 권유가 아님. 과거 성과는 미래 수익을 보장하지 않음.
