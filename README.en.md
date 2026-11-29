# Asset-Management-Verify

English · [한국어](README.md)

A Python backtest engine that compares asset allocation models under identical conditions and verifies the calculations.

> Do mean-variance optimisation or volatility management beat 1/N and 60/40 out of sample?
> Is the difference statistically meaningful?
> How do drawdowns and risk change with the equity share?

It answers these for a KRW-based investor.
1. **Strategy comparison**: run fixed weights, 1/N, inverse volatility, minimum variance, maximum Sharpe, minimum CVaR and target volatility under the same execution and cost rules, and test Sharpe differences versus 60/40 with a block bootstrap.
2. **Risk decomposition**: compute drawdowns and recovery times by equity share, risk contributions by asset, and the effect of hedging the currency risk of USD assets.

## Example: evaluation period (2019-01-02 to 2026-11-18)

KRW basis, unhedged, net of transaction costs.

| Strategy | CAGR | Volatility | Sharpe | MDD | Annual turnover |
|---|---:|---:|---:|---:|---:|
| Fixed 60/40 | 12.40% | 10.85% | 1.13 | -21.81% | 36% |
| Equal weight 1/N | 12.21% | 8.82% | 1.35 | -19.46% | 36% |
| Inverse volatility | 8.35% | 6.50% | 1.27 | -11.12% | 32% |
| Minimum variance | 3.64% | 5.41% | 0.69 | -15.22% | 30% |
| Maximum Sharpe | 11.80% | 10.48% | 1.12 | -22.75% | 191% |
| Minimum CVaR | 4.45% | 5.54% | 0.81 | -13.52% | 53% |
| Target volatility | 9.44% | 7.89% | 1.18 | -16.45% | 90% |

- The 95% bootstrap intervals of Sharpe differences versus 60/40 **include zero in all 8 comparisons**, including two reference settings with covariance shrinkage.

Fixed allocations by equity share (full period 2011-10-21 to 2026-11-18; equity and bonds each split half domestic, half US)

| Equity share | MDD | Worst 1-year | Equity share of risk |
|---:|---:|---:|---:|
| 20% | -11.97% | -11.11% | 24.0% |
| 40% | -16.74% | -12.98% | 70.9% |
| 60% | -21.81% | -14.93% | 93.1% |
| 80% | -26.73% | -16.94% | 99.2% |

## Structure
| Part | Contents |
|---|---|
| `src/amv/data.py` | Price collection, filling domestic price gaps, aligning valuation times and converting to KRW |
| `src/amv/engine.py` | Month-end decision → next-day execution, weight drift, transaction costs, daily portfolio value |
| `src/amv/strategies.py` | Target weights for the seven strategies |
| `src/amv/metrics.py` | Performance metrics, stationary block bootstrap of Sharpe differences |
| `src/amv/evidence.py` | Drawdowns and recovery times by equity share |
| `src/amv/risk.py` | Euler decomposition of risk contributions |
| `src/amv/rates.py`, `hedge.py` | Korean and US short rates, covered interest parity (CIP) hedged returns |
| `scripts/` | Data collection and per-analysis run scripts |
| `tests/` | Synthetic-data, independent-calculation and look-ahead tests |
| `docs/`, `results/` | Definitions and detailed results, result CSVs |

## Run
Python 3.12, Windows PowerShell.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip install -e .
& $python -m pytest -q                                          # synthetic-data tests
& $python scripts/fetch_data.py --start 2011-01-01 --end 2026-11-18   # prices, FX and rates
```

```powershell
& $python scripts/run_strategies.py   # run the seven strategies
& $python scripts/run_metrics.py      # metrics and Sharpe-difference tests
& $python scripts/run_evidence.py     # drawdowns and recovery by equity share
& $python scripts/run_risk.py         # risk contributions
& $python scripts/run_hedge.py        # hedged vs unhedged
```

Any weights can be run from the `scripts` folder. Enter assets you do not hold as 0.

```python
from amv.engine import fixed_weights, run_backtest
from amv.metrics import summarize_backtest
from run_engine_check import cached_krw_returns

weights = fixed_weights({"kr_equity": 0.2, "us_equity": 0.3,
                         "kr_bond": 0.2, "us_bond": 0.2, "gold": 0.1})
result = run_backtest(cached_krw_returns(), weights, rebalance="M", cost_bps=10, split_date="2019-01-01")
m = summarize_backtest(result, "out_of_sample")
print(f"CAGR {m['net_cagr']:.2%} | Sharpe {m['net_sharpe']:.2f} | MDD {m['net_mdd']:.2%}")
```

Results use the data below, downloaded through 2026-11-18. If providers revise past values, re-downloaded data may give slightly different results.
- Prices: Yahoo Finance adjusted close via FinanceDataReader; gaps in domestic ETF prices filled from Naver Finance
- FX: FinanceDataReader KRW/USD daily open
- Rates: FRED `IR3TIB01KRM156N` (Korea 3-month interbank), `TB3MS` (US 3-month Treasury bill)

## Method
**Assets and execution**

| Asset class | Product | Ticker |
|---|---|---|
| Korean equity | KODEX 200 | `069500.KS` |
| Korean bonds | KIWOOM KTB 10Y | `148070.KS` |
| US equity | SPDR S&P 500 | `SPY` |
| US bonds | iShares 7-10 Year Treasury | `IEF` |
| Gold | SPDR Gold Shares | `GLD` |

Daily returns use adjusted closes (dividends reinvested) converted to KRW. Target weights are set at each month-end close and executed at the next trading day's close, with 10bp deducted from each buy and sell amount. 2011-10-21 to 2018-12-28 is the training period; 2019-01-02 to 2026-11-18 is the evaluation period.

**Strategies**

| Strategy | Rule | Source |
|---|---|---|
| Fixed 60/40 | 60% equity, 40% bonds, each half domestic and half US (benchmark) | — |
| Equal weight | `wᵢ = 1/N` | DeMiguel, Garlappi & Uppal (2009) |
| Inverse volatility | `wᵢ ∝ 1/σᵢ` | — |
| Minimum variance | `min wᵀΣw` | Markowitz (1952) |
| Maximum Sharpe | `max wᵀμ / √(wᵀΣw)` | Markowitz (1952) |
| Minimum CVaR | Minimise the mean of the worst 5% daily losses, linear program | Rockafellar & Uryasev (2000) |
| Target volatility | `w = min(1, target vol / trailing 63-day vol) × 60/40`, rest in cash | Moreira & Muir (2017) |

Optimised strategies estimate means and covariances from the 756 trading days up to each decision date. Minimum variance and maximum Sharpe are also run with covariance shrinkage (Ledoit & Wolf, 2004) as reference settings. Formulas, estimation windows and edge cases are in [`docs/strategy_notes.md`](docs/strategy_notes.md) (in Korean).

## Verification
| Item | Result |
|---|---|
| Daily portfolio value | Checked against a separate ledger that rolls holdings directly; max difference within 1e-13 over 3,705 live-data days |
| Minimum variance, maximum Sharpe | Solved separately with SciPy SLSQP; objective relative error within 1e-8 |
| Minimum CVaR | Linear program built directly and solved with HiGHS; relative error within 1e-8 |
| Risk contributions | Ex-ante contributions from the covariance match ex-post contributions from daily P&L |
| Hedged returns | Rebuilt separately from USD prices, FX and rates; missing-value positions and values match |
| Look-ahead protection | Changing returns after a decision date leaves earlier decisions unchanged |
| Tests | 145 passing |

Full definitions and check records are in [`docs/`](docs/) (in Korean).

## Limitations
- A single market path. The sample ends before the decline that began in June 2026 has recovered; results with earlier end dates are in [`docs/metrics_notes.md`](docs/metrics_notes.md).
- The five ETFs were chosen with hindsight from those that exist today.
- Sharpe ratios use a zero risk-free rate; taxes and management or advisory fees are not included.
- Hedged returns are approximated by the Korea–US rate differential; cross-currency basis and hedging costs are excluded.

## References
- Markowitz (1952), *Portfolio Selection*, Journal of Finance
- Rockafellar & Uryasev (2000), *Optimization of Conditional Value-at-Risk*, Journal of Risk
- Ledoit & Wolf (2004), *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*, Journal of Multivariate Analysis
- DeMiguel, Garlappi & Uppal (2009), *Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?*, Review of Financial Studies
- Moreira & Muir (2017), *Volatility-Managed Portfolios*, Journal of Finance
- Politis & Romano (1994), *The Stationary Bootstrap*, Journal of the American Statistical Association

For research and learning only; not investment advice. Past performance does not guarantee future returns.
