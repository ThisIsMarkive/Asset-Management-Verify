"""원화 수익률 캐시로 월간 전략을 실행하고 NAV·체결·진단 및 평가기 보유 비중을 출력한다."""

from collections.abc import Iterator

import pandas as pd

from amv.data import STUDY_START
from amv.engine import BacktestResult, run_backtest
from amv.strategies import (
    EqualWeight, FixedWeights, InverseVolatility, MaxSharpe, MinCVaR, MinVariance,
    VolTarget, target_vol_from_training,
)
from run_engine_check import cached_krw_returns


SPLIT = pd.Timestamp("2019-01-01")


def run_strategies(
    returns: pd.DataFrame, *, include_lw: bool = True,
) -> Iterator[tuple[str, BacktestResult, pd.DataFrame]]:
    """전략 실행과 성과지표 계산이 같은 원화 패널, 학습 목표변동성, 월말 결정 및 10bp 설정을 사용한다."""
    returns = returns.loc[STUDY_START:]
    fixed = FixedWeights()
    target = target_vol_from_training(returns, SPLIT, fixed.base_weights)
    strategies = {
        "FixedWeights": fixed,
        "EqualWeight": EqualWeight(),
        "InverseVolatility": InverseVolatility(),
        "MinVariance": MinVariance(),
        "MaxSharpe": MaxSharpe(),
        "MinCVaR": MinCVaR(),
        "VolTarget": VolTarget(target, base_weights=fixed.base_weights, split_date=SPLIT),
    }
    if include_lw:
        strategies["MinVariance (LW, 참고)"] = MinVariance(cov_method="ledoit_wolf")
        strategies["MaxSharpe (LW, 참고)"] = MaxSharpe(cov_method="ledoit_wolf")
    for name, strategy in strategies.items():
        # 평가 중에도 당일까지의 최근 창을 갱신한다. 사전에 동결하는 추정치는 목표변동성이다.
        result = run_backtest(returns, strategy, rebalance="M", cost_bps=10, split_date=SPLIT)
        yield name, result, strategy.diagnostics


def main() -> None:
    summary, exposures = [], []
    for name, result, diag in run_strategies(cached_krw_returns()):
        train = result.sample("in_sample")
        test = result.sample("out_of_sample")
        reasons = diag.loc[diag["fallback"], "reason"].value_counts()
        summary.append({
            "전략": name,
            "학습 NAV": f"{train['nav'].iloc[-1]:.6f}",
            "평가 NAV": f"{test['nav'].iloc[-1]:.6f}",
            "전체 NAV": f"{result.daily['nav'].iloc[-1]:.6f}",
            "총 회전율": f"{result.daily['turnover'].sum():.2%}",
            "체결": result.events["execution_date"].count(),
            "워밍업": diag["warmup"].sum(),
            "대체": diag["fallback"].sum(),
            "대체 사유별 건수": ", ".join(f"{reason} ({n}건)" for reason, n in reasons.items()) or "—",
            "엔진 보정": result.settings["adjusted_weight_decisions"],
        })
        # 평가일별 체결 후 종가 비중에는 월중 드리프트와 현금도 반영된다.
        average = result.weights_post.loc[test.index].mean()
        exposures.append({"전략": name, **{asset: f"{w:.2%}" for asset, w in average.items()}})

    print(pd.DataFrame(summary).to_markdown(index=False, disable_numparse=True))
    print()
    print(pd.DataFrame(exposures).to_markdown(index=False, disable_numparse=True))


if __name__ == "__main__":
    main()
