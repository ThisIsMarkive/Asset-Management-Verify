"""결정일 종가까지 관측한 원화 단순수익률로 다음 체결의 위험자산 비중을 정한다."""

from numbers import Integral

import numpy as np
import pandas as pd
from cvxpy.error import SolverError
from pypfopt import EfficientCVaR, EfficientFrontier, risk_models
from pypfopt.exceptions import OptimizationError
from scipy.optimize import linprog
from scipy.sparse import eye, hstack


YEAR = 252
_LOOKBACK = 756
_MIN_OBS = 252
# 설치된 CLARABEL은 분산의 이차계획과 시나리오 CVaR의 선형계획을 모두 푼다.
# 기본 솔버 선택에 의존하지 않고, 경계해도 닫힌 해와 대조할 수 있도록 정밀도를 지정한다.
_SOLVER_OPTIONS = {
    "CLARABEL": dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10),
    "OSQP": dict(eps_abs=1e-10, eps_rel=1e-10, polishing=True),
}


def min_variance_two_assets(cov: np.ndarray) -> float:
    """두 자산에서 w₂=1−w₁을 대입하고 분산을 미분한 w₁을 [0, 1]로 자른다."""
    cov = np.asarray(cov, dtype=float)
    spread_variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if spread_variance == 0:
        return 0.5  # 두 수익률 차이의 분산이 0이면 어떤 배분도 같은 분산이다.
    return float(np.clip((cov[1, 1] - cov[0, 1]) / spread_variance, 0, 1))


def max_sharpe_uncorrelated(mu, variances, risk_free_rate=0.0) -> np.ndarray:
    """무상관·양의 초과수익 내부해는 wᵢ ∝ (μᵢ−rf)/σᵢ²다. 세 입력의 기간은 같다."""
    excess = np.asarray(mu, dtype=float) - risk_free_rate
    variances = np.asarray(variances, dtype=float)
    if np.any(excess <= 0) or np.any(variances <= 0):
        raise ValueError("내부해 검산에는 양의 초과수익과 분산이 필요합니다.")
    scores = excess / variances
    return scores / scores.sum()


def inverse_vol_weights(volatilities) -> np.ndarray:
    """wᵢ = (1/σᵢ) / Σⱼ(1/σⱼ). σ가 0인 자산들은 같은 극한 비중을 나눈다."""
    sigma = np.asarray(volatilities, dtype=float)
    if not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("각 변동성은 유한한 음이 아닌 값이어야 합니다.")
    zero = sigma == 0
    if zero.any():
        return zero / zero.sum()
    scores = 1 / sigma
    return scores / scores.sum()


def min_cvar_lp(returns, beta=0.95) -> tuple[np.ndarray, float]:
    """완전한 일별 시나리오에서 HiGHS로 검산한 최소 CVaR 비중과 목적함수 값을 반환한다."""
    scenarios = np.asarray(returns, dtype=float)
    if scenarios.ndim != 2 or scenarios.size == 0 or not np.isfinite(scenarios).all():
        raise ValueError("CVaR 검산에는 유한한 시나리오×자산 행렬이 필요합니다.")
    if not 0 < beta < 1:
        raise ValueError("beta는 0과 1 사이여야 합니다.")
    n_days, n_assets = scenarios.shape
    # Rockafellar–Uryasev LP의 변수 순서는 (w, α, u). min α + Σuₜ/[T(1−β)].
    # −rₜᵀw − α − uₜ ≤ 0, Σwᵢ = 1, 0 ≤ wᵢ ≤ 1, α는 자유변수, uₜ ≥ 0.
    objective = np.r_[np.zeros(n_assets), 1.0, np.full(n_days, 1 / (n_days * (1 - beta)))]
    tail_constraints = hstack([-scenarios, -np.ones((n_days, 1)), -eye(n_days)], format="csr")
    budget = np.r_[np.ones(n_assets), np.zeros(1 + n_days)]
    result = linprog(objective, A_ub=tail_constraints, b_ub=np.zeros(n_days),
                     A_eq=budget[None, :], b_eq=[1.0], method="highs",
                     bounds=[(0, 1)] * n_assets + [(None, None)] + [(0, None)] * n_days)
    if not result.success:
        raise RuntimeError(f"HiGHS CVaR 검산 실패: {result.message}")
    return result.x[:n_assets], float(result.fun)


def _align_base(weights: pd.Series, columns: pd.Index) -> pd.Series:
    if not weights.index.is_unique or not columns.is_unique or set(weights.index) != set(columns):
        raise ValueError("기반 비중과 수익률의 자산명이 일치해야 합니다.")
    aligned = weights.reindex(columns).astype(float)
    if not aligned.between(0, 1).all() or not np.isclose(aligned.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("기반 비중은 자산별 0~1이고 합이 1이어야 합니다.")
    return aligned


def target_vol_from_training(returns: pd.DataFrame, split_date: str | pd.Timestamp,
                             base_weights: pd.Series) -> float:
    """날짜 < split_date인 완전 관측만으로 고정비중 일수익률의 장기 표준편차를 연율화한다."""
    training = returns.loc[returns.index < pd.Timestamp(split_date)].dropna()
    if len(training) < 2:
        raise ValueError("장기 목표변동성에는 분할일 이전 완전 관측이 2개 이상 필요합니다.")
    weights = _align_base(base_weights, training.columns)
    return float((training @ weights).std(ddof=1) * np.sqrt(YEAR))


class _Strategy:
    # 추정할 것이 없는 전략에 공통 워밍업을 걸면 기준 전략의 배분이 바뀐다.
    uses_min_obs = True

    def __init__(self, *, lookback=_LOOKBACK, min_obs=_MIN_OBS):
        if not (isinstance(lookback, Integral) and isinstance(min_obs, Integral)
                and 2 <= min_obs <= lookback):
            raise ValueError("평가행 수는 정수이고 2 ≤ min_obs ≤ lookback이어야 합니다.")
        self.lookback = lookback
        self.min_obs = min_obs
        self._records = {}

    @property
    def diagnostics(self) -> pd.DataFrame:
        """결정일별 유효 관측 수, 워밍업·최소분산 대체 여부 및 사유. 재호출은 같은 행을 갱신한다."""
        if not self._records:
            return pd.DataFrame(columns=["n_obs", "warmup", "fallback", "reason"]).rename_axis("decision_date")
        return pd.DataFrame.from_dict(self._records, orient="index").rename_axis("decision_date").sort_index()

    def __call__(self, history: pd.DataFrame, decision_date: pd.Timestamp) -> pd.Series:
        day = pd.Timestamp(decision_date)
        history = history.loc[:day]
        # 먼저 평가행 수로 창을 자른다. 가격 없는 날의 변동은 다음 유효행에 실려 있으므로
        # 결측을 0으로 채우거나 더 오래된 관측으로 창을 보충하지 않고 해당 행 전체를 뺀다.
        window = history.tail(self.lookback).dropna()
        warmup = self.uses_min_obs and len(window) < self.min_obs
        record = dict(n_obs=len(window), warmup=warmup, fallback=False, reason="")
        self._records[day] = record
        if record["warmup"]:
            record["reason"] = "유효 관측이 min_obs 미만"
            return pd.Series(1 / len(history.columns), index=history.columns)
        return self._weights(window, history=history, day=day, record=record)

    def _weights(self, window, **context):
        raise NotImplementedError


class FixedWeights(_Strategy):
    """주식 몫 e와 채권 몫 1−e를 각각 국내 d, 미국 1−d로 나눈 기준 배분이다."""

    uses_min_obs = False

    def __init__(self, equity_share=0.6, domestic_share=0.5, *, lookback=_LOOKBACK, min_obs=_MIN_OBS):
        super().__init__(lookback=lookback, min_obs=min_obs)
        if not (0 <= equity_share <= 1 and 0 <= domestic_share <= 1):
            raise ValueError("주식 비중과 국내 비중은 0~1이어야 합니다.")
        self.base_weights = pd.Series({
            "kr_equity": equity_share * domestic_share,
            "kr_bond": (1 - equity_share) * domestic_share,
            "us_equity": equity_share * (1 - domestic_share),
            "us_bond": (1 - equity_share) * (1 - domestic_share),
            "gold": 0.0,
        })

    def _weights(self, window, **context):
        return _align_base(self.base_weights, window.columns)


class EqualWeight(_Strategy):
    """추정 없이 모든 자산에 같은 자본 wᵢ=1/N을 배정한다."""

    uses_min_obs = False

    def _weights(self, window, **context):
        return pd.Series(1 / len(window.columns), index=window.columns)


class InverseVolatility(_Strategy):
    """개별 변동성이 큰 자산의 비중을 줄이는 wᵢ ∝ 1/σᵢ 규칙이다. 상관은 추정하지 않는다."""

    def _weights(self, window, **context):
        # σ를 연율화하는 √252는 정규화할 때 소거되므로 일별 표본 표준편차를 쓴다.
        return pd.Series(inverse_vol_weights(window.std(ddof=1)), index=window.columns)


def _frontier(window, cov_method, solver):
    if cov_method == "sample":
        cov = risk_models.sample_cov(window, returns_data=True, frequency=YEAR)
    else:
        cov = risk_models.CovarianceShrinkage(window, returns_data=True, frequency=YEAR).ledoit_wolf()
    return EfficientFrontier(window.mean() * YEAR, cov, weight_bounds=(0, 1),
                             solver=solver, solver_options=_SOLVER_OPTIONS[solver])


def _solver_weights(solution, columns):
    # clean_weights()의 5자리 반올림은 닫힌 해 검산에 영향을 준다. 원래 정밀도를 유지하고
    # 허용오차 안의 제약 잔차만 제거한다. 큰 위반/비유한 해는 최적화 실패로 기록한다.
    w = pd.Series(solution, dtype=float).reindex(columns)
    if not w.between(-1e-9, 1 + 1e-9).all() or abs(w.sum() - 1) > 1e-9:
        raise OptimizationError("최적 비중이 long-only 또는 합 1 제약을 위반")
    w = w.clip(0, 1)
    return w / w.sum()


class _Optimized(_Strategy):
    def __init__(self, *, cov_method="sample", lookback=_LOOKBACK, min_obs=_MIN_OBS):
        super().__init__(lookback=lookback, min_obs=min_obs)
        if cov_method not in ("sample", "ledoit_wolf"):
            raise ValueError("cov_method는 sample 또는 ledoit_wolf이어야 합니다.")
        self.cov_method = cov_method

    def _weights(self, window, *, record, **context):
        errors = (OptimizationError, SolverError, np.linalg.LinAlgError, ValueError)
        try:
            return _solver_weights(self._optimize(window), window.columns)
        except errors as exc:
            record.update(fallback=True, reason=f"{type(exc).__name__}: {exc}")

        # 최소분산 자체의 솔버 오류에도 대응하도록 대체 이차계획은 독립적인 OSQP로 푼다.
        try:
            frontier = _frontier(window, self.cov_method, "OSQP")
            return _solver_weights(frontier.min_volatility(), window.columns)
        except errors as exc:
            record["reason"] += f" / 최소분산 재시도 실패 ({type(exc).__name__}: {exc})"
            raise RuntimeError(record["reason"]) from exc

    def _optimize(self, window):
        raise NotImplementedError


class MinVariance(_Optimized):
    """min wᵀΣw. 표본 또는 Ledoit–Wolf 공분산으로 허용된 배분 중 분산이 가장 작은 해를 구한다."""

    def _optimize(self, window):
        return _frontier(window, self.cov_method, "CLARABEL").min_volatility()


class MaxSharpe(_Optimized):
    """max (wᵀμ−rf)/√(wᵀΣw). 연 산술평균 초과수익을 연 변동성 한 단위당 최대화한다."""

    def __init__(self, risk_free_rate=0.0, *, cov_method="sample", lookback=_LOOKBACK, min_obs=_MIN_OBS):
        super().__init__(cov_method=cov_method, lookback=lookback, min_obs=min_obs)
        if not np.isfinite(risk_free_rate):
            raise ValueError("연 무위험수익률은 유한해야 합니다.")
        self.risk_free_rate = float(risk_free_rate)

    def _optimize(self, window):
        frontier = _frontier(window, self.cov_method, "CLARABEL")
        if frontier.expected_returns.max() <= self.risk_free_rate:
            raise ValueError("모든 연 기대수익률이 무위험수익률 이하")
        return frontier.max_sharpe(risk_free_rate=self.risk_free_rate)


class MinCVaR(_Optimized):
    """min α + Σₜ max(−rₜᵀw−α, 0)/[T(1−β)]. 최악의 1−β 비율에 해당하는 일평균 손실을 줄인다."""

    def __init__(self, beta=0.95, *, lookback=_LOOKBACK, min_obs=_MIN_OBS):
        super().__init__(lookback=lookback, min_obs=min_obs)
        if not 0 < beta < 1:
            raise ValueError("beta는 0과 1 사이여야 합니다.")
        self.beta = beta

    def _optimize(self, window):
        # 평균은 자산 라벨을 유지한다. min_cvar에는 목표수익 제약이 없고 일별 시나리오만 쓰인다.
        frontier = EfficientCVaR(window.mean(), window, beta=self.beta, weight_bounds=(0, 1),
                                 solver="CLARABEL", solver_options=_SOLVER_OPTIONS["CLARABEL"])
        return frontier.min_cvar()


class VolTarget(_Strategy):
    """w = min(1, 목표변동성/실현변동성) × 기반 비중. 줄인 투자액은 무차입 현금으로 둔다.

    target_vol은 외부에서 정한 연율 상수다. 학습 NAV도 함께 계산할 때는 split_date를
    지정한다. 학습 결정에서는 그때까지의 장기 변동성을 쓰고 분할일부터 상수를 적용한다.
    """

    uses_min_obs = False

    def __init__(self, target_vol, *, base_weights=None, vol_window=63, split_date=None,
                 lookback=_LOOKBACK, min_obs=_MIN_OBS):
        super().__init__(lookback=lookback, min_obs=min_obs)
        if not np.isfinite(target_vol) or target_vol < 0:
            raise ValueError("연 목표변동성은 유한한 음이 아닌 값이어야 합니다.")
        if not isinstance(vol_window, Integral) or vol_window < 2:
            raise ValueError("vol_window는 2 이상의 정수여야 합니다.")
        self.target_vol = float(target_vol)
        self.vol_window = vol_window
        self.split_date = None if split_date is None else pd.Timestamp(split_date)
        self.base_weights = FixedWeights().base_weights if base_weights is None else base_weights.copy()

    def _weights(self, window, *, history, day, record):
        recent = history.tail(self.vol_window).dropna()
        base = _align_base(self.base_weights, history.columns)
        training = self.split_date is not None and day < self.split_date
        record["vol_n_obs"] = len(recent)
        if len(recent) < 2:
            reason = "단기 변동성 창의 유효 관측이 2개 미만"
            # 학습 이력은 단기 창을 포함하므로 장기 관측 부족도 이 분기에서 처리된다.
            if training and len(history.dropna()) < 2:
                reason += ", 학습 목표변동성의 유효 관측도 2개 미만"
            record.update(warmup=True, reason=reason, scale=1.0)
            return base
        target = self.target_vol
        if training:
            target = target_vol_from_training(history, self.split_date, base)
        # 고정 w_base를 매일 적용해 드리프트를 무시한 근사 일수익률로 실현 σ를 구한다.
        sigma = float((recent @ base).std(ddof=1) * np.sqrt(YEAR))
        scale = min(1.0, target / sigma) if sigma > 0 else 1.0
        record.update(target_vol=target, realized_vol=sigma, scale=scale)
        return scale * base
