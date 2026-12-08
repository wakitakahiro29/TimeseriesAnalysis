"""残差の wild bootstrap 検定。

モデル r_at = Σ_i x_ait f_it + ε_at の残差 û に、まだ共通の構造が残っているかを調べる。
1. r*_at = Σ_i x_ait f̂_it + ξ_at u_at（ξ は平均 0、分散 1 の乱数）
2. r* に同じクロスセクショナル回帰をかけて残差 u* を得る
3. 統計量 S(u*) を B 回計算し、S(û) が上位に入るかを見る

X f̂ は回帰で消えるので、u*_t = (I − X_t A_t)(ξ_t ∘ u_t) を直接計算する（A_t は回帰の係数行列）。
ξ は系列ごと・日ごとに独立なので、H0（残差が系列間で無相関）の下で近似的に正しい。
モザイク検定と違って p 値は正確ではないが、全系列を 1 本の回帰で扱える。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs

from .core import TS
from .estimators import Estimator
from .matrix import Exposure
from .mosaic import MaxEig, TestResult, _pvalue
from .regression import CrossSectionalRegression
from .series import Increment

MULTIPLIERS = ("rademacher", "normal")


@dataclass(frozen=True, repr=False)
class WildBootstrapTest(Estimator):
    """残差の wild bootstrap 検定。fit(y, exposure, weights=None) → TestResult。
    multiplier：ξ の分布（"rademacher" は ±1、"normal" は標準正規）。
    leverage = True なら、û_at を √(1 − h_at) で割ってから使う（h_t = diag(X_t A_t)。回帰で縮んだ分を戻す）"""
    statistic: object = MaxEig()
    n_boot: int = 999
    multiplier: str = "rademacher"
    leverage: bool = True
    seed: int = 0
    n_jobs: int = 1
    regression: CrossSectionalRegression = CrossSectionalRegression()

    def __post_init__(self):
        if self.n_boot < 1:
            raise ValueError("n_boot は 1 以上です")
        if self.multiplier not in MULTIPLIERS:
            raise ValueError(f"multiplier は {MULTIPLIERS} のどれかです（{self.multiplier!r} が渡されました）")

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> TestResult:
        cs = self.regression.cross_section(y, exposure, weights)
        d = cs.done
        X, A, ok = cs.X[d], cs.A[d], cs.ok[d]
        U = cs.resid(cs.R)[d]                                  # û（使わないマスは NaN）
        statistic = float(self.statistic(U))
        V = np.where(ok, U, 0)
        if self.leverage:
            h = np.einsum("tak,tka->ta", X, A)                 # diag(X_t A_t)
            V = np.where(ok & (h < 1 - 1e-10), V / np.sqrt(np.clip(1 - h, 1e-10, None)), 0)
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_boot)
        chunks = np.array_split(np.arange(self.n_boot), min(self.n_boot, 4 * effective_n_jobs(self.n_jobs)))
        null = np.concatenate(Parallel(n_jobs=self.n_jobs)(
            delayed(_null)(X, A, ok, V, [seeds[i] for i in c], self.multiplier, self.statistic) for c in chunks))
        return TestResult(statistic=statistic, null=null, pvalue=_pvalue(statistic, null),
                          resid=y._new(pd.DataFrame(U, index=cs.index[d], columns=cs.names)))


def _null(X, A, ok, V, seeds: list, multiplier: str, statistic) -> np.ndarray:
    """ξ ∘ V を回帰し直した残差 u* = v − X (A v) の統計量"""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        xi = rng.choice([-1.0, 1.0], V.shape) if multiplier == "rademacher" else rng.standard_normal(V.shape)
        v = xi * V
        u = v - np.einsum("tak,tk->ta", X, np.einsum("tka,ta->tk", A, v))
        out.append(statistic(np.where(ok, u, np.nan)))
    return np.array(out, float)
