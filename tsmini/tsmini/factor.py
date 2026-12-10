"""ファクターリスクモデル：クロスセクション回帰から、銘柄の多い共分散を作る。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .adjust import apply_vra
from .estimators import CovEstimator, RiskEstimator, VolEstimator
from .matrix import Exposure, FactorCov
from .regression import CrossSectionalRegression
from .series import Increment
from .timeline import asof


@dataclass(frozen=True, repr=False)
class FactorCovEstimator(RiskEstimator):
    """F_ij = X_ik G_kl X_jl + δ_ij s_i²。fit(x, exposure=...) で使う
    G_kl：回帰で取り出したファクターリターンの共分散（factor で推定）、s_i：残差のボラティリティ（specific で推定）
    回帰に重みを付けるときは fit(x, exposure=..., weights=...)。業種の制約の重みは fit(..., cap=...)（CrossSectionalRegression）
    固有値調整は、factor=CovEstimator().eigen_adjust() のように、ファクターの共分散に付ける"""
    factor: CovEstimator = CovEstimator()
    specific: VolEstimator = VolEstimator()
    regression: CrossSectionalRegression = CrossSectionalRegression()

    def _initial(self, x: Increment, exposure: Exposure, weights=None, cap=None) -> FactorCov:
        res = self.regression.fit(x, exposure, weights, cap)
        G, s = self.factor.fit(res.coef), self.specific.fit(res.resid)
        t = G.data.index.intersection(s.data.index)            # 両方が推定できた時点だけ
        known = exposure.data.iloc[asof(exposure.data.index, t, strict=False)]     # 時点 t で分かっている exposure
        X, factors = self.regression.design(known, exposure, s.names)              # X_tak
        K = len(factors)
        lam, v = np.linalg.eigh(G.data.loc[t].to_numpy().reshape(-1, K, K))
        L = X @ (v * np.sqrt(np.clip(lam, 0, None))[:, None, :])                   # L L' = X G X'
        values = np.concatenate([L, s.data.loc[t].to_numpy()[:, :, None]], axis=2)
        columns = pd.MultiIndex.from_product([s.names, [*range(K), "specific"]], names=["a", "k"])
        return FactorCov(pd.DataFrame(values.reshape(len(t), -1), index=t, columns=columns), x.freq)

    def vra(self, **kw) -> "FactorCovEstimator":
        return self._then(apply_vra, **kw)
