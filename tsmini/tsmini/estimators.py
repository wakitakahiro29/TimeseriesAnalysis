"""設定としての推定手順。fit(x) で初めて計算する。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd

from .adjust import apply_eigen_adjust, apply_vra, refit_last
from .core import TS
from .ewma import EWMA
from .matrix import Corr, Cov
from .series import Increment, Vol


@dataclass(frozen=True, repr=False)
class Estimator(ABC):
    """推定の設定だけを持つ。結果は fit が返す。fit が受け取る data は、class ごとに決める"""

    @abstractmethod
    def fit(self, *args, **kwargs):
        """data から推定した結果を返す"""

    def _params(self) -> list[str]:
        return [f"{fl.name}={getattr(self, fl.name)!r}" for fl in fields(self) if fl.repr]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(self._params())})"


@dataclass(frozen=True, repr=False)
class RiskEstimator(Estimator):
    """ボラティリティ・共分散・相関の予測。設定に加えて、補正の手順（steps）を持つ。
    horizon：何期先までの予測か。結果の period を (0, horizon) にするだけで、数字（1 期あたり）は変えない"""
    steps: tuple = field(default=(), kw_only=True, repr=False)
    horizon: int = field(default=1, kw_only=True, repr=False)

    def __post_init__(self):
        if int(self.horizon) != self.horizon or self.horizon < 1:
            raise ValueError(f"horizon は 1 以上の整数です（{self.horizon!r}）")

    @abstractmethod
    def _initial(self, x: TS, **data) -> TS:
        """補正前の推定。x のほかに使う data があれば、名前付きの引数で受け取る"""

    def _then(self, fn, **kw) -> "RiskEstimator":
        """補正 fn(forecast, x, **kw) を steps の最後に足した、新しい estimator"""
        return replace(self, steps=self.steps + ((fn, kw),))

    def fit(self, x: TS, **data) -> TS:
        y = self._initial(x, **data)
        y = y._new(y.data, period=(0, int(self.horizon)))   # 予測の期間 (t, t + horizon]
        for fn, kw in self.steps:
            y = fn(y, x, **kw)
        return y

    def _params(self) -> list[str]:
        return super()._params() + ([f"horizon={self.horizon}"] if self.horizon != 1 else [])

    def __repr__(self) -> str:
        parts = [super().__repr__()]
        for fn, kw in self.steps:
            args = ", ".join(f"{k}={_short(v)}" for k, v in kw.items()
                             if not (k == "estimator" and v == replace(self, steps=())))   # 自分自身は省く
            parts.append(f"{fn.__name__.removeprefix('apply_')}({args})")
        return " → ".join(parts)


@dataclass(frozen=True, repr=False)
class VolEstimator(RiskEstimator):
    """σ_{a,t+1|t} を推定する。
    horizon = h の予測では、EWMA の nw_lags を h − 1 にすると、h 期の和の分散として正しい数字になる"""
    vol: EWMA = EWMA(84)

    def _initial(self, x: Increment) -> Vol:
        return self.vol.vol(x)

    def vra(self, **kw) -> "VolEstimator":
        return self._then(apply_vra, **kw)


@dataclass(frozen=True, repr=False)
class CovEstimator(RiskEstimator):
    """F_ij = σ_i C_ij σ_j 。σ は vol の EWMA、C は corr の EWMA から作る。
    horizon = h の予測では、EWMA の nw_lags を h − 1 にすると、h 期の和の分散として正しい数字になる"""
    vol: EWMA = EWMA(84)
    corr: EWMA = EWMA(504)

    def _initial(self, x: Increment) -> Cov:
        C = self.corr.cov(x).corr()                            # C_{ij,t+1|t}
        return Cov.from_var_corr(self.vol.var(x), C)

    def vra(self, **kw) -> "CovEstimator":
        return self._then(apply_vra, **kw)

    def eigen_adjust(self, **kw) -> "CovEstimator":
        """全期間で固有値調整する（on, n_obs, n_sim, a, seed を渡せる）。
        simulation の推定には、この estimator 自身（steps を除く）を使う。
        chain の中では時点を絞れない：絞ると返る Cov にその時点しか残らず、後ろの補正（vra など）が
        過去の予測を使えなくなるから。時点を絞るときは apply_eigen_adjust(cov, x, estimator, dates=...) を外から呼ぶ"""
        if "dates" in kw:
            raise TypeError("chain の eigen_adjust は全期間で補正します。時点を絞るときは "
                            "apply_eigen_adjust(cov, x, estimator, dates=...) を外から呼んでください")
        return self._then(apply_eigen_adjust, estimator=replace(self, steps=()), **kw)


@dataclass(frozen=True, repr=False)
class CorrEstimator(RiskEstimator):
    """C_ij を推定する"""
    corr: EWMA = EWMA(504)

    def _initial(self, x: Increment) -> Corr:
        return self.corr.cov(x).corr()

    def eigen_adjust(self, **kw) -> "CorrEstimator":
        """相関だけを固有値調整する（dates, n_obs, n_sim, a, seed を渡せる）"""
        return self._then(apply_eigen_adjust, estimator=replace(self, steps=()), **kw)


# ---- simulation 用：path をまとめて計算する速い版（fit の最後の行と同じ値）----

@refit_last.register(CorrEstimator)
def _refit_last_corr(estimator: CorrEstimator, R: np.ndarray) -> np.ndarray:
    G = estimator.corr.last_cov(R)
    d = np.sqrt(np.diagonal(G, axis1=1, axis2=2))
    return G / (d[:, :, None] * d[:, None, :])                 # C_ij


@refit_last.register(CovEstimator)
def _refit_last_cov(estimator: CovEstimator, R: np.ndarray) -> np.ndarray:
    C = _refit_last_corr(estimator, R)
    s = np.sqrt(estimator.vol.last_var(R))                     # σ_i
    return s[:, :, None] * C * s[:, None, :]                   # σ_i C_ij σ_j


def _short(v) -> str:
    if isinstance(v, (pd.Index, np.ndarray, list)) and len(v) > 3:
        return f"<{len(v)} dates>"
    return repr(v)
