"""回帰：時系列回帰（系列ごと）と、クロスセクション回帰（時点ごと）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import TS
from .estimators import Estimator
from .matrix import Exposure, MatrixTS
from .series import Increment
from .timeline import realize


# ============================================================
# 共通の計算
# ============================================================

def _ols(X: np.ndarray) -> np.ndarray | None:
    """X: (観測 n, 説明変数 k) → A_kn。係数は b_k = A_kn y_n。
    係数が 1 つに決まらないとき（観測が足りない、説明変数が共線）は None"""
    scale = np.sqrt((X**2).sum(axis=0))                        # 説明変数の単位の差で、共線と間違えないため
    if X.shape[0] <= X.shape[1] or (scale == 0).any():
        return None
    U, d, Vt = np.linalg.svd(X / scale, full_matrices=False)
    if d[-1] < 1e-10 * d[0]:
        return None
    return (Vt.T / d) @ U.T / scale[:, None]


def _align(x: TS, y: Increment) -> tuple[pd.DataFrame, pd.DataFrame]:
    """x と y の行を並べる。同じ期間の値なら同じ時点どうし、x が予測なら realize に従う"""
    if x.period == y.period and x.freq == y.freq:
        t = y.data.index.intersection(x.data.index)
        X, Y = x.data.loc[t], y.data.loc[t]
    else:
        X, Y = realize(x.data, y.data, x.period, y.period)
    if Y.empty:
        raise ValueError(f"説明変数（period={x.period}）と y（period={y.period}）を並べられる時点がありません")
    return X, Y


def _check_increment(y) -> None:
    if not isinstance(y, Increment):
        raise TypeError(f"y は Increment です（{type(y).__name__} が渡されました）")


# ============================================================
# 時系列回帰
# ============================================================

@dataclass(frozen=True)
class TimeSeriesFit:
    """時系列回帰の結果（a は系列、k はファクター）。係数は全期間で 1 つ。
    resid も全期間の係数で作るので、先の data を含む（過去の予測の評価には使えない）"""
    alpha: pd.Series                                           # a : 1 期あたり
    beta: pd.DataFrame                                         # a × k
    tstats: pd.DataFrame                                       # a × (alpha, k)
    resid: Increment                                           # y と同じ型


@dataclass(frozen=True, repr=False)
class TimeSeriesRegression(Estimator):
    """系列 a ごとに y_{a,t} = α_a + β_ak f_{k,t} + ε_{a,t}
    t 値は Newey–West（Bartlett weight）。nw_lags = 0 なら、不均一分散だけを考慮する"""
    nw_lags: int = 0

    def fit(self, y: Increment, factors: TS | None = None) -> TimeSeriesFit:
        """factors を省くと定数項だけの回帰（alpha は平均、tstats は平均の t 値）"""
        _check_increment(y)
        if isinstance(factors, MatrixTS):
            raise TypeError(f"factors は t × k の TS です（{type(factors).__name__} が渡されました）")
        F, Y = (pd.DataFrame(index=y.data.index), y.data) if factors is None else _align(factors, y)
        X = np.column_stack([np.ones(len(F)), F.to_numpy()])
        A = _ols(X)
        if A is None:
            raise ValueError("係数が決まりません（時点が足りないか、factors が共線です）")
        b = A @ Y.to_numpy()                                   # b_ka
        e = Y.to_numpy() - X @ b                               # ε_ta
        h = A[:, :, None] * e                                  # h_kta = A_kt ε_ta（係数の誤差への、時点 t の寄与）
        var = (h**2).sum(axis=1)
        for d in range(1, self.nw_lags + 1):
            var += 2 * (1 - d / (self.nw_lags + 1)) * (h[:, d:] * h[:, :-d]).sum(axis=1)
        coef = pd.DataFrame(b.T, index=Y.columns, columns=["alpha", *F.columns])
        return TimeSeriesFit(alpha=coef.iloc[:, 0], beta=coef.iloc[:, 1:], tstats=coef / np.sqrt(var.T),
                             resid=y._new(pd.DataFrame(e, index=Y.index, columns=Y.columns)))


# ============================================================
# クロスセクション回帰
# ============================================================

@dataclass(frozen=True)
class CrossSectionalFit:
    """クロスセクション回帰の結果。どちらも y と同じ型・同じ period"""
    coef: Increment                                            # t × k : ファクターリターン g_{k,t}
    resid: Increment                                           # t × a : 回帰に使わなかった系列は NaN


@dataclass(frozen=True, repr=False)
class CrossSectionalRegression(Estimator):
    """時点 t ごとに y_{a,t} = X_{ak,t-1} g_{k,t} + ε_{a,t}（exposure は期間の初めに分かっていたもの）
    intercept = True なら定数項 "const" を足す。業種 dummy のように、足すと 1 になる exposure があるときは False にする"""
    intercept: bool = True

    def design(self, X: pd.DataFrame, exposure: Exposure, names: list) -> tuple[np.ndarray, list]:
        """exposure と同じ columns の X（t × (a, k)）を、説明変数 X_tak（定数項を含む）とその名前にする"""
        factors = list(exposure.factors)
        Z = X[pd.MultiIndex.from_product([names, factors])].to_numpy().reshape(len(X), len(names), len(factors))
        if self.intercept:
            Z = np.concatenate([np.ones((*Z.shape[:2], 1)), Z], axis=2)
            factors = ["const", *factors]
        return Z, factors

    def fit(self, y: Increment, exposure: Exposure) -> CrossSectionalFit:
        """y や exposure が NaN の系列は、その時点の回帰から外す。係数が決まらない時点は返さない"""
        _check_increment(y)
        if not isinstance(exposure, Exposure):
            raise TypeError(f"exposure は Exposure です（{type(exposure).__name__} が渡されました）")
        X, Y = _align(exposure, y)
        names = [a for a in y.names if a in exposure.names]
        X, factors = self.design(X, exposure, names)
        R = Y[names].to_numpy(float)
        ok = np.isfinite(R) & np.isfinite(X).all(axis=2)
        g, e = np.full((len(Y), len(factors)), np.nan), np.full(R.shape, np.nan)
        for t in range(len(Y)):
            X_t, r_t = X[t, ok[t]], R[t, ok[t]]
            A = _ols(X_t)
            if A is not None:
                g[t] = A @ r_t
                e[t, ok[t]] = r_t - X_t @ g[t]
        done = np.isfinite(g).all(axis=1)
        if not done.any():
            raise ValueError("係数が決まる時点がありません（系列が足りないか、exposure が共線です。"
                             "業種 dummy などがあるときは intercept=False にします）")
        return CrossSectionalFit(coef=y._new(pd.DataFrame(g, index=Y.index, columns=factors)[done]),
                                 resid=y._new(pd.DataFrame(e, index=Y.index, columns=names)[done]))
