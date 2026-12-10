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

def _ols(X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray | None:
    """X: (観測 n, 説明変数 k) → A_kn。係数は b_k = A_kn y_n。w を渡すと重み付き（Σ_n w_n ε_n² を最小にする）。
    係数が 1 つに決まらないとき（観測が足りない、説明変数が共線）は None"""
    if w is not None:
        s = np.sqrt(w)
        A = _ols(X * s[:, None])
        return None if A is None else A * s[None, :]             # (X'WX)⁻¹ X'W
    scale = np.sqrt((X**2).sum(axis=0))                        # 説明変数の単位の差で、共線と間違えないため
    if X.shape[0] <= X.shape[1] or (scale == 0).any():
        return None
    U, d, Vt = np.linalg.svd(X / scale, full_matrices=False)
    if d[-1] < 1e-10 * d[0]:
        return None
    return (Vt.T / d) @ U.T / scale[:, None]


def _constrained_ols(X: np.ndarray, w: np.ndarray | None, c: np.ndarray) -> np.ndarray | None:
    """制約 c_k b_k = 0 の下で _ols と同じ A_kn を返す。b = Q h（Q の列は c に直交する）として h を回帰で決める"""
    if not c.any():
        return None
    Q = np.linalg.svd(c[None, :])[2][1:].T                     # k × (k − 1)
    H = _ols(X @ Q, w)
    return None if H is None else Q @ H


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
class CrossSection:
    """全時点の、時点ごとの回帰。g_t = A_t r_t、残差は r_t − X_t g_t（a は系列、k は説明変数）。
    回帰に使わないマス（ok が False）は、X と A を 0 にしてある"""
    index: pd.Index
    names: list
    factors: list
    R: np.ndarray                                              # t × a
    X: np.ndarray                                              # t × a × k
    A: np.ndarray                                              # t × k × a
    ok: np.ndarray                                             # t × a : その時点の回帰に使う系列
    done: np.ndarray                                           # t : 係数が決まった時点

    def coef(self, R: np.ndarray) -> np.ndarray:
        """t × a の R（使わないマスは何でもよい）→ t × k の係数"""
        return np.einsum("tka,ta->tk", self.A, np.where(self.ok, R, 0))

    def resid(self, R: np.ndarray) -> np.ndarray:
        """t × a の R → 同じ回帰の残差（使わないマスは NaN）"""
        return np.where(self.ok, R - np.einsum("tak,tk->ta", self.X, self.coef(R)), np.nan)


@dataclass(frozen=True)
class CrossSectionalFit:
    """クロスセクション回帰の結果。どちらも y と同じ型・同じ period"""
    coef: Increment                                            # t × k : ファクターリターン g_{k,t}
    resid: Increment                                           # t × a : 回帰に使わなかった系列は NaN


@dataclass(frozen=True, repr=False)
class CrossSectionalRegression(Estimator):
    """時点 t ごとに y_{a,t} = X_{ak,t-1} g_{k,t} + ε_{a,t}（exposure は期間の初めに分かっていたもの）
    intercept = True なら定数項 "const" を足す。
    industries：業種 dummy の exposure の名前（各系列で足すと 1）。定数項と業種を両方入れ、
    業種のファクターリターンの加重和が 0（Σ_j c_j g_j = 0）という制約で係数を決める。c_j は業種 j の系列の cap の和で、
    cap を渡さなければ系列の数。残差は、定数項を入れずに業種だけで回帰したときと同じ。
    weights（t × a の TS）を渡すと重み付き回帰。exposure と同じく、期間の初めに分かっていた値を使う（例：時価総額の平方根）。
    cap（t × a の TS）も同じく期間の初めの値（例：時価総額）"""
    intercept: bool = True
    industries: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "industries", tuple(self.industries))
        if self.industries and not self.intercept:
            raise ValueError("industries を使うときは intercept=True にします（定数項と業種の両方を入れて、制約で決めます）")

    def design(self, X: pd.DataFrame, exposure: Exposure, names: list) -> tuple[np.ndarray, list]:
        """exposure と同じ columns の X（t × (a, k)）を、説明変数 X_tak（定数項を含む）とその名前にする"""
        factors = list(exposure.factors)
        missing = [f for f in self.industries if f not in factors]
        if missing:
            raise ValueError(f"industries {missing} が exposure にありません（exposure：{factors}）")
        Z = X[pd.MultiIndex.from_product([names, factors])].to_numpy().reshape(len(X), len(names), len(factors))
        if self.intercept:
            Z = np.concatenate([np.ones((*Z.shape[:2], 1)), Z], axis=2)
            factors = ["const", *factors]
        return Z, factors

    def inputs(self, y: Increment, exposure: Exposure, weights: TS | None = None, cap: TS | None = None):
        """y、exposure、weights、cap を並べる → (時点, 系列の名前, 説明変数の名前, R_ta, X_tak, W_ta か None, C_ta か None)"""
        _check_increment(y)
        if not isinstance(exposure, Exposure):
            raise TypeError(f"exposure は Exposure です（{type(exposure).__name__} が渡されました）")
        if cap is not None and not self.industries:
            raise ValueError("cap は industries を使うときだけ渡します")
        X, Y = _align(exposure, y)
        names = [a for a in y.names if a in exposure.names]
        side = {}
        for key, v in (("weights", weights), ("cap", cap)):
            if v is None:
                continue
            if not isinstance(v, TS) or isinstance(v, MatrixTS):
                raise TypeError(f"{key} は t × a の TS です（{type(v).__name__} が渡されました）")
            side[key], Yv = _align(v, y)
            Y = Y.loc[Y.index.intersection(Yv.index)]
        X = X.loc[Y.index]
        W, C = (side[k].loc[Y.index].reindex(columns=names).to_numpy(float) if k in side else None
                for k in ("weights", "cap"))
        for key, v in (("weights", W), ("cap", C)):
            if v is not None and (v < 0).any():
                raise ValueError(f"{key} は 0 以上です")
        Z, factors = self.design(X, exposure, names)
        if self.industries:
            total = Z[:, :, [factors.index(f) for f in self.industries]].sum(axis=2)
            if (np.abs(total[np.isfinite(total)] - 1) > 1e-8).any():
                raise ValueError("industries の exposure は、各系列で足すと 1 です（どれか 1 つの業種に属する）")
        return Y.index, names, factors, Y[names].to_numpy(float), Z, W, C

    def cross_section(self, y: Increment, exposure: Exposure, weights: TS | None = None,
                      cap: TS | None = None) -> CrossSection:
        """時点ごとの回帰を作る。y、exposure、weights、cap が NaN の系列は、その時点の回帰から外す"""
        index, names, factors, R, Z, W, C = self.inputs(y, exposure, weights, cap)
        ok = np.isfinite(R) & np.isfinite(Z).all(axis=2)
        for v in (W, C):
            if v is not None:
                ok &= np.isfinite(v)
        T, N, K = Z.shape
        ind = [factors.index(f) for f in self.industries]
        A, done = np.zeros((T, K, N)), np.zeros(T, bool)
        for t in range(T):
            Z_t, w_t = Z[t, ok[t]], None if W is None else W[t, ok[t]]
            if ind:
                c = np.zeros(K)
                c[ind] = (np.ones(len(Z_t)) if C is None else C[t, ok[t]]) @ Z_t[:, ind]
                A_t = _constrained_ols(Z_t, w_t, c)
            else:
                A_t = _ols(Z_t, w_t)
            if A_t is not None:
                A[t][:, ok[t]], done[t] = A_t, True
        if not done.any():
            raise ValueError("係数が決まる時点がありません（系列が足りないか、exposure が共線です。"
                             "業種 dummy があるときは industries に業種の名前を渡します）")
        return CrossSection(index, names, factors, R, np.where(ok[:, :, None], Z, 0), A, ok, done)

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None,
            cap: TS | None = None) -> CrossSectionalFit:
        """係数が決まらない時点は返さない"""
        cs = self.cross_section(y, exposure, weights, cap)
        d = cs.done
        return CrossSectionalFit(coef=y._new(pd.DataFrame(cs.coef(cs.R)[d], index=cs.index[d], columns=cs.factors)),
                                 resid=y._new(pd.DataFrame(cs.resid(cs.R)[d], index=cs.index[d], columns=cs.names)))
