"""回帰：時系列回帰（系列ごと）と、クロスセクション回帰（時点ごと）。"""

from __future__ import annotations

import warnings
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
    説明変数が共線なら、当てはめ X b と残差は 1 つに決まるが、係数は決まらないので、
    列の大きさをそろえた後の係数の 2 乗和が最小の解にする（擬似逆行列）。全部 0 の説明変数の係数は 0。
    観測の数が、説明変数の張る次元以下（残差が 0 になる）ときは None"""
    return _ols_rank(X, w)[0]


def _ols_rank(X: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray | None, bool]:
    """_ols と、共線か（全部 0 ではない説明変数の数より、張る次元が小さいか）"""
    if w is not None:
        s = np.sqrt(w)
        A, collinear = _ols_rank(X * s[:, None])
        return (None if A is None else A * s[None, :]), collinear  # (X'WX)⁺ X'W
    scale = np.sqrt((X**2).sum(axis=0))                        # 説明変数の単位の差で、共線と間違えないため
    scale = np.where(scale > 0, scale, 1.0)
    U, d, Vt = np.linalg.svd(X / scale, full_matrices=False)
    rank = int((d > 1e-10 * d[0]).sum()) if d.size and d[0] > 0 else 0
    collinear = rank < (np.abs(X) > 0).any(axis=0).sum()
    if X.shape[0] <= rank:
        return None, collinear
    return (Vt[:rank].T / d[:rank]) @ U[:, :rank].T / scale[:, None], collinear


def _warn_collinear(n: int, what: str) -> None:
    if n:
        warnings.warn(f"{what}が共線です（{n} 回）。当てはめと残差は 1 つに決まりますが、係数は決まらないので、"
                      "列の大きさをそろえた後の 2 乗和が最小の解にしました。係数をそのまま読んだり、"
                      "係数から共分散を推定したりするときは、共線にならないように説明変数を選びます"
                      "（業種 dummy なら intercept=False）", stacklevel=3)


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
        for name, d in (("y", Y), ("factors", F)):
            if d.isna().to_numpy().any():
                bad = d.columns[d.isna().any()].tolist()
                raise ValueError(f"{name} に NaN があります（{bad[:5]}）。時系列回帰は NaN を扱わないので、"
                                 "系列を選ぶか期間を切って（between）から渡します")
        X = np.column_stack([np.ones(len(F)), F.to_numpy()])
        A, collinear = _ols_rank(X)
        if A is None:
            raise ValueError("時点が足りません（時点の数が、定数項と factors の張る次元以下です）")
        _warn_collinear(int(collinear), "定数項と factors ")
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
    intercept = True なら定数項 "const" を足す。業種 dummy のように、足すと 1 になる exposure があるときは False にする
    （True のままでも回帰はでき、残差は同じ。ただ定数項と業種の係数は共線で決まらず、そのままでは読めない）
    （市場と、業種の市場との差に分けるときは、結果を split_market に渡す）。
    weights（t × a の TS）を渡すと重み付き回帰。exposure と同じく、期間の初めに分かっていた値を使う（例：時価総額の平方根）。
    first：2 段階で回帰するときに、先に回帰する説明変数の名前（定数項があれば、定数項も 1 段目）。
    時点ごとに、1 段目の説明変数だけで回帰し、その残差を残りの説明変数で回帰する（どちらも同じ weights）。
    残りの説明変数の係数は、1 段目の説明変数を除いた回帰ではないので、全部を一度に入れた回帰とは係数も残差も違う。
    空（既定）なら、全部を一度に回帰する"""
    intercept: bool = True
    first: tuple = ()

    def __post_init__(self):
        if isinstance(self.first, str):
            raise TypeError(f"first は説明変数の名前の tuple です（{self.first!r} なら ({self.first!r},)）")
        object.__setattr__(self, "first", tuple(self.first))

    def _params(self) -> list[str]:
        return [p for p in super()._params() if self.first or not p.startswith("first=")]

    def solve(self, Z: np.ndarray, w: np.ndarray | None, factors: list) -> tuple[np.ndarray | None, bool]:
        """1 時点の回帰：Z（系列 n × 説明変数 k、design の並び）→ (A_kn か None、共線か)。係数は g = A r。
        first があれば 2 段階：g₁ = A₁ r、g₂ = A₂ (r − Z₁ g₁)"""
        if not self.first:
            return _ols_rank(Z, w)
        one = np.array([f == "const" or f in self.first for f in factors])
        A1, c1 = _ols_rank(Z[:, one], w)
        if A1 is None or one.all():
            return A1, c1
        A2, c2 = _ols_rank(Z[:, ~one], w)
        if A2 is None:
            return None, c1 or c2
        A = np.empty((len(factors), len(Z)))
        A[one], A[~one] = A1, A2 - (A2 @ Z[:, one]) @ A1        # A₂ (I − Z₁ A₁) を、n × n の行列を作らずに
        return A, c1 or c2

    def design(self, X: pd.DataFrame, exposure: Exposure, names: list) -> tuple[np.ndarray, list]:
        """exposure と同じ columns の X（t × (a, k)）を、説明変数 X_tak（定数項を含む）とその名前にする"""
        factors = list(exposure.factors)
        unknown = [f for f in self.first if f not in factors]
        if unknown:
            raise ValueError(f"first の {unknown} が exposure にありません（exposure：{factors}）")
        Z = X[pd.MultiIndex.from_product([names, factors])].to_numpy().reshape(len(X), len(names), len(factors))
        if self.intercept:
            Z = np.concatenate([np.ones((*Z.shape[:2], 1)), Z], axis=2)
            factors = ["const", *factors]
        return Z, factors

    def inputs(self, y: Increment, exposure: Exposure, weights: TS | None = None):
        """y、exposure、weights を並べる → (時点, 系列の名前, 説明変数の名前, R_ta, X_tak, W_ta か None)"""
        _check_increment(y)
        if not isinstance(exposure, Exposure):
            raise TypeError(f"exposure は Exposure です（{type(exposure).__name__} が渡されました）")
        X, Y = _align(exposure, y)
        known = set(exposure.names)
        names = [a for a in y.names if a in known]
        if not names:
            raise ValueError(f"y と exposure に共通の系列がありません（y：{y.names[:3]}…、exposure：{exposure.names[:3]}…）。"
                             "名前の型（文字列と数）も確かめます")
        W = None
        if weights is not None:
            if not isinstance(weights, TS) or isinstance(weights, MatrixTS):
                raise TypeError(f"weights は t × a の TS です（{type(weights).__name__} が渡されました）")
            Wd, Yw = _align(weights, y)
            t = Y.index.intersection(Yw.index)
            X, Y, W = X.loc[t], Y.loc[t], Wd.loc[t].reindex(columns=names).to_numpy(float)
            if (W < 0).any():
                raise ValueError("weights は 0 以上です")
        Z, factors = self.design(X, exposure, names)
        return Y.index, names, factors, Y[names].to_numpy(float), Z, W

    def cross_section(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> CrossSection:
        """時点ごとの回帰を作る。y、exposure、weights が NaN の系列は、その時点の回帰から外す"""
        index, names, factors, R, Z, W = self.inputs(y, exposure, weights)
        ok = np.isfinite(R) & np.isfinite(Z).all(axis=2)
        if W is not None:
            ok &= np.isfinite(W)
        T, N, K = Z.shape
        A, done = np.zeros((T, K, N)), np.zeros(T, bool)
        collinear = 0
        for t in range(T):
            A_t, c = self.solve(Z[t, ok[t]], None if W is None else W[t, ok[t]], factors)
            if A_t is not None:
                A[t][:, ok[t]], done[t] = A_t, True
                collinear += c
        if not done.any():
            raise ValueError("回帰できる時点がありません（どの時点も、系列の数が exposure の張る次元以下です）")
        _warn_collinear(collinear, "時点ごとの回帰で、exposure ")
        return CrossSection(index, names, factors, R, np.where(ok[:, :, None], Z, 0), A, ok, done)

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> CrossSectionalFit:
        """回帰できない時点（系列の数が、exposure の張る次元以下）は返さない"""
        cs = self.cross_section(y, exposure, weights)
        d = cs.done
        return CrossSectionalFit(coef=y._new(pd.DataFrame(cs.coef(cs.R)[d], index=cs.index[d], columns=cs.factors)),
                                 resid=y._new(pd.DataFrame(cs.resid(cs.R)[d], index=cs.index[d], columns=cs.names)))


def split_market(fit: CrossSectionalFit, y: Increment, exposure: Exposure, industries,
                 cap: TS | None = None) -> CrossSectionalFit:
    """業種 dummy（各系列で足すと 1）を入れた、intercept=False のクロスセクション回帰の結果 fit と、
    その回帰に渡した y、exposure を受け取り、
    業種の係数 h_j を、市場 m = Σ_j c_j h_j / Σ_j c_j と、業種の市場との差 g_j = h_j − m に分ける（Σ_j c_j g_j = 0）。
    c_j は、その時点の回帰に使った系列のうち、業種 j の系列の cap の和（cap を渡さなければ系列の数。cap が NaN の系列は数えない）。
    cap は exposure と同じく期間の初めに分かっていた値（例：時価総額）。業種以外の係数と残差は変えない。
    定数項と業種を両方入れ、Σ_j c_j g_j = 0 の制約で解いた回帰と同じ答えになる。
    その時点に系列が 1 つも無い業種は、g_j = 0"""
    industries = list(industries)
    coef, E = fit.coef.data, fit.resid.data
    if "const" in coef.columns:
        raise ValueError("fit は intercept=False の回帰の結果です（業種で市場が張れるので、定数項は要りません）")
    missing = [f for f in industries if f not in coef.columns]
    if not industries or missing:
        raise ValueError(f"industries {missing or industries} が fit の係数にありません（係数：{list(coef.columns)}）")
    used = E.notna().to_numpy()                                # その時点の回帰に使った系列
    _check_increment(y)
    X, _ = _align(exposure, y)                                 # 回帰と同じ並べ方（fit には回帰できなかった時点が無い）
    D = X.reindex(E.index)[pd.MultiIndex.from_product([E.columns, industries])].to_numpy(float)
    D = D.reshape(*E.shape, len(industries))                   # t × a × j
    if not np.isfinite(D[used]).all():
        raise ValueError("exposure が fit と同じ時点・系列に並びません（fit と同じ exposure を渡します）")
    if (np.abs(D[used].sum(axis=1) - 1) > 1e-8).any():
        raise ValueError("industries の exposure は、各系列で足すと 1 です（どれか 1 つの業種に属する）")
    C = np.ones(E.shape)
    if cap is not None:
        if not isinstance(cap, TS) or isinstance(cap, MatrixTS):
            raise TypeError(f"cap は t × a の TS です（{type(cap).__name__} が渡されました）")
        C = _align(cap, y)[0].reindex(index=E.index, columns=E.columns).to_numpy(float)
        if (C < 0).any():
            raise ValueError("cap は 0 以上です")
    w = np.where(used & np.isfinite(C), C, 0.0)
    c = np.einsum("ta,taj->tj", w, np.nan_to_num(D))           # t × j
    H = coef[industries].to_numpy()
    total = c.sum(axis=1)
    m = np.where(total > 0, (c * H).sum(axis=1) / np.where(total > 0, total, 1), np.nan)
    present = np.einsum("ta,taj->tj", used.astype(float), np.nan_to_num(D)) > 0   # その時点に系列のある業種
    g = np.where(present, H - m[:, None], 0.0)                 # 系列の無い業種は、市場との差も 0
    out = pd.concat([pd.DataFrame({"market": m}, index=coef.index), coef.drop(columns=industries),
                     pd.DataFrame(g, index=coef.index, columns=industries)], axis=1)
    return CrossSectionalFit(coef=fit.coef._new(out), resid=fit.resid)
