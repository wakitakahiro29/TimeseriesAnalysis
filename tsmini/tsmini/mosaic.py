"""モザイク検定：ファクターモデルの残差に、系列にまたがる共通の動きが残っていないかを調べる。

r_{at} = Σ_k X_{ak} f_{kt} + ε_{at} について
  H0：ε_{at} は系列の間で独立。block（短い期間）の中では、各系列の ε の分布は変わらない
  H1：系列にまたがる共通の動き（足りないファクター）が ε に残っている
block × 系列のグループ（タイル）ごとに回帰し、タイルの中で日を並べ替えて null 分布を作る。"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from scipy.linalg import eigh
from sklearn.decomposition import SparsePCA

from .core import TS
from .estimators import Estimator
from .matrix import Exposure
from .regression import CrossSectionalRegression
from .series import Increment
from .timeline import asof


# ============================================================
# 統計量：残差の行列 E（日 × 系列。NaN はその日に使わない系列）→ 数。大きいほど H1 らしい
# 正規化は、受け取った行列から毎回計算する（実データの値を使い回すと、null 分布がずれる）
# ============================================================

def _normalized(E: np.ndarray) -> np.ndarray:
    """ε / (σ̂_a ŝ_t)（σ̂_a：系列の標準偏差、ŝ_t：その日の大きさ = 系列で割った後の 2 乗平均の平方根）。
    ŝ_t で割るのは、全系列に共通のボラティリティの変動を取り除くため（無相関でも独立ではないので、
    残すと並べ替えの null 分布がずれる）。使えないマスは NaN のまま"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列や日
        s = np.nanstd(E, axis=0)
        Z = E / np.where((np.isfinite(E).sum(axis=0) > 1) & (s > 0), s, np.nan)
        d = np.sqrt(np.nanmean(Z**2, axis=1))
    return Z / np.where(d > 0, d, np.nan)[:, None]


def _scaled(E: np.ndarray) -> np.ndarray:
    """_normalized の後、使えない系列と日を落とし、NaN を 0 にする"""
    Z = _normalized(E)
    Z = Z[:, np.isfinite(Z).sum(axis=0) > 1]
    return np.nan_to_num(Z[np.isfinite(Z).any(axis=1)])


def _max_corr(E: np.ndarray) -> np.ndarray:
    """ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関（系列ごと）"""
    Z = _scaled(E)
    U = Z / np.linalg.norm(Z, axis=0)
    C = np.abs(U.T @ U)
    np.fill_diagonal(C, 0)
    return C.max(axis=0)


@dataclass(frozen=True)
class MMC:
    """ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関の平均（mean maximum correlation）"""

    def __call__(self, E: np.ndarray) -> float:
        return float(_max_corr(E).mean())


@dataclass(frozen=True)
class QMC:
    """ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関の、quantile 分位点（quantile maximum correlation）。
    平均（MMC）では薄まる、少数の系列のかたまりに強い。系列の 1 − quantile より多くが、
    強く連動するかたまりに入っていると、統計量が大きくなる"""
    quantile: float = 0.99

    def __post_init__(self):
        if not 0 < self.quantile <= 1:
            raise ValueError(f"quantile は 0 より大きく 1 以下です（{self.quantile}）")

    def __call__(self, E: np.ndarray) -> float:
        return float(np.quantile(_max_corr(E), self.quantile))


@dataclass(frozen=True)
class MaxEig:
    """ε / (σ̂_a ŝ_t) の第 1 主成分が説明する割合 λ_max / Σλ"""

    def __call__(self, E: np.ndarray) -> float:
        Z = _scaled(E)
        G = Z @ Z.T if Z.shape[0] < Z.shape[1] else Z.T @ Z    # 小さいほうの行列で計算する（固有値は同じ）
        n = len(G)
        return float(eigh(G, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0] / np.trace(G))


@dataclass(frozen=True)
class SparsePCAR2:
    """ε / (σ̂_a ŝ_t) を、sparse PCA の n_components 個の成分で説明できる割合 R²"""
    n_components: int = 1
    alpha: float = 1.0

    def __call__(self, E: np.ndarray) -> float:
        Z = _scaled(E)
        pca = SparsePCA(self.n_components, alpha=self.alpha, random_state=0)
        resid = Z - pca.inverse_transform(pca.fit_transform(Z))
        return float(1 - (resid**2).sum() / ((Z - Z.mean(axis=0)) ** 2).sum())


def _day_scaled(E: np.ndarray) -> np.ndarray:
    """ε / ŝ_t（ŝ_t は _normalized と同じ、その日の大きさ。系列ごとの大きさは残す）。使えないマスは 0"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列
        return np.nan_to_num(_normalized(E) * np.nanstd(E, axis=0))


@dataclass(frozen=True, repr=False, eq=False)
class VarianceRatio:
    """決めた portfolio w の、残差のリスクの倍率 b² = Σ_t (Σ_a w_a ε_{at} / ŝ_t)² / Σ_t Σ_a w_a² (ε_{at} / ŝ_t)²
    （ŝ_t：その日の大きさ。全系列に共通のボラティリティの変動を取り除く）。
    portfolio の残差の分散が、系列が独立なとき（個別リスクの和）の何倍か。独立なら 1 のまわり。
    weights：系列の名前を index にした Series（portfolio 1 本）か DataFrame（列ごとに 1 本）。
    統計量は、portfolio ごとの b² の最大（モザイク検定では、並べ替えでも最大を取るので、本数の分の補正も正確）。
    portfolio ごとの値は ratios。
    w は検定する期間とは別の期間で決める（同じ期間の残差で選んだ portfolio は、ノイズだけでも b² が大きく出る）。
    w に無い系列の重みは 0。行列（日 × 系列）を渡すときは、列の並びが w と同じ。
    DataFrame や Increment を渡すと系列の名前で合わせ、MosaicTest では align で合わせる"""
    weights: pd.Series | pd.DataFrame

    def __post_init__(self):
        w = self.weights
        if not isinstance(w, (pd.Series, pd.DataFrame)) or not w.index.is_unique:
            raise ValueError("weights は、系列の名前を index にした（重複の無い）pd.Series か pd.DataFrame です")
        if not np.isfinite(w.to_numpy(float)).all():
            raise ValueError("weights に NaN があります（持たない系列は 0 にします）")

    def __repr__(self) -> str:
        w = self.weights
        k = "" if isinstance(w, pd.Series) else f"、{w.shape[1]} 本"
        return f"VarianceRatio(weights=<{len(w)} 系列{k}>)"

    def align(self, names) -> VarianceRatio:
        """系列の並びを names に合わせる（w に無い系列は 0）"""
        w = self.weights.reindex(names).fillna(0.0)
        if not (w.to_numpy(float).reshape(len(w), -1) != 0).any(axis=0).all():
            raise ValueError("weights の系列が、残差の系列に 1 つもない portfolio があります")
        return VarianceRatio(w)

    def ratios(self, E) -> np.ndarray | pd.Series:
        """portfolio ごとの b²（DataFrame や Increment を渡すと、portfolio の名前を index にした Series）"""
        if isinstance(E, TS):
            E = E.data
        if isinstance(E, pd.DataFrame):
            w = self.weights
            keys = w.columns if isinstance(w, pd.DataFrame) else [w.name]
            return pd.Series(self.align(E.columns).ratios(E.to_numpy(float)), index=keys)
        W = self.weights.to_numpy(float).reshape(len(self.weights), -1)
        if len(W) != E.shape[1]:
            raise ValueError(f"weights の系列の数 {len(W)} が、残差の系列の数 {E.shape[1]} と違います")
        Y = _day_scaled(E)
        return ((Y @ W) ** 2).sum(axis=0) / ((Y**2) @ W**2).sum(axis=0)

    def __call__(self, E) -> float:
        return float(np.max(self.ratios(E)))


def principal_portfolios(resid: Increment, exposure: Exposure, n: int = 1, intercept: bool = True,
                         n_names: int | None = None) -> pd.DataFrame:
    """resid の期間で、残差のリスクの倍率 b²（VarianceRatio）が大きい、ファクター中立な portfolio を上位 n 本。
    中立：resid の最後の日に分かっている exposure X について X′w = 0。intercept なら Σ_a w_a = 0 も
    （exposure に定数の列がもうあれば、False でよい。入れても結果は同じ）。
    b² が最大の中立な portfolio は、z = ε / (σ̂_a ŝ_t) の、X′(v / σ̂) = 0 の中での第 1 主成分 v から w = v / σ̂。
    2 本目からは、それまでの v と直交する中で最大のもの。
    n_names：portfolio ごとに |w_a σ̂_a| の大きい n_names 系列だけを残し、その系列の中で中立にし直す（読みやすくする）。
    結果：系列 × n（列は 1, …, n）。各列 Σ_a |w_a| = 1 で、絶対値の最大の重みが正。実質の系列の数は 1 / Σ_a w_a²。
    exposure の無い系列と、resid で σ̂ を計算できない系列の重みは 0。
    resid は重みなしの回帰で作る（重み付きの回帰の残差には、exposure の方向に見かけの相関がある）"""
    if not isinstance(exposure, Exposure):
        raise TypeError(f"exposure は Exposure です（{type(exposure).__name__} が渡されました）")
    if n < 1 or (n_names is not None and n_names < 2):
        raise ValueError(f"n は 1 以上、n_names は 2 以上です（n={n}、n_names={n_names}）")
    E = resid.data
    i = asof(exposure.data.index, E.index[-1:], strict=False)[0]
    if i < 0:
        raise ValueError(f"resid の最後の日（{E.index[-1]:%Y-%m-%d}）までに分かっている exposure がありません")
    X = exposure.data.iloc[i].unstack().reindex(index=E.columns, columns=exposure.factors).to_numpy(float)
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    R = E.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列
        Z, sigma = _normalized(R), np.nanstd(R, axis=0)
    ok = np.isfinite(Z).any(axis=0) & np.isfinite(X).all(axis=1)
    Z, C, s = np.nan_to_num(Z[:, ok]), X[ok] / sigma[ok, None], sigma[ok]   # X′w = 0 ⇔ C′v = 0
    _, _, Vt = np.linalg.svd(Z - (Z @ C) @ np.linalg.pinv(C), full_matrices=False)
    V = Vt[:n].T
    if n_names is not None:
        for j in range(V.shape[1]):
            keep = np.argsort(-np.abs(V[:, j]))[:n_names]
            v = np.zeros(len(V))
            v[keep] = V[keep, j] - C[keep] @ (np.linalg.pinv(C[keep]) @ V[keep, j])
            if np.linalg.norm(v) < 1e-8 * np.linalg.norm(V[keep, j]):
                raise ValueError(f"{n_names} 系列では、中立な portfolio を作れません（n_names を増やします）")
            V[:, j] = v
    W = V / s[:, None]
    W = W / np.abs(W).sum(axis=0)
    W = W * np.sign(W[np.abs(W).argmax(axis=0), np.arange(W.shape[1])])
    out = np.zeros((len(E.columns), W.shape[1]))
    out[ok] = W
    return pd.DataFrame(out, index=E.columns, columns=range(1, W.shape[1] + 1))


# ============================================================
# 検定
# ============================================================

@dataclass(frozen=True)
class TestResult:
    """残差の検定の結果"""
    __test__ = False                                           # pytest にテストではないと伝える
    statistic: float                                           # 実データの S(ε̂)
    null: np.ndarray                                           # 並べ替えた残差での S（並べ替えの回数だけ）
    pvalue: float                                              # (1 + #{null ≥ statistic}) / (回数 + 1)
    resid: Increment                                           # 統計量を計算した残差 ε̂。使わなかったマスは NaN


def _pvalue(statistic: float, null: np.ndarray) -> float:
    return float((1 + (null >= statistic).sum()) / (len(null) + 1))


@dataclass(frozen=True, repr=False)
class MosaicTest(Estimator):
    """block 日ごとに、系列をランダムに D = max(2, ⌈N / (group_size × K)⌉) グループに分け（K は説明変数の数）、
    タイル（block × グループ）ごとに、その系列だけで回帰して残差を作る。
    exposure_at：タイルの回帰に使う exposure と weights。"date"（既定）は各日の値で日ごとに回帰する
    （exposure の変化が十分遅ければ、並べ替えはほぼ正確）。"block_start" は block の初めの値を block の中で使う
    （残差がタイルの ε だけで決まるので、並べ替えは正確）。
    block の途中で欠ける系列は、その block では使わない。タイルの系列で exposure が全部 0 の説明変数は、そのタイルの回帰から外す。
    day_scale：その日の大きさ ŝ を計算する範囲。"tile"（既定）は、統計量に渡す前にタイルの中だけで ŝ_{g,t} を
    計算して割る（タイルの行は並べ替えでもまとまって動くので、実データと並べ替えで ŝ の意味が同じになる）。
    "all" は、統計量の中で全系列から ŝ_t を計算する（並べ替えた行列では別々の日の大きさが混ざる）。
    statistic に align(names) があれば、それで系列の並びを合わせてから使う（VarianceRatio など）"""
    statistic: object = MMC()
    block: int = 10
    group_size: int = 5
    n_perm: int = 999
    seed: int = 0
    n_jobs: int = 1
    regression: CrossSectionalRegression = CrossSectionalRegression()
    day_scale: str = "tile"
    exposure_at: str = "date"

    def __post_init__(self):
        if self.block < 2 or self.n_perm < 1 or self.group_size < 1:
            raise ValueError("block は 2 以上、n_perm と group_size は 1 以上です")
        if self.day_scale not in ("all", "tile"):
            raise ValueError(f"day_scale は 'all' か 'tile' です（{self.day_scale!r} が渡されました）")
        if self.exposure_at not in ("date", "block_start"):
            raise ValueError(f"exposure_at は 'date' か 'block_start' です（{self.exposure_at!r} が渡されました）")

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> TestResult:
        index, names, factors, R, X, W = self.regression.inputs(y, exposure, weights)
        statistic = self.statistic.align(names) if hasattr(self.statistic, "align") else self.statistic
        group_seed, *perm_seeds = np.random.SeedSequence(self.seed).spawn(1 + self.n_perm)
        E, groups = self._residuals(R, X, W, np.random.default_rng(group_seed), factors)
        if not np.isfinite(E).any():
            raise ValueError("残差を計算できるタイルがありません（タイルの系列の数が、exposure の張る次元以下です）")
        Z = _tile_scaled(E, groups, self.block) if self.day_scale == "tile" else E
        value = float(statistic(Z))
        chunks = np.array_split(np.arange(self.n_perm), min(self.n_perm, 4 * effective_n_jobs(self.n_jobs)))
        null = np.concatenate(Parallel(n_jobs=self.n_jobs)(
            delayed(_null)(Z, groups, self.block, [perm_seeds[i] for i in c], statistic) for c in chunks))
        return TestResult(statistic=value, null=null, pvalue=_pvalue(value, null),
                          resid=y._new(pd.DataFrame(E, index=index, columns=names)))

    def _residuals(self, R: np.ndarray, X: np.ndarray, W, rng, factors: list | None = None) -> tuple[np.ndarray, np.ndarray]:
        """タイルごとの残差 E と、block ごとの系列のグループ番号。回帰は regression.solve（first があれば 2 段階）"""
        factors = list(range(X.shape[2])) if factors is None else factors
        E = np.full(R.shape, np.nan)
        starts = range(0, len(R), self.block)
        groups = np.zeros((len(starts), R.shape[1]), int)
        for b, s in enumerate(starts):
            days = np.arange(s, min(s + self.block, len(R)))
            used = days[:1] if self.exposure_at == "block_start" else days     # exposure と weights を使う日
            ok = np.isfinite(R[days]).all(axis=0) & np.isfinite(X[used]).all(axis=(0, 2))
            if W is not None:
                ok &= np.isfinite(W[used]).all(axis=0)
            idx = rng.permutation(np.flatnonzero(ok))
            D = max(2, -(-len(idx) // (self.group_size * X.shape[2])))
            for g, members in enumerate(np.array_split(idx, D)):
                groups[b, members] = g
                for t in days:
                    u = s if self.exposure_at == "block_start" else t
                    if u == t or t == s:                                    # block_start なら block で 1 回だけ
                        Xg = X[u][members]
                        used_k = (Xg != 0).any(axis=0)                     # タイルに居ない業種 dummy などは残差に効かない
                        Xg = Xg[:, used_k]
                        A = (self.regression.solve(Xg, None if W is None else W[u, members],
                                                   [f for f, k in zip(factors, used_k) if k])[0]
                             if Xg.shape[1] else np.zeros((0, len(members))))
                    if A is not None:
                        r = R[t, members]
                        E[t, members] = r - Xg @ (A @ r)                    # (I − X A) r
        return E, groups


def _tile_scaled(E: np.ndarray, groups: np.ndarray, block: int) -> np.ndarray:
    """ε / ŝ_{g,t}。ŝ_{g,t} はタイル（block × グループ g）の中の、日 t の ε / σ̂_a の 2 乗平均の平方根。
    系列ごとの大きさ σ̂_a は残す（統計量が自分で正規化する。VarianceRatio は大きさのまま使う）。
    σ̂_a は並べ替えても変わらず、タイルの行はまとまって動くので、並べ替えとこの正規化は入れ替えられる"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列や日
        Z = E / np.nanstd(E, axis=0)
        out = E.copy()
        for b, s in enumerate(range(0, len(E), block)):
            for g in np.unique(groups[b]):
                cols = groups[b] == g
                d = np.sqrt(np.nanmean(Z[s:s + block, cols] ** 2, axis=1))
                out[s:s + block, cols] /= np.where(d > 0, d, np.nan)[:, None]
    return out


def _null(E: np.ndarray, groups: np.ndarray, block: int, seeds: list, statistic) -> np.ndarray:
    """タイルの中で日（その日のタイル内の全系列）をまとめて並べ替え、統計量を計算する"""
    T, N = E.shape
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        src = np.empty((T, N), int)                            # 各マスが、どの日の値を持ってくるか
        for b, s in enumerate(range(0, T, block)):
            L = min(block, T - s)
            perm = np.argsort(rng.random((groups[b].max() + 1, L)), axis=1)  # グループごとの日の並べ替え
            src[s:s + L] = s + perm[groups[b]].T
        out.append(statistic(E[src, np.arange(N)]))
    return np.array(out, float)
