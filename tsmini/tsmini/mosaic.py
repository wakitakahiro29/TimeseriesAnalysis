"""モザイク検定：ファクターモデルの残差に、まだ構造が残っていないかを調べる。

r_{at} = Σ_k X_{ak} f_{kt} + ε_{at} について
  H0：ε_{at} は系列の間で独立で、ファクターリターン f とも独立。block（短い期間）の中では、各系列の ε の分布は変わらない
  H1：系列にまたがる共通の動き（足りないファクター）が ε に残っている（統計量 MMC など）
      または ε が f と相関している（統計量 FactorCorr。exposure の誤りなど）
block × 系列のグループ（タイル）ごとに回帰し、タイルの中で日を並べ替えて null 分布を作る。"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from scipy.linalg import eigh
from sklearn.decomposition import SparsePCA

from .core import TS
from .estimators import Estimator
from .matrix import Exposure
from .regression import CrossSectionalRegression, _ols
from .series import Increment


# ============================================================
# 統計量：残差の行列 E（日 × 系列。NaN はその日に使わない系列）→ 数。大きいほど H1 らしい
# 正規化は、受け取った行列から毎回計算する（実データの値を使い回すと、null 分布がずれる）
# uses_factors = True の統計量は、(E, F) を受け取る。F は日 × 系列 × ファクターで、
# F[t, a] は系列 a のタイル以外の系列で推定したファクターリターン（a の ε を含まない）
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


@dataclass(frozen=True)
class MMC:
    """ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関の平均（mean maximum correlation）"""

    def __call__(self, E: np.ndarray) -> float:
        Z = _scaled(E)
        U = Z / np.linalg.norm(Z, axis=0)
        C = np.abs(U.T @ U)
        np.fill_diagonal(C, 0)
        return float(C.max(axis=0).mean())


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


@dataclass(frozen=True)
class FactorCorr:
    """ε / (σ̂_a ŝ_t) と各ファクターリターンの相関について、絶対値のファクターでの最大の、系列での平均。
    ファクターリターンは、その系列のタイルを除いて推定したもの（同じ回帰から来る見かけの相関を避ける）"""
    uses_factors: ClassVar[bool] = True

    def __call__(self, E: np.ndarray, F: np.ndarray) -> float:
        E = _normalized(E)
        m = np.isfinite(E)[:, :, None] & np.isfinite(F)        # 日 × 系列 × ファクター
        n = m.sum(axis=0)
        e = np.where(m, E[:, :, None], 0.0)
        f = np.where(m, F, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(m, e - e.sum(axis=0) / n, 0.0)
            f = np.where(m, f - f.sum(axis=0) / n, 0.0)
            rho = (e * f).sum(axis=0) / np.sqrt((e * e).sum(axis=0) * (f * f).sum(axis=0))
        rho = np.where(n > 2, np.abs(rho), np.nan)
        best = rho.max(axis=1, initial=-np.inf, where=np.isfinite(rho))
        return float(best[np.isfinite(best)].mean())


# ============================================================
# 検定
# ============================================================

def _call(statistic, E: np.ndarray, F) -> float:
    return statistic(E, F) if getattr(statistic, "uses_factors", False) else statistic(E)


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
    exposure と weights は、block の初めに分かっているものを block の中で使う（日ごとに変わると、並べ替えが正確でなくなる）。
    block の途中で欠ける系列は、その block では使わない。
    statistic=FactorCorr() なら、残差とファクターリターンの相関を調べる。ファクターリターンは、タイルごとに
    そのタイル以外の系列で推定する。並べ替えるのは残差だけ。
    day_scale：統計量に渡す前に、その日の大きさ ŝ_t で割る範囲。"all" は統計量の中で全系列から計算する（既定）。
    "tile" は先にタイルの中だけで ŝ_{g,t} を計算して割る（タイルの行は並べ替えでもまとまって動くので、
    実データと並べ替えで ŝ の意味が同じになる。代わりに ŝ_{g,t} は少ない系列から計算するのでノイズが大きい）"""
    statistic: object = MMC()
    block: int = 10
    group_size: int = 5
    n_perm: int = 999
    seed: int = 0
    n_jobs: int = 1
    regression: CrossSectionalRegression = CrossSectionalRegression()
    day_scale: str = "all"

    def __post_init__(self):
        if self.block < 2 or self.n_perm < 1 or self.group_size < 1:
            raise ValueError("block は 2 以上、n_perm と group_size は 1 以上です")
        if self.day_scale not in ("all", "tile"):
            raise ValueError(f"day_scale は 'all' か 'tile' です（{self.day_scale!r} が渡されました）")

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> TestResult:
        index, names, _, R, X, W = self.regression.inputs(y, exposure, weights)
        group_seed, *perm_seeds = np.random.SeedSequence(self.seed).spawn(1 + self.n_perm)
        uses_factors = getattr(self.statistic, "uses_factors", False)
        E, F, groups = self._residuals(R, X, W, np.random.default_rng(group_seed), uses_factors)
        if not np.isfinite(E).any():
            raise ValueError("残差を計算できるタイルがありません（系列が足りないか、exposure が共線です）")
        Z = _tile_scaled(E, groups, self.block) if self.day_scale == "tile" else E
        statistic = float(_call(self.statistic, Z, F))
        chunks = np.array_split(np.arange(self.n_perm), min(self.n_perm, 4 * effective_n_jobs(self.n_jobs)))
        null = np.concatenate(Parallel(n_jobs=self.n_jobs)(
            delayed(_null)(Z, F, groups, self.block, [perm_seeds[i] for i in c], self.statistic) for c in chunks))
        return TestResult(statistic=statistic, null=null, pvalue=_pvalue(statistic, null),
                          resid=y._new(pd.DataFrame(E, index=index, columns=names)))

    def _residuals(self, R: np.ndarray, X: np.ndarray, W, rng, uses_factors: bool = False):
        """タイルごとの残差 E、（uses_factors なら）タイルの外で推定したファクターリターン F、block ごとの系列のグループ番号"""
        E = np.full(R.shape, np.nan)
        F = np.full((*R.shape, X.shape[2]), np.nan) if uses_factors else None
        starts = range(0, len(R), self.block)
        groups = np.zeros((len(starts), R.shape[1]), int)
        for b, s in enumerate(starts):
            rows, Xb = slice(s, s + self.block), X[s]          # block の初めの exposure
            ok = np.isfinite(R[rows]).all(axis=0) & np.isfinite(Xb).all(axis=1)
            if W is not None:
                ok &= np.isfinite(W[s])
            idx = rng.permutation(np.flatnonzero(ok))
            D = max(2, -(-len(idx) // (self.group_size * Xb.shape[1])))
            for g, members in enumerate(np.array_split(idx, D)):
                groups[b, members] = g
                A = _ols(Xb[members], None if W is None else W[s, members])
                if A is not None:
                    r = R[rows][:, members]
                    E[rows, members] = r - r @ (Xb[members] @ A).T          # (I − X A) r
                if uses_factors:
                    others = np.setdiff1d(idx, members)
                    A = _ols(Xb[others], None if W is None else W[s, others])
                    if A is not None:
                        F[rows, members] = (R[rows][:, others] @ A.T)[:, None, :]   # このタイルを除いて推定した f̂
        return E, F, groups


def _tile_scaled(E: np.ndarray, groups: np.ndarray, block: int) -> np.ndarray:
    """ε / (σ̂_a ŝ_{g,t})。ŝ_{g,t} はタイル（block × グループ g）の中の、日 t の 2 乗平均の平方根。
    σ̂_a は並べ替えても変わらず、タイルの行はまとまって動くので、並べ替えとこの正規化は入れ替えられる"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列や日
        Z = E / np.nanstd(E, axis=0)
        for b, s in enumerate(range(0, len(E), block)):
            for g in np.unique(groups[b]):
                cols = groups[b] == g
                d = np.sqrt(np.nanmean(Z[s:s + block, cols] ** 2, axis=1))
                Z[s:s + block, cols] /= np.where(d > 0, d, np.nan)[:, None]
    return Z


def _null(E: np.ndarray, F, groups: np.ndarray, block: int, seeds: list, statistic) -> np.ndarray:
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
        out.append(_call(statistic, E[src, np.arange(N)], F))   # F は並べ替えない
    return np.array(out, float)
