"""推定の部品：EWMA + Newey–West。平均は 0 とみなすか、EWMA の平均を引く。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .matrix import Cov
from .series import Increment, Vol


@dataclass(frozen=True)
class EWMA:
    """Γ^(Δ)_{ij,t} = Σ_{s≤t} w_{t−s} f_{i,s} f_{j,s−Δ},  w_k ∝ 2^(−k/halflife)
    F_ij = Γ^(0)_ij + Σ_{Δ=1}^{D} (1 − Δ/(D+1)) (Γ^(Δ)_ij + Γ^(Δ)_ji)   （D = nw_lags）
    demean = True なら、Γ^(Δ)_ij から m_i m_j を引く（m は同じ重みの平均 Σ_{s≤t} w_{t−s} f_s）。
    unbiased = True なら（demean のときだけ）、F を 1 / (1 − Σ_s w_s²) 倍する（w は和が 1 の重み）。
    f が独立なら Γ^(0) は不偏になる。lag の項にも同じ倍率をかける（こちらは近似）。
    Σ_s w_s² は、その系列（共分散なら系列の組）の、それまでの NaN でない data の数で決める（途中から始まる系列のため）。
    行 t は時点 t までの data だけを使う。推定できない最初の行（warm-up）は返さない。"""
    halflife: float
    nw_lags: int = 0
    demean: bool = False
    unbiased: bool = False

    def __post_init__(self):
        if self.unbiased and not self.demean:
            raise ValueError("unbiased は demean=True のときだけ使えます（平均 0 とみなす推定は、もともと不偏です）")

    def _correction(self, n: np.ndarray) -> np.ndarray:
        """n 個の data の重みで、1 / (1 − Σ w²)（w は和が 1）。n = 1 では決まらないので NaN"""
        lam = 2.0 ** (-1 / self.halflife)
        s1, s2 = (1 - lam**n) / (1 - lam), (1 - lam ** (2 * n)) / (1 - lam**2)   # Σ w、Σ w²（和を 1 にする前）
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n > 1, 1 / (1 - s2 / s1**2), np.nan)

    def _unbias(self, F: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
        """n：F と同じ形の、それまでの data の数"""
        if not self.unbiased:
            return F
        return F * self._correction(n.to_numpy())

    def _mean(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.ewm(halflife=self.halflife, min_periods=int(self.halflife)).mean()

    def _nw(self, d: int) -> float:
        return 1 - d / (self.nw_lags + 1)                      # Bartlett weight

    def var(self, x: Increment) -> pd.DataFrame:
        """t × a : 対角だけ計算する（N 列で済む）"""
        f = x.data
        mm = self._mean(f) ** 2 if self.demean else 0
        var = self._mean(f * f) - mm
        for d in range(1, self.nw_lags + 1):
            var = var + self._nw(d) * 2 * (self._mean(f * f.shift(d)) - mm)
        return self._unbias(var, f.notna().cumsum()).dropna(how="all")      # warm-up の行は返さない

    def vol(self, x: Increment) -> Vol:
        return Vol(np.sqrt(self.var(x)), x.freq, period=(0, 1))          # 行 t までの data で、次の 1 期

    def cov(self, x: Increment) -> Cov:
        """t × (i, j) : 行列全体（N² 列）"""
        f = x.data
        cols = pd.MultiIndex.from_product([x.names, x.names], names=["i", "j"])

        if self.demean:
            m = self._mean(f)
            mm = m[cols.get_level_values(0)].to_numpy() * m[cols.get_level_values(1)].to_numpy()   # m_i m_j
        else:
            mm = 0

        def gamma(g: pd.DataFrame) -> pd.DataFrame:            # Γ^(Δ)_ij
            X = f[cols.get_level_values(0)].to_numpy() * g[cols.get_level_values(1)].to_numpy()
            return self._mean(pd.DataFrame(X, index=f.index, columns=cols)) - mm

        F = gamma(f)
        for d in range(1, self.nw_lags + 1):
            G = gamma(f.shift(d))
            G_T = G.set_axis(cols.swaplevel(), axis=1)[cols]   # Γ^(Δ)_ji
            F = F + self._nw(d) * (G + G_T)
        ok, N = f.notna().to_numpy(), len(x.names)
        both = ok[:, np.repeat(np.arange(N), N)] & ok[:, np.tile(np.arange(N), N)]   # 列 (i, j) の順
        n = pd.DataFrame(np.cumsum(both, axis=0), index=f.index, columns=cols)
        return Cov(self._unbias(F, n).dropna(how="all"), x.freq, period=(0, 1))   # warm-up の行は返さない

    # ---- simulation 用：多数の path の「最後の行」だけをまとめて計算する ----
    def _weights(self, T: int) -> np.ndarray:
        """長さ T の path の各行の重み（古い → 新しい）。pandas の ewm(halflife, adjust=True) と同じ"""
        return 2.0 ** (-(T - 1 - np.arange(T)) / self.halflife)

    def last_cov(self, R: np.ndarray) -> np.ndarray:
        """R: (path, 時点, 系列) → 各 path の最後の行の F_ij（cov(x) の最後の行と同じ値）"""
        S, T, N = R.shape
        if T - self.nw_lags < int(self.halflife):                   # cov(x) で lag の項がまだ NaN の長さ
            return np.full((S, N, N), np.nan)
        w = self._weights(T)
        mm = 0
        if self.demean:
            m = (R * w[:, None]).sum(axis=1) / w.sum()         # 各 path の m_i
            mm = m[:, :, None] * m[:, None, :]
        F = np.swapaxes(R * w[:, None], 1, 2) @ R / w.sum() - mm   # Σ_t w_t R_ti R_tj（einsum より行列積のほうがずっと速い）
        for d in range(1, self.nw_lags + 1):
            wd = w[d:]
            G = np.swapaxes(R[:, d:] * wd[:, None], 1, 2) @ R[:, :-d] / wd.sum() - mm   # Γ^(Δ)_ij
            F = F + self._nw(d) * (G + np.swapaxes(G, 1, 2))
        return F * self._correction(np.array(T)) if self.unbiased else F

    def last_var(self, R: np.ndarray) -> np.ndarray:
        """R: (path, 時点, 系列) → 各 path の最後の行の分散（var(x) の最後の行と同じ値）"""
        return np.diagonal(self.last_cov(R), axis1=1, axis2=2)
