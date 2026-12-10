"""各時点に行列を持つ時系列（MatrixTS）と、Cov, Corr, Exposure, FactorCov。"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

from .core import TS
from .series import weights_frame
from .timeline import Freq


class MatrixTS(TS):
    """各時点 t に行列を持つ TS。data: index 時点 t, columns (行, 列) の MultiIndex。
    columns は常に「行 × 列」の全組を、行優先の順に並べる（reshape で行列に戻せる）。"""

    default_period = (0, 1)

    def __init__(self, data: pd.DataFrame, freq: Freq = "D", period=None):
        rows = list(dict.fromkeys(data.columns.get_level_values(0)))
        cols = list(dict.fromkeys(data.columns.get_level_values(1)))
        full = pd.MultiIndex.from_product([rows, cols], names=data.columns.names)
        super().__init__(data.reindex(columns=full), freq, period)

    @classmethod
    def from_matrices(cls, mats: dict, freq: Freq = "D", names=("i", "j"), period=None) -> "MatrixTS":
        """{t: 行 × 列 の DataFrame} → t × (行, 列)"""
        rows = list(dict.fromkeys(i for m in mats.values() for i in m.index))      # 途中から増える系列も残す
        cols = list(dict.fromkeys(j for m in mats.values() for j in m.columns))
        full = pd.MultiIndex.from_product([rows, cols], names=list(names))
        data = pd.DataFrame(
            [m.reindex(index=rows, columns=cols).to_numpy().ravel() for m in mats.values()],
            index=pd.Index(list(mats.keys()), name="t"), columns=full)
        return cls(data, freq, period)

    # ---- 形（immutable なので一度だけ計算して覚える）----
    @cached_property
    def names(self) -> list:
        """系列の名前（行の名前）"""
        return list(dict.fromkeys(self._data.columns.get_level_values(0)))

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(freq={self.freq!r}, period={self.period}, "
                f"T={len(self._data)}, N={len(self.names)})")

    # ---- 行列として取り出す ----
    def _matrix(self, t) -> np.ndarray:
        """時点 t の行を行列に並べ直す（内部用）"""
        return self._data.loc[t].to_numpy().reshape(len(self.names), -1)

    def _pair(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """t × i の df から、columns (i, j) に並べた df_i と df_j を作る"""
        cols = self._data.columns
        return (df[cols.get_level_values(0)].to_numpy(),
                df[cols.get_level_values(1)].to_numpy())


class Corr(MatrixTS):
    """columns: (i, j)。行 t: 期間 (t + a, t + b] の C_ij。default の (0, 1) は予測 C_{ij,t+1|t}"""
    time_power = 0


class Cov(MatrixTS):
    """columns: (i, j)。行 t: 期間 (t + a, t + b] の F_ij（1期あたり）。default の (0, 1) は予測 F_{ij,t+1|t}"""
    time_power = 1

    @classmethod
    def from_var_corr(cls, var: pd.DataFrame, corr: Corr) -> "Cov":
        """F_ij = σ_i C_ij σ_j （i, j について和はとらない）"""
        t = corr.data.index.intersection(var.index)             # 両方が推定できた時点だけ
        C = corr.data.loc[t]
        s_i, s_j = corr._pair(np.sqrt(var.loc[t]))
        return cls(C * s_i * s_j, corr.freq, corr.period)

    def variances(self) -> pd.DataFrame:
        """t × i : F_ii"""
        var = self._data[[(i, i) for i in self.names]]
        var.columns = self.names
        return var

    def scaled(self, k2: pd.Series) -> "Cov":
        """分散を行ごとに k2 倍する"""
        return self._new(self._data.mul(k2, axis=0))

    def portfolio_var(self, w) -> pd.Series:
        """行 t: σ²_P = w_{i,t} w_{j,t} F_ij（行 t の保有と行 t の F）"""
        wi, wj = self._pair(weights_frame(w, self.names, self._data.index))
        F = self._data.to_numpy()
        var = (F * wi * wj).sum(axis=1)                        # warm-up の行は NaN のまま
        return pd.Series(var, index=self._data.index, name="portfolio")

    def corr(self) -> Corr:
        """C_ij = F_ij / √(F_ii F_jj)"""
        vi, vj = self._pair(self.variances())
        return self._new(self._data / np.sqrt(vi * vj), Corr, self.period)


class Exposure(MatrixTS):
    """columns: (a, k)。行 t: 時点 t で分かっている、系列 a のファクター k への exposure X_{ak,t}。
    系列が途中で増減するときは、無い時点を NaN にしておく"""
    time_power = 0

    @classmethod
    def from_frames(cls, frames: dict, freq: Freq = "D", period=None) -> "Exposure":
        """{k: t × a の DataFrame} → t × (a, k)"""
        data = pd.concat(frames, axis=1).swaplevel(axis=1)
        data.columns = data.columns.set_names(["a", "k"])
        return cls(data, freq, period)

    @cached_property
    def factors(self) -> list:
        """ファクターの名前（列の名前）"""
        return list(dict.fromkeys(self._data.columns.get_level_values(1)))


class FactorCov(MatrixTS):
    """ファクターモデルの共分散 F_ij = Σ_k L_ik L_jk + δ_ij s_i²（1期あたり。期間は period、default (0, 1) は予測）。
    columns: (a, k)。行 t: L_ak（ファクターの分）と、最後の列に s_a（"specific"、系列固有の分）。
    N × N の行列を持たないので、系列が多くても使える。行列が要るときは to_cov()"""
    time_power = 0.5

    def _parts(self) -> tuple[np.ndarray, np.ndarray]:
        """L_tak と s_ta"""
        x = self._data.to_numpy().reshape(len(self._data), len(self.names), -1)
        return x[:, :, :-1], x[:, :, -1]

    def variances(self) -> pd.DataFrame:
        """t × a : F_aa"""
        L, s = self._parts()
        return pd.DataFrame((L**2).sum(axis=2) + s**2, index=self._data.index, columns=self.names)

    def scaled(self, k2: pd.Series) -> "FactorCov":
        """分散を行ごとに k2 倍する"""
        return self._new(self._data.mul(np.sqrt(k2), axis=0))

    def portfolio_var(self, w) -> pd.Series:
        """行 t: σ²_P = w_{i,t} w_{j,t} F_ij。推定できない系列（NaN）は、保有が 0 なら無視する"""
        L, s = self._parts()
        W = weights_frame(w, self.names, self._data.index).to_numpy()
        wL = np.where(W[:, :, None] == 0, 0, W[:, :, None] * L).sum(axis=1)        # w_i L_ik
        ws = np.where(W == 0, 0, W * s)
        return pd.Series((wL**2).sum(axis=1) + (ws**2).sum(axis=1), index=self._data.index, name="portfolio")

    def to_cov(self, dates=None) -> Cov:
        """N × N の Cov にする。系列が多いときは dates で時点を絞る"""
        x = self if dates is None else self._new(self._data.loc[self._data.index.intersection(pd.Index(dates))])
        L, s = x._parts()
        F = L @ L.transpose(0, 2, 1) + s[:, :, None] * np.eye(len(self.names)) * s[:, :, None]
        columns = pd.MultiIndex.from_product([self.names, self.names], names=["i", "j"])
        return Cov(pd.DataFrame(F.reshape(len(F), -1), index=x._data.index, columns=columns), self.freq, self.period)
