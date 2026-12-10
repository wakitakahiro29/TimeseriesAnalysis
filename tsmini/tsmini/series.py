"""1つの時点 index と、固定された系列（columns）を持つ量。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import TS
from .timeline import asof


class Position(TS):
    """行 t: 時点 t で決めて (t, t+1] に持つ保有 w_{a,t}"""
    time_power = 0
    default_period = (0, 1)


# ============================================================
# 増分（increment）：期間の変化
# ============================================================

class Increment(TS):
    """行 t: 期間 (t + a, t + b] の変化（return、金利の変化幅など）。default の (-1, 0) は実現 (t-1, t]。time_power = 1
    0 のまわりで揺れる量であること（推定は平均を 0 とみなす）。欠損は無い前提（前処理で埋めておく）。"""
    time_power = 1
    default_period = (-1, 0)


class Change(Increment):
    """行 t: 変化幅 Δy（金利、spread など）"""


class SimpleReturn(Increment):
    """行 t: return r"""


def horizon_sum(x: Increment, h: int) -> Increment:
    """行 t：直近 h 期の和。period (a, b) の 1 期の data を、period (b − h, b) の h 期の data にする。
    SimpleReturn は単純に足す（複利との差は無視する）"""
    a, b = x.period
    if b - a != 1:
        raise ValueError(f"horizon_sum は 1 期の data（b − a = 1）を受け取ります（{x.period}）")
    if int(h) != h or h < 1:
        raise ValueError(f"h は 1 以上の整数です（{h!r}）")
    return x._new(x.data.rolling(int(h)).sum().iloc[int(h) - 1:], period=(b - int(h), b))


# ============================================================
# ボラティリティ
# ============================================================

class Vol(TS):
    """行 t: 期間 (t + a, t + b] の σ_a（1 期あたり）。default の (0, 1) は予測 σ_{a,t+1|t}。time_power = 1/2"""
    time_power = 0.5
    default_period = (0, 1)

    def variances(self) -> pd.DataFrame:
        """t × a : σ²_a"""
        return self._data**2

    def scaled(self, k2: pd.Series) -> "Vol":
        """分散を行ごとに k2 倍する（σ は √k2 倍）"""
        return self._new(self._data.mul(np.sqrt(k2), axis=0))


# ============================================================
# 保有の並べ方（Cov と評価で共通）
# ============================================================

def weights_frame(w, names: list, index: pd.Index) -> pd.DataFrame:
    """index × names の保有 w_{a,t}（Position なら as-of、固定 weight なら全行同じ）。
    w は Position、{名前: 保有} の dict か Series、または names と同じ順の長さ N の配列。
    予測に無い系列を保有していればエラー（黙って捨てると、リスクを小さく見積もるため）"""
    if isinstance(w, Position):
        W = w.data
    elif isinstance(w, (dict, pd.Series)):
        W = pd.Series(w).to_frame().T
    else:
        row = np.asarray(w, dtype=float)
        if row.shape != (len(names),):
            raise ValueError(f"保有の配列は長さ {len(names)}（予測の系列の数）です（shape {row.shape}）。"
                             "名前で渡すときは dict か Series にします")
        W = pd.DataFrame([row], columns=names)
    extra = [a for a in W.columns if a not in set(names) and W[a].fillna(0).ne(0).any()]
    if extra:
        raise ValueError(f"予測に無い系列を保有しています：{extra[:5]}（名前の型も確かめます）")
    W = W.reindex(columns=names)
    if not isinstance(w, Position):
        return pd.DataFrame(np.tile(W.fillna(0).to_numpy(), (len(index), 1)), index=index, columns=names)
    pos = asof(W.index, index, strict=False)
    out = W.iloc[np.clip(pos, 0, None)].set_axis(index)
    out[pos < 0] = np.nan
    return out
