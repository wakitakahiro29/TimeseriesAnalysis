"""時間軸の扱い。時点のずれ（as-of）を扱う関数はこの module だけにある。"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12}

Freq = str | float


def periods_per_year(freq: Freq) -> float:
    """1年あたりの期数 P。freq は "D" / "W" / "M" か、数（例：365、252 × 78）"""
    if isinstance(freq, str):
        if freq not in PERIODS_PER_YEAR:
            raise ValueError(f"freq は {list(PERIODS_PER_YEAR)} か正の数です（{freq!r}）")
        return PERIODS_PER_YEAR[freq]
    if freq > 0:
        return float(freq)
    raise ValueError(f"freq は正の数です（{freq!r}）")


def asof(src: pd.Index, target, strict: bool) -> np.ndarray:
    """target の各時点 t について、src の中で最新の時点の位置を返す（無ければ −1）。
    strict=True: s < t（t より前の情報だけ）, strict=False: s ≤ t"""
    return src.searchsorted(target, side="left" if strict else "right") - 1


def realize(forecast: pd.DataFrame, realized: pd.DataFrame,
            f_period: tuple[int, int] = (0, 1), r_period: tuple[int, int] = (-1, 0)
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """予測と実現を並べる。index はどちらも「値が分かった日」t、period (a, b) は期間 (t+a, t+b]
    を、それぞれ自分の index の上の期の数で表したもの。

    実現の行 k（期間 (s_r, e_r]）には、次の 2 つを満たす予測を並べる：
      1. 分かった日 t_f ≤ s_r の中で、最新のもの
      2. その予測の期間 (s_f, e_f] が、(s_r, e_r] を含む（s_f ≤ s_r、e_r ≤ e_f）
    満たす予測が無い行は捨てる。予測の期間の終わりが index の外にあるとき（最後のほうの予測）は、
    index の外の 1 期を、予測の index の最も長い間隔とみなす（予測が 1 行だけなら限りなく先）。
    古い予測を、その先の実現に何年も使い回さないため。"""
    (a_f, b_f), (a_r, b_r) = f_period, r_period
    fidx, ridx = forecast.index, realized.index
    nf, nr = len(fidx), len(ridx)
    if nf == 0 or nr == 0:
        return forecast.iloc[:0].set_axis(ridx[:0]), realized.iloc[:0]
    k = np.arange(nr)
    ks, ke = k + a_r, k + b_r
    ok = (ks >= 0) & (ke >= 0) & (ks < nr) & (ke < nr)
    s_r = ridx[np.clip(ks, 0, nr - 1)]
    e_r = ridx[np.clip(ke, 0, nr - 1)]
    q = asof(fidx, s_r, strict=False)                                   # 1. t_f ≤ s_r の最新
    ok &= q >= 0
    p = np.clip(q, 0, max(nf - 1, 0))
    ps, pe = p + a_f, p + b_f
    ok &= ps < nf
    s_f = fidx[np.clip(ps, 0, nf - 1)]
    last = fidx[-1].to_datetime64()
    if nf > 1:
        outside = last + (pe - (nf - 1)) * np.diff(fidx.to_numpy()).max()          # index の外の期間の終わり
    else:
        outside = np.full(nr, np.datetime64("2262-01-01"), dtype=last.dtype)
    e_f = np.where(pe < nf, fidx[np.clip(pe, 0, nf - 1)].to_numpy(), outside)
    ok &= (s_f <= s_r) & (e_r.to_numpy() <= e_f)                        # 2. 期間が含む
    lagged = forecast.iloc[p[ok]].set_axis(ridx[ok])
    return lagged, realized.loc[ok]


def month_ends(index: pd.Index) -> pd.Index:
    """index の中で、各月の最後の時点"""
    return pd.Index(index.to_series().groupby(index.to_period("M")).last().to_numpy())


def time_index(T: int, freq: str, start) -> pd.DatetimeIndex:
    """長さ T の時点 index（営業日・週末・月末）"""
    if freq == "D":
        return pd.bdate_range(start, periods=T)
    if freq == "W":
        return pd.date_range(start, periods=T, freq="W-FRI")
    if freq == "M":
        return pd.date_range(start, periods=T, freq="ME")
    raise ValueError("time_index の freq は 'D', 'W', 'M' のどれかです")
