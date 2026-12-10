"""base class TS と、どの型にも共通の道具。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .timeline import Freq, periods_per_year


Period = tuple[int, int]


class TS(ABC):
    """index: 時点 t（その行の値が分かった日）の時系列。子 class は time_power を必ず宣言する。

    period = (a, b)：行 t の値が、どの期間 (t + a, t + b] の値か（期の数。t からのずれ）。
    ・b ≤ 0：期間が分かった日より前に終わっている → 実現（例：return の default (-1, 0)）
    ・a ≥ 0：期間が分かった日より後に始まる → 予測（例：Vol の default (0, 1)）
    型は量の種類（return、ボラティリティ、共分散など）だけを表し、予測か実現かは period で決める。
    省略すると型ごとの default_period（その型でよく使う方）を使う。実現のボラティリティや return の予測も、
    period を渡せば同じ型に入れられる。

    immutable：data と freq は作ったあと変えられない。
    ・constructor に渡した DataFrame をあとで書き換えても、TS の中身は変わらない
    ・ts.data で受け取った DataFrame を書き換えても、TS の中身は変わらない
    （どちらも pandas の Copy-on-Write による。copy は書き換えたときだけ起きる）"""

    default_period: Period = (0, 0)

    def __init__(self, data: pd.DataFrame | pd.Series, freq: Freq = "D", period: Period | None = None):
        if isinstance(data, pd.Series):
            data = data.to_frame()
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"data は DataFrame か Series です（{type(data).__name__}）")
        periods_per_year(freq)                                 # freq を check
        if not isinstance(data.index, pd.DatetimeIndex):
            raise TypeError(f"index は日付（DatetimeIndex）です（{type(data.index).__name__}）。"
                            "文字列や datetime.date の日付は pd.to_datetime で直します")
        if data.index.has_duplicates:
            dup = data.index[data.index.duplicated()].unique()
            raise ValueError(f"同じ日付の行が重複しています（{len(dup)} 個。最初：{dup[0]}）")
        a, b = self.default_period if period is None else period
        if int(a) != a or int(b) != b or a > b:
            raise ValueError(f"period は a ≤ b の整数の組 (a, b) です（{period!r}）")
        if not data.index.is_monotonic_increasing:             # 時点の規則は、古い順に並んでいることが前提
            data = data.sort_index()
        self._data = data.copy(deep=False)
        self._freq = freq
        self._period = (int(a), int(b))

    @property
    @abstractmethod
    def time_power(self) -> float:
        """年率化で periods_per_year ** p 倍するときの p"""

    # ---- read-only な中身 ----
    @property
    def data(self) -> pd.DataFrame:
        return self._data.copy(deep=False)

    @property
    def freq(self) -> Freq:
        return self._freq

    @property
    def period(self) -> Period:
        """行 t の値の期間 (t + a, t + b] の (a, b)"""
        return self._period

    @property
    def periods_per_year(self) -> float:
        return periods_per_year(self._freq)

    @property
    def names(self) -> list:
        """系列の名前（銘柄 or ファクター）"""
        return list(self._data.columns)

    def _new(self, data, cls: type | None = None, period: Period | None = None) -> "TS":
        """同じ freq で新しい TS を作る。内部用。
        cls を省略すると同じ型・同じ period。cls を渡すと、period を省略すればその型の default"""
        if cls is None:
            return type(self)(data, self._freq, period or self._period)
        return cls(data, self._freq, period)

    # ---- 共通の操作 ----
    def annualized(self) -> pd.DataFrame:
        return self._data * self.periods_per_year ** self.time_power

    def between(self, start=None, end=None) -> "TS":
        """期間を切り出す（中身の意味は変わらないので型を保つ）"""
        return self._new(self._data.loc[start:end])

    def apply(self, fn, cls: type | None = None) -> "TS":
        """fn(data) を新しい TS にする。返す型は cls で明示する（省略すると Dimensionless）。
        2乗など中身の意味が変わる変換で、元の型のまま残らないようにするため。
        型を保つ変換（winsorize など）は cls=type(ts) と書く。"""
        return self._new(fn(self.data), cls or Dimensionless, self._period)   # 期間は変わらない

    def __repr__(self) -> str:
        name = type(self).__name__
        return (f"{name}(freq={self._freq!r}, period={self._period}, T={len(self._data)}, "
                f"columns={len(self._data.columns)})")


class Dimensionless(TS):
    """次元の無い量（比、z_t² など）。time_power = 0"""
    time_power = 0
