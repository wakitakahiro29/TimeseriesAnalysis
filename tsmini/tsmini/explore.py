"""探索的データ分析の計算。図は plot にある。"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .core import TS
from .series import Increment


def _lag_products(d: np.ndarray, lags: int) -> np.ndarray:
    """Σ_t d_{t,a} d_{t−Δ,a}（Δ = 1..lags の行 × a）"""
    if lags >= len(d):
        raise ValueError(f"lag（{lags}）は時点の数（{len(d)}）より小さくします")
    return np.array([(d[k:] * d[:-k]).sum(axis=0) for k in range(1, lags + 1)]).reshape(lags, d.shape[1])


def _lag_frame(values: np.ndarray, x: TS) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.RangeIndex(1, len(values) + 1, name="lag"), columns=x.data.columns)


def acf(x: TS, lags: int = 40) -> pd.DataFrame:
    """Δ × a : 自己相関 ρ_a(Δ) = Σ_t d_{t,a} d_{t−Δ,a} / Σ_t d_{t,a}²（d は平均を引いた x）"""
    d = (x.data - x.data.mean()).to_numpy()
    return _lag_frame(_lag_products(d, lags) / (d**2).sum(axis=0), x)


def acf_null_var(x: TS, lags: int = 40) -> pd.DataFrame:
    """Δ × a : 本当の自己相関が 0 のときの、ρ_a(Δ) の分散。
    1/T と違い、ボラティリティが変動しても正しい"""
    d2 = ((x.data - x.data.mean()) ** 2).to_numpy()
    return _lag_frame(_lag_products(d2, lags) / d2.sum(axis=0) ** 2, x)


def _bartlett(horizon: int) -> np.ndarray:
    """2 (1 − Δ/h)（h = 1..horizon の行 × Δ = 1..horizon−1）。Δ ≥ h は 0"""
    h, k = np.arange(1, horizon + 1)[:, None], np.arange(1, horizon)
    return 2 * np.clip(1 - k / h, 0, None)


def _horizon_frame(values: np.ndarray, x: TS) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.RangeIndex(1, len(values) + 1, name="h"), columns=x.data.columns)


def variance_ratio(x: Increment, horizon: int = 63) -> pd.DataFrame:
    """h × a : h 期の和の分散 ÷ (h × 1 期の分散) = 1 + 2 Σ_{Δ<h} (1 − Δ/h) ρ_a(Δ)
    1 なら、リスクは √h で伸びる。EWMA の nw_lags = h − 1 は、この比の分だけ分散を補正する"""
    if not isinstance(x, Increment):
        raise TypeError(f"variance_ratio は Increment を受け取ります（{type(x).__name__} が渡されました）")
    return _horizon_frame(1 + _bartlett(horizon) @ acf(x, horizon - 1).to_numpy(), x)


def variance_ratio_null_var(x: Increment, horizon: int = 63) -> pd.DataFrame:
    """h × a : 本当の自己相関が 0 のときの、variance_ratio の分散（Lo–MacKinlay）"""
    return _horizon_frame(_bartlett(horizon) ** 2 @ acf_null_var(x, horizon - 1).to_numpy(), x)


def _cross(d: np.ndarray, x: TS, lag: int) -> pd.DataFrame:
    """a × b : Σ_t d_{t,a} d_{t−Δ,b}"""
    if not 0 <= lag < len(d):
        raise ValueError(f"lag は 0 以上、時点の数（{len(d)}）未満です（{lag!r}）")
    return pd.DataFrame(d[lag:].T @ d[:len(d) - lag], index=x.data.columns, columns=x.data.columns)


def cross_corr(x: TS, lag: int = 0) -> pd.DataFrame:
    """a × b : 系列 a と、lag 期前の系列 b の相関。lag = 0 なら普通の相関行列"""
    d = (x.data - x.data.mean()).to_numpy()
    s = np.sqrt((d**2).sum(axis=0))
    return _cross(d, x, lag) / np.outer(s, s)


def cross_corr_null_var(x: TS, lag: int = 0) -> pd.DataFrame:
    """a × b : 本当の相関が 0 のときの、cross_corr の分散（ボラティリティが変動しても正しい）"""
    d2 = ((x.data - x.data.mean()) ** 2).to_numpy()
    v = d2.sum(axis=0)
    return _cross(d2, x, lag) / np.outer(v, v)


def similar_order(C: pd.DataFrame) -> list:
    """相関行列 C の系列を、似たものが隣になるように並べた名前。
    平均の相関がいちばん高いグループどうしを、1 つになるまでまとめる"""
    S = np.nan_to_num(C.to_numpy(dtype=float, copy=True))
    np.fill_diagonal(S, -np.inf)
    groups = [[name] for name in C.columns]
    while len(groups) > 1:
        i, j = sorted(np.unravel_index(S.argmax(), S.shape))
        n_i, n_j = len(groups[i]), len(groups[j])
        S[i] = S[:, i] = (n_i * S[i] + n_j * S[j]) / (n_i + n_j)
        S[i, i] = -np.inf
        groups[i] += groups.pop(j)
        S = np.delete(np.delete(S, j, axis=0), j, axis=1)
    return groups[0]


def qq(x: TS) -> pd.DataFrame:
    """標準正規の分位点 × a : 小さい順に並べた x。x が標準正規なら、値は index と同じになる"""
    n = len(x.data)
    q = [NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)]
    return pd.DataFrame(np.sort(x.data.to_numpy(), axis=0), index=pd.Index(q, name="normal"), columns=x.data.columns)
