"""予測と実現の比較。時点のずれは timeline.realize() だけで扱う。

予測として受け取るのは Vol か Cov か FactorCov（どれも variances() と scaled() を持つ）。
portfolio の評価（w を渡す）は Cov と FactorCov だけ。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import Dimensionless
from .matrix import Cov, FactorCov
from .series import Increment, Vol, weights_frame
from .timeline import realize

Forecast = Vol | Cov | FactorCov
FORECASTS = (Vol, Cov, FactorCov)


def _check(forecast, x, w) -> None:
    if not isinstance(forecast, FORECASTS):
        raise TypeError(f"forecast は Vol か Cov か FactorCov です（{type(forecast).__name__} が渡されました）")
    if forecast.period[0] < 0:
        raise ValueError(f"forecast は予測（period の a ≥ 0）です（{forecast.period}）")
    if x.period[1] > 0:
        raise ValueError(f"x は実現（period の b ≤ 0）です（{x.period}）")
    if w is not None and not isinstance(forecast, (Cov, FactorCov)):
        raise TypeError(f"portfolio の評価（w を渡す）には Cov が必要です（{type(forecast).__name__}）")
    if x.period[1] - x.period[0] > forecast.period[1] - forecast.period[0]:
        raise ValueError(f"予測の期間 {forecast.period} が、実現の期間 {x.period} より短いです")


def standardize(forecast: Forecast, x: Increment, w=None) -> Dimensionless:
    """行 t: z_t = r_t / √(L σ²)。L = 実現の期間の長さ（期の数）、σ² は 1 期あたりの予測分散。
    w=None なら系列ごとの z_{a,t}、w を渡すと portfolio の z_t"""
    _check(forecast, x, w)
    L = x.period[1] - x.period[0]
    f = x.data.reindex(columns=forecast.names)
    if w is None:
        var, f = realize(forecast.variances(), f, forecast.period, x.period)
        z = f / np.sqrt(L * var)
    else:
        pv = forecast.portfolio_var(w)
        var, _ = realize(pv.to_frame("portfolio"), f, forecast.period, x.period)
        W, f = realize(weights_frame(w, forecast.names, pv.index), f, forecast.period, x.period)
        r = (W * f).sum(axis=1, min_count=1)                   # r_t = w_{a,t-1} f_{a,t}
        z = (r / np.sqrt(L * var["portfolio"])).to_frame("portfolio")
    return Dimensionless(z.dropna(how="all"), x.freq, x.period)


def bias(forecast: Forecast, x: Increment, w=None, window: int = 252) -> Dimensionless:
    """行 t: 直近 window 期の b = √<z^2>_c 。1 なら水準が合っている"""
    z = standardize(forecast, x, w).data
    return Dimensionless(z.rolling(window).std(), x.freq, x.period)


def qlike_loss(forecast: Forecast, x: Increment, w=None) -> Dimensionless:
    """行 t: L_t = z_t^2 − ln z_t^2（時点ごとの loss）。
    z_t = 0（return がちょうど 0）の時点は NaN にして使わない（ln 0 で無限大になるため。どの予測でも同じ時点を外す）"""
    z2 = standardize(forecast, x, w).data ** 2
    z2 = z2.where(z2 > 0)
    return Dimensionless(z2 - np.log(z2), x.freq, x.period)


def qlike(forecast: Forecast, x: Increment, w=None) -> pd.Series:
    """Q = (1/T) Σ_t (z_t^2 − ln z_t^2) 。小さいほど良い（正しい予測で約 2.27）。z_t = 0 の時点は使わない"""
    return qlike_loss(forecast, x, w).data.mean()
