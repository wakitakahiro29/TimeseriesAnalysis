"""補正の step。すべて step(forecast, x, **kw) -> 同じ型 の形。"""

from __future__ import annotations

from functools import singledispatch

import numpy as np
import pandas as pd

from .evaluation import Forecast, standardize
from .timeline import asof
from .matrix import Corr, Cov, MatrixTS
from .series import Change, Increment


@singledispatch
def refit_last(estimator, R: np.ndarray) -> np.ndarray:
    """R（path, 時点, 系列）の各 path を estimator で推定し直し、最後の行の行列を返す。補正（steps）は当てない。
    path ごとに推定するので遅い。速く書ける estimator は、その型の関数を register する"""
    S, T, N = R.shape
    idx = pd.bdate_range("2000-01-03", periods=T)
    out = np.empty((S, N, N))
    for s in range(S):
        F = estimator._initial(Change(pd.DataFrame(R[s], index=idx)))
        if not isinstance(F, MatrixTS):
            raise TypeError(f"固有値調整には Cov か Corr を返す estimator が必要です（{type(F).__name__}）")
        out[s] = F._matrix(F.data.index[-1])
    return out


def _gamma(G: np.ndarray, estimator, Z: np.ndarray, a: float) -> np.ndarray:
    """G を真の行列として path を作り、estimator で推定し直して、固有値ごとの倍率 γ^(α) を返す。
    Z: (path, 時点, 系列) の標準正規。r_{s,t,i} = Σ_j L_ij Z_{s,t,j},  L_ik L_jk = G_ij"""
    lam, v = np.linalg.eigh(G)                                 # λ^(α), v_i^(α)（小さい順）
    L = v * np.sqrt(np.clip(lam, 0, None))
    G_s = refit_last(estimator, Z @ L.T)                       # 各 path の推定 Ĝ_ij
    lam_s, w_s = np.linalg.eigh(G_s)                           # λ̂^(α), w_i^(α)（小さい順）
    true_var = np.einsum("sia,ij,sja->sa", w_s, G, w_s)        # w_i^(α) G_ij w_j^(α)：推定の固有方向の本当の分散
    return a * (np.sqrt((true_var / lam_s).mean(axis=0)) - 1) + 1


def apply_eigen_adjust(cov: Cov | Corr, x: Increment, estimator, on: str = "cov", dates=None,
                       n_obs: int | None = None, n_sim: int = 200, a: float = 1.4,
                       seed: int = 0) -> Cov | Corr:
    """各時点 t で、推定した F_ij を真の行列とみなして n_sim 本の path を作り、同じ estimator で推定し直す。
    推定し直した行列の固有方向が「本当の分散 / 推定した分散」の比でどれだけずれるかを測り、
    F_ij = Σ_α λ^(α) P^(α)_ij → Σ_α (γ^(α))² λ^(α) P^(α)_ij と補正する。
    n_obs=None なら、各時点で path の長さを「x の時点 t までの行数」（実際の推定と同じ長さ）にする。
    on="cov": F を補正（σ_i も変わる）／ on="corr": C だけ補正（σ_i は保つ）。Corr を渡すと、いつも C を補正して Corr を返す。
    dates を渡すと、その時点だけを補正し、その時点だけを返す。"""
    if not isinstance(cov, (Cov, Corr)):
        raise TypeError(f"apply_eigen_adjust は Cov か Corr を受け取ります（{type(cov).__name__} が渡されました）")
    if not hasattr(estimator, "_initial"):
        raise TypeError(f"estimator は RiskEstimator です（{type(estimator).__name__} が渡されました）")
    if on not in ("cov", "corr"):
        raise ValueError("on は 'cov' か 'corr' です")
    if isinstance(cov, Corr):
        on = "corr"
    idx = cov.data.index
    dates = idx if dates is None else idx.intersection(pd.to_datetime(pd.Index(dates)))
    if len(dates) == 0:
        raise ValueError("dates に、予測のある時点がありません")
    T_max = n_obs or int((x.data.index <= dates[-1]).sum())
    Z = np.random.default_rng(seed).standard_normal((n_sim, T_max, len(cov.names)))   # 全時点で共通の乱数
    mats = {}
    for t in dates:
        n = n_obs or int((x.data.index <= t).sum())
        Zt = Z[:, T_max - n:]
        F = cov._matrix(t)
        if on == "cov":
            lam, v = np.linalg.eigh(F)
            F_adj = (v * _gamma(F, estimator, Zt, a) ** 2 * lam) @ v.T
        else:
            s = np.sqrt(np.diag(F))
            C = F / np.outer(s, s)
            lam, v = np.linalg.eigh(C)
            C_adj = (v * _gamma(C, estimator, Zt, a) ** 2 * lam) @ v.T
            d = np.sqrt(np.diag(C_adj))
            F_adj = C_adj / np.outer(d, d) * np.outer(s, s)    # σ_i C''_ij σ_j
        mats[t] = pd.DataFrame(F_adj, index=cov.names, columns=cov.names)
    return type(cov).from_matrices(mats, cov.freq, names=("i", "j"), period=cov.period)


def apply_vra(forecast: Forecast, x: Increment, halflife: float = 42) -> Forecast:
    """行 t: 分散を κ_t² 倍する,  κ_t² = EWMA_{s≤t} B_s²,  B_t² = (1/N) Σ_a z_{a,t}²（Vol にも Cov にも使える）"""
    z = standardize(forecast, x).data                          # 行 t: f_{a,t} / σ_{a,t|t-1}
    B2 = (z**2).mean(axis=1)                                   # B_t²
    if B2.empty:
        raise ValueError("予測と x を並べられる時点がありません（予測の期間が、x の期間を含みません）")
    kappa2 = B2.ewm(halflife=halflife).mean()
    idx = forecast.data.index
    pos = asof(kappa2.index, idx, strict=False)               # 予測の時点 t で分かっている最新の κ²
    k2 = pd.Series(np.where(pos >= 0, kappa2.to_numpy()[np.clip(pos, 0, None)], np.nan), index=idx).dropna()
    # κ² は、比べられる z が 1 つ以上ある時点から決まる（最初の予測の行には z がまだ無い）
    return forecast._new(forecast.data.loc[k2.index]).scaled(k2)
