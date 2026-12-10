"""ダミーデータの生成（test と example 用）。seed で再現できる。
ボラティリティ・期待リターンは年率で指定し、data は1期あたりで返す。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .matrix import Cov
from .series import Change, SimpleReturn
from .timeline import periods_per_year, time_index


def _corr_matrix(corr, n: int) -> np.ndarray:
    """corr が数なら全 pair 同じ相関、行列ならそのまま"""
    C = np.asarray(corr, dtype=float)
    return C if C.ndim == 2 else C * np.ones((n, n)) + (1 - C) * np.eye(n)


def _ar1(e: np.ndarray, ar: float) -> np.ndarray:
    """時間方向を AR(1) にする（分散は変えない）"""
    z = np.empty_like(e)
    z[0] = e[0]
    for t in range(1, len(e)):
        z[t] = ar * z[t - 1] + np.sqrt(1 - ar**2) * e[t]
    return z


def _shocks(rng: np.random.Generator, T: int, n: int, corr, ar: float, tail_df: float | None) -> np.ndarray:
    """T × n の shock z_{a,t}：<z_a z_b>_c = C_ab、時間方向は AR(1)（分散は 1 のまま）。
    tail_df を渡すと、正規分布の代わりに自由度 tail_df の t 分布（全系列が同じ日に大きく動く）"""
    e = rng.standard_normal((T, n)) @ np.linalg.cholesky(_corr_matrix(corr, n)).T
    if tail_df is not None:
        e = e * np.sqrt((tail_df - 2) / rng.chisquare(tail_df, size=(T, 1)))
    return _ar1(e, ar) if ar else e


def regime_path(T: int, regimes: list[tuple[int, int, float]]) -> np.ndarray:
    """ボラティリティの倍率 m_t。regimes = [(開始行, 終了行, 倍率), ...]"""
    m = np.ones(T)
    for s_, e_, k in regimes:
        m[s_:e_] = k
    return m


def sv_path(T: int, halflife: float = 60, vol_of_vol: float = 0.4, seed: int = 0) -> np.ndarray:
    """ボラティリティの倍率 m_t。ln m_t が平均に戻りながらゆっくり揺れる（<m_t²> = 1）"""
    x = _ar1(np.random.default_rng(seed).standard_normal(T), 2 ** (-1 / halflife))
    return np.exp(vol_of_vol * x - vol_of_vol**2)


def simulate_returns(T: int = 1000, N: int = 5, vol=0.20, mu=0.0, corr=0.3, ar: float = 0.0,
                     vol_path: np.ndarray | None = None, tail_df: float | None = None,
                     freq: str = "D", start="2015-01-01", names: list | None = None,
                     seed: int = 0) -> SimpleReturn:
    """r_{a,t} = μ_a/P + (σ_a/√P) m_t z_{a,t}（P = 1年あたりの期数）
    vol, mu は年率（数 or 長さ N）。corr は数 or N×N。ar は時間方向の AR(1) 係数。
    tail_df（> 2）を渡すと、裾の厚い t 分布になる（小さいほど急変動が多い）。"""
    rng = np.random.default_rng(seed)
    P = periods_per_year(freq)
    sig = np.broadcast_to(np.asarray(vol, float), (N,)) / np.sqrt(P)
    m = np.ones(T) if vol_path is None else np.asarray(vol_path)
    r = np.asarray(mu, float) / P + _shocks(rng, T, N, corr, ar, tail_df) * sig * m[:, None]
    names = names or [f"r{a}" for a in range(N)]
    return SimpleReturn(pd.DataFrame(r, index=time_index(T, freq, start),
                                     columns=names), freq)


def simulate_changes(T: int = 240, N: int = 3, vol=1.0, mu=0.0, corr=0.3, ar: float = 0.3,
                     season: float = 0.0, jumps: list[tuple[int, float]] = (),
                     freq: str = "M", start="2005-01-01", names: list | None = None,
                     seed: int = 0) -> Change:
    """マクロ系列（雇用者数など）の変化幅。simulate_returns に、1年周期の季節性と突発的な変化を足す。
    season と jumps = [(行, 大きさ), ...] の大きさは、1期あたりの標準偏差の何倍か。"""
    x = simulate_returns(T, N, vol, mu, corr, ar, freq=freq, start=start, names=names, seed=seed).data
    P = periods_per_year(freq)
    k = season * np.sin(2 * np.pi * np.arange(T) / P)
    for t, size in jumps:
        k[t] += size
    return Change(x + k[:, None] * np.broadcast_to(np.asarray(vol, float), (N,)) / np.sqrt(P), freq)


# ============================================================
# ARMA / VAR、GARCH とその多変量版
# ============================================================

BURN = 500                                                     # 初期値の影響を消すため、最初に捨てる期の数


def _sd(vol, N: int, freq) -> np.ndarray:
    """年率ボラティリティ（数 or 長さ N）→ 1期あたりの標準偏差"""
    return np.broadcast_to(np.asarray(vol, float), (N,)) / np.sqrt(periods_per_year(freq))


def _coef(c, N: int) -> np.ndarray:
    """係数。数なら全系列に同じ値（数 × 単位行列）、N×N ならそのまま"""
    c = np.asarray(c, float)
    if c.shape not in ((), (N, N)):
        raise ValueError(f"係数は数か {N}×{N} の行列です（shape {c.shape}）")
    return c * np.eye(N) if c.ndim == 0 else c


def _frame(x: np.ndarray, freq, start, names) -> pd.DataFrame:
    return pd.DataFrame(x, index=time_index(len(x), freq, start),
                        columns=names or [f"r{a}" for a in range(x.shape[1])])


def _with_truth(r: np.ndarray, H: np.ndarray, truth: bool, freq, start, names):
    """return（と、truth=True なら真の共分散）。H[t] は時点 t で決まる H_{t+1}：Cov の行 t と同じ意味"""
    ret = SimpleReturn(_frame(r[BURN:], freq, start, names), freq)
    if not truth:
        return ret
    cols = pd.MultiIndex.from_product([ret.names, ret.names], names=["i", "j"])
    return ret, Cov(pd.DataFrame(H[BURN:].reshape(len(ret.data), -1), index=ret.data.index, columns=cols), freq,
                    period=(0, 1))


def simulate_arma(T: int = 1000, N: int = 3, ar=(0.5,), ma=(), vol=0.20, corr=0.3,
                  freq: str = "D", start="2015-01-01", names: list | None = None, seed: int = 0) -> Change:
    """x_t = Σ_k A_k x_{t−k} + e_t + Σ_k M_k e_{t−k}（k = 1, 2, ...）
    ar = [A_1, A_2, ...]、ma = [M_1, ...]。係数が数なら ARMA、N×N の行列なら VAR / VARMA。
    vol, corr は shock e_t のもの（vol は年率）。"""
    A, M = [_coef(c, N) for c in ar], [_coef(c, N) for c in ma]
    if A:
        p = len(A)
        F = np.vstack([np.hstack(A), np.eye(N * (p - 1), N * p)])   # companion matrix
        if np.abs(np.linalg.eigvals(F)).max() >= 1:
            raise ValueError("ar の係数が大きすぎて、値が発散します")
    e = _shocks(np.random.default_rng(seed), T + BURN, N, corr, 0.0, None) * _sd(vol, N, freq)
    x = np.zeros_like(e)
    for t in range(len(e)):
        x[t] = (e[t] + sum(a @ x[t - k] for k, a in enumerate(A, 1) if t >= k)
                + sum(m @ e[t - k] for k, m in enumerate(M, 1) if t >= k))
    return Change(_frame(x[BURN:], freq, start, names), freq)


def simulate_garch(T: int = 1000, N: int = 5, vol=0.20, corr=0.3, alpha: float = 0.08, beta: float = 0.90,
                   gamma: float = 0.0, dcc: tuple[float, float] | None = None, tail_df: float | None = None,
                   truth: bool = False, freq: str = "D", start="2015-01-01", names: list | None = None,
                   seed: int = 0):
    """GARCH(1,1)：h_{a,t+1} = ω_a + (α + γ [r_{a,t} < 0]) r_{a,t}² + β h_{a,t}（長期の平均は vol²）
    gamma > 0：下落のあとにボラティリティが上がりやすい（GJR）。
    dcc=None：相関は一定（CCC）。dcc=(a, b)：相関も動く（DCC）。Q_{t+1} = (1−a−b) corr + a z_t z_t' + b Q_t
    truth=True なら、(return, 真の共分散 Cov) を返す。"""
    a, b = dcc or (0.0, 0.0)
    if min(alpha, beta, alpha + gamma, a, b) < 0 or alpha + beta + gamma / 2 >= 1 or a + b >= 1:
        raise ValueError("係数は 0 以上で、alpha + beta + gamma/2 と dcc の a + b は 1 未満です")
    var, C0 = _sd(vol, N, freq) ** 2, _corr_matrix(corr, N)
    e = _shocks(np.random.default_rng(seed), T + BURN, N, 0.0, 0.0, tail_df)
    r, H = np.empty_like(e), np.empty((T + BURN, N, N))
    h, Q, C = var, C0, C0
    for t in range(T + BURN):
        z = np.linalg.cholesky(C) @ e[t]
        r[t] = np.sqrt(h) * z
        h = var * (1 - alpha - beta - gamma / 2) + (alpha + gamma * (r[t] < 0)) * r[t] ** 2 + beta * h
        Q = (1 - a - b) * C0 + a * np.outer(z, z) + b * Q
        d = np.sqrt(np.diag(Q))
        C = Q / np.outer(d, d)
        H[t] = C * np.sqrt(np.outer(h, h))
    return _with_truth(r, H, truth, freq, start, names)


def simulate_bekk(T: int = 1000, N: int = 5, vol=0.20, corr=0.3, A=0.25, B=0.95, tail_df: float | None = None,
                  truth: bool = False, freq: str = "D", start="2015-01-01", names: list | None = None,
                  seed: int = 0):
    """BEKK(1,1)：H_{t+1} = W + A' r_t r_t' A + B' H_t B（長期の平均は vol と corr で決まる共分散）
    A, B は数か N×N の行列。行列なら、ある系列の動きが別の系列のボラティリティに伝わる。
    truth=True なら、(return, 真の共分散 Cov) を返す。"""
    A, B, sd = _coef(A, N), _coef(B, N), _sd(vol, N, freq)
    S = _corr_matrix(corr, N) * np.outer(sd, sd)
    W = S - A.T @ S @ A - B.T @ S @ B
    if np.linalg.eigvalsh(W).min() <= 0:
        raise ValueError("A と B が大きすぎます（数なら A² + B² < 1）")
    e = _shocks(np.random.default_rng(seed), T + BURN, N, 0.0, 0.0, tail_df)
    r, H = np.empty_like(e), np.empty((T + BURN, N, N))
    Ht = S
    for t in range(T + BURN):
        r[t] = np.linalg.cholesky(Ht) @ e[t]
        Ar = A.T @ r[t]
        H[t] = Ht = W + np.outer(Ar, Ar) + B.T @ Ht @ B
    return _with_truth(r, H, truth, freq, start, names)
