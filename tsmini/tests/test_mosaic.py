import numpy as np
import pandas as pd
import pytest

from tsmini import (MMC, CrossSectionalRegression, Dimensionless, Exposure, FactorCorr, MaxEig, MosaicTest,
                    SimpleReturn, SparsePCAR2, month_ends, sv_path)
from tsmini.regression import _ols


def panel(T=200, N=40, missing=0.0, seed=0, beta=0.0, common_vol=False):
    """r_{at} = β_a f_{0t} + x_a f_{1t} + ε_{at}。missing > 0 なら、ε に足りないファクター g_t b_a を足す。
    β_a = 1 + beta × (−1 … 1)（モデルは β = 1 とみなす）。common_vol なら、全部に共通のボラティリティの倍率 m_t を掛ける"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=T)
    names = [f"s{a}" for a in range(N)]
    x = rng.standard_normal(N)
    f = rng.standard_normal((T, 2)) * 0.01
    vol = 0.01 * np.exp(0.3 * rng.standard_normal(N))
    eps = rng.standard_normal((T, N)) * vol + missing * rng.standard_normal((T, 1)) * rng.standard_normal(N) * 0.01
    b = 1 + beta * np.linspace(-1, 1, N)
    m = sv_path(T, halflife=60, vol_of_vol=0.5, seed=seed)[:, None] if common_vol else 1
    r = SimpleReturn(pd.DataFrame(m * (f[:, :1] * b + f[:, 1:] * x + eps), index=idx, columns=names))
    return r, Exposure.from_frames({"x": pd.DataFrame(np.tile(x, (T, 1)), index=idx, columns=names)})


@pytest.mark.parametrize("statistic", [MMC(), FactorCorr()])
def test_size_under_null(statistic):
    """H0 の下では、p ≤ 0.1 になる割合は 0.1（n_perm = 19 なら p は 1/20 刻み）"""
    p = np.array([MosaicTest(statistic=statistic, n_perm=19, seed=s).fit(*panel(seed=s)).pvalue for s in range(300)])
    assert 0.06 < (p <= 0.1).mean() < 0.15


@pytest.mark.parametrize("statistic", [MMC(), FactorCorr()])
def test_size_with_common_volatility(statistic):
    """全系列に共通のボラティリティの変動（無相関だが独立ではない）があっても、ŝ_t で割るので棄却しすぎない"""
    p = np.array([MosaicTest(statistic=statistic, n_perm=19, seed=s).fit(*panel(T=500, seed=s, common_vol=True)).pvalue
                  for s in range(150)])
    assert (p <= 0.1).mean() < 0.17


def test_factor_corr_finds_wrong_beta():
    """β が 1 でない系列の残差は、市場（const）のリターンと相関する"""
    r, x = panel(beta=0.5)
    assert MosaicTest(statistic=FactorCorr(), n_perm=49).fit(r, x).pvalue == 1 / 50


def test_factors_come_from_other_tiles():
    """F[t, a] は、a のタイル以外の系列だけで推定したファクターリターン"""
    r, x = panel(T=30)
    test = MosaicTest(statistic=FactorCorr())
    _, _, _, R, X, _ = test.regression.inputs(r, x)
    E, F, groups = test._residuals(R, X, None, np.random.default_rng(0), uses_factors=True)
    others = np.flatnonzero(groups[0] != groups[0, 0])
    assert np.allclose(F[:10, 0], R[:10][:, others] @ _ols(X[0][others]).T)
    assert np.isfinite(F).all() and np.isfinite(E).all()


@pytest.mark.parametrize("statistic", [MMC(), MaxEig(), SparsePCAR2()])
def test_power_with_missing_factor(statistic):
    res = MosaicTest(statistic=statistic, n_perm=49).fit(*panel(missing=0.5))
    assert res.pvalue == 1 / 50 and len(res.null) == 49


def test_reproducible_and_parallel():
    r, x = panel()
    a = MosaicTest(n_perm=40, seed=3).fit(r, x)
    b = MosaicTest(n_perm=40, seed=3, n_jobs=2).fit(r, x)
    assert np.array_equal(a.null, b.null) and a.statistic == b.statistic
    assert not np.array_equal(a.null, MosaicTest(n_perm=40, seed=4).fit(r, x).null)


def test_residuals_come_from_each_tile():
    r, x = panel()
    resid = MosaicTest(n_perm=1).fit(r, x).resid
    full = CrossSectionalRegression().fit(r, x).resid.data
    assert type(resid) is SimpleReturn and resid.data.notna().all().all()
    assert list(resid.data.index) == list(full.index)          # 最初の日は、分かっている exposure が無い
    assert np.allclose(resid.data.sum(axis=1), 0)              # どのタイルにも定数項がある
    assert not np.allclose(resid.data, full)                   # 全系列で 1 本の回帰ではない


def test_missing_series_and_monthly_exposure():
    r, x = panel(T=120)
    d = r.data
    d.iloc[:60, 0] = np.nan                                    # 途中から上場
    monthly = Exposure(x.data.loc[month_ends(x.data.index)], freq="M")
    res = MosaicTest(n_perm=9).fit(SimpleReturn(d), monthly)
    e = res.resid.data
    assert e["s0"].loc[:d.index[59]].isna().all() and e["s0"].iloc[-30:].notna().all()


def test_statistics():
    rng = np.random.default_rng(0)
    rank1 = np.outer(rng.standard_normal(100), rng.standard_normal(20))
    noise = rng.standard_normal((100, 20))
    assert MMC()(rank1) == pytest.approx(1) and MaxEig()(rank1) == pytest.approx(1)
    assert MMC()(noise) < 0.4 and MaxEig()(noise) < 0.2
    assert SparsePCAR2()(rank1 + 0.1 * noise) > 0.6 > 0.2 > SparsePCAR2()(noise)   # ŝ_t で割ると、信号の小さい日はノイズになる
    F = rng.standard_normal((100, 20, 2))
    related = F.copy()
    related[:, :, 0] += noise
    assert FactorCorr()(noise, F) < 0.3 < 0.6 < FactorCorr()(noise, related)
    with_nan = noise.copy()
    with_nan[:50, 0] = np.nan
    assert np.isfinite([MMC()(with_nan), MaxEig()(with_nan), SparsePCAR2()(with_nan)]).all()


def test_repr():
    assert repr(MosaicTest(n_perm=99)) == ("MosaicTest(statistic=MMC(), block=10, group_size=5, n_perm=99, seed=0, "
                                           "n_jobs=1, regression=CrossSectionalRegression(intercept=True), day_scale='tile')")
    with pytest.raises(ValueError, match="day_scale"):
        MosaicTest(day_scale="block")


def test_tile_scale_commutes_with_permutation():
    """タイルの中で計算する ŝ_{g,t} で割ることと、タイルの中で日を並べ替えることは、順番を入れ替えても同じ"""
    from tsmini.mosaic import _tile_scaled
    r, x = panel()
    test = MosaicTest(day_scale="tile")
    _, _, _, R, X, _ = test.regression.inputs(r, x)
    E, _, groups = test._residuals(R, X, None, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    T, N = E.shape
    src = np.empty((T, N), int)
    for b, s in enumerate(range(0, T, 10)):
        L = min(10, T - s)
        src[s:s + L] = s + np.argsort(rng.random((groups[b].max() + 1, L)), axis=1)[groups[b]].T
    rows = np.arange(N)
    assert np.allclose(_tile_scaled(E[src, rows], groups, 10), _tile_scaled(E, groups, 10)[src, rows], equal_nan=True)


def test_tile_scale_with_volatility_spikes():
    """block の途中でボラティリティが跳ねても、day_scale="tile" なら棄却しすぎない"""
    def spiky(s):
        r, x = panel(T=400, seed=s)
        m = np.ones(400)
        for d in np.random.default_rng(s + 99).choice(397, 10, replace=False):
            m[d:d + 3] *= 3
        return SimpleReturn(r.data.mul(m, axis=0)), x
    p = np.array([MosaicTest(statistic=MaxEig(), n_perm=19, seed=s, day_scale="tile").fit(*spiky(s)).pvalue
                  for s in range(150)])
    assert (p <= 0.1).mean() < 0.17


def test_mosaic_accepts_weights():
    r, x = panel(missing=0.5)
    w = Dimensionless(r.data * 0 + 1, period=(0, 1))
    assert np.allclose(MosaicTest(n_perm=9).fit(r, x, w).null, MosaicTest(n_perm=9).fit(r, x).null)
