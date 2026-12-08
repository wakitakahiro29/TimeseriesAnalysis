import numpy as np
import pandas as pd
import pytest

from tsmini import (MMC, CrossSectionalRegression, Exposure, MaxEig, MosaicTest, SimpleReturn, SparsePCAR2,
                    month_ends)


def panel(T=200, N=40, missing=0.0, seed=0):
    """r_{at} = f_{0t} + x_a f_{1t} + m ε_{at}。missing > 0 なら、ε に足りないファクター g_t b_a を足す"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=T)
    names = [f"s{a}" for a in range(N)]
    x = rng.standard_normal(N)
    f = rng.standard_normal((T, 2)) * 0.01
    vol = 0.01 * np.exp(0.3 * rng.standard_normal(N))
    eps = rng.standard_normal((T, N)) * vol + missing * rng.standard_normal((T, 1)) * rng.standard_normal(N) * 0.01
    r = SimpleReturn(pd.DataFrame(f[:, :1] + f[:, 1:] * x + eps, index=idx, columns=names))
    return r, Exposure.from_frames({"x": pd.DataFrame(np.tile(x, (T, 1)), index=idx, columns=names)})


def test_size_under_null():
    """H0 の下では、p ≤ 0.1 になる割合は 0.1（n_perm = 19 なら p は 1/20 刻み）"""
    p = np.array([MosaicTest(n_perm=19, seed=s).fit(*panel(seed=s)).pvalue for s in range(300)])
    assert 0.06 < (p <= 0.1).mean() < 0.15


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
    assert SparsePCAR2()(rank1 + 0.1 * noise) > 0.8 > SparsePCAR2()(noise)
    with_nan = noise.copy()
    with_nan[:50, 0] = np.nan
    assert np.isfinite([MMC()(with_nan), MaxEig()(with_nan), SparsePCAR2()(with_nan)]).all()


def test_repr():
    assert repr(MosaicTest(n_perm=99)) == ("MosaicTest(statistic=MMC(), block=10, group_size=5, n_perm=99, seed=0, "
                                           "n_jobs=1, regression=CrossSectionalRegression(intercept=True))")
