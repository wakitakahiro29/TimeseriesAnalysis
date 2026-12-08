import numpy as np
import pandas as pd
import pytest

from test_mosaic import panel
from tsmini import (MMC, CrossSectionalRegression, Dimensionless, MaxEig, MosaicTest, TestResult,
                    WildBootstrapTest)


def test_size_under_null():
    """H0 の下で p ≤ 0.1 になる割合。wild bootstrap は近似で、MaxEig は K / N が大きいと棄却しすぎる（README を参照）"""
    p = np.array([WildBootstrapTest(statistic=MMC(), n_boot=19, seed=s).fit(*panel(seed=s)).pvalue
                  for s in range(200)])
    assert 0.05 < (p <= 0.1).mean() < 0.18
    p = np.array([WildBootstrapTest(n_boot=19, seed=s).fit(*panel(seed=s)).pvalue for s in range(100)])
    assert (p <= 0.1).mean() < 0.35                            # N = 40, K = 2 では 0.2 前後


@pytest.mark.parametrize("statistic", [MMC(), MaxEig()])
def test_power_with_missing_factor(statistic):
    res = WildBootstrapTest(statistic=statistic, n_boot=49).fit(*panel(missing=0.5))
    assert isinstance(res, TestResult) and res.pvalue == 1 / 50 and len(res.null) == 49


def test_bootstrap_equals_refitting_rstar():
    """u* = (I − XA)(ξ ∘ û) は、r* = X f̂ + ξ ∘ û に同じ回帰をかけた残差と同じ"""
    r, x = panel(T=60, N=12)
    d = r.data
    d.iloc[:20, 0] = np.nan
    w = Dimensionless(pd.DataFrame(np.random.default_rng(1).uniform(1, 3, d.shape), index=d.index,
                                   columns=d.columns), period=(0, 1))
    seen = []
    WildBootstrapTest(statistic=lambda E: seen.append(E) or 0.0, n_boot=3, leverage=False).fit(type(r)(d), x, w)
    fit = CrossSectionalRegression().fit(type(r)(d), x, w)
    u, f = fit.resid.data, fit.coef.data
    xi = np.random.default_rng(np.random.SeedSequence(0).spawn(3)[0]).choice([-1.0, 1.0], u.shape)
    X = np.stack([np.ones(d.shape), x.data.xs("x", axis=1, level=1).to_numpy()], axis=2)[:-1][-len(u):]
    rstar = np.einsum("tak,tk->ta", X, f.to_numpy()) + xi * u.fillna(0).to_numpy()
    rstar = pd.DataFrame(np.where(u.notna(), rstar, np.nan), index=u.index, columns=u.columns)
    rstar = type(r)(rstar.reindex(d.index))                    # 最初の行は、前の日の exposure が無い
    refit = CrossSectionalRegression().fit(rstar, x, w).resid.data
    assert np.allclose(seen[1], refit.to_numpy(), equal_nan=True)


def test_reproducible_and_parallel():
    r, x = panel()
    a = WildBootstrapTest(n_boot=40, seed=3, multiplier="normal").fit(r, x)
    b = WildBootstrapTest(n_boot=40, seed=3, multiplier="normal", n_jobs=2).fit(r, x)
    assert np.array_equal(a.null, b.null) and a.statistic == b.statistic
    assert np.allclose(a.resid.data, CrossSectionalRegression().fit(r, x).resid.data)
    with pytest.raises(ValueError, match="multiplier"):
        WildBootstrapTest(multiplier="mammen")


def test_mosaic_accepts_weights():
    r, x = panel(missing=0.5)
    w = Dimensionless(r.data * 0 + 1, period=(0, 1))
    assert np.allclose(MosaicTest(n_perm=9).fit(r, x, w).null, MosaicTest(n_perm=9).fit(r, x).null)


def test_repr():
    assert repr(WildBootstrapTest(n_boot=99)) == (
        "WildBootstrapTest(statistic=MaxEig(), n_boot=99, multiplier='rademacher', leverage=True, seed=0, n_jobs=1, "
        "regression=CrossSectionalRegression(intercept=True))")
