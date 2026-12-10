import numpy as np
import pandas as pd
import pytest

from conftest import frame
from tsmini import (EWMA, CovEstimator, Dimensionless, Vol, VolEstimator, apply_vra, bias,
                    qlike, qlike_loss, realize, regime_path,
                    simulate_returns, standardize)


def test_realize_has_no_lookahead():
    fc = frame([1.0, 2.0, 3.0])
    rz = frame([10.0, 20.0, 30.0])
    lagged, real = realize(fc, rz)
    assert list(lagged.iloc[:, 0]) == [1.0, 2.0] and list(real.iloc[:, 0]) == [20.0, 30.0]


def test_realize_with_sparse_forecast():
    fc = frame([1.0, 2.0, 3.0, 4.0, 5.0]).iloc[[0, 3]]        # 1日目と4日目だけ
    rz = frame(np.arange(5.0))
    lagged, real = realize(fc, rz)
    assert list(lagged.iloc[:, 0]) == [1.0, 1.0, 1.0, 4.0]    # 2〜4日目は1日目、5日目は4日目


def test_qlike_of_true_vol_is_theoretical():
    # 真のボラティリティで standardize すると z ~ N(0,1)、<z² − ln z²> = 1 + ln 2 + γ ≈ 2.27
    r = simulate_returns(T=20000, N=3, vol=0.2, corr=0.0, seed=5)
    true = Vol(pd.DataFrame(0.2 / np.sqrt(252), index=r.data.index, columns=r.names))
    assert np.allclose(qlike(true, r), 1 + np.log(2) + np.euler_gamma, atol=0.05)


def test_bias_is_one_for_true_vol():
    r = simulate_returns(T=5000, N=2, vol=0.2, corr=0.0, seed=6)
    true = Vol(pd.DataFrame(0.2 / np.sqrt(252), index=r.data.index, columns=r.names))
    b = bias(true, r, window=1000)
    assert isinstance(b, Dimensionless)
    assert np.allclose(b.data.dropna().mean(), 1.0, atol=0.03)


def test_forecast_types_are_checked(ret):
    v = VolEstimator(vol=EWMA(60)).fit(ret)
    with pytest.raises(TypeError, match="Cov"):
        standardize(v, ret, w=pd.Series(0.2, index=ret.names))  # portfolio には Cov が必要
    with pytest.raises(TypeError, match="Vol か Cov"):
        standardize(ret, ret)


def test_portfolio_qlike_with_cov(ret):
    c = CovEstimator(vol=EWMA(60), corr=EWMA(252)).fit(ret)
    w = {n: 0.2 for n in ret.names}
    z = standardize(c, ret, w)
    assert list(z.names) == ["portfolio"]
    assert np.isfinite(qlike(c, ret, w).iloc[0])


def test_vra_improves_qlike_under_regime_shift():
    r = simulate_returns(T=2000, N=5, corr=0.0, vol_path=regime_path(2000, [(1000, 1300, 3.0)]),
                         seed=7)
    v = VolEstimator(vol=EWMA(126)).fit(r)
    assert isinstance(apply_vra(v, r), Vol)
    assert qlike(apply_vra(v, r, halflife=21), r).mean() < qlike(v, r).mean()


def test_qlike_skips_zero_returns():
    """return がちょうど 0 の時点は、ln 0 で無限大になるので使わない"""
    ret = simulate_returns(T=600, N=2, seed=1)
    vol = VolEstimator(vol=EWMA(20)).fit(ret)
    r = ret.data.copy()
    r.iloc[300, 0] = 0.0
    q = qlike(vol, type(ret)(r))
    assert np.isfinite(q).all()
    assert np.isnan(qlike_loss(vol, type(ret)(r)).data.loc[r.index[300], "r0"])


def test_vra_uses_latest_kappa_for_forecast_dates_outside_x():
    """予測の時点が x に無くても、その時点で分かっている最新の κ² を使い、NaN の行を作らない"""
    ret = simulate_returns(T=600, N=2, seed=1)
    vol = VolEstimator(vol=EWMA(20)).fit(ret)
    gap = type(ret)(ret.data.drop(ret.data.index[300]))       # x に無い日がある（予測にはある）
    out = apply_vra(vol, gap)
    assert out.data.notna().all().all() and len(out.data) == len(vol.data) - 1
    k2 = out.data / vol.data.loc[out.data.index]
    assert np.allclose(k2.loc[ret.data.index[300]], k2.loc[ret.data.index[299]])
    with pytest.raises(ValueError, match="並べられる"):
        apply_vra(Vol(vol.data.set_axis(vol.data.index + pd.Timedelta(hours=12))), ret)
