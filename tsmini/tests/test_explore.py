import numpy as np
import pytest

from conftest import frame
from tsmini import (Change, Vol, acf, acf_null_var, cross_corr, cross_corr_null_var, horizon_sum, plot_acf,
                    plot_corr, plot_lead_lag, plot_qq, plot_variance_ratio, qq, simulate_arma, simulate_garch,
                    simulate_returns, variance_ratio, variance_ratio_null_var)
from tsmini.explore import similar_order


def test_acf_matches_definition():
    x = np.random.default_rng(0).standard_normal((200, 2))
    d = x - x.mean(axis=0)
    rho = acf(Change(frame(x)), lags=5)
    assert list(rho.index) == [1, 2, 3, 4, 5]
    assert np.allclose(rho.loc[3], (d[3:] * d[:-3]).sum(axis=0) / (d**2).sum(axis=0))


def test_acf_of_ar1():
    rho = acf(simulate_arma(T=50000, N=1, ar=[0.5]), lags=3).iloc[:, 0]
    assert np.allclose(rho, [0.5, 0.25, 0.125], atol=0.03)


def test_null_band_is_right_under_garch():
    """ボラティリティが変動しても、帯から出る割合は約 5%。よくある 1/T の帯では出すぎる"""
    x = simulate_garch(T=2000, N=300, corr=0.0, alpha=0.15, beta=0.8, seed=1)
    rho = acf(x, lags=1)
    robust = (rho.abs() > 1.96 * np.sqrt(acf_null_var(x, lags=1))).to_numpy().mean()
    naive = (rho.abs() > 1.96 / np.sqrt(2000)).to_numpy().mean()
    assert 0.02 < robust < 0.09 < naive
    vr = variance_ratio(x, 10).loc[10]
    z = (vr - 1) / np.sqrt(variance_ratio_null_var(x, 10).loc[10])
    assert 0.02 < (z.abs() > 1.96).mean() < 0.09


def test_variance_ratio_matches_horizon_sum():
    x = simulate_arma(T=50000, N=2, ar=[0.3], seed=2)
    vr = variance_ratio(x, 10)
    assert np.allclose(vr.loc[1], 1)
    direct = horizon_sum(x, 10).data.var() / (10 * x.data.var())
    assert np.allclose(vr.loc[10], direct, rtol=0.01)


def test_explore_rejects_bad_input(ret):
    with pytest.raises(TypeError, match="Increment"):
        variance_ratio(Vol(ret.data.abs()))
    with pytest.raises(ValueError, match="時点の数"):
        acf(ret, lags=len(ret.data))


def test_plots(ret):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    assert plot_acf(ret).shape == (5, 2)
    assert plot_acf(ret, names=ret.names[:1]).shape == (1, 2)
    assert plot_variance_ratio(ret).shape == (2, 3)
    assert plot_qq(ret).shape == (2, 3)
    plot_corr(ret)
    plot_lead_lag(ret)
    plot_corr(simulate_garch(T=100, N=50))
    with pytest.raises(ValueError, match="names"):
        plot_acf(simulate_garch(T=100, N=21))
    plt.close("all")


def test_cross_corr(ret):
    assert np.allclose(cross_corr(ret), ret.data.corr())
    assert np.allclose(np.diag(cross_corr(ret, lag=2)), acf(ret, lags=2).loc[2])
    d = ret.data
    d["c"] = d.iloc[:, 0].shift(1).fillna(0)                   # c は、系列 0 の 1 期前
    C = cross_corr(Change(d), lag=1)
    assert C.loc["c"].iloc[0] > 0.99 and abs(C.iloc[0]["c"]) < 0.1


def test_cross_corr_null_var_under_garch():
    x = simulate_garch(T=2000, N=40, corr=0.0, alpha=0.15, beta=0.8, seed=1)
    out = cross_corr(x, 1).abs() > 1.96 * np.sqrt(cross_corr_null_var(x, 1))
    assert 0.03 < out.to_numpy().mean() < 0.07


def test_similar_order_keeps_blocks_together():
    block = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    x = simulate_returns(T=1000, N=9, corr=np.where(block[:, None] == block, 0.7, 0.2) + 0.3 * np.eye(9))
    order = [block[x.names.index(a)] for a in similar_order(x.data.corr())]
    assert (np.diff(order) != 0).sum() == 2                    # 3 つのかたまりの境目だけ


def test_qq_of_normal_is_on_the_line():
    q = qq(Change(frame(np.random.default_rng(0).standard_normal(20000)))).iloc[:, 0]
    mid = q[abs(q.index) < 2]
    assert np.allclose(mid, mid.index, atol=0.06)
