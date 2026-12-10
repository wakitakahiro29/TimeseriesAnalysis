import dataclasses

import numpy as np
import pandas as pd
import pytest

import tsmini
from tsmini import (EWMA, Change, Corr, CorrEstimator, Cov, CovEstimator, Estimator, RiskEstimator, Vol,
                    VolEstimator, apply_eigen_adjust, apply_vra)
from tsmini.adjust import refit_last


def test_ewma_newey_west_on_ma1():
    # MA(1): f_t = e_t + 0.2 e_{t-1}。lag 5 の Bartlett 重みでの理論値
    rng = np.random.default_rng(2)
    e = rng.standard_normal(30000) * 0.01
    f = e.copy()
    f[1:] += 0.2 * e[:-1]
    x = Change(pd.DataFrame({"f": f}, index=pd.bdate_range("2000-01-01", periods=len(f))))
    g0, g1 = (1 + 0.2**2) * 1e-4, 0.2 * 1e-4
    assert abs(EWMA(5000).var(x).iloc[-1, 0] / g0 - 1) < 0.1
    assert abs(EWMA(5000, nw_lags=5).var(x).iloc[-1, 0] / (g0 + 2 * (5 / 6) * g1) - 1) < 0.1


def test_estimator_is_abstract():
    with pytest.raises(TypeError):
        Estimator()


def test_estimators_accept_any_increment():
    dy = Change(pd.DataFrame(np.random.default_rng(1).standard_normal((600, 3)) * 0.01,
                             index=pd.bdate_range("2020-01-01", periods=600), columns=list("abc")))
    assert isinstance(VolEstimator(vol=EWMA(60)).vra().fit(dy), Vol)   # 金利の変化幅でも動く


def test_where_steps_live():
    assert not hasattr(Estimator, "vra")                        # 分散の補正なので、Vol と Cov の estimator だけ
    assert hasattr(VolEstimator, "vra") and hasattr(CovEstimator, "vra")
    assert not hasattr(VolEstimator, "eigen_adjust") and hasattr(CovEstimator, "eigen_adjust")


def test_eigen_adjust_needs_cov(ret):
    v = VolEstimator(vol=EWMA(60)).fit(ret)
    with pytest.raises(TypeError, match="Cov"):
        apply_eigen_adjust(v, ret, CovEstimator())


def test_estimator_is_frozen():
    est = CovEstimator()
    with pytest.raises(dataclasses.FrozenInstanceError):
        est.vol = EWMA(10)
    assert [f.name for f in dataclasses.fields(CovEstimator)] == ["steps", "horizon", "vol", "corr"]


def test_vol_and_cov_estimators_agree(ret):
    cov = CovEstimator(vol=EWMA(84, nw_lags=2), corr=EWMA(252)).fit(ret)
    vol = VolEstimator(vol=EWMA(84, nw_lags=2)).fit(ret)
    s = np.sqrt(cov.variances())
    assert np.allclose(s, vol.data.loc[s.index])               # Cov は相関の warm-up のぶん短い


def test_chain_equals_outside_apply(ret):
    r = ret.between(None, ret.data.index[700])
    a = CovEstimator(corr=EWMA(252)).eigen_adjust(n_sim=20).vra().fit(r)
    c = CovEstimator(corr=EWMA(252)).fit(r)
    b = apply_vra(apply_eigen_adjust(c, r, CovEstimator(corr=EWMA(252)), n_sim=20), r)
    assert np.allclose(a.data, b.data, equal_nan=True)
    assert a.data.notna().any().any()


def test_chain_eigen_adjust_rejects_dates(ret):
    with pytest.raises(TypeError, match="apply_eigen_adjust"):
        CovEstimator().eigen_adjust(dates=[ret.data.index[-1]])


def test_eigen_adjust_corr_route_keeps_vol(ret):
    est = CovEstimator(vol=EWMA(84), corr=EWMA(252))
    base = est.fit(ret)
    dates = base.data.index[::50]
    adj = apply_eigen_adjust(base, ret, est, on="corr", dates=dates, n_sim=50)
    lam = np.linalg.eigvalsh(np.stack([adj._matrix(t) for t in adj.data.index]))
    assert (lam > 0).all()
    assert np.allclose(adj.variances(), base.variances().loc[adj.data.index])


def test_repr_shows_steps():
    s = repr(CovEstimator().eigen_adjust(n_sim=50).vra(halflife=21))
    assert "eigen_adjust(n_sim=50)" in s and "vra(halflife=21)" in s


def test_single_inheritance_only():
    """多重継承を使わない：どの class も親は 1 つだけ"""
    for name in tsmini.__all__:
        obj = getattr(tsmini, name)
        if isinstance(obj, type):
            assert len(obj.__bases__) == 1, name


def test_fast_refit_matches_fit():
    """速い refit_last（path をまとめて計算）は、path ごとに fit した最後の行と同じ"""
    R = np.random.default_rng(0).standard_normal((3, 600, 4)) * 0.01
    for e in [CovEstimator(vol=EWMA(84, nw_lags=2), corr=EWMA(252)), CorrEstimator(corr=EWMA(252, nw_lags=2))]:
        assert np.allclose(refit_last(e, R), refit_last.dispatch(object)(e, R))


def test_corr_eigen_adjust(ret):
    """相関だけの固有値調整：Corr のまま（対角は 1）で、最小固有値が持ち上がる"""
    est = CorrEstimator(corr=EWMA(126))
    d = ret.data.index[[-100, -1]]
    base, adj = est.fit(ret), est.eigen_adjust(dates=d, n_sim=100).fit(ret)
    assert type(adj) is Corr and list(adj.data.index) == list(d)
    for t in d:
        assert np.allclose(np.diag(adj._matrix(t)), 1)
        assert np.linalg.eigvalsh(adj._matrix(t))[0] > np.linalg.eigvalsh(base._matrix(t))[0]


def test_eigen_adjust_with_custom_estimator(ret):
    """速い refit_last を登録していない estimator でも（遅いが）使える。推定し直しに渡した estimator が使われる"""
    @dataclasses.dataclass(frozen=True, repr=False)
    class PlainCov(RiskEstimator):
        h: float = 120

        def _initial(self, x):
            return EWMA(self.h).cov(x)

    base = PlainCov().fit(ret)
    d = [base.data.index[-1]]
    adj = apply_eigen_adjust(base, ret, PlainCov(), dates=d, n_sim=10, n_obs=400)
    assert isinstance(adj, Cov) and list(adj.data.index) == d


def test_eigen_adjust_lifts_smallest_eigenvalue(ret):
    """推定の最小固有値は過小になりやすいので、補正で持ち上がる"""
    e = CovEstimator(vol=EWMA(84), corr=EWMA(252))
    base = e.fit(ret)
    d = base.data.index[-1]
    adj = apply_eigen_adjust(base, ret, e, dates=[d], n_sim=100)
    lam0, lam1 = np.linalg.eigvalsh(base._matrix(d)), np.linalg.eigvalsh(adj._matrix(d))
    assert lam1[0] / lam0[0] > 1 > lam1[-1] / lam0[-1]


def test_fast_refit_matches_fit_with_demean():
    R = np.random.default_rng(1).standard_normal((3, 600, 4)) * 0.01 + 0.003
    for e in [CovEstimator(vol=EWMA(84, nw_lags=2, demean=True), corr=EWMA(252, demean=True)),
              CorrEstimator(corr=EWMA(252, nw_lags=2, demean=True, unbiased=True)),
              CovEstimator(vol=EWMA(84, nw_lags=2, demean=True, unbiased=True), corr=EWMA(252, demean=True))]:
        assert np.allclose(refit_last(e, R), refit_last.dispatch(object)(e, R))


def test_ewma_demean_removes_drift():
    """平均が 0 でない data でも、demean=True なら分散を取り戻す（False だと平均の 2 乗だけ大きい）"""
    x = Change(pd.DataFrame(np.random.default_rng(2).standard_normal((20000, 1)) + 1.0,
                            index=pd.bdate_range("2000-01-03", periods=20000)))
    assert abs(EWMA(5000, demean=True).var(x).iloc[-1, 0] - 1) < 0.1
    assert abs(EWMA(5000).var(x).iloc[-1, 0] - 2) < 0.15
    c = EWMA(5000, demean=True).cov(x)
    assert abs(c.data.iloc[-1, 0] - 1.0) < 0.1


def test_ewma_unbiased():
    """平均を引くと分散は (1 − Σw²) 倍に縮む。unbiased=True なら、独立な data で期待値が真の分散になる"""
    idx = pd.bdate_range("2000-01-03", periods=60)
    X = np.random.default_rng(3).standard_normal((60, 4000)) + 5.0
    x = Change(pd.DataFrame(X, index=idx))
    w = 2.0 ** (-np.arange(60)[::-1] / 10)
    w /= w.sum()
    biased = EWMA(10, demean=True).var(x).iloc[-1].mean()
    unbiased = EWMA(10, demean=True, unbiased=True).var(x).iloc[-1].mean()
    assert abs(biased - (1 - (w**2).sum())) < 0.03 and abs(unbiased - 1) < 0.03
    assert np.allclose(EWMA(10, demean=True, unbiased=True).cov(Change(x.data.iloc[:, :3])).data.iloc[-1].to_numpy()[[0, 4, 8]],
                       EWMA(10, demean=True, unbiased=True).var(x).iloc[-1, :3])
    with pytest.raises(ValueError, match="demean"):
        EWMA(10, unbiased=True)


def test_unbiased_ewma_counts_each_series_own_data():
    """途中から始まる系列の不偏補正は、その系列の data の数で決める（その系列だけで推定したのと同じ）"""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((800, 3)) * 0.01, index=pd.bdate_range("2010-01-01", periods=800),
                      columns=["z", "a", "b"])
    df.iloc[:500, 2] = np.nan
    e = EWMA(20, demean=True, unbiased=True)
    late = e.var(Change(df.iloc[500:]))["b"]
    assert np.allclose(e.var(Change(df))["b"].dropna(), late)
    assert np.allclose(e.cov(Change(df)).data[("b", "b")].dropna(), late)
    assert np.allclose(e.cov(Change(df)).data[("z", "z")].dropna(), e.var(Change(df))["z"].dropna())


def test_last_cov_is_nan_while_lag_terms_are_warming_up():
    """lag の項の data が halflife に足りない長さでは、cov(x) と同じく NaN"""
    e = EWMA(10, nw_lags=5)
    R = np.random.default_rng(0).standard_normal((1, 12, 2))
    assert len(e.cov(Change(pd.DataFrame(R[0], index=pd.bdate_range("2010-01-01", periods=12)))).data) == 0
    assert np.isnan(e.last_cov(R)).all()


def test_eigen_adjust_rejects_dates_without_forecast(ret):
    cov = CovEstimator(vol=EWMA(20), corr=EWMA(60)).fit(ret)
    with pytest.raises(ValueError, match="dates"):
        apply_eigen_adjust(cov, ret, CovEstimator(vol=EWMA(20), corr=EWMA(60)), dates=["1990-01-01"], n_sim=5)
