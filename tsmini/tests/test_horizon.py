"""h 期先の予測：horizon で period を (0, h) にし、h 期の和（horizon_sum）と比べる"""
import numpy as np
import pandas as pd
import pytest

from conftest import frame
from tsmini import (EWMA, Change, CovEstimator, SimpleReturn, Vol, VolEstimator, horizon_sum,
                    qlike, realize, simulate_returns, standardize)


def test_horizon_sets_period_only(ret):
    v1 = VolEstimator(vol=EWMA(60)).fit(ret)
    v21 = VolEstimator(vol=EWMA(60), horizon=21).fit(ret)
    assert v1.period == (0, 1) and v21.period == (0, 21)
    assert np.allclose(v1.data, v21.data)                      # 数字は 1 期あたりのまま
    assert CovEstimator(horizon=21).vra().fit(ret).period == (0, 21)
    assert "horizon=21" in repr(CovEstimator(horizon=21)) and "horizon" not in repr(CovEstimator())
    with pytest.raises(ValueError):
        VolEstimator(horizon=0)


def test_horizon_sum_value_and_period():
    x = Change(frame([1.0, 2.0, 3.0, 4.0]))
    s3 = horizon_sum(x, 3)
    assert list(s3.data.iloc[:, 0]) == [6.0, 9.0] and s3.period == (-3, 0)
    assert horizon_sum(Change(frame([1.0, 2.0]), period=(-3, -2)), 2).period == (-4, -2)
    with pytest.raises(ValueError):
        horizon_sum(s3, 2)                                     # 1 期の data だけ


def test_h_period_forecast_meets_h_period_realized():
    """行 t の h 期の実現（期間 (t−h, t]）には、時点 t−h に作った予測が並ぶ"""
    h = 3
    fc = frame(np.arange(10.0))
    rz = horizon_sum(Change(frame(np.ones(10))), h)
    lagged, real = realize(fc, rz.data, (0, h), rz.period)
    idx = fc.index
    assert list(lagged.iloc[:, 0]) == [float(list(idx).index(t)) - h for t in real.index]


def test_qlike_is_theoretical_for_h_period():
    """真の 1 期あたりの分散で、h 期の和を z = R / √(h σ²) にすると N(0, 1)"""
    r = simulate_returns(T=20000, N=2, vol=0.2, corr=0.0, seed=5)
    true = Vol(pd.DataFrame(0.2 / np.sqrt(252), index=r.data.index, columns=r.names), period=(0, 10))
    q = qlike(true, horizon_sum(r, 10))
    assert np.allclose(q, 1 + np.log(2) + np.euler_gamma, atol=0.1)


def test_newey_west_gives_h_period_variance():
    """MA(1)：h 期の和の分散 = h γ0 + 2 (h−1) γ1 = h × NW(D = h−1)"""
    rng = np.random.default_rng(2)
    e = rng.standard_normal(40000) * 0.01
    f = e.copy()
    f[1:] += 0.3 * e[:-1]
    x = Change(pd.DataFrame({"f": f}, index=pd.bdate_range("2000-01-01", periods=len(f))))
    h = 5
    g0, g1 = (1 + 0.3**2) * 1e-4, 0.3 * 1e-4
    nw = EWMA(20000, nw_lags=h - 1).var(x).iloc[-1, 0]
    assert abs(h * nw / (h * g0 + 2 * (h - 1) * g1) - 1) < 0.05


def test_forecast_shorter_than_realized_is_rejected(ret):
    v = VolEstimator(vol=EWMA(60)).fit(ret)                    # period (0, 1)
    with pytest.raises(ValueError, match="短い"):
        standardize(v, horizon_sum(ret, 5))


def test_portfolio_h_period(ret):
    c = CovEstimator(vol=EWMA(60), corr=EWMA(120), horizon=5).fit(ret)
    w = {n: 0.2 for n in ret.names}
    z = standardize(c, horizon_sum(ret, 5), w)
    assert z.period == (-5, 0) and np.isfinite(z.data.to_numpy()).all()
    assert isinstance(horizon_sum(ret, 5), SimpleReturn)
