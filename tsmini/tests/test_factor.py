import numpy as np
import pandas as pd
import pytest

from tsmini import (EWMA, Cov, CovEstimator, CrossSectionalRegression, Exposure, FactorCov, FactorCovEstimator,
                    Position, SimpleReturn, Vol, VolEstimator, month_ends, qlike, simulate_returns, standardize)

EST = FactorCovEstimator(factor=CovEstimator(vol=EWMA(60), corr=EWMA(60)), specific=VolEstimator(vol=EWMA(60)))


@pytest.fixture(scope="module")
def panel():
    T, N = 800, 12
    f = simulate_returns(T=T, N=2, vol=[0.15, 0.06], corr=0, seed=1).data.to_numpy()
    e = simulate_returns(T=T, N=N, vol=0.2, corr=0, seed=2)
    b = np.random.default_rng(0).standard_normal(N)
    value = pd.DataFrame(np.tile(b, (T, 1)), index=e.data.index, columns=e.names)
    return SimpleReturn(e.data + f[:, :1] + f[:, 1:] * b), value


def test_matches_definition(panel):
    ret, value = panel
    x = Exposure.from_frames({"value": value})
    model = EST.fit(ret, exposure=x)
    res = CrossSectionalRegression().fit(ret, x)
    G, s = EST.factor.fit(res.coef), EST.specific.fit(res.resid)
    t = model.data.index[-1]
    B = np.column_stack([np.ones(12), value.loc[t]])
    F = B @ G._matrix(t) @ B.T + np.diag(s.data.loc[t] ** 2)
    cov = model.to_cov()
    assert type(model) is FactorCov and type(cov) is Cov and model.period == cov.period == (0, 1)
    assert np.allclose(cov._matrix(t), F)
    assert np.allclose(cov.variances(), model.variances())
    w = Position(pd.DataFrame(np.random.default_rng(1).standard_normal(ret.data.shape), ret.data.index, ret.names))
    assert np.allclose(cov.portfolio_var(w), model.portfolio_var(w))
    assert list(model.to_cov([t]).data.index) == [t]


def test_works_with_evaluation_and_vra(panel):
    ret, value = panel
    x = Exposure.from_frames({"value": value})
    w = dict.fromkeys(ret.names, 1 / 12)
    model = EST.vra().fit(ret, exposure=x)
    assert type(model) is FactorCov
    assert abs(standardize(model, ret, w).data.std().item() - 1) < 0.1
    plain = EST.fit(ret, exposure=x)
    assert np.allclose(qlike(plain, ret, w), qlike(plain.to_cov(), ret, w))
    assert np.allclose(plain.annualized(), plain.data * np.sqrt(252))
    with pytest.raises(TypeError):
        EST.fit(ret)                                           # exposure が無い


def test_uses_only_known_exposure(panel):
    """月次の exposure でも動く。先の exposure を変えても、それより前の予測は変わらない"""
    ret, value = panel
    ends = month_ends(value.index)
    monthly = value.loc[ends]
    changed = monthly.copy()
    changed.iloc[-3:] *= -2
    a, b = (EST.fit(ret, exposure=Exposure.from_frames({"value": v}, freq="M")) for v in (monthly, changed))
    before = a.data.index < ends[-3]
    assert before.sum() > 100
    assert np.allclose(a.data[before] ** 2, b.data[before] ** 2) and not np.allclose(a.variances(), b.variances())


def test_series_listed_later(panel):
    """途中から上場した系列：推定できるまで NaN。保有していなければ portfolio のリスクは計算できる"""
    ret, value = panel
    r, v = ret.data, value.copy()
    r.iloc[:600, 0] = np.nan
    v.iloc[:600, 0] = np.nan
    model = EST.fit(SimpleReturn(r), exposure=Exposure.from_frames({"value": v}))
    var = model.variances()
    assert var.iloc[:400, 0].isna().all() and var.iloc[-1].notna().all()
    w = pd.Series(1 / 11, index=ret.names)
    assert model.portfolio_var(w).iloc[:400].isna().all()
    w.iloc[0] = 0
    assert model.portfolio_var(w).notna().all()
