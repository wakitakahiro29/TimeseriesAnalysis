"""period (a, b)：行 t の値は期間 (t + a, t + b] のもの（t は値が分かった日）"""
import numpy as np
import pandas as pd
import pytest

from conftest import frame
from tsmini import (EWMA, Change, Cov, CovEstimator, Dimensionless, Position,
                    SimpleReturn, Vol, VolEstimator, apply_vra, qlike, realize, simulate_returns,
                    standardize)


def test_defaults():
    assert SimpleReturn(frame([0.0])).period == (-1, 0)
    assert Change(frame([0.0])).period == (-1, 0)
    assert Vol(frame([0.1])).period == (0, 1)
    assert Position(frame([0.1])).period == (0, 1)
    assert Dimensionless(frame([1.0])).period == (0, 0)
    with pytest.raises(ValueError):
        SimpleReturn(frame([0.0]), period=(0, -1))             # a > b は不可


def test_period_is_kept_or_reset_by_meaning():
    r = SimpleReturn(frame([0.01, 0.02, 0.03]), period=(-3, -2))   # 公表が 2 期遅れる return
    assert r.between(r.data.index[1], None).period == (-3, -2)          # 切り出しても同じ
    assert r.apply(np.square).period == (-3, -2)                   # 値を変えても期間は同じ
    assert r.apply(np.square, cls=Dimensionless).period == (-3, -2)


def test_realize_with_publication_lag():
    """行 k の return は期間 (k−3, k−2]。並ぶ予測は、期間の初め k−3 までに分かったもの"""
    fc = frame(np.arange(10.0))
    rz = frame(np.arange(10.0) * 10)
    lagged, real = realize(fc, rz, (0, 1), (-3, -2))
    assert list(real.iloc[:, 0]) == [30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
    assert list(lagged.iloc[:, 0]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]   # 行 k には予測 k−3


def test_sparse_forecast_covers_until_next_row():
    """予測の期間 (0, 1) は「自分の index の次の行まで」。月末だけの予測は、次の月末までの毎日に並ぶ"""
    fc = frame([1.0, 4.0, 5.0]).set_axis(pd.bdate_range("2020-01-01", periods=5)[[0, 3, 4]])
    rz = frame(np.arange(5.0))
    lagged, real = realize(fc, rz)
    assert list(lagged.iloc[:, 0]) == [1.0, 1.0, 1.0, 4.0]


def test_ewma_returns_no_warmup_rows(ret):
    v = VolEstimator(vol=EWMA(60)).fit(ret)
    assert not v.data.isna().to_numpy().any()
    assert v.data.index[0] == ret.data.index[59]               # 60 行そろってから始まる


def test_evaluation_checks_realized_and_forecast(ret):
    v = VolEstimator(vol=EWMA(60)).fit(ret)
    with pytest.raises(ValueError, match="予測"):
        qlike(Vol(v.data, v.freq, period=(-1, 0)), ret)        # 実現のボラティリティは予測として使えない
    with pytest.raises(ValueError, match="実現"):
        qlike(v, SimpleReturn(ret.data, ret.freq, period=(0, 1)))   # return の予測は実現として使えない


def test_lagged_returns_flow_through_evaluation():
    r = simulate_returns(T=800, N=3, vol=0.2, seed=2)
    v = VolEstimator(vol=EWMA(60)).fit(r)
    lag = SimpleReturn(r.data.shift(2).dropna(how="all"), r.freq, period=(-3, -2))  # 2 日遅れで分かる
    z0, z2 = standardize(v, r), standardize(v, lag)
    common = z0.data.index.intersection(z2.data.index - pd.tseries.offsets.BDay(2))
    assert np.allclose(z0.data.loc[common].to_numpy(),
                       z2.data.loc[common + pd.tseries.offsets.BDay(2)].to_numpy())
    assert z2.period == (-3, -2)


def test_matrix_keeps_period(ret):
    c = CovEstimator(vol=EWMA(60), corr=EWMA(120)).fit(ret)
    c3 = Cov(c.data, c.freq, period=(0, 3))
    assert c3.corr().period == (0, 3)
    assert apply_vra(c3, ret).period == (0, 3)
    assert "period=(0, 1)" in repr(c)


def test_position_is_used_asof_in_portfolio_evaluation(ret):
    """月末に決めた保有は、次の月末まで portfolio の評価に使われる"""
    from tsmini import month_ends
    c = CovEstimator(vol=EWMA(60), corr=EWMA(120)).fit(ret)
    me = month_ends(ret.data.index)
    pos = Position(pd.DataFrame(0.2, index=me, columns=ret.names))
    fixed = {n: 0.2 for n in ret.names}
    z_pos, z_fix = standardize(c, ret, pos), standardize(c, ret, fixed)
    t = z_pos.data.index
    assert np.allclose(z_pos.data.to_numpy(), z_fix.data.loc[t].to_numpy())
