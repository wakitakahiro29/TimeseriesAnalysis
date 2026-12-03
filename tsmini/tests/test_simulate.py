"""ダミーデータが、指定した性質を持つこと"""
import numpy as np
import pytest

from tsmini import (Change, qlike, simulate_arma, simulate_bekk, simulate_changes, simulate_garch,
                    simulate_returns, sv_path)


def test_fat_tails_keep_vol_and_corr():
    r = simulate_returns(T=100000, N=2, vol=0.2, corr=0.3, tail_df=6, seed=1)
    assert np.allclose(r.data.std() * np.sqrt(252), 0.2, rtol=0.03)
    assert abs(r.data.corr().iloc[0, 1] - 0.3) < 0.03
    assert (r.data.kurt() > 1.5).all()                         # 正規分布なら 0


def test_sv_path_has_unit_mean_square():
    m2 = np.concatenate([sv_path(5000, seed=s) ** 2 for s in range(60)])
    assert abs(m2.mean() - 1) < 0.05


def test_simulate_changes_adds_season_and_jumps():
    base = simulate_changes(T=120, N=2, vol=1.0, seed=3)
    x = simulate_changes(T=120, N=2, vol=1.0, season=2.0, jumps=[(50, -20)], seed=3)
    added = (x.data - base.data) * np.sqrt(12)                 # 1期あたりの標準偏差が単位
    assert type(x) is Change
    assert np.allclose(added.iloc[3], 2.0)                     # 季節性の山
    assert np.allclose(added.iloc[50], -20 + 2.0 * np.sin(2 * np.pi * 50 / 12))


def test_var_coefficients_are_recovered():
    """VAR(2)：最小二乗で推定すると、指定した係数に戻る"""
    A1, A2 = np.array([[0.5, 0.2], [0.0, 0.3]]), np.array([[0.1, 0.0], [0.1, 0.2]])
    x = simulate_arma(T=30000, N=2, ar=[A1, A2], seed=2).data.to_numpy()
    est = np.linalg.lstsq(np.hstack([x[1:-1], x[:-2]]), x[2:], rcond=None)[0].T
    assert np.allclose(est, np.hstack([A1, A2]), atol=0.03)


def test_arma_autocorrelation():
    x = simulate_arma(T=60000, N=1, ar=[0.5], ma=[0.4], seed=1).data["r0"]
    assert abs(x.autocorr(1) - 0.692) < 0.02                   # (1 + φθ)(φ + θ) / (1 + 2φθ + θ²)


@pytest.mark.parametrize("simulate", [
    simulate_garch,
    lambda **kw: simulate_garch(alpha=0.03, gamma=0.1, **kw),  # GJR
    lambda **kw: simulate_garch(dcc=(0.04, 0.94), **kw),       # DCC
    simulate_bekk,
])
def test_garch_truth_is_the_right_forecast(simulate):
    """真の共分散で評価すると、qlike は正規分布の理論値になる（時点のずれも確かめている）"""
    ret, cov = simulate(T=15000, N=3, vol=[0.1, 0.2, 0.3], truth=True, seed=3)
    assert np.allclose(ret.data.std() * np.sqrt(252), [0.1, 0.2, 0.3], rtol=0.15)
    assert np.allclose(qlike(cov, ret), 1 + np.log(2) + np.euler_gamma, atol=0.07)


def test_explosive_parameters_are_rejected():
    for f in [lambda: simulate_arma(ar=[1.1]), lambda: simulate_garch(alpha=0.2, beta=0.9),
              lambda: simulate_bekk(A=0.5, B=0.95)]:
        with pytest.raises(ValueError):
            f()
