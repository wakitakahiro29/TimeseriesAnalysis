import numpy as np
import pandas as pd
import pytest

from tsmini import (CrossSectionalRegression, Exposure, FactorScreen, MaxEig, MosaicTest, SimpleReturn, cosine_similarity,
                    eigen_factor, explanatory_gain, plot_sphere_path, sphere_path)

REG = CrossSectionalRegression(intercept=False)


def make(T=504, N=60, missing=0.0, seed=0, n_ind=5):
    """r = 業種 + スタイル 2 つ + 個別 + 足りないファクター g_t b_a（missing は、個別の分散に対する g b の分散の比）"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=T)
    names = [f"s{a}" for a in range(N)]
    X, D = rng.standard_normal((N, 2)), np.eye(n_ind)[np.arange(N) % n_ind]
    sig = 0.02 * np.exp(0.3 * rng.standard_normal(N))
    b, g = rng.standard_normal(N), rng.standard_normal(T)
    R = (rng.standard_normal((T, 2)) * 0.01 @ X.T + rng.standard_normal((T, n_ind)) * 0.01 @ D.T
         + sig * (rng.standard_normal((T, N)) + np.sqrt(missing) * g[:, None] * b))
    frames = {f"x{k}": pd.DataFrame(np.tile(X[:, k], (T, 1)), index=idx, columns=names) for k in range(2)}
    frames |= {f"I{j}": pd.DataFrame(np.tile(D[:, j], (T, 1)), index=idx, columns=names) for j in range(n_ind)}
    return SimpleReturn(pd.DataFrame(R, index=idx, columns=names)), Exposure.from_frames(frames), b, g, sig


def test_eigen_factor_finds_missing_factor():
    ret, x, b, g, sig = make(missing=0.3)
    ef = eigen_factor(REG.fit(ret, x).resid)
    assert np.isclose((ef.loading**2).sum(), 1) and ef.loading.abs().idxmax() == ef.loading.idxmax()
    assert abs(np.corrcoef(ef.loading, b)[0, 1]) > 0.8 and abs(np.corrcoef(ef.returns.iloc[:-1], g[1:-1])[0, 1]) > 0.8
    sigma = REG.fit(ret, x).resid.data.std(ddof=0)
    assert np.allclose(ef.exposure, sigma * ef.loading)
    assert 0 < ef.share < 1 and 1 <= ef.n_effective <= len(b)
    assert ef.share == pytest.approx(MaxEig()(REG.fit(ret, x).resid.data.to_numpy()))


def test_cosine_similarity():
    a = pd.Series([1.0, 2.0, 0.0], index=["x", "y", "z"])
    assert cosine_similarity(a, -a) == pytest.approx(1)                     # 符号によらない
    assert cosine_similarity(a, a[["y", "x"]]) == pytest.approx(1)          # 名前で合わせる
    assert cosine_similarity(a, pd.Series([1.0], index=["w"])) == 0         # 片方にしか無い系列は 0
    with pytest.raises(ValueError, match="長さ 0"):
        cosine_similarity(a, a * 0)


def test_explanatory_gain():
    """R² = 1 − Σ ε² / Σ y²。足りないファクターの exposure を足すと、業種を抜くより説明力が上がる"""
    ret, x, b, _, sig = make(T=126, missing=0.3)
    ef = eigen_factor(REG.fit(ret, x).resid)
    res = explanatory_gain(ret, x, ef.exposure, regression=REG)
    base = REG.fit(ret, x)
    y = ret.data.loc[base.resid.data.index]
    r2 = lambda e: 1 - (e**2).sum().sum() / (y**2).sum().sum()
    frames = {k: x.data.xs(k, axis=1, level=1) for k in x.factors} | {"new": x.data.xs("x0", axis=1, level=1) * 0 + ef.exposure}
    assert res.gain == pytest.approx(r2(REG.fit(ret, Exposure.from_frames(frames)).resid.data) - r2(base.resid.data))
    no_x0 = Exposure.from_frames({k: v for k, v in frames.items() if k not in ("new", "x0")})
    assert res.drops["x0"] == pytest.approx(r2(base.resid.data) - r2(REG.fit(ret, no_x0).resid.data))
    assert list(res.drops.index) == list(x.factors) and res.material and res.gain > res.median_drop
    noise = pd.Series(np.random.default_rng(9).standard_normal(len(b)), index=ef.exposure.index) * sig
    assert explanatory_gain(ret, x, noise, regression=REG).gain < res.gain / 10
    first = explanatory_gain(ret, x, ef.exposure, regression=CrossSectionalRegression(intercept=False, first=("x0",)))
    assert first.gain > 0 and set(first.drops.index) == set(x.factors)   # x0 を抜くときは first からも外す
    with_const = explanatory_gain(ret, x, ef.exposure)                     # 定数項は抜く対象にしない
    assert "const" not in with_const.drops.index
    styles = explanatory_gain(ret, x, ef.exposure, regression=REG, compare_with=["x0", "x1"])
    assert list(styles.drops.index) == ["x0", "x1"] and np.allclose(styles.drops, res.drops[["x0", "x1"]])
    assert styles.gain == res.gain and styles.median_drop > res.median_drop   # スタイルは業種 1 つより強い
    with pytest.raises(ValueError, match="compare_with"):
        explanatory_gain(ret, x, ef.exposure, regression=REG, compare_with=["beta"])


def test_factor_screen():
    """続く足りないファクターがあれば、2 期目から重要。無ければ、どの期間も重要ではない"""
    test = MosaicTest(statistic=MaxEig(), n_perm=19, regression=REG)
    res = FactorScreen(threshold=0.5, test=test).fit(*make(missing=0.3)[:2])
    t = res.table
    assert list(t.index.month) == [6, 12, 6, 12] and t["days"].sum() == 504
    assert not t["important"].iloc[0] and np.isnan(t["cos"].iloc[0]) and t["important"].iloc[1:].all()
    assert (t["pvalue"] == 1 / 20).all() and (t["cos"].iloc[1:] > 0.8).all() and len(res.important) == 3
    assert list(res.drops.columns) == ["x0", "x1", "I0", "I1", "I2", "I3", "I4"] and set(res.factors) == set(t.index)
    assert set(res.tests) == set(t.index) and all(len(r.null) == 19 and r.pvalue == t.loc[e, "pvalue"] for e, r in res.tests.items())
    v = [f.loading for f in res.factors.values()]
    assert all(v[i] @ v[i + 1] > 0 for i in range(3))                     # 符号は前の期間にそろえる
    prev = FactorScreen(threshold=0.5, test=test, gain_from="previous").fit(*make(missing=0.3)[:2])
    assert np.isnan(prev.table["gain"].iloc[0]) and prev.table["important"].iloc[1:].all() and len(prev.drops) == 3
    assert (prev.table["gain"].iloc[1:] < t["gain"].iloc[1:]).all()       # 前の期間の方向は、その期間の方向より上げ幅が小さい
    assert res.loadings.shape == (60, 4) and np.allclose(res.loadings.iloc[:, 0], v[0])
    null = FactorScreen(threshold=0.5, test=test).fit(*make(seed=1)[:2])
    assert not null.table["important"].any() and (null.table["cos"].iloc[1:] < 0.5).all()
    with pytest.raises(ValueError, match="months"):
        FactorScreen(threshold=0.5, months=5)
    with pytest.raises(ValueError, match="threshold"):
        FactorScreen(threshold=1.5)
    styles = FactorScreen(threshold=0.5, test=test, compare_with=["x0", "x1"]).fit(*make(missing=0.3)[:2])
    assert list(styles.drops.columns) == ["x0", "x1"] and (styles.table["median_drop"] > t["median_drop"]).all()
    assert repr(FactorScreen(threshold=0.5, compare_with=["x0"])).count("compare_with=('x0',)") == 1
    with pytest.raises(TypeError, match="tuple"):
        FactorScreen(threshold=0.5, compare_with="x0")
    with pytest.raises(ValueError, match="gain_from"):
        FactorScreen(threshold=0.5, gain_from="next")


def test_sphere_path():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(50)
    vecs = {k: pd.Series(base + 0.5 * rng.standard_normal(50)) * (-1) ** k for k in range(5)}
    P = sphere_path(vecs)
    xyz = P[["x", "y", "z"]].to_numpy()
    assert list(P.index) == list(range(5)) and np.allclose(np.linalg.norm(xyz, axis=1), 1)
    assert ((P["captured"] > 0) & (P["captured"] <= 1 + 1e-12)).all()
    assert (np.sum(xyz[1:] * xyz[:-1], axis=1) > 0).all()                 # 符号をそろえるので、隣は同じ側
    flipped = sphere_path({k: v * (-1 if k == 2 else 1) for k, v in vecs.items()})
    assert np.allclose(flipped, P)
    two = sphere_path({0: vecs[0], 1: vecs[1]})                            # 方向が 3 本より少なくてもよい
    assert np.allclose(np.linalg.norm(two[["x", "y", "z"]], axis=1), 1) and np.allclose(two["captured"], 1)
    plot_sphere_path(vecs, highlight=[2, 3])
