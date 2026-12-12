import numpy as np
import pandas as pd
import pytest

from tsmini import (CrossSectionalRegression, Exposure, FactorScreen, MaxEig, MosaicTest, SimpleReturn, cosine_similarity,
                    eigen_factor, explanatory_gain)

REG = CrossSectionalRegression(intercept=False)


def make(T=504, N=60, missing=0.0, seed=0, n_ind=5, only=None):
    """r = 業種 + スタイル 2 つ + 個別 + 足りないファクター g_t b_a（missing は、個別の分散に対する g b の分散の比）。
    only を渡すと、足りないファクターはその半期（0 から数える）だけ"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=T)
    names = [f"s{a}" for a in range(N)]
    X, D = rng.standard_normal((N, 2)), np.eye(n_ind)[np.arange(N) % n_ind]
    sig = 0.02 * np.exp(0.3 * rng.standard_normal(N))
    b, g = rng.standard_normal(N), rng.standard_normal(T)
    if only is not None:
        g = g * ((idx.year - idx.year[0]) * 2 + (idx.month > 6) == only)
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
    """続く足りないファクターがあれば、出てきた期間は amber、2 期目から red（重要）。無いときは green。
    1 期だけの動きは amber で、重要にはならない"""
    test = MosaicTest(statistic=MaxEig(), n_perm=19, regression=REG)
    y, exposure = make(missing=0.3)[:2]
    res = FactorScreen(test=test).fit(y, exposure)
    t = res.table
    assert list(t.index.month) == [6, 12, 6, 12] and t["days"].sum() == 504
    assert not t["important"].iloc[0] and np.isnan(t[["cos", "gain_previous"]].iloc[0]).all()
    assert t["important"].iloc[1:].all() and len(res.important) == 3
    assert list(t["status"]) == ["amber", "red", "red", "red"]
    assert (t["pvalue"] == 1 / 20).all() and t["significant"].all() and (t["cos"].iloc[1:] > 0.8).all()
    assert (t["gain_current"].iloc[1:] > t["gain_previous"].iloc[1:]).all()   # 前期の方向は推定のずれの分だけ小さい
    assert list(res.drops.columns) == ["x0", "x1", "I0", "I1", "I2", "I3", "I4"] and list(res.drops.index) == list(t.index)
    assert np.allclose(res.drops.median(axis=1), t["median_drop"])
    assert set(res.factors) == set(t.index) and set(res.tests) == set(t.index)
    assert all(len(r.null) == 19 and r.pvalue == t.loc[e, "pvalue"] for e, r in res.tests.items())
    v = [f.loading for f in res.factors.values()]
    assert all(v[i] @ v[i + 1] > 0 for i in range(3))                     # 符号は前の期間にそろえる
    assert res.loadings.shape == (60, 4) and np.allclose(res.loadings.iloc[:, 0], v[0])
    # 説明力は explanatory_gain と同じ（前の期間と、その期間の固有ファクター）
    end = t.index[2]
    part = y._new(y.data[y.data.index.year * 12 + (y.data.index.month - 1) // 6 * 6 == end.year * 12 + (end.month - 1) // 6 * 6])
    g = explanatory_gain(part, exposure, res.factors[t.index[1]].exposure, regression=REG)
    assert np.isclose(g.gain, t.loc[end, "gain_previous"]) and np.isclose(g.median_drop, t.loc[end, "median_drop"])
    assert np.isclose(explanatory_gain(part, exposure, res.factors[end].exposure, regression=REG).gain, t.loc[end, "gain_current"])
    null = FactorScreen(test=test).fit(*make(seed=1)[:2])
    assert (null.table["significant"] == (null.table["pvalue"] <= 0.05)).all()
    assert not null.table["important"].any() and (null.table["cos"].iloc[1:] < 0.5).all()
    assert (null.table["status"] == "green").all()
    once = FactorScreen(test=test).fit(*make(missing=0.3, only=1)[:2])  # 2 期目だけの動き
    assert list(once.table["status"]) == ["green", "amber", "green", "green"] and not once.table["important"].any()
    with pytest.raises(ValueError, match="months"):
        FactorScreen(months=5)
    # 今期の方向で測る：検定と、続いているか（threshold）も要る
    cur = FactorScreen(test=test, gain_from="current", threshold=0.5).fit(y, exposure)
    assert cur.gain_from == "current" and res.gain_from == "previous"
    assert list(cur.table["status"]) == ["amber", "red", "red", "red"]
    once_cur = FactorScreen(test=test, gain_from="current", threshold=0.5).fit(*make(missing=0.3, only=1)[:2])
    assert once_cur.table["gain_current"].iloc[1] > once_cur.table["median_drop"].iloc[1]   # 1 期だけでも上昇は大きい
    assert not once_cur.table["important"].any()                                             # 続いていないので重要ではない
    strict = FactorScreen(test=test, threshold=0.99).fit(y, exposure)    # previous でも cos の条件を足せる
    assert not strict.table["important"].any() and (strict.table["status"] == "amber").all()
    with pytest.raises(ValueError, match="threshold"):
        FactorScreen(gain_from="current")
    with pytest.raises(ValueError, match="gain_from"):
        FactorScreen(gain_from="next")
    with pytest.raises(ValueError, match="threshold"):
        FactorScreen(threshold=1.5)
    # 強さ：統計量 ÷ null の 95% 点。p が下限に張り付いても順が付く
    assert np.allclose(t["strength"], [r.statistic / np.quantile(r.null, 0.95) for r in res.tests.values()])
    assert (t["strength"] > 1).all() and (null.table["strength"] < t["strength"].min()).all()
    # 検定しない（監視向け）：p と significant と strength は NaN、significant の条件を外す
    mon = FactorScreen(test=None, regression=REG).fit(y, exposure)
    assert mon.tests == {} and mon.table[["pvalue", "significant", "strength"]].isna().all().all()
    assert list(mon.table["status"]) == ["amber", "red", "red", "red"]
    assert np.allclose(mon.table[["gain_previous", "gain_current", "median_drop"]].fillna(0),
                       t[["gain_previous", "gain_current", "median_drop"]].fillna(0))   # 説明力は検定と関係ない
    once_mon = FactorScreen(test=None, regression=REG).fit(*make(missing=0.3, only=1)[:2])
    assert list(once_mon.table["status"]) == ["green", "amber", "green", "green"]
    assert FactorScreen(test=None)._regression == CrossSectionalRegression()
    with pytest.raises(ValueError, match="test.regression"):
        FactorScreen(test=test, regression=CrossSectionalRegression())
    assert FactorScreen(test=test, regression=REG)._regression == REG
    styles = FactorScreen(test=test, compare_with=["x0", "x1"]).fit(y, exposure)
    assert list(styles.drops.columns) == ["x0", "x1"] and (styles.table["median_drop"] > t["median_drop"]).all()
    assert repr(FactorScreen(compare_with=["x0"])).count("compare_with=('x0',)") == 1
    with pytest.raises(TypeError, match="tuple"):
        FactorScreen(compare_with="x0")
