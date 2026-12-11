import numpy as np
import pandas as pd
import pytest

from conftest import frame
from tsmini import (EWMA, Change, Cov, CovEstimator, CrossSectionalRegression, Dimensionless, Exposure,
                    SimpleReturn, TimeSeriesRegression, split_market)


def _white_nw_se(X, e, lags):
    """教科書どおりの (X'X)^-1 S (X'X)^-1"""
    u = X * e[:, None]
    S = u.T @ u
    for d in range(1, lags + 1):
        G = u[d:].T @ u[:-d]
        S += (1 - d / (lags + 1)) * (G + G.T)
    B = np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(B @ S @ B))


@pytest.mark.parametrize("lags", [0, 4])
def test_time_series_regression_matches_textbook(lags):
    rng = np.random.default_rng(0)
    f = rng.standard_normal((300, 2))
    y = 0.1 + f @ np.array([[1.0, 0.5, 0.0], [0.0, -1.0, 2.0]]) + rng.standard_normal((300, 3))
    res = TimeSeriesRegression(nw_lags=lags).fit(Change(frame(y)), Change(frame(f, columns=["f0", "f1"])))
    X = np.column_stack([np.ones(300), f])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(res.alpha, b[0]) and np.allclose(res.beta.T, b[1:])
    assert list(res.beta.columns) == ["f0", "f1"] and list(res.beta.index) == ["c0", "c1", "c2"]
    for a in range(3):
        assert np.allclose(res.tstats.iloc[a], b[:, a] / _white_nw_se(X, y[:, a] - X @ b[:, a], lags))
    assert type(res.resid) is Change and np.allclose(res.resid.data, y - X @ b)


def test_time_series_regression_without_factors_is_mean(ret):
    res = TimeSeriesRegression().fit(ret)
    assert np.allclose(res.alpha, ret.data.mean()) and res.beta.shape == (5, 0)


def test_signal_explains_next_period():
    """予測（period (0, 1)）の説明変数は、次の期の y に並ぶ"""
    s = np.random.default_rng(1).standard_normal((200, 1))
    y = np.vstack([[[0.0]], 0.5 * s[:-1]])                     # y_t = 0.5 s_{t-1}
    res = TimeSeriesRegression().fit(Change(frame(y)), Dimensionless(frame(s, columns=["s"]), period=(0, 1)))
    assert np.allclose(res.beta, 0.5) and len(res.resid.data) == 199


def test_regression_rejects_unalignable_and_short():
    f = frame(np.random.default_rng(2).standard_normal((100, 1)))
    y = Change(f)
    with pytest.raises(ValueError, match="並べられる"):
        TimeSeriesRegression().fit(y, Dimensionless(f))        # period (0, 0)：予測でも、同じ期間の実現でもない
    with pytest.raises(ValueError, match="時点が足りません"):
        TimeSeriesRegression().fit(Change(f.iloc[:2]), Change(f.iloc[:2]))


def test_collinear_regression_uses_minimum_norm():
    """共線なら、残差は共線でない回帰と同じ。係数は、列の大きさをそろえた後の 2 乗和が最小の解"""
    rng = np.random.default_rng(2)
    f = frame(rng.standard_normal((100, 1)), columns=["a"])
    y = Change(frame(0.5 * f.to_numpy() + 0.1 * rng.standard_normal((100, 2))))
    with pytest.warns(UserWarning, match="共線"):
        res = TimeSeriesRegression().fit(y, Change(f.assign(b=2 * f["a"])))
    one = TimeSeriesRegression().fit(y, Change(f))
    assert np.allclose(res.resid.data, one.resid.data) and np.allclose(res.alpha, one.alpha)
    assert np.allclose(res.beta["b"], res.beta["a"] / 2)                # |b| = 2|a| なので、そろえると同じ大きさ
    assert np.allclose(res.beta["a"] + 2 * res.beta["b"], one.beta["a"])


def test_ols_matches_pseudo_inverse():
    from tsmini.regression import _ols
    rng = np.random.default_rng(3)
    X = rng.standard_normal((30, 3)) * [1, 100, 0.01]
    X = np.column_stack([X, X[:, 0] - X[:, 1], np.zeros(30)])         # 共線な列と、全部 0 の列
    w = rng.uniform(0.5, 2, 30)
    s = np.sqrt((X**2).sum(axis=0)); s[s == 0] = 1
    assert np.allclose(_ols(X), np.linalg.pinv(X / s) / s[:, None])
    y = rng.standard_normal(30)
    b = _ols(X, w) @ y
    ref = np.linalg.lstsq(X[:, :3] * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    assert np.allclose(X @ b, X[:, :3] @ ref) and b[-1] == 0
    assert _ols(X[:3]) is None                                         # 観測 3 つで 3 次元：残差が 0


@pytest.fixture
def panel():
    """r_{a,t} = 0.01 + X_{ak,t-1} g_{k,t}（誤差なし）"""
    rng = np.random.default_rng(3)
    X, g = rng.standard_normal((400, 8, 2)), rng.standard_normal((400, 2)) * 0.01
    X[:, :, 1] *= 1e9                                          # 単位が大きく違う exposure
    g[:, 1] /= 1e9
    r = np.zeros((400, 8))
    r[1:] = 0.01 + np.einsum("tak,tk->ta", X[:-1], g[1:])
    frames = {"value": frame(X[:, :, 0]), "size": frame(X[:, :, 1])}
    return SimpleReturn(frame(r)), frames, g


def test_cross_sectional_regression_uses_previous_exposure(panel):
    ret, frames, g = panel
    res = CrossSectionalRegression().fit(ret, Exposure.from_frames(frames))
    assert type(res.coef) is SimpleReturn and res.coef.period == (-1, 0)
    assert res.coef.names == ["const", "value", "size"]
    assert np.allclose(res.coef.data["const"], 0.01)
    assert np.allclose(res.coef.data["value"], g[1:, 0]) and np.allclose(res.coef.data["size"] * 1e9, g[1:, 1] * 1e9)
    assert np.allclose(res.resid.data, 0)
    assert isinstance(CovEstimator(vol=EWMA(60), corr=EWMA(60)).fit(res.coef), Cov)


def test_cross_sectional_regression_with_missing_series(panel):
    ret, frames, g = panel
    r = ret.data
    r.iloc[:200, 0] = np.nan                                   # 途中から上場
    r.iloc[300, :6] = np.nan                                   # 系列が足りない時点
    res = CrossSectionalRegression().fit(SimpleReturn(r), Exposure.from_frames(frames))
    assert r.index[300] not in res.coef.data.index and len(res.coef.data) == 398
    assert res.resid.data["c0"].isna().sum() == 199
    assert np.allclose(res.coef.data["value"], np.delete(g[1:, 0], 299))


def test_cross_sectional_regression_with_dummies(panel):
    ret, frames, _ = panel
    d = frames["value"] * 0
    d.iloc[:, :4] = 1
    x = Exposure.from_frames({"A": d, "B": 1 - d})
    res = CrossSectionalRegression(intercept=False).fit(ret, x)
    assert np.allclose(res.coef.data["A"], ret.data.iloc[1:, :4].mean(axis=1))
    with pytest.warns(UserWarning, match="intercept=False"):           # 定数項と業種は共線
        both = CrossSectionalRegression().fit(ret, x)
    assert np.allclose(both.resid.data, res.resid.data)
    c = both.coef.data
    assert np.allclose(c["const"] + c["A"], res.coef.data["A"]) and np.allclose(c["const"] + c["B"], res.coef.data["B"])


def test_cross_section_keeps_dates_with_an_empty_industry(panel):
    """ある時点に系列が 1 つも無い業種は、その時点の係数が 0。時点は落とさず、警告もしない"""
    ret, frames, _ = panel
    d = frames["value"] * 0
    d.iloc[:, :4] = 1
    r = ret.data.copy()
    r.iloc[50, :4] = np.nan                                            # 時点 50 には、業種 A の系列が無い
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = CrossSectionalRegression(intercept=False).fit(SimpleReturn(r), Exposure.from_frames({"A": d, "B": 1 - d}))
    assert r.index[50] in res.coef.data.index and res.coef.data.loc[r.index[50], "A"] == 0
    split = split_market(res, SimpleReturn(r), Exposure.from_frames({"A": d, "B": 1 - d}), ["A", "B"])
    assert split.coef.data.loc[r.index[50], "A"] == 0 and np.isclose(split.coef.data.loc[r.index[50], "B"], 0)


def test_from_matrices_keeps_series_added_later():
    m = pd.DataFrame(1.0, index=["a", "b"], columns=["k"])
    t = pd.bdate_range("2020-01-01", periods=2)
    x = Exposure.from_matrices({t[0]: m.loc[["a"]], t[1]: m}, names=("a", "k"))
    assert x.names == ["a", "b"] and x._matrix(t[1]).shape == (2, 1)


def test_regression_repr():
    assert repr(TimeSeriesRegression(nw_lags=5)) == "TimeSeriesRegression(nw_lags=5)"


def test_weighted_cross_sectional_regression(panel):
    """重みを付けると (X'WX)⁻¹X'W r。重みが全部同じなら、付けないときと同じ。NaN の重みは、その系列を外す"""
    ret, frames, _ = panel
    rng = np.random.default_rng(5)
    r = ret.data + rng.standard_normal(ret.data.shape) * 0.01
    x = Exposure.from_frames(frames)
    w = pd.DataFrame(rng.uniform(0.5, 2, r.shape), index=r.index, columns=r.columns)
    w.iloc[:, 0] = np.where(np.arange(len(w)) % 2, np.nan, w.iloc[:, 0])
    res = CrossSectionalRegression().fit(SimpleReturn(r), x, Dimensionless(w, period=(0, 1)))
    t = 10                                                     # r の行 t は、行 t − 1 の exposure と重みを使う
    X = np.column_stack([np.ones(8), frames["value"].iloc[t - 1], frames["size"].iloc[t - 1]])
    W = w.iloc[t - 1].to_numpy()
    keep = np.isfinite(W)
    sw = np.sqrt(W[keep])
    b = np.linalg.lstsq(X[keep] * sw[:, None], r.iloc[t].to_numpy()[keep] * sw, rcond=None)[0]
    assert np.allclose(res.coef.data.loc[r.index[t]], b, rtol=1e-6)
    assert np.isnan(res.resid.data.iloc[t - 1, 0]) and np.isfinite(res.resid.data.iloc[t - 2, 0])
    e = r.iloc[t].to_numpy()[keep] - X[keep] @ b               # 残差は重みを掛けない
    assert np.allclose(res.resid.data.loc[r.index[t]].dropna(), e)
    same = CrossSectionalRegression().fit(SimpleReturn(r), x, Dimensionless(pd.DataFrame(3.0, index=w.index, columns=w.columns), period=(0, 1)))
    plain = CrossSectionalRegression().fit(SimpleReturn(r), x)
    assert np.allclose(same.coef.data, plain.coef.data)


def test_weights_must_be_nonnegative(panel):
    ret, frames, _ = panel
    w = ret.data * 0 - 1
    with pytest.raises(ValueError, match="0 以上"):
        CrossSectionalRegression().fit(ret, Exposure.from_frames(frames), Dimensionless(w, period=(0, 1)))
    with pytest.raises(TypeError, match="weights"):
        CrossSectionalRegression().fit(ret, Exposure.from_frames(frames), w)


@pytest.fixture
def industry_panel():
    """3 業種（系列 c0 が途中で業種を移る）と、業種でない exposure "value"。r には誤差と欠損がある"""
    rng = np.random.default_rng(7)
    T, N = 120, 12
    idx = pd.bdate_range("2020-01-01", periods=T)
    names = [f"c{a}" for a in range(N)]
    ind = np.tile(np.arange(N) % 3, (T, 1))
    ind[60:, 0] = 1
    dummies = {f"I{j}": pd.DataFrame((ind == j).astype(float), index=idx, columns=names) for j in range(3)}
    value = pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=names)
    x = Exposure.from_frames({"value": value, **dummies})
    r = pd.DataFrame(rng.standard_normal((T, N)) * 0.01, index=idx, columns=names)
    r.iloc[80, 3] = np.nan                                     # 回帰に使わない系列は、c にも数えない
    cap = pd.DataFrame(rng.uniform(1, 10, (T, N)), index=idx, columns=names)
    return SimpleReturn(r), x, Dimensionless(cap, period=(0, 1))


def _constrained(X, r, c, w):
    """min Σ w ε² s.t. c'b = 0 を KKT 方程式で解く"""
    XtW = X.T * w
    kkt = np.block([[2 * XtW @ X, c[:, None]], [c[None, :], np.zeros((1, 1))]])
    return np.linalg.solve(kkt, np.r_[2 * XtW @ r, 0])[:-1]


@pytest.mark.parametrize("use_cap", [False, True])
@pytest.mark.parametrize("use_weights", [False, True])
def test_split_market_is_constrained_regression(industry_panel, use_cap, use_weights):
    """定数項と業種を両方入れ、Σ_j c_j g_j = 0 の制約で解いた回帰と同じ。業種以外の係数と残差は変わらない"""
    ret, x, cap = industry_panel
    weights = Dimensionless(np.sqrt(cap.data), period=(0, 1)) if use_weights else None
    fit = CrossSectionalRegression(intercept=False).fit(ret, x, weights)
    res = split_market(fit, ret, x, ["I0", "I1", "I2"], cap if use_cap else None)
    assert type(res.coef) is SimpleReturn and res.coef.names == ["market", "value", "I0", "I1", "I2"]
    assert res.resid is fit.resid and np.allclose(res.coef.data["value"], fit.coef.data["value"])
    for t in (10, 80):                                         # r の行 t は、行 t − 1 の exposure と cap を使う
        keep = ret.data.iloc[t].notna().to_numpy()
        e = x.data.iloc[t - 1]
        D = np.column_stack([e.xs(f"I{j}", level=1) for j in range(3)])[keep]
        X = np.column_stack([np.ones(12), e.xs("value", level=1)])[keep]
        X = np.column_stack([X, D])
        c_a = cap.data.iloc[t - 1].to_numpy()[keep] if use_cap else np.ones(keep.sum())
        w = np.sqrt(cap.data.iloc[t - 1].to_numpy()[keep]) if use_weights else np.ones(keep.sum())
        b = _constrained(X, ret.data.iloc[t].to_numpy()[keep], np.r_[0, 0, c_a @ D], w)
        assert np.allclose(res.coef.data.loc[ret.data.index[t]], b)


def test_split_market_errors(industry_panel):
    ret, x, cap = industry_panel
    fit = CrossSectionalRegression(intercept=False).fit(ret, x)
    with pytest.raises(ValueError, match="intercept=False"):
        split_market(CrossSectionalRegression().fit(ret, Exposure.from_frames({"v": x.data.xs("value", axis=1, level=1)})),
                     ret, x, ["I0"])
    with pytest.raises(ValueError, match="係数にありません"):
        split_market(fit, ret, x, ["I9"])
    with pytest.raises(ValueError, match="足すと 1"):
        split_market(fit, ret, x, ["I0", "I1"])
    with pytest.raises(ValueError, match="cap は 0 以上"):
        split_market(fit, ret, x, ["I0", "I1", "I2"], Dimensionless(-cap.data, period=(0, 1)))
    with pytest.raises(TypeError, match="cap"):
        split_market(fit, ret, x, ["I0", "I1", "I2"], cap.data)


def test_time_series_regression_rejects_nan():
    y = frame(np.random.default_rng(0).standard_normal((100, 2)))
    y.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        TimeSeriesRegression().fit(Change(y))


def test_cross_section_needs_common_names(panel):
    """名前の型が違う（文字列と数）と共通の系列が無い。共線のエラーではなく、そのことを伝える"""
    ret, frames, _ = panel
    x = Exposure.from_frames({k: v.set_axis(range(8), axis=1) for k, v in frames.items()})
    with pytest.raises(ValueError, match="共通の系列"):
        CrossSectionalRegression().fit(ret, x)


def test_two_stage_cross_sectional_regression(panel):
    """first：時点ごとに、定数項と first で重み付き回帰し、その残差を残りの説明変数で重み付き回帰する"""
    ret, frames, _ = panel
    rng = np.random.default_rng(3)
    r = ret.data + rng.standard_normal(ret.data.shape) * 0.01
    w = pd.DataFrame(rng.uniform(0.5, 2, r.shape), index=r.index, columns=r.columns)
    x, weights = Exposure.from_frames(frames), Dimensionless(w, period=(0, 1))
    res = CrossSectionalRegression(first=("value",)).fit(SimpleReturn(r), x, weights)
    t = 10                                                     # r の行 t は、行 t − 1 の exposure と重みを使う
    sw = np.sqrt(w.iloc[t - 1].to_numpy())
    X1 = np.column_stack([np.ones(8), frames["value"].iloc[t - 1]])
    X2 = frames["size"].iloc[t - 1].to_numpy()[:, None]
    y = r.iloc[t].to_numpy()
    b1 = np.linalg.lstsq(X1 * sw[:, None], y * sw, rcond=None)[0]
    r1 = y - X1 @ b1
    b2 = np.linalg.lstsq(X2 * sw[:, None], r1 * sw, rcond=None)[0]
    assert np.allclose(res.coef.data.loc[r.index[t]], [*b1, *b2])
    assert np.allclose(res.resid.data.loc[r.index[t]], r1 - X2 @ b2)
    joint = CrossSectionalRegression().fit(SimpleReturn(r), x, weights)
    assert not np.allclose(joint.resid.data, res.resid.data)  # 一度に回帰したのとは違う
    assert repr(CrossSectionalRegression(first=("value",))) == "CrossSectionalRegression(intercept=True, first=('value',))"
    assert repr(CrossSectionalRegression()) == "CrossSectionalRegression(intercept=True)"
    with pytest.raises(ValueError, match="first の"):
        CrossSectionalRegression(first=("beta",)).fit(SimpleReturn(r), x)
    with pytest.raises(TypeError, match="tuple"):
        CrossSectionalRegression(first="value")


def test_two_stage_regression_in_mosaic_tiles(panel):
    """MosaicTest のタイルの回帰も、regression の 2 段階に従う"""
    from tsmini import MosaicTest
    ret, frames, _ = panel
    r = ret.data + np.random.default_rng(4).standard_normal(ret.data.shape) * 0.01
    test = MosaicTest(regression=CrossSectionalRegression(first=("value",)), group_size=2)
    _, _, factors, R, X, W = test.regression.inputs(SimpleReturn(r), Exposure.from_frames(frames))
    E, groups = test._residuals(R, X, W, np.random.default_rng(0), factors)
    members = np.flatnonzero(groups[0] == 0)
    reg = CrossSectionalRegression(first=("value",))
    A, _ = reg.solve(X[0][members], None, factors)
    assert np.allclose(E[0, members], R[0, members] - X[0][members] @ (A @ R[0, members]))
