import numpy as np
import pandas as pd
import pytest

from tsmini import (MMC, QMC, CrossSectionalRegression, Dimensionless, Exposure, MaxEig, MosaicTest, SimpleReturn,
                    SparsePCAR2, VarianceRatio, month_ends, principal_portfolios, sv_path)


def panel(T=200, N=40, missing=0.0, seed=0, common_vol=False, drift=0.0):
    """r_{at} = f_{0t} + x_{a,t−1} f_{1t} + ε_{at}。missing > 0 なら、ε に足りないファクター g_t b_a を足す。
    common_vol なら、全部に共通のボラティリティの倍率 m_t を掛ける。drift > 0 なら、exposure がランダムウォークでゆっくり動く"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=T)
    names = [f"s{a}" for a in range(N)]
    x = rng.standard_normal(N)
    f = rng.standard_normal((T, 2)) * 0.01
    vol = 0.01 * np.exp(0.3 * rng.standard_normal(N))
    eps = rng.standard_normal((T, N)) * vol + missing * rng.standard_normal((T, 1)) * rng.standard_normal(N) * 0.01
    X = np.tile(x, (T, 1))
    if drift:
        X = X + drift * np.cumsum(rng.standard_normal((T, N)), axis=0) / np.sqrt(T)
    prev = np.vstack([X[:1], X[:-1]])                          # 行 t の return には、行 t − 1 の exposure が効く
    m = sv_path(T, halflife=60, vol_of_vol=0.5, seed=seed)[:, None] if common_vol else 1
    r = SimpleReturn(pd.DataFrame(m * (f[:, :1] + f[:, 1:] * prev + eps), index=idx, columns=names))
    return r, Exposure.from_frames({"x": pd.DataFrame(X, index=idx, columns=names)})


@pytest.mark.parametrize("statistic", [MMC(), QMC(), MaxEig()])
def test_size_under_null(statistic):
    """H0 の下では、p ≤ 0.1 になる割合は 0.1（n_perm = 19 なら p は 1/20 刻み）"""
    p = np.array([MosaicTest(statistic=statistic, n_perm=19, seed=s).fit(*panel(seed=s)).pvalue for s in range(300)])
    assert 0.06 < (p <= 0.1).mean() < 0.15


@pytest.mark.parametrize("statistic", [MMC(), MaxEig()])
def test_size_with_common_volatility(statistic):
    """全系列に共通のボラティリティの変動（無相関だが独立ではない）があっても、ŝ_t で割るので棄却しすぎない"""
    p = np.array([MosaicTest(statistic=statistic, n_perm=19, seed=s).fit(*panel(T=500, seed=s, common_vol=True)).pvalue
                  for s in range(150)])
    assert (p <= 0.1).mean() < 0.17


def test_exposure_at():
    """exposure が日ごとに変わるとき、"date" はその日の exposure で回帰するのでファクターを消し切る。
    "block_start" は block の初めの exposure を使うので、消し残る"""
    rng = np.random.default_rng(0)
    T, N = 60, 30
    idx = pd.bdate_range("2020-01-01", periods=T)
    X = rng.standard_normal(N) + np.cumsum(rng.standard_normal((T, N)), axis=0) * 0.3
    f = rng.standard_normal((T, 2)) * 0.01
    R = np.full((T, N), np.nan)
    R[1:] = f[1:, :1] + f[1:, 1:] * X[:-1]                     # 誤差なし。行 t は行 t − 1 の exposure
    ret = SimpleReturn(pd.DataFrame(R, index=idx))
    x = Exposure.from_frames({"x": pd.DataFrame(X, index=idx)})
    assert np.allclose(MosaicTest(n_perm=1).fit(ret, x).resid.data, 0)
    assert not np.allclose(MosaicTest(n_perm=1, exposure_at="block_start").fit(ret, x).resid.data, 0)
    with pytest.raises(ValueError, match="exposure_at"):
        MosaicTest(exposure_at="start")


def test_size_with_moving_exposure():
    """exposure がゆっくり動くとき、"date" の並べ替えは正確ではないが、棄却しすぎない"""
    p = np.array([MosaicTest(statistic=MaxEig(), n_perm=19, seed=s).fit(*panel(seed=s, drift=0.5)).pvalue
                  for s in range(200)])
    assert 0.05 < (p <= 0.1).mean() < 0.16


@pytest.mark.parametrize("statistic", [MMC(), MaxEig(), SparsePCAR2()])
def test_power_with_missing_factor(statistic):
    res = MosaicTest(statistic=statistic, n_perm=49).fit(*panel(missing=0.5))
    assert res.pvalue == 1 / 50 and len(res.null) == 49


def test_reproducible_and_parallel():
    r, x = panel()
    a = MosaicTest(n_perm=40, seed=3).fit(r, x)
    b = MosaicTest(n_perm=40, seed=3, n_jobs=2).fit(r, x)
    assert np.array_equal(a.null, b.null) and a.statistic == b.statistic
    assert not np.array_equal(a.null, MosaicTest(n_perm=40, seed=4).fit(r, x).null)


def test_residuals_come_from_each_tile():
    r, x = panel()
    resid = MosaicTest(n_perm=1).fit(r, x).resid
    full = CrossSectionalRegression().fit(r, x).resid.data
    assert type(resid) is SimpleReturn and resid.data.notna().all().all()
    assert list(resid.data.index) == list(full.index)          # 最初の日は、分かっている exposure が無い
    assert np.allclose(resid.data.sum(axis=1), 0)              # どのタイルにも定数項がある
    assert not np.allclose(resid.data, full)                   # 全系列で 1 本の回帰ではない


def test_missing_series_and_monthly_exposure():
    r, x = panel(T=120)
    d = r.data
    d.iloc[:60, 0] = np.nan                                    # 途中から上場
    monthly = Exposure(x.data.loc[month_ends(x.data.index)], freq="M")
    res = MosaicTest(n_perm=9).fit(SimpleReturn(d), monthly)
    e = res.resid.data
    assert e["s0"].loc[:d.index[59]].isna().all() and e["s0"].iloc[-30:].notna().all()


def test_statistics():
    rng = np.random.default_rng(0)
    rank1 = np.outer(rng.standard_normal(100), rng.standard_normal(20))
    noise = rng.standard_normal((100, 20))
    assert MMC()(rank1) == pytest.approx(1) and MaxEig()(rank1) == pytest.approx(1)
    assert MMC()(noise) < 0.4 and MaxEig()(noise) < 0.2
    assert SparsePCAR2()(rank1 + 0.1 * noise) > 0.6 > 0.2 > SparsePCAR2()(noise)   # ŝ_t で割ると、信号の小さい日はノイズになる
    with_nan = noise.copy()
    with_nan[:50, 0] = np.nan
    assert np.isfinite([MMC()(with_nan), QMC()(with_nan), MaxEig()(with_nan), SparsePCAR2()(with_nan)]).all()


def test_qmc():
    """系列ごとの最大の絶対相関の分位点。quantile = 1 なら最大、平均は MMC"""
    from tsmini.mosaic import _max_corr
    noise = np.random.default_rng(1).standard_normal((100, 30))
    m = _max_corr(noise)
    assert QMC(1.0)(noise) == pytest.approx(m.max()) and MMC()(noise) == pytest.approx(m.mean())
    assert QMC(0.5)(noise) == pytest.approx(np.median(m)) and np.median(m) < QMC()(noise)
    with pytest.raises(ValueError, match="quantile"):
        QMC(0.0)


def test_qmc_finds_a_small_cluster():
    """60 系列のうち 3 つだけが、残差で強く連動する（共通の動きの分散が、個別の約 4 倍）"""
    r, x = panel(N=60)
    d = r.data.copy()
    d.iloc[:, :3] += 0.02 * np.random.default_rng(5).standard_normal((len(d), 1))
    res = MosaicTest(statistic=QMC(), n_perm=49).fit(SimpleReturn(d), x)
    assert res.pvalue == 1 / 50


def test_repr():
    assert repr(MosaicTest(n_perm=99)) == ("MosaicTest(statistic=MMC(), block=10, group_size=5, n_perm=99, seed=0, "
                                           "n_jobs=1, regression=CrossSectionalRegression(intercept=True), day_scale='tile', "
                                           "exposure_at='date')")
    with pytest.raises(ValueError, match="day_scale"):
        MosaicTest(day_scale="block")


def test_tile_scale_commutes_with_permutation():
    """タイルの中で計算する ŝ_{g,t} で割ることと、タイルの中で日を並べ替えることは、順番を入れ替えても同じ"""
    from tsmini.mosaic import _tile_scaled
    r, x = panel()
    test = MosaicTest(day_scale="tile")
    _, _, _, R, X, _ = test.regression.inputs(r, x)
    E, groups = test._residuals(R, X, None, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    T, N = E.shape
    src = np.empty((T, N), int)
    for b, s in enumerate(range(0, T, 10)):
        L = min(10, T - s)
        src[s:s + L] = s + np.argsort(rng.random((groups[b].max() + 1, L)), axis=1)[groups[b]].T
    rows = np.arange(N)
    assert np.allclose(_tile_scaled(E[src, rows], groups, 10), _tile_scaled(E, groups, 10)[src, rows], equal_nan=True)


def test_tile_scale_with_volatility_spikes():
    """block の途中でボラティリティが跳ねても、day_scale="tile" なら棄却しすぎない"""
    def spiky(s):
        r, x = panel(T=400, seed=s)
        m = np.ones(400)
        for d in np.random.default_rng(s + 99).choice(397, 10, replace=False):
            m[d:d + 3] *= 3
        return SimpleReturn(r.data.mul(m, axis=0)), x
    p = np.array([MosaicTest(statistic=MaxEig(), n_perm=19, seed=s, day_scale="tile").fit(*spiky(s)).pvalue
                  for s in range(150)])
    assert (p <= 0.1).mean() < 0.17


def test_mosaic_accepts_weights():
    r, x = panel(missing=0.5)
    w = Dimensionless(r.data * 0 + 1, period=(0, 1))
    assert np.allclose(MosaicTest(n_perm=9).fit(r, x, w).null, MosaicTest(n_perm=9).fit(r, x).null)


def test_mosaic_with_many_industries():
    """業種 dummy が多いと、タイルに居ない業種が出る。その業種はタイルの回帰から外すので、残差は NaN にならない"""
    r, x = panel(N=60, seed=3)
    ind = np.arange(60) % 20
    frames = {"x": x.data.xs("x", axis=1, level=1)}
    frames |= {f"I{j}": frames["x"] * 0 + (ind == j) for j in range(20)}
    res = MosaicTest(n_perm=9, regression=CrossSectionalRegression(intercept=False)).fit(r, Exposure.from_frames(frames))
    assert res.resid.data.notna().all().all() and np.isfinite(res.null).all()
    both = MosaicTest(n_perm=9).fit(r, Exposure.from_frames(frames))   # 定数項も入れると共線だが、残差は同じ
    assert np.allclose(both.resid.data, res.resid.data)


def quarters(missing=0.0, seed=0, N=40):
    """前の 3 期の、全系列で回帰した残差から中立な portfolio を作り、残りの 1 期の return を返す"""
    r, x = panel(T=400, N=N, missing=missing, seed=seed)
    first = CrossSectionalRegression().fit(SimpleReturn(r.data.iloc[:300]), x).resid
    return principal_portfolios(first, x)[1], SimpleReturn(r.data.iloc[300:]), x


def test_variance_ratio():
    """独立なら b² は 1 のまわり。w_a = 1 / σ_a の 10 系列が相関 ρ で動くなら 1 + 9ρ（系列が多ければ、ŝ_t で割る影響は小さい）"""
    rng = np.random.default_rng(0)
    names = [f"s{a}" for a in range(200)]
    vol = np.linspace(1, 3, 200)
    noise = pd.DataFrame(rng.standard_normal((2000, 200)) * vol,
                         index=pd.bdate_range("2000-01-03", periods=2000), columns=names)
    w = pd.Series(1 / vol[:10], index=names[:10])
    assert VarianceRatio(w)(noise) == pytest.approx(1, abs=0.1)
    common = noise.copy()
    common.iloc[:, :10] += rng.standard_normal((2000, 1)) * vol[:10]           # 10 系列で相関 0.5
    assert VarianceRatio(w)(common) == pytest.approx(1 + 9 * 0.5, rel=0.1)
    assert VarianceRatio(w)(common) == pytest.approx(VarianceRatio(w)(common[names[::-1]]))   # 名前で合わせる
    assert VarianceRatio(w)(SimpleReturn(common)) == pytest.approx(VarianceRatio(w)(common))
    aligned = VarianceRatio(w).align(names)
    assert list(aligned.weights.index) == names and aligned(common.to_numpy()) == pytest.approx(VarianceRatio(w)(common))
    both = VarianceRatio(pd.DataFrame({"common": w, "other": pd.Series(1.0, index=names[100:110])}).fillna(0.0))
    r = both.ratios(common)
    assert list(r.index) == ["common", "other"] and r["other"] == pytest.approx(1, abs=0.1)
    assert both(common) == r.max()                             # 統計量は b² の最大
    assert repr(MosaicTest(statistic=both)).startswith("MosaicTest(statistic=VarianceRatio(weights=<20 系列、2 本>)")
    with pytest.raises(ValueError, match="1 つもない"):
        VarianceRatio(pd.Series(1.0, index=["x"]))(common)
    with pytest.raises(ValueError, match="系列の数"):
        VarianceRatio(w)(common.to_numpy())
    with pytest.raises(ValueError, match="NaN"):
        VarianceRatio(pd.Series([1.0, np.nan]))
    with pytest.raises(ValueError, match="pd.Series"):
        VarianceRatio(np.ones(3))


def test_principal_portfolios():
    """resid の最後の日の exposure で中立（定数項も）。各列 Σ|w| = 1、絶対値の最大の重みが正。
    上位の portfolio は、足りないファクターの loading / σ に向く"""
    rng = np.random.default_rng(0)
    T, N = 400, 60
    idx = pd.bdate_range("2020-01-01", periods=T + 20)
    names = [f"s{a}" for a in range(N)]
    X = rng.standard_normal((N, 2)) + np.cumsum(rng.standard_normal((T + 20, N, 2)), axis=0) * 0.05
    x = Exposure.from_frames({k: pd.DataFrame(X[:, :, j], index=idx, columns=names) for j, k in enumerate("ab")})
    b, sig = rng.standard_normal(N), np.exp(0.3 * rng.standard_normal(N))
    E = pd.DataFrame((rng.standard_normal((T, N)) + rng.standard_normal((T, 1)) * b) * sig, index=idx[:T], columns=names)
    E.iloc[:50, 0] = np.nan                                    # 途中から居る系列
    W = principal_portfolios(SimpleReturn(E), x, n=3)
    last = X[T - 1]                                            # resid の最後の日の exposure（その先の行は使わない）
    assert W.shape == (N, 3) and list(W.columns) == [1, 2, 3]
    assert np.allclose(last.T @ W, 0) and np.allclose(W.sum(), 0) and not np.allclose(X[0].T @ W, 0)
    assert np.allclose(W.abs().sum(), 1) and (W.max() >= -W.min()).all()
    assert abs(np.corrcoef(W[1] * sig, b)[0, 1]) > 0.8                # 中立にする分、exposure に沿う部分は消える
    assert not np.allclose(principal_portfolios(SimpleReturn(E), x, intercept=False).sum(), 0)
    few = principal_portfolios(SimpleReturn(E), x, n=2, n_names=10)
    assert ((few != 0).sum() <= 10).all() and np.allclose(last.T @ few, 0) and np.allclose(few.sum(), 0)
    top = (W[1] * E.std()).abs().nlargest(10).index          # |w_a σ̂_a| の大きい 10 系列だけを残す
    assert set(few.index[few[1] != 0]) <= set(top)
    with pytest.raises(ValueError, match="中立な portfolio を作れません"):
        principal_portfolios(SimpleReturn(E), x, n_names=3)    # 3 系列で、3 つの制約
    with pytest.raises(ValueError, match="n は 1 以上"):
        principal_portfolios(SimpleReturn(E), x, n=0)
    with pytest.raises(ValueError, match="分かっている exposure"):
        principal_portfolios(SimpleReturn(E.set_axis(idx[:T] - pd.Timedelta(days=3650))), x)


def test_variance_ratio_size_under_null():
    """portfolio を別の期間で決めれば、H0 の下で p ≤ 0.1 になる割合は 0.1"""
    p = np.array([MosaicTest(statistic=VarianceRatio(w), n_perm=19, seed=s).fit(r, x).pvalue
                  for s in range(200) for w, r, x in [quarters(seed=s)]])
    assert 0.06 < (p <= 0.1).mean() < 0.15


def test_variance_ratio_finds_a_lasting_factor():
    """前の 3 期から続く足りないファクターは、そこで作った portfolio で、残りの 1 期に見つかる"""
    w, r, x = quarters(missing=0.5)
    res = MosaicTest(statistic=VarianceRatio(w), n_perm=49).fit(r, x)
    assert res.pvalue == 1 / 50 and res.statistic > 2
    full = CrossSectionalRegression().fit(r, x).resid
    assert VarianceRatio(w)(full) > res.statistic              # タイルの回帰は、足りない loading の一部も消す


def test_tile_scale_keeps_series_scale():
    """タイルの正規化は系列ごとの大きさを残す。ほかの統計量は大きさによらないので、値は変わらない"""
    from tsmini.mosaic import _tile_scaled
    r, x = panel()
    test = MosaicTest()
    _, _, _, R, X, _ = test.regression.inputs(r, x)
    E, groups = test._residuals(R, X, None, np.random.default_rng(0))
    Z = _tile_scaled(E, groups, 10)
    scale = np.nanstd(Z, axis=0)
    assert np.std(scale) > 0.1 * np.mean(scale)
    for statistic in [MMC(), QMC(), MaxEig()]:
        assert statistic(Z) == pytest.approx(statistic(Z / scale))
