"""FactorScreen の結果を図にする、デモ用のユーティリティ（matplotlib を使う）。

    from screen_plots import (plot_summary, plot_nulls, plot_gain, plot_top_loadings, plot_eigen_returns,
                              characteristic_corr, plot_characteristics, plot_exposure_vs)

図の中の文字は、日本語フォントが無くても読めるように英語にする。
どの関数も、FactorScreen().fit(...) の結果（ScreenResult）を受け取る。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#888888", "#191919"
SHADE = "#fde3d6"                                              # 重要と判定した期間の背景（オレンジを薄くしたもの）


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)


def _label(end) -> str:
    return f"{end:%Y-%m}" if isinstance(end, pd.Timestamp) else str(end)


def _runs(mask) -> list[np.ndarray]:
    """True が続く区間ごとの位置"""
    idx = np.flatnonzero(np.asarray(mask, bool))
    return [r for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(r)]


def _connected(ax, x, y, mask, marker, ls, label, **kw):
    """点は全部描き、線は mask が True の点どうしが隣り合うところだけ結ぶ。凡例用の Line2D を返す"""
    from matplotlib.lines import Line2D

    ms, lw = kw.pop("ms"), kw.pop("lw")
    ax.plot(x, y, marker=marker, ls="none", ms=ms, **kw)
    for r in _runs(mask):
        if len(r) > 1:
            ax.plot(x[r], y[r], ls=ls, lw=lw, **kw)
    return Line2D([], [], marker=marker, ls=ls, lw=lw, ms=ms, color=kw["color"], label=label)


def plot_summary(result, alpha: float = 0.05):
    """期間ごとの判定を、上から p 値、説明力、cos（参考）の 3 段で描く。重要と判定した期間は背景をオレンジにする。
    説明力の線は、検定で有意な期間どうしが隣り合うときだけ結ぶ。alpha は FactorScreen に渡した値（線を引く位置）。
    axes を返す"""
    t = result.table
    x = np.arange(len(t))
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for ax in axes:
        _clean(ax)
        for i in x[t["important"].to_numpy()]:
            ax.axvspan(i - 0.45, i + 0.45, color=SHADE, lw=0, zorder=0)

    ax = axes[0]
    ax.plot(x, t["pvalue"], "o", color=BLUE, ms=8, zorder=3)
    ax.set_yscale("log")
    ax.axhline(alpha, color=GRAY, lw=1, ls="--")
    ax.text(x[-1] + 0.5, alpha, f"alpha = {alpha:g}", color=GRAY, va="bottom", ha="right", fontsize="small")
    ax.set_ylabel("p-value (log)")
    ax.set_title("1. test: is there a common factor in the residuals? (below the line = yes)", loc="left", fontsize="medium")

    ax = axes[1]
    sig = t["significant"].to_numpy()
    handles = [_connected(ax, x, t["gain"].to_numpy(float) * 100, sig, color=ORANGE, lw=2, ms=8, marker="o", ls="-",
                          zorder=3, label="R² gain from the previous period's factor"),
               _connected(ax, x, t["median_drop"].to_numpy(float) * 100, sig, color=GRAY, lw=1, ms=6, marker="s",
                          ls="--", zorder=2, label="median R² drop of existing factors")]
    ax.set_ylim(0, np.nanmax(t[["gain", "median_drop"]].to_numpy(float)) * 100 * 1.45)   # 凡例の場所を空ける
    ax.set_ylabel("R² (%)")
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize="small", ncols=2)
    ax.set_title("2. materiality: does last period's factor beat the median drop?", loc="left", fontsize="medium")

    ax = axes[2]
    ax.plot(x, t["cos"], "o", color=BLUE, ms=8, zorder=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("|cos| with previous")
    ax.set_title("reference: direction similar to the previous period?", loc="left", fontsize="medium")
    ax.set_xticks(x, [_label(e) for e in t.index])
    ax.set_xlabel("period end (shaded: important; lines connect only significant periods)")
    return axes


def plot_nulls(result, ncols: int = 4):
    """期間ごとに、並べ替えで作った null 分布（ヒストグラム）と、実データの統計量（縦線）を描く。
    縦線が分布の右の外にあるほど p 値が小さい。axes を返す"""
    ends = list(result.tests)
    nrows = -(-len(ends) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.3 * nrows), squeeze=False, layout="constrained")
    for ax, end in zip(axes.flat, ends):
        _clean(ax)
        test = result.tests[end]
        ax.hist(test.null, bins=25, color=BLUE, alpha=0.5, lw=0)
        ax.axvline(test.statistic, color=ORANGE, lw=2)
        lo, hi = min(test.null.min(), test.statistic), max(test.null.max(), test.statistic)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{_label(end)}   p = {test.pvalue:.3f}", loc="left", fontsize="small")
    for ax in axes.flat[len(ends):]:
        ax.set_visible(False)
    fig.supxlabel("statistic (blue: permutation null, orange line: observed)", fontsize="small")
    return axes


def plot_gain(result, end, ax=None):
    """ある期間の説明力：比べた説明変数を 1 つ抜いたときの R² の減少（青）と、新しいファクターを足したときの
    R² の上昇（オレンジ。前の期間の固有ファクターを足す）を横棒で並べ、減少の中央値を破線で描く。ax を返す"""
    if end not in result.drops.index:
        raise ValueError(f"{end} は説明力を比べた期間ではありません（最初の期間など）")
    drops = result.drops.loc[end].sort_values() * 100
    gain = result.table.loc[end, "gain"] * 100
    median = result.table.loc[end, "median_drop"] * 100
    names = [f"without {k}" for k in drops.index] + ["with last period's factor"]
    values = [*drops.to_numpy(), gain]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.2), layout="constrained")
    _clean(ax)
    y = np.arange(len(names))
    ax.barh(y, values, color=[BLUE] * len(drops) + [ORANGE], height=0.6)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:.2f}%", va="center", ha="left", color=INK, fontsize="small")
    ax.axvline(median, color=GRAY, lw=1, ls="--")
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xlabel("change in R² (%): drop (blue) / gain (orange)")
    ax.set_title(f"{_label(end)}: explanatory power (dashed: median drop = {median:.2f}%)", loc="left", fontsize="medium")
    return ax


def plot_top_loadings(result, end, n: int = 15, ax=None):
    """ある期間の固有ファクターの loading のうち、絶対値の大きい n 系列を横棒で描く（正は青、負はオレンジ）。ax を返す"""
    v = result.factors[end].loading
    top = v.reindex(v.abs().sort_values(ascending=False).index[:n])[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.3 * n + 1.2), layout="constrained")
    _clean(ax)
    ax.barh(np.arange(len(top)), top, color=np.where(top > 0, BLUE, ORANGE), height=0.6)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks(np.arange(len(top)), top.index)
    ax.set_xlabel("loading v (blue: positive, orange: negative)")
    ax.set_title(f"{_label(end)}: top {n} loadings of the eigen factor "
                 f"(effective names {result.factors[end].n_effective:.0f})", loc="left", fontsize="medium")
    return ax


def plot_eigen_returns(result, ax=None):
    """期間ごとの固有ファクターの return の累積を描く。検定で有意な期間だけを描き、有意な期間が続くところは
    つないで累積する（符号は前の期間にそろえてある）。有意でない期間で線を切り、次の有意な期間は 0 から始める。
    重要と判定した期間はオレンジ。つないだ期間どうしでも方向は違いうるので、cos と一緒に読む。ax を返す"""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    _clean(ax)
    t = result.table
    ends = list(result.factors)
    for run in _runs(t["significant"].reindex(ends)):
        level = 0.0
        for end in [ends[i] for i in run]:
            path = level + result.factors[end].returns.cumsum()
            important = t.loc[end, "important"]
            ax.plot(path.index, path, color=ORANGE if important else BLUE, lw=2 if important else 1.2)
            level = path.iloc[-1]
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlim(t["start"].iloc[0], t.index[-1])
    ax.set_ylabel("cumulative f (standardized)")
    ax.set_title("eigen factor returns of significant periods (orange: important; gaps: not significant)",
                 loc="left", fontsize="medium")
    return ax


def characteristic_corr(result, characteristics: pd.DataFrame) -> pd.DataFrame:
    """期間ごとの固有ファクターの exposure と、モデルに入れていない候補の特性（系列 × 特性）との相関の絶対値。
    期間 × 特性 の DataFrame。固有ファクターの符号は決まらないので絶対値にする"""
    return pd.DataFrame({end: characteristics.reindex(f.exposure.index).corrwith(f.exposure).abs()
                         for end, f in result.factors.items()}).T.rename_axis("end")


def plot_characteristics(result, characteristics: pd.DataFrame, ax=None):
    """characteristic_corr を、期間 × 特性 のヒートマップに描く（濃いほど相関が大きい）。重要と判定した期間の
    ラベルはオレンジ。ax を返す"""
    from matplotlib.colors import LinearSegmentedColormap

    C = characteristic_corr(result, characteristics)
    if ax is None:
        _, ax = plt.subplots(figsize=(1.2 * C.shape[1] + 2, 0.4 * len(C) + 1.3), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blues", ["#f5f8fd", BLUE, "#0b3d78"])
    ax.imshow(C.to_numpy(float), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(C.to_numpy(float)):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize="small", color="white" if v > 0.55 else INK)
    ax.set_xticks(range(C.shape[1]), C.columns)
    ax.set_yticks(range(len(C)), [_label(e) for e in C.index])
    for tick, imp in zip(ax.get_yticklabels(), result.table["important"].reindex(C.index)):
        if imp:
            tick.set_color(ORANGE)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("|corr| of the eigen factor's exposure with candidate characteristics", loc="left", fontsize="medium")
    return ax


def plot_exposure_vs(result, end, characteristic: pd.Series, ax=None):
    """ある期間の固有ファクターの exposure（縦）と、候補の特性（横）の散布図。ax を返す"""
    x = result.factors[end].exposure
    c = characteristic.reindex(x.index)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
    _clean(ax)
    ax.scatter(c, x, s=14, color=BLUE, alpha=0.7, lw=0)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel(characteristic.name or "characteristic")
    ax.set_ylabel("exposure of the eigen factor")
    ax.set_title(f"{_label(end)}: corr = {np.corrcoef(c, x)[0, 1]:.2f}", loc="left", fontsize="medium")
    return ax
