"""FactorScreen の結果を図にする、デモ用のユーティリティ（matplotlib を使う）。

    from screen_plots import plot_summary, plot_nulls, plot_gain, plot_top_loadings, plot_eigen_returns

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


def plot_summary(result, threshold: float, alpha: float = 0.05):
    """期間ごとの 3 つの判定を、上から p 値、cos、説明力の 3 段で描く。重要と判定した期間は背景をオレンジにする。
    threshold と alpha は、FactorScreen に渡した値。axes を返す"""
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
    ax.plot(x, t["cos"], "o", color=BLUE, ms=8, zorder=3)
    ax.axhline(threshold, color=GRAY, lw=1, ls="--")
    ax.text(x[-1] + 0.5, threshold, f"threshold = {threshold:g}", color=GRAY, va="bottom", ha="right", fontsize="small")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("|cos| with previous")
    ax.set_title("2. persistence: similar to the previous period? (above the line = yes)", loc="left", fontsize="medium")

    ax = axes[2]
    ax.plot(x, t["gain"] * 100, "o-", color=ORANGE, lw=2, ms=8, zorder=3, label="R² gain from the new factor")
    ax.plot(x, t["median_drop"] * 100, "s--", color=GRAY, lw=1, ms=6, zorder=2, label="median R² drop of existing factors")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("R² (%)")
    ax.legend(loc="upper left", frameon=False, fontsize="small")
    ax.set_title("3. materiality: gain above the median drop?", loc="left", fontsize="medium")
    ax.set_xticks(x, [_label(e) for e in t.index])
    ax.set_xlabel("period end (shaded: important)")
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
    R² の上昇（オレンジ）を横棒で並べ、減少の中央値を破線で描く。ax を返す"""
    if end not in result.drops.index:
        raise ValueError(f"{end} は説明力を比べた期間ではありません（gain_from='previous' の最初の期間など）")
    drops = result.drops.loc[end].sort_values() * 100
    gain = result.table.loc[end, "gain"] * 100
    median = result.table.loc[end, "median_drop"] * 100
    names = [f"without {k}" for k in drops.index] + ["with the new factor"]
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
    """期間ごとの固有ファクターの return の累積を、期間をつないで描く（符号は前の期間にそろえてある）。
    重要と判定した期間はオレンジ。期間ごとに方向が違うので、つないだ線は 1 つのファクターではない。ax を返す"""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    _clean(ax)
    level = 0.0
    important = result.table["important"]
    for end, f in result.factors.items():
        path = level + f.returns.cumsum()
        ax.plot(path.index, path, color=ORANGE if important[end] else BLUE, lw=2 if important[end] else 1.2)
        level = path.iloc[-1]
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylabel("cumulative f (standardized)")
    ax.set_title("eigen factor returns, period by period (orange: important)", loc="left", fontsize="medium")
    return ax
