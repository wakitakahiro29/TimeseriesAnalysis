"""FactorScreen の結果を図にする、デモ用のユーティリティ（matplotlib を使う）。

    from screen_plots import (plot_summary, plot_nulls, plot_gain, plot_top_loadings, plot_eigen_returns,
                              characteristic_corr, plot_characteristics, plot_exposure_vs, links)

図の中の文字は、日本語フォントが無くても読めるように英語にする。
どの関数も、FactorScreen().fit(...) の結果（ScreenResult）を受け取る。status（red / amber / green）の色は、
いつも文字と一緒に使う。
期間をまたぐ線は、同じファクターが続いているときだけ結ぶ（links。その期間と前の期間がどちらも検定で有意で、
前の期間との |cos| が min_cos 以上）。有意でない期間の固有ファクターはノイズの方向で、cos が小さければ別のファクター。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, PURPLE, GRAY, INK, SLATE = "#257de0", "#f47230", "#8a5cd1", "#888888", "#191919", "#3d4a5c"
STATUS = {"red": "#d93636", "amber": "#e8a317", "green": "#2f9e5a"}       # status の色（いつも文字と一緒に使う）
TINT = {"red": "#fbdada", "amber": "#fcefd2", "green": "#e3f3e9"}          # status の背景


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)


def _label(end) -> str:
    return f"{end:%Y-%m}" if isinstance(end, pd.Timestamp) else str(end)


def _status_handles():
    from matplotlib.patches import Patch

    return [Patch(color=STATUS[k], label=k) for k in STATUS]


def _ns(result, end) -> str:
    """有意でない期間のタイトルに付ける印"""
    return "" if result.table.loc[end, "significant"] else " (not significant)"


def links(result, min_cos: float = 0.5) -> list:
    """前の期間と線で結ぶ期間（の最後の日）：その期間と前の期間がどちらも検定で有意で、前の期間との |cos| が
    min_cos 以上（同じファクターが続いている）。plot_sphere_path の connect にも渡せる"""
    t = result.table
    sig = t["significant"].to_numpy(bool)
    ok = sig & np.r_[False, sig[:-1]] & (t["cos"].to_numpy(float) >= min_cos)
    return list(t.index[ok])


def _linked(result, min_cos: float) -> np.ndarray:
    """期間ごとに、前の期間と結ぶか"""
    return result.table.index.isin(links(result, min_cos))


def _points(ax, x, y, sig, color, marker="o", ms=8, zorder=3) -> None:
    """有意な期間の点は塗りつぶし、有意でない期間の点は白抜きのグレーで描く"""
    sig = np.asarray(sig, bool)
    ax.plot(x[sig], y[sig], marker=marker, ls="none", ms=ms, color=color, zorder=zorder)
    ax.plot(x[~sig], y[~sig], marker=marker, ls="none", ms=ms - 1, color=GRAY, markerfacecolor="white",
            markeredgewidth=1.5, zorder=zorder)


def _not_significant_handle():
    from matplotlib.lines import Line2D

    return Line2D([], [], marker="o", ls="none", ms=7, color=GRAY, markerfacecolor="white", markeredgewidth=1.5,
                  label="not significant")


def _connected(ax, x, y, linked, sig, marker, ls, label, **kw):
    """点は有意かどうかで描き分け（_points）、線は前の点と結ぶ点（linked）のところだけ引く。凡例用の Line2D を返す"""
    from matplotlib.lines import Line2D

    ms, lw = kw.pop("ms"), kw.pop("lw")
    _points(ax, x, y, sig, kw["color"], marker, ms, kw.get("zorder", 3))
    for i in np.flatnonzero(linked):
        ax.plot(x[i - 1:i + 1], y[i - 1:i + 1], ls=ls, lw=lw, **kw)
    return Line2D([], [], marker=marker, ls=ls, lw=lw, ms=ms, color=kw["color"], label=label)


def plot_summary(result, alpha: float = 0.05, min_cos: float = 0.5):
    """期間ごとの判定を描く。上から status（red / amber / green）、p 値、説明力、cos の 4 段。
    説明力は、前の期間の固有ファクター（青）と、その期間の固有ファクター（紫）を足したときの R² の上昇と、既存の説明変数を
    抜いたときの減少の中央値（グレー）。red は青が、amber は紫がグレーを超えた期間（amber は有意も要る）。
    有意でない期間の点は白抜きのグレー。線は、同じファクターが続いているとき（links）だけ結ぶ。
    青は前の期間の固有ファクターを使うので、白抜きかどうかも線を結ぶかも、1 期前にずらして決める
    （前の期間が有意なら塗りつぶし、前の期間とその前が同じファクターなら結ぶ）。
    alpha は FactorScreen に渡した値、min_cos は cos の段に引く線。axes を返す"""
    t = result.table
    x = np.arange(len(t))
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.2), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [0.35, 1, 1.2, 1]})
    status = t["status"].to_numpy()
    for ax in axes[1:]:
        _clean(ax)
        for i in x:
            if status[i] != "green":
                ax.axvspan(i - 0.45, i + 0.45, color=TINT[status[i]], lw=0, zorder=0)

    ax = axes[0]
    for i in x:
        ax.add_patch(plt.Rectangle((i - 0.45, 0), 0.9, 1, color=STATUS[status[i]], lw=0))
        ax.text(i, 0.5, status[i].upper(), ha="center", va="center", color="white", fontsize="small", fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("status", loc="left", fontsize="medium")

    sig = t["significant"].to_numpy(bool)
    ax = axes[1]
    _points(ax, x, t["pvalue"].to_numpy(float), sig, SLATE)
    ax.set_yscale("log")
    ax.axhline(alpha, color=GRAY, lw=1, ls="--")
    ax.text(x[-1] + 0.5, alpha, f"alpha = {alpha:g}", color=GRAY, va="bottom", ha="right", fontsize="small")
    ax.set_ylabel("p-value (log)")
    ax.legend(handles=[_not_significant_handle()], loc="upper left", frameon=False, fontsize="small")
    ax.set_title("1. test: is there a common factor in the residuals? (below the line = yes)", loc="left", fontsize="medium")

    ax = axes[2]
    linked = _linked(result, min_cos)
    sig_prev, linked_prev = np.r_[False, sig[:-1]], np.r_[False, linked[:-1]]   # 青は前の期間のファクター
    handles = [_connected(ax, x, t["gain_previous"].to_numpy(float) * 100, linked_prev, sig_prev, color=BLUE, lw=2, ms=8,
                          marker="o", ls="-", zorder=4, label="gain: last period's factor (red)"),
               _connected(ax, x, t["gain_current"].to_numpy(float) * 100, linked, sig, color=PURPLE, lw=1.5, ms=7,
                          marker="D", ls="-", zorder=3, label="gain: this period's factor (amber)"),
               _connected(ax, x, t["median_drop"].to_numpy(float) * 100, linked, sig, color=GRAY, lw=1, ms=6, marker="s",
                          ls="--", zorder=2, label="median drop of existing factors")]
    top = np.nanmax(t[["gain_previous", "gain_current", "median_drop"]].to_numpy(float)) * 100
    ax.set_ylim(0, top * 1.5)                                   # 凡例の場所を空ける
    ax.set_ylabel("R² (%)")
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize="small", ncols=2)
    ax.set_title("2. materiality: R² gain vs the median drop of existing factors", loc="left", fontsize="medium")

    ax = axes[3]
    _points(ax, x, t["cos"].to_numpy(float), sig, SLATE)
    ax.axhline(min_cos, color=GRAY, lw=1, ls="--")
    ax.text(x[-1] + 0.5, min_cos, f"min_cos = {min_cos:g}", color=GRAY, va="bottom", ha="right", fontsize="small")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("|cos| with previous")
    ax.set_title("3. same factor as the previous period? (above the line = lines are connected)",
                 loc="left", fontsize="medium")
    ax.set_xticks(x, [_label(e) for e in t.index])
    ax.set_xlabel("period end (lines connect only significant periods of the same factor)")
    return axes


def plot_nulls(result, ncols: int = 4):
    """期間ごとに、並べ替えで作った null 分布（ヒストグラム）と、実データの統計量（縦線）を描く。
    縦線が分布の右の外にあるほど p 値が小さい。有意でない期間は、縦線をグレーの破線にする。axes を返す"""
    ends = list(result.tests)
    nrows = -(-len(ends) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.3 * nrows), squeeze=False, layout="constrained")
    for ax, end in zip(axes.flat, ends):
        _clean(ax)
        test = result.tests[end]
        ax.hist(test.null, bins=25, color=BLUE, alpha=0.5, lw=0)
        sig = result.table.loc[end, "significant"]
        ax.axvline(test.statistic, color=ORANGE if sig else GRAY, lw=2, ls="-" if sig else "--")
        lo, hi = min(test.null.min(), test.statistic), max(test.null.max(), test.statistic)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{_label(end)}   p = {test.pvalue:.3f}" + ("" if sig else "  (not significant)"), loc="left",
                     fontsize="small", color=INK if sig else GRAY)
    for ax in axes.flat[len(ends):]:
        ax.set_visible(False)
    fig.supxlabel("statistic (blue: permutation null, orange line: observed; gray dashed: not significant)",
                  fontsize="small")
    return axes


def plot_gain(result, end, ax=None):
    """ある期間の説明力：比べた説明変数を 1 つ抜いたときの R² の減少（グレー）と、前の期間の固有ファクター（青）と
    その期間の固有ファクター（紫）を足したときの R² の上昇を横棒で並べ、減少の中央値を破線で描く。
    前の期間が有意でなければ、青は薄くして (n.s.) を付ける（ノイズの方向）。ax を返す"""
    drops = result.drops.loc[end].sort_values() * 100
    row = result.table.loc[end]
    median = row["median_drop"] * 100
    names = [f"without {k}" for k in drops.index]
    values = list(drops.to_numpy())
    colors = ["#b5bcc4"] * len(drops)
    if np.isfinite(row["gain_previous"]):
        i = result.table.index.get_loc(end)
        ns = "" if result.table["significant"].iloc[i - 1] else " (n.s.)"     # 前の期間のファクターが有意か
        names = names + [f"with last period's factor{ns}"]
        values, colors = values + [row["gain_previous"] * 100], colors + [BLUE if not ns else "#9cc4f0"]
    names, values, colors = names + ["with this period's factor"], values + [row["gain_current"] * 100], colors + [PURPLE]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.2), layout="constrained")
    _clean(ax)
    y = np.arange(len(names))
    ax.barh(y, values, color=colors, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:.2f}%", va="center", ha="left", color=INK, fontsize="small")
    ax.axvline(median, color=INK, lw=1, ls="--")
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xlabel("change in R² (%)")
    ax.set_title(f"{_label(end)} [{row['status'].upper()}]: explanatory power (dashed: median drop = {median:.2f}%)"
                 + _ns(result, end), loc="left", fontsize="medium")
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
    ax.set_title(f"{_label(end)}{_ns(result, end)}: top {n} loadings of the eigen factor "
                 f"(effective names {result.factors[end].n_effective:.0f})", loc="left", fontsize="medium")
    return ax


def plot_eigen_returns(result, min_cos: float = 0.5, ax=None):
    """検定で有意な期間の、固有ファクターの return の累積を描く。同じファクターが続いているとき（links）は
    前の期間につないで累積し（符号は前の期間にそろえてある）、そうでなければ線を切って 0 から始める。
    有意でない期間は描かない。線の色はその期間の status。ax を返す"""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    _clean(ax)
    t = result.table
    linked = dict(zip(t.index, _linked(result, min_cos)))
    level = 0.0
    for end, f in result.factors.items():
        if not t.loc[end, "significant"]:
            continue
        path = (level if linked[end] else 0.0) + f.returns.cumsum()
        ax.plot(path.index, path, color=STATUS[t.loc[end, "status"]], lw=1.8)
        level = path.iloc[-1]
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlim(t["start"].iloc[0], t.index[-1])
    ax.set_ylabel("cumulative f (standardized)")
    ax.legend(handles=_status_handles(), loc="upper left", frameon=False, fontsize="small", ncols=3)
    ax.set_title("eigen factor returns of significant periods (color: status; a new line starts at 0 "
                 "when the factor changes)", loc="left", fontsize="medium")
    return ax


def characteristic_corr(result, characteristics: pd.DataFrame) -> pd.DataFrame:
    """期間ごとの固有ファクターの exposure と、モデルに入れていない候補の特性（系列 × 特性）との相関の絶対値。
    期間 × 特性 の DataFrame。固有ファクターの符号は決まらないので絶対値にする"""
    return pd.DataFrame({end: characteristics.reindex(f.exposure.index).corrwith(f.exposure).abs()
                         for end, f in result.factors.items()}).T.rename_axis("end")


def plot_characteristics(result, characteristics: pd.DataFrame, ax=None):
    """characteristic_corr を、期間 × 特性 のヒートマップに描く（濃いほど相関が大きい）。期間のラベルには
    status を付け（red と amber は色も）、検定で有意でない期間はグレーで (n.s.) を付ける。ax を返す"""
    from matplotlib.colors import LinearSegmentedColormap

    C = characteristic_corr(result, characteristics)
    if ax is None:
        _, ax = plt.subplots(figsize=(1.2 * C.shape[1] + 2, 0.4 * len(C) + 1.3), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blues", ["#f5f8fd", BLUE, "#0b3d78"])
    ax.imshow(C.to_numpy(float), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(C.to_numpy(float)):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize="small", color="white" if v > 0.55 else INK)
    ax.set_xticks(range(C.shape[1]), C.columns)
    t = result.table.reindex(C.index)
    ax.set_yticks(range(len(C)), [f"{_label(e)} {st}" + ("" if sig else " (n.s.)")
                                  for e, st, sig in zip(C.index, t["status"], t["significant"])])
    for tick, st, sig in zip(ax.get_yticklabels(), t["status"], t["significant"]):
        tick.set_color(STATUS[st] if st != "green" else INK if sig else GRAY)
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
    ax.set_title(f"{_label(end)}{_ns(result, end)}: corr = {np.corrcoef(c, x)[0, 1]:.2f}", loc="left", fontsize="medium")
    return ax
