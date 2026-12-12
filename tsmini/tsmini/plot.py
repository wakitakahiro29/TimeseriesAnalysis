"""探索的データ分析の図。計算は explore にある。matplotlib は図を描くときだけ使う。
図の中の文字は、日本語フォントが無くても読めるように英語にする。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import TS
from .estimators import VolEstimator
from .evaluation import Forecast, standardize
from .explore import (acf, acf_null_var, cross_corr, cross_corr_null_var, qq, similar_order, variance_ratio,
                      variance_ratio_null_var)
from .series import Increment

BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#888888"
MAX_SERIES = 20
BAND = "gray: 95% range if there is no autocorrelation"


def _names(x: TS, names: list | None) -> list:
    names = list(x.data.columns) if names is None else list(names)
    if len(names) > MAX_SERIES:
        raise ValueError(f"一度に描けるのは {MAX_SERIES} 系列までです（{len(names)}）。names で選んでください")
    return names


def _subplots(nrows: int, ncols: int, size: tuple[float, float], **kw):
    """size は 1 枚あたりの (幅, 高さ)"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows + 0.6),
                             squeeze=False, layout="constrained", **kw)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
    return fig, axes


def _panels(names: list, size: tuple[float, float]):
    """系列ごとに 1 枚。3 列に並べる"""
    ncols = min(3, len(names))
    fig, axes = _subplots(-(-len(names) // ncols), ncols, size, sharex=True, sharey=True)
    for ax, a in zip(axes.flat, names):
        ax.set_title(a, loc="left")
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax in axes.flat[len(names) - ncols:len(names)]:        # 下に図が無い列にも、目盛りの数字を出す
        ax.tick_params(labelbottom=True)
    return fig, axes


def _heatmap(M: pd.DataFrame, limit: float, text: pd.DataFrame):
    """行列 M の色分け（青が負、赤が正）。text が True のマスには、系列が少なければ数字も書く。ax を返す"""
    from matplotlib.colors import LinearSegmentedColormap
    N = len(M)
    side = min(max(0.55 * N, 3.5), 9)
    fig, axes = _subplots(1, 1, (side + 1, side))
    ax = axes[0, 0]
    cmap = LinearSegmentedColormap.from_list("blue_red", [BLUE, "#efefef", RED])
    gap = dict(edgecolors=ax.get_facecolor(), linewidth=2) if N <= 20 else {}
    im = ax.pcolormesh(M.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit, **gap)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    show = N <= 40                                             # 多いと名前が重なる
    tall = N > 12 or max(len(str(c)) for c in M.columns) > 4    # 横に書くと名前が重なる
    ax.set_xticks(np.arange(N) + 0.5 if show else [], M.columns if show else [], rotation=90 if tall else 0)
    ax.set_yticks(np.arange(N) + 0.5 if show else [], M.index if show else [])
    if N <= 12:
        for i, j in zip(*np.nonzero(text.to_numpy())):
            ax.text(j + 0.5, i + 0.5, f"{M.iat[i, j]:.2f}", ha="center", va="center", color="#191919", fontsize="small")
    fig.colorbar(im, ax=ax, shrink=0.6).outline.set_visible(False)
    return ax


def _band(ax, center: float, var: pd.Series) -> None:
    half = 1.96 * np.sqrt(var)
    ax.fill_between(var.index, center - half, center + half, color=GRAY, alpha=0.2, lw=0)
    ax.axhline(center, color=GRAY, lw=1)


def plot_acf(x: TS, lags: int = 40, names: list | None = None):
    """系列ごとに、x の自己相関（左）と |x| の自己相関（右）を描く。axes を返す。
    左が帯から出る → 系列相関がある。右が長く残る → ボラティリティの変動が長く続く"""
    names = _names(x, names)
    fig, axes = _subplots(len(names), 2, (4.5, 1.5), sharex=True, sharey="col")
    for j, (v, title) in enumerate([(x, "autocorrelation of x"), (x.apply(np.abs), "autocorrelation of |x|")]):
        rho, var = acf(v, lags), acf_null_var(v, lags)
        axes[0, j].set_title(title, loc="left")
        for i, a in enumerate(names):
            _band(axes[i, j], 0, var[a])
            axes[i, j].bar(rho.index, rho[a], width=0.5, color=BLUE)
    for i, a in enumerate(names):
        axes[i, 0].set_ylabel(a)
    fig.supxlabel(f"lag ({BAND})", fontsize="medium")
    return axes


def plot_variance_ratio(x: Increment, horizon: int = 63, names: list | None = None):
    """系列ごとに variance_ratio を描く。axes を返す。
    1 より上 → 期間を延ばすと、リスクが √h より速く増える（下なら遅い）"""
    names = _names(x, names)
    vr, var = variance_ratio(x, horizon), variance_ratio_null_var(x, horizon)
    fig, axes = _panels(names, (3.2, 2.2))
    for ax, a in zip(axes.flat, names):
        _band(ax, 1, var[a])
        ax.plot(vr[a], color=BLUE, lw=2)
    fig.supylabel("variance ratio", fontsize="medium")
    fig.supxlabel(f"horizon h ({BAND})", fontsize="medium")
    return axes


def plot_qq(x: Increment, forecast: Forecast | None = None, names: list | None = None):
    """系列ごとに、正規分布との QQ プロットを描く。axes を返す。
    青：x を全期間の標準偏差で割ったもの。オレンジ：x を予測ボラティリティで割ったもの（どちらも同じ時点）。
    オレンジが線に乗る → 裾の厚さは、ボラティリティの変動で説明できる。forecast を省くと VolEstimator() で予測する"""
    z = standardize(VolEstimator().fit(x) if forecast is None else forecast, x)
    names = _names(z, names)
    r = x.apply(lambda d: d.loc[z.data.index] / d.loc[z.data.index].std())
    fig, axes = _panels(names, (3.2, 3.0))
    for v, color, label in [(qq(r), BLUE, "x / standard deviation"), (qq(z), ORANGE, "x / forecast volatility")]:
        for ax, a in zip(axes.flat, names):
            ax.plot(v[a], "o", color=color, ms=3, mew=0, label=label)
    for ax in axes.flat[:len(names)]:
        ax.axline((0, 0), slope=1, color=GRAY, lw=1)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False, markerscale=2)
    fig.supylabel("actual", fontsize="medium")
    fig.supxlabel("normal quantile (gray line: normal distribution)", fontsize="medium")
    return axes


def plot_corr(x: TS):
    """相関行列を、似た系列が隣になるように並べて描く。ax を返す"""
    C = cross_corr(x)
    order = similar_order(C)
    C = C.loc[order, order]
    ax = _heatmap(C, 1, pd.DataFrame(~np.eye(len(C), dtype=bool)))
    ax.set_title("correlation", loc="left")
    return ax


def plot_lead_lag(x: TS, lag: int = 1):
    """行の系列と、lag 期前の列の系列の相関を描く。ax を返す。
    色が付くのは、本当の相関が 0 なら 95% の確率で収まる範囲から出たマスだけ（偶然でも、全体の約 5% は色が付く）"""
    C = cross_corr(x, lag)
    out = C.abs() > 1.96 * np.sqrt(cross_corr_null_var(x, lag))
    ax = _heatmap(C.where(out, 0), C.abs().to_numpy().max(), out)
    ax.set_title("lead-lag correlation (colored: outside the 95% range)", loc="left")
    ax.set_ylabel("at t")
    ax.set_xlabel(f"at t \u2212 {lag}")
    return ax


def _sphere_labels(fig, ax, xyz: np.ndarray, texts: list[str], colors: list[str]) -> None:
    """点のラベルを、画面の上で点の集まりの外側に置く。重なるラベルは上下にずらし、点と細い線で結ぶ"""
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d import proj3d

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    pts = np.array([ax.transData.transform(proj3d.proj_transform(*p, ax.get_proj())[:2]) for p in xyz])
    center = pts.mean(axis=0)
    placed = []
    for i in np.argsort(-pts[:, 1]):                           # 上の点から順に置く
        out = pts[i] - center
        out = out / np.linalg.norm(out) if np.linalg.norm(out) > 1 else np.array([1.0, 0.0])
        side = 1.0 if out[0] >= 0 else -1.0
        anchor = pts[i] + 14 * out + np.array([6 * side, 0])
        t = fig.text(0, 0, texts[i], color=colors[i], fontsize="small", va="center", ha="left" if side > 0 else "right")
        for shift in [0, *[s * k for k in range(1, 40) for s in (-1, 1)]]:
            t.set_position(to_fig.transform(anchor + [0, shift * 7]))
            box = t.get_window_extent(renderer).expanded(1.05, 1.2)
            if not any(box.overlaps(b) for b in placed):
                break
        placed.append(box)
        end = to_fig.transform(anchor + [0, shift * 7])
        if shift:                                              # ずらしたラベルは点と線で結ぶ
            start = to_fig.transform(pts[i])
            fig.add_artist(Line2D([start[0], end[0]], [start[1], end[1]], color=GRAY, lw=0.6, zorder=1))


def plot_sphere_path(vectors: dict | pd.DataFrame, highlight: list | None = None, connect: list | None = None,
                     dim: list | None = None):
    """方向（例：期間ごとの固有ファクターの loading）が時間とともにどう動くかを、球面の上の点と線で描く。ax を返す。
    vectors：sphere_path と同じ（例：ScreenResult.loadings）。点の位置は sphere_path の x, y, z。
    近い点ほど方向が似ていて、線（大円の弧）は時間の順。最初の点は輪で囲む。
    highlight：オレンジにする点のラベル（例：list(res.important.index)）。
    connect：前の点と線で結ぶ点のラベル（既定の None は全部。例：同じファクターが続いている期間）。
    dim：白抜きのグレーにする点のラベル（例：検定で有意でない期間）。
    タイトルの captured（主成分 3 本で表せる長さの最小）が 1 より小さいほど、球面の上の角度は実際の角度からずれる
    （数字は cosine_similarity で確かめる）"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .screen import sphere_path
    P = sphere_path(vectors)
    xyz = P[["x", "y", "z"]].to_numpy()
    fig = plt.figure(figsize=(6.4, 6.4))                       # ラベルを画面の座標で置くので、レイアウトは固定
    ax = fig.add_axes((0, 0, 1, 0.9), projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 37), np.linspace(0, np.pi, 19))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=GRAY, alpha=0.2, lw=0.5)
    linked = set(P.index) if connect is None else set(connect)
    for i, (a, b) in enumerate(zip(xyz[:-1], xyz[1:])):        # 隣の点を、球面の上の大円の弧で結ぶ
        if P.index[i + 1] not in linked:
            continue
        angle = np.arccos(np.clip(a @ b, -1, 1))
        s = np.linspace(0, 1, 30)[:, None]
        arc = a * np.ones_like(s) if angle < 1e-9 else (np.sin((1 - s) * angle) * a + np.sin(s * angle) * b) / np.sin(angle)
        ax.plot(*arc.T, color=BLUE, lw=2)
    marked = set() if highlight is None else set(highlight)
    faint = np.isin(P.index, [] if dim is None else list(dim))
    colors = [ORANGE if k in marked else BLUE for k in P.index]
    if (~faint).any():
        ax.scatter(*xyz[~faint].T, s=60, c=[c for c, f in zip(colors, faint) if not f], depthshade=False,
                   edgecolors="white", linewidths=1.5, zorder=3)
    if faint.any():
        ax.scatter(*xyz[faint].T, s=50, facecolors="white", edgecolors=GRAY, linewidths=1.5, depthshade=False, zorder=3)
    center = xyz.mean(axis=0)
    center = center / np.linalg.norm(center) if np.linalg.norm(center) > 1e-9 else np.array([1.0, 0, 0])
    ax.scatter(*xyz[0], s=160, facecolors="none", edgecolors="#191919", linewidths=1, depthshade=False)
    ax.view_init(elev=np.degrees(np.arcsin(center[2])), azim=np.degrees(np.arctan2(center[1], center[0])))  # 集まりを正面に
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    _sphere_labels(fig, ax, xyz, [f"{k:%Y-%m}" if isinstance(k, pd.Timestamp) else str(k) for k in P.index],
                   [GRAY if f else "#191919" for f in faint])
    handles = [Line2D([], [], color=BLUE, lw=2, marker="o", label="direction (line: time order, ring: first)")]
    if marked:
        handles.append(Line2D([], [], color=ORANGE, lw=0, marker="o", label="highlighted"))
    if faint.any():
        handles.append(Line2D([], [], color=GRAY, lw=0, marker="o", markerfacecolor="white", markeredgewidth=1.5,
                              label="dimmed"))
    ax.legend(handles=handles, loc="upper left", frameon=False)
    ax.set_title(f"direction on the unit sphere (top 3 principal axes, captured length ≥ {P['captured'].min():.2f})",
                 loc="left", fontsize="medium")
    return ax
