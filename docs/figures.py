"""lecture_notes.tex の図を作る。docs で python figures.py"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsmini import (EWMA, Cov, CovEstimator, Position, SimpleReturn, Vol, VolEstimator, apply_eigen_adjust, month_ends,
                    plot_acf, qlike, simulate_garch, simulate_returns, standardize)
from tsmini.simulate import sv_path

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#888888"
plt.rcParams.update({"figure.figsize": (5.6, 3.0), "figure.constrained_layout.use": True, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(name: str) -> None:
    plt.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close("all")


def autocorrelation() -> None:
    """A：系列相関なし。B：値動きが数日に分かれて出る"""
    d = simulate_garch(T=2500, N=2, corr=0.3, names=["A", "B"], seed=3).data
    d["B"] = d["B"].ewm(alpha=0.7, adjust=False).mean()
    plot_acf(SimpleReturn(d))
    save("acf")


def halflife() -> None:
    """half-life と、予測の悪さ（真の σ を使った場合との qlike の差）"""
    T, N = 6000, 20
    m = sv_path(T, halflife=120, vol_of_vol=0.4, seed=1)
    ret = simulate_returns(T=T, N=N, vol=0.2, corr=0, vol_path=m, seed=2)
    idx = ret.data.index
    truth = Vol(pd.DataFrame(np.tile(m[1:, None] * 0.2 / np.sqrt(252), N), index=idx[:-1], columns=ret.names))
    H = np.array([3, 5, 8, 12, 18, 25, 35, 50, 75, 110, 160, 250])
    start = idx[300]
    best = qlike(truth.between(start), ret).mean()
    loss = [qlike(VolEstimator(vol=EWMA(h)).fit(ret).between(start), ret).mean() - best for h in H]
    fig, ax = plt.subplots()
    ax.plot(H, np.log(2) / (2 * H), color=GRAY, lw=1.5, label="noise only (theory)")
    ax.plot(H, loss, "o-", color=BLUE, ms=4, label="EWMA forecast")
    ax.set(xscale="log", xlabel="half-life H (days)", ylabel="excess QLIKE loss", ylim=(0, 0.25))
    ax.set_xticks([3, 10, 30, 100, 250], ["3", "10", "30", "100", "250"])
    ax.minorticks_off()
    ax.legend()
    print("halflife:", dict(zip(H.tolist(), np.round(loss, 3).tolist())))
    save("halflife")


def optimized_risk() -> None:
    """最小分散 portfolio の「実際 ÷ 予測」ボラティリティ。理論は 1 / (1 − N/T)"""
    rng, T = np.random.default_rng(0), 250
    N = np.array([5, 25, 50, 75, 100, 125, 150])
    ratio = []
    for n in N:
        r = []
        for _ in range(100):
            x = rng.standard_normal((T, n))                    # 真の共分散は単位行列
            y = np.linalg.solve(x.T @ x / T, np.ones(n))
            w = y / y.sum()
            r.append((w @ w) * y.sum())                        # 実際の分散 w·w ÷ 予測の分散 1 / Σ y
        ratio.append(np.sqrt(np.mean(r)))
    fig, ax = plt.subplots()
    q = np.linspace(0, 0.62, 100)
    ax.plot(q, 1 / (1 - q), color=GRAY, lw=1.5, label="theory 1 / (1 − N/T)")
    ax.plot(N / T, ratio, "o", color=BLUE, ms=5, label="simulation (T = 250)")
    ax.set(xlabel="N / T (assets / observations)", ylabel="actual / forecast volatility", ylim=(0.9, None))
    ax.legend()
    print("optimized:", dict(zip((N / T).tolist(), np.round(ratio, 2).tolist())), np.round(1 / (1 - N / T), 2))
    save("optimized_risk")


def eigen_adjustment() -> None:
    """固有方向ごとの「実際 ÷ 予測」ボラティリティ。固有値調整の前と後"""
    n = 10
    ret = simulate_returns(T=2000, N=n, vol=0.2, corr=0.3, seed=3)
    est = CovEstimator(vol=EWMA(84), corr=EWMA(126))
    cov = est.fit(ret)
    days = month_ends(cov.data.index)
    before = Cov(cov.data.loc[days], cov.freq, cov.period)
    after = apply_eigen_adjust(cov, ret, est, dates=days, n_sim=100)
    v = np.linalg.eigh(before.data.to_numpy().reshape(-1, n, n))[1]
    pos = [Position(pd.DataFrame(v[:, :, k], index=days, columns=ret.names)) for k in range(n)]
    fig, ax = plt.subplots()
    ax.axhline(1, color=GRAY, lw=1)
    for c, style, color, label in [(before, "o-", BLUE, "before"), (after, "s-", ORANGE, "after")]:
        b = [standardize(c, ret, p).data["portfolio"].std() for p in pos]
        ax.plot(range(1, n + 1), b, style, color=color, ms=4, label=label)
        print("eigen", label, np.round(b, 2))
    ax.set(xlabel="eigenvector (1 = smallest forecast risk)", ylabel="actual / forecast volatility", xticks=range(1, n + 1))
    ax.legend()
    save("eigen")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in [autocorrelation, halflife, optimized_risk, eigen_adjustment]:
        f()
