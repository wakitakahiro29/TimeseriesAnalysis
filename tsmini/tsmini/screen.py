"""新しいファクターの判定：ファクターモデルに足りない共通の動きを期間ごとに見つけ、モデルに足すべきかを判定する。
期間ごとに、残差に共通の動きがあるかをモザイク検定で調べ、残差の第 1 主成分を固有ファクターとして取り出す
（検定の結果によらず毎期）。固有ファクター（既定は前の期間のもの）が、この期間の説明力を既存の説明変数並みに
上げるかで重要かを判定し、red / amber / green の 3 段階に分ける。"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .core import TS
from .estimators import Estimator
from .matrix import Exposure
from .mosaic import MaxEig, MosaicTest, _normalized
from .regression import CrossSectionalRegression
from .series import Increment


# ============================================================
# 固有ファクター
# ============================================================

@dataclass(frozen=True)
class EigenFactor:
    """残差の第 1 主成分。ε_{at} ≈ exposure_a × returns_t"""
    loading: pd.Series                                         # v_a：z = ε / (σ̂_a ŝ_t) の第 1 主成分（Σ v² = 1）
    exposure: pd.Series                                        # x_a = σ̂_a v_a（return の単位の exposure）
    returns: pd.Series                                         # f_t = Σ_a v_a ε_{at} / σ̂_a（w = v / σ̂ の portfolio の残差 return）
    share: float                                               # 第 1 主成分が説明する割合 λ_max / Σλ（MaxEig と同じ）

    @property
    def n_effective(self) -> float:
        """方向にかかわる実質の系列の数 1 / Σ v_a⁴"""
        return float(1 / (self.loading**4).sum())


def eigen_factor(resid: Increment) -> EigenFactor:
    """残差 ε（t × a）から固有ファクターを作る。ε / (σ̂_a ŝ_t) の第 1 主成分 v（使わなかったマスは 0）。
    符号は、絶対値の最大の要素が正になるようにそろえる。σ̂_a や v を計算できない系列の loading と exposure は 0。
    方向を探す残差は、重みなしの回帰で作る（重み付きの回帰の残差には、exposure の方向に見かけの相関がある）"""
    E = resid.data
    R = E.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN の系列
        Z, sigma = np.nan_to_num(_normalized(R)), np.nanstd(R, axis=0)
    _, d, Vt = np.linalg.svd(Z, full_matrices=False)
    v = Vt[0] * np.sign(Vt[0][np.abs(Vt[0]).argmax()])
    sigma = np.where(np.isfinite(sigma), sigma, 0.0)
    scaled = np.nan_to_num(R / np.where(sigma > 0, sigma, np.nan))
    return EigenFactor(loading=pd.Series(v, index=E.columns), exposure=pd.Series(sigma * v, index=E.columns),
                       returns=pd.Series(scaled @ v, index=E.index), share=float(d[0] ** 2 / (d**2).sum()))


def cosine_similarity(a: pd.Series, b: pd.Series) -> float:
    """2 つの方向の |cos|（系列の名前で合わせ、片方にしか無い系列は 0。固有ベクトルの符号は決まらないので絶対値）"""
    names = a.index.union(b.index)
    x, y = a.reindex(names, fill_value=0.0).to_numpy(float), b.reindex(names, fill_value=0.0).to_numpy(float)
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm == 0:
        raise ValueError("長さ 0 の方向とは、cos を計算できません")
    return float(abs(x @ y) / norm)


# ============================================================
# 説明力
# ============================================================

@dataclass(frozen=True)
class ExplanatoryGain:
    """新しいファクターを足したときの説明力の上昇と、既存の説明変数を 1 つ抜いたときの減少（どちらも R² の差）"""
    gain: float                                                # R²（既存 ＋ 新） − R²（既存）
    drops: pd.Series                                           # 説明変数 k ごとの R²（既存） − R²（既存 − k）

    @property
    def median_drop(self) -> float:
        return float(self.drops.median())

    @property
    def material(self) -> bool:
        """上昇が、既存の説明変数を抜いたときの減少の中央値を超えるか"""
        return bool(self.gain > self.median_drop)


def _sse(regression: CrossSectionalRegression, R, Z, W, ok, factors: list) -> np.ndarray:
    """時点ごとの Σ_a w_a ε_a²（ok のマスだけ。回帰できない時点は NaN）"""
    out = np.full(len(R), np.nan)
    for t in range(len(R)):
        m = ok[t]
        w = None if W is None else W[t, m]
        A, _ = regression.solve(Z[t, m], w, factors)
        if A is not None:
            e = R[t, m] - Z[t, m] @ (A @ R[t, m])
            out[t] = (e**2 if w is None else w * e**2).sum()
    return out


def explanatory_gain(y: Increment, exposure: Exposure, new: pd.Series, weights: TS | None = None,
                     regression: CrossSectionalRegression = CrossSectionalRegression(),
                     compare_with=None) -> ExplanatoryGain:
    """新しいファクター（時点によらない exposure new、系列の名前が index。無い系列は 0）を足したときの R² の上昇と、
    既存の説明変数 k を 1 つずつ抜いたときの R² の減少。R² = 1 − Σ w ε² / Σ w y²（全時点・全系列をまとめて。
    w は weights、無ければ 1）。どの回帰も、既存の説明変数での回帰に使った時点と系列でそろえて比べる。
    定数項は抜く対象にしない。regression.first に入っている説明変数を抜くときは、first からも外す。
    compare_with：抜いて比べる説明変数の名前（既定の None は全部）。業種 dummy のように一部の系列にしか効かない
    説明変数は、1 つあたりの R² の減少が小さいので、全部の中央値は小さくなりやすい。全系列に効くスタイルだけと
    比べれば、「典型的なスタイルと同じくらい説明するか」になる。
    weights（例：時価総額の平方根）は、exposure と同じく期間の初めに分かっていた値"""
    gains, drops = _gains(y, exposure, [new], weights, regression, compare_with)
    return ExplanatoryGain(gain=gains[0], drops=drops)


def _gains(y: Increment, exposure: Exposure, news: list, weights: TS | None, regression: CrossSectionalRegression,
           compare_with) -> tuple[list[float], pd.Series]:
    """explanatory_gain を、いくつかの新しいファクター（None は NaN）についてまとめて測る。抜いたときの減少は 1 回だけ"""
    compare = list(exposure.factors) if compare_with is None else list(compare_with)
    unknown = [k for k in compare if k not in exposure.factors]
    if unknown or not compare:
        raise ValueError(f"compare_with の {unknown or compare} が exposure にありません（exposure：{list(exposure.factors)}）")
    index, names, factors, R, Z, W = regression.inputs(y, exposure, weights)
    ok = np.isfinite(R) & np.isfinite(Z).all(axis=2)
    if W is not None:
        ok &= np.isfinite(W)
    R, Z = np.where(ok, R, 0.0), np.where(ok[:, :, None], Z, 0.0)
    W = None if W is None else np.where(ok, W, 0.0)
    base = _sse(regression, R, Z, W, ok, factors)
    done = np.isfinite(base)
    if not done.any():
        raise ValueError("回帰できる時点がありません（どの時点も、系列の数が exposure の張る次元以下です）")
    sst = ((R**2 if W is None else W * R**2)[done]).sum()

    def loss(sse: np.ndarray) -> float:
        if not np.isfinite(sse[done]).all():
            raise ValueError("説明変数を変えた回帰で、回帰できない時点があります")
        return float(sse[done].sum() / sst)

    gains = []
    for new in news:
        if new is None:
            gains.append(np.nan)
            continue
        x = np.broadcast_to(new.reindex(names, fill_value=0.0).to_numpy(float), R.shape)[:, :, None]
        gains.append(loss(base) - loss(_sse(regression, R, np.concatenate([Z, x], axis=2), W, ok, [*factors, None])))
    drops = {}
    for j, k in enumerate(factors):
        if k not in compare:                                   # 定数項も、ここで外れる
            continue
        reg = replace(regression, first=tuple(f for f in regression.first if f != k))
        drops[k] = loss(_sse(reg, R, np.delete(Z, j, axis=2), W, ok, [f for f in factors if f != k])) - loss(base)
    return gains, pd.Series(drops)


# ============================================================
# 期間ごとの判定
# ============================================================

@dataclass(frozen=True)
class ScreenResult:
    """FactorScreen の結果。table の行は期間（index は期間の最後の日）"""
    table: pd.DataFrame                                        # 期間ごとの p 値と有意か、固有ファクター、cos、説明力、判定と status
    factors: dict                                              # 期間の最後の日 → EigenFactor（符号は前の期間にそろえてある）
    drops: pd.DataFrame                                        # 期間 × 比べた説明変数：抜いたときの R² の減少
    tests: dict = field(default_factory=dict)                  # 期間の最後の日 → 検定の結果 TestResult（null 分布も）
    gain_from: str = "previous"                                # 説明力をどの期間の固有ファクターで測ったか

    @property
    def important(self) -> pd.DataFrame:
        """重要と判定した期間"""
        return self.table[self.table["important"]]

    @property
    def loadings(self) -> pd.DataFrame:
        """系列 × 期間：固有ファクターの loading（plot_sphere_path に渡せる）"""
        return pd.DataFrame({end: f.loading for end, f in self.factors.items()})


@dataclass(frozen=True, repr=False)
class FactorScreen(Estimator):
    """months か月ごと（暦の上で 1 年を割った期間。6 なら 1〜6 月と 7〜12 月）に、新しいファクターを調べる。
    1. 検定：test（既定は MaxEig のモザイク検定）で、残差に共通の動きがあるか（p ≤ alpha で significant）。
    2. 固有ファクター：重みなしの回帰の残差の第 1 主成分（eigen_factor）。符号は前の期間にそろえる。
    3. 説明力（explanatory_gain。weights を渡せば重み付き）：固有ファクターの exposure を足したときのその期間の
       R² の上昇を、既存の説明変数を 1 つ抜いたときの R² の減少の中央値（median_drop）と比べる。
       compare_with：中央値を取る説明変数の名前（既定の None は全部。例：スタイルだけ）。
       gain_previous は前の期間の固有ファクター、gain_current はその期間の固有ファクターを足したときの上昇。
    重要（important）の判定は、どちらの上昇で測るかで 2 つの方法がある。
    gain_from="previous"（既定）：gain_previous > median_drop。「前の期間に見つけたファクターをモデルに入れていたら、
       この期間に既存の説明変数並みに効いたか」で、続いていることと大きいことを一緒に見る。方向を選ぶ偏りが無いので、
       検定には頼らない。方向の推定のずれの分（およそ cos² 倍）だけ上昇が小さく出る。
    gain_from="current"：significant かつ 前の期間との |cos| ≥ threshold かつ gain_current > median_drop。
       その期間の残差から選んだ方向はノイズでも R² を上げるので検定が偏りの対策になり、1 期だけの動きも上昇が
       大きいので続いているかを cos で見る（threshold が必須）。
    threshold を渡すと、previous でも |cos| ≥ threshold を足す。最初の期間は前の期間が無いので、重要にならない。
    status（モデルの監視向けの 3 段階）：
       red：重要。続いていて大きい、足りないファクターがある
       amber：red ではないが、significant かつ gain_current > median_drop。既存の説明変数並みの大きさの共通の動きが
          この期間に出てきた（新しいファクターか、1 期だけの動き）。次の期間を見る
       green：それ以外（共通の動きが無いか、あっても小さい）
    回帰（test.regression）は、検定、固有ファクター、説明力で同じものを使う"""
    months: int = 6
    test: MosaicTest = field(default_factory=lambda: MosaicTest(statistic=MaxEig()))
    alpha: float = 0.05
    compare_with: tuple | None = None
    gain_from: str = "previous"
    threshold: float | None = None

    def __post_init__(self):
        if self.compare_with is not None:
            if isinstance(self.compare_with, str):
                raise TypeError(f"compare_with は説明変数の名前の tuple です（{self.compare_with!r} なら ({self.compare_with!r},)）")
            object.__setattr__(self, "compare_with", tuple(self.compare_with))
        if self.months < 1 or 12 % self.months:
            raise ValueError(f"months は 12 を割り切る月の数です（{self.months}）")
        if self.gain_from not in ("previous", "current"):
            raise ValueError(f"gain_from は 'previous' か 'current' です（{self.gain_from!r}）")
        if self.gain_from == "current" and self.threshold is None:
            raise ValueError("gain_from='current' では、続いているかを見る threshold（|cos| の下限）が要ります")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError(f"threshold は 0 以上 1 以下の |cos| です（{self.threshold}）")

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> ScreenResult:
        idx = y.data.index
        labels = idx.year * 12 + (idx.month - 1) // self.months * self.months
        rows, factors, drops, tests, prev = {}, {}, {}, {}, None
        for label in pd.unique(labels):
            part = y._new(y.data[labels == label])
            end = part.data.index[-1]
            res = self.test.fit(part, exposure, weights)
            ef = eigen_factor(self.test.regression.fit(part, exposure).resid)
            cos = np.nan
            if prev is not None:
                cos = cosine_similarity(prev.loading, ef.loading)
                common = prev.loading.index.intersection(ef.loading.index)
                if prev.loading[common] @ ef.loading[common] < 0:                # 符号を前の期間にそろえる
                    ef = EigenFactor(-ef.loading, -ef.exposure, -ef.returns, ef.share)
            (g_prev, g_cur), d = _gains(part, exposure, [None if prev is None else prev.exposure, ef.exposure], weights,
                                        self.test.regression, self.compare_with)
            median = float(d.median())
            significant = bool(res.pvalue <= self.alpha)
            lasting = prev is not None and (self.threshold is None or cos >= self.threshold)
            if self.gain_from == "previous":
                important = bool(lasting and g_prev > median)
            else:
                important = bool(lasting and significant and g_cur > median)
            status = "red" if important else "amber" if significant and g_cur > median else "green"
            rows[end] = {"start": part.data.index[0], "days": len(part.data), "pvalue": res.pvalue,
                         "significant": significant, "share": ef.share, "n_effective": ef.n_effective, "cos": cos,
                         "gain_previous": g_prev, "gain_current": g_cur, "median_drop": median,
                         "important": important, "status": status}
            factors[end], tests[end], drops[end], prev = ef, res, d, ef
        return ScreenResult(table=pd.DataFrame(rows).T.infer_objects().rename_axis("end"), factors=factors,
                            drops=pd.DataFrame(drops).T.rename_axis("end"), tests=tests, gain_from=self.gain_from)


# ============================================================
# 方向の動きを球面に
# ============================================================

def sphere_path(vectors: dict | pd.DataFrame) -> pd.DataFrame:
    """方向（長さで割った loading）の並び → 球面の上の点（x, y, z）と、captured。
    vectors は {ラベル: 系列の名前を index にした Series}（並びは時間の順）か、系列 × ラベル の DataFrame。
    片方にしか無い系列は 0。符号は、前の方向との cos が 0 以上になるように順にそろえる。
    全部の方向を並べた行列（ラベル × 系列）の、平均を引かない主成分の上位 3 本に射影し、長さ 1 に直して球面に載せる。
    captured：もとの方向（長さ 1）のうち、3 本の主成分で表せる長さ（1 に近いほど、球面の上の角度が実際の角度に近い）"""
    V = pd.DataFrame(vectors).fillna(0.0) if isinstance(vectors, dict) else vectors.fillna(0.0)
    M = (V / np.linalg.norm(V.to_numpy(float), axis=0)).to_numpy(float).T.copy()   # ラベル × 系列
    for i in range(1, len(M)):
        if M[i] @ M[i - 1] < 0:
            M[i] = -M[i]
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    P = M @ Vt[:3].T
    if P.shape[1] < 3:
        P = np.column_stack([P, np.zeros((len(P), 3 - P.shape[1]))])
    P = P * np.where(P[:, :1].sum() < 0, -1, 1)                                  # 最初の軸が正の側に来るように
    length = np.linalg.norm(P, axis=1)
    out = pd.DataFrame(P / length[:, None], index=V.columns, columns=["x", "y", "z"])
    out["captured"] = length
    return out
