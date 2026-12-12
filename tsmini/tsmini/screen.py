"""新しいファクターの判定：ファクターモデルに足りない共通の動きを期間ごとに見つけ、モデルに足すべきかを判定する
（モデルの監視向け）。

分担
  regression  ファクターモデルを推定する（クロスセクション回帰）
  mosaic      残差に共通の動きが残っているかを検定する（その期間の中で、有無だけ）
  screen      その動きが何で、どのくらい大きく、続いているかを評価し、期間ごとに red / amber / green を付ける

部品（単体でも使える）
  eigen_factor       残差 → 固有ファクター（第 1 主成分の loading、exposure、return）       何か
  explanatory_gain   新しい exposure を足したときの R² の上昇と、既存の説明変数を抜いたときの減少   どのくらい大きいか
  cosine_similarity  2 つの方向の |cos|                                                     続いているか
まとめ
  FactorScreen       期間ごとに上の部品を回して判定する。結果は ScreenResult"""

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
    """固有ファクター：残差の第 1 主成分を、ファクターモデルの 1 本のファクターの形にしたもの。ε_{at} ≈ exposure_a × returns_t。
    loading と exposure の index は系列の名前、returns の index は日付。符号は決まらない（FactorScreen は前の期間にそろえる）"""
    loading: pd.Series                                         # v_a：z = ε / (σ̂_a ŝ_t) の第 1 主成分（Σ v² = 1）。方向の比較に使う
    exposure: pd.Series                                        # x_a = σ̂_a v_a（return の単位の exposure）。説明力の回帰に足す
    returns: pd.Series                                         # f_t = Σ_a v_a ε_{at} / σ̂_a（w = v / σ̂ の portfolio の残差 return）
    share: float                                               # 第 1 主成分が説明する割合 λ_max / Σλ（MaxEig と同じ値）

    @property
    def n_effective(self) -> float:
        """方向にかかわる実質の系列の数 1 / Σ v_a⁴（全系列に均等なら系列の数、1 系列だけなら 1）。
        小さいほど一部の系列に偏った動き（例：あるテーマの銘柄だけ）"""
        return float(1 / (self.loading**4).sum())


def eigen_factor(resid: Increment) -> EigenFactor:
    """残差から固有ファクターを作る。
    resid：回帰の残差（日付 × 系列の Increment。例：CrossSectionalRegression().fit(y, exposure).resid）。
    計算：系列ごとの標準偏差 σ̂_a と日ごとの大きさ ŝ_t で割った z = ε / (σ̂_a ŝ_t)（NaN のマスは 0）の、平均を引かない
    第 1 主成分 v を取る。exposure は σ̂_a v_a、returns は Σ_a v_a ε_{at} / σ̂_a、share は λ_max / Σλ。
    符号は、絶対値の最大の要素が正になるようにそろえる。σ̂_a を計算できない系列の loading と exposure は 0。
    注意：残差は重みなしの回帰で作る（重み付きの回帰の残差には、exposure の方向に見かけの相関が出る）"""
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
    """2 つの方向（系列の名前が index の Series）の |cos|。0 以上 1 以下。
    系列の名前で合わせ、片方にしか無い系列は 0 とする。固有ベクトルの符号は決まらないので絶対値を取る。
    目安：ノイズだけの方向どうしは、およそ 1/√（実質の系列の数）。どちらかの長さが 0 なら ValueError"""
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
    """explanatory_gain の結果。新しいファクターを足したときの説明力の上昇と、既存の説明変数を 1 つ抜いたときの減少。
    どちらも R² の差（0.01 = 1 パーセントポイント）"""
    gain: float                                                # R²（既存 ＋ 新） − R²（既存）
    drops: pd.Series                                           # index は説明変数の名前：R²（既存） − R²（既存 − k）

    @property
    def median_drop(self) -> float:
        """drops の中央値（典型的な既存の説明変数 1 つ分の説明力）"""
        return float(self.drops.median())

    @property
    def material(self) -> bool:
        """上昇が、既存の説明変数を抜いたときの減少の中央値を超えるか"""
        return bool(self.gain > self.median_drop)


def _sse(regression: CrossSectionalRegression, R, Z, W, ok, factors: list) -> np.ndarray:
    """時点ごとの残差平方和 Σ_a w_a ε_a²（ok のマスだけ。regression.solve で解けない時点は NaN）。
    R は日付 × 系列、Z は日付 × 系列 × 説明変数、W は日付 × 系列（None なら重み 1）、ok は使うマス"""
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
    """新しいファクターの説明力を、既存の説明変数と同じ物差しで測る。
    y：return（日付 × 系列の Increment）。exposure：既存の説明変数。
    new：新しいファクターの exposure（系列の名前が index。期間の中で一定。無い系列は 0。例：EigenFactor.exposure）。
    weights：重み付き回帰の重み（日付 × 系列の TS。例：時価総額の平方根。exposure と同じく期間の初めに分かっていた値）。
    regression：使う回帰（定数項の有無や first の 2 段階もそのまま使う）。
    compare_with：抜いて比べる説明変数の名前（既定の None は全部）。業種 dummy のように一部の系列にしか効かない
    説明変数は 1 つあたりの減少が小さいので、全部の中央値は小さくなりやすい。全系列に効くスタイルだけを挙げると、
    「典型的なスタイルと同じくらい説明するか」の物差しになる。
    返り値：ExplanatoryGain。gain は既存 ＋ new の R² − 既存の R²、drops[k] は既存の R² − k を抜いた R²。
    R² = 1 − Σ w ε² / Σ w y²（全時点・全系列をまとめて。w は weights、無ければ 1）。どの回帰も、既存の説明変数での
    回帰に使った時点と系列でそろえる。定数項は抜く対象にしない。first に入っている説明変数を抜くときは first からも外す。
    注意：new を同じ期間の残差から作ると、ノイズでも gain が出る（方向を選ぶ偏り。残差の分散のおよそ (1 + √(N/T))² / N）。
    時間：回帰を (compare_with の数 + 2) 回する"""
    gains, drops = _gains(y, exposure, [new], weights, regression, compare_with)
    return ExplanatoryGain(gain=gains[0], drops=drops)


def _gains(y: Increment, exposure: Exposure, news: list, weights: TS | None, regression: CrossSectionalRegression,
           compare_with) -> tuple[list[float], pd.Series]:
    """explanatory_gain を、いくつかの新しいファクター（news の要素。None の上昇は NaN）についてまとめて測る。
    抜いたときの減少（drops）は 1 回だけ計算する。返り値は（news と同じ順の上昇のリスト, drops）"""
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
    """FactorScreen の結果。どの表も、行の index は期間の最後の日（"end"）で、時間の順。
    table の列：
      start, days              期間の最初の日と日数
      pvalue, significant      検定の p 値と、p ≤ alpha か（共通の動きがあるか）。検定しない（test=None）ときは NaN
      strength                 検定の統計量 ÷ null 分布の (1 − alpha) 分位点（強さ。1 を超えるとおおむね有意）。
                               p は並べ替えの回数で下限（1 / (n_perm + 1)）に張り付くが、こちらは強さの順が付く。
                               分位点が 0 以下か、検定しないときは NaN
      share, n_effective       固有ファクターの λ_max / Σλ と、実質の系列の数（EigenFactor）
      cos                      前の期間の固有ファクターとの |cos|（最初の期間は NaN）
      gain_previous            前の期間の固有ファクターの exposure を足したときの R² の上昇（最初の期間は NaN）
      gain_current             その期間の固有ファクターの exposure を足したときの R² の上昇
      median_drop              compare_with の説明変数を 1 つ抜いたときの R² の減少の中央値
      important                重要か（判定は FactorScreen の gain_from による）
      status                   "red" / "amber" / "green"（FactorScreen を参照）
    R² の差は 0.01 = 1 パーセントポイント"""
    table: pd.DataFrame                                        # 期間 × 上の列
    factors: dict                                              # 期間の最後の日 → EigenFactor（符号は前の期間にそろえてある）
    drops: pd.DataFrame                                        # 期間 × compare_with の説明変数：抜いたときの R² の減少
    tests: dict = field(default_factory=dict)                  # 期間の最後の日 → 検定の結果 TestResult（null 分布も。検定しないときは空）
    gain_from: str = "previous"                                # important をどちらの上昇で判定したか（FactorScreen と同じ）

    @property
    def important(self) -> pd.DataFrame:
        """table のうち、重要（status が red）の期間の行"""
        return self.table[self.table["important"]]

    @property
    def loadings(self) -> pd.DataFrame:
        """系列 × 期間：期間ごとの固有ファクターの loading（片方にしか無い系列は NaN）"""
        return pd.DataFrame({end: f.loading for end, f in self.factors.items()})


@dataclass(frozen=True, repr=False)
class FactorScreen(Estimator):
    """ファクターモデルに足りない共通の動きを期間ごとに見つけ、モデルに足すべきかを red / amber / green で判定する。

    使い方
      test = MosaicTest(statistic=MaxEig(), regression=CrossSectionalRegression(intercept=False))
      res = FactorScreen(test=test, compare_with=["value", "size", "momentum"]).fit(ret, exposure, weights)
      res.table["status"]   # 期間ごとの red / amber / green
      monitor = FactorScreen(test=None, regression=test.regression, compare_with=[...])   # 検定しない（監視向け）

    引数
      months        期間の長さ（12 を割り切る月の数）。暦で区切る（6 なら 1〜6 月と 7〜12 月）
      test          残差に共通の動きがあるかの検定（既定は MaxEig のモザイク検定）。None なら検定しない
                    （significant の条件を外す。並べ替えが無いので速い。下の「検定を外すとき」）
      regression    固有ファクターと説明力に使う回帰。既定の None は test.regression（test も None なら
                    CrossSectionalRegression()）。test と一緒に渡すなら test.regression と同じもの
      alpha         有意水準（p ≤ alpha で significant）
      compare_with  説明力の物差しにする既存の説明変数の名前（既定の None は全部。全系列に効くスタイルだけを推奨）
      gain_from     重要の判定に使う上昇。"previous"（既定）か "current"
      threshold     前の期間との |cos| の下限。"current" では必須、"previous" でも渡せば条件に足す

    期間ごとの手順（fit）
      1. 検定：test で p 値と strength を出し、significant = p ≤ alpha（test=None なら飛ばす）
      2. 固有ファクター：重みなしの回帰の残差から eigen_factor を作り、符号を前の期間にそろえ、前の期間との cos を取る
      3. 説明力：前の期間とその期間の固有ファクターの exposure を、それぞれ既存の説明変数に足したときの R² の上昇
         （gain_previous、gain_current）と、compare_with を 1 つずつ抜いたときの減少の中央値（median_drop）を測る
         （explanatory_gain と同じ。weights を渡せば重み付き）
      4. 重要（important）
         "previous"：gain_previous > median_drop。「前の期間に見つけたファクターをモデルに入れていたら、この期間に
            既存の説明変数並みに効いたか」で、続いていることと大きいことを一緒に見る。方向は前の期間に決まって
            いるので方向を選ぶ偏りが無く、検定には頼らない。方向の推定のずれの分（およそ cos² 倍）だけ小さく出る
         "current"：significant かつ |cos| ≥ threshold かつ gain_current > median_drop。その期間の残差から選んだ
            方向はノイズでも R² を上げるので、検定が偏りの対策になる。1 期だけの動きも上昇が大きいので、続いて
            いるかを cos で見る
         どちらも、最初の期間は前の期間が無いので重要にならない
      5. status（モデルの監視向けの 3 段階）
         red    important。続いていて大きい、足りないファクターがある（モデルを直す）
         amber  red ではないが、significant かつ gain_current > median_drop。既存の説明変数並みの大きさの共通の
                動きがこの期間に出てきた（新しいファクターか、1 期だけの動き）。次の期間を見る
         green  それ以外（共通の動きが無いか、あっても小さい）
      新しいファクターは、出てきた期間に amber、続けば次の期間に red になる。1 期だけの動きは amber のあと green

    検定を外すとき（test=None。例：モデルの監視）
      red（"previous"）はもともと検定を使わない。amber と "current" の important は significant の条件を外して判定する。
      gain_current はノイズでも出る（残差の分散のおよそ (1 + √(N/T))² / N）ので、外してよいのは、検証で
      (a) p がどの期間でも小さく、検定が何も選り分けていない、か (b) ノイズの期間の gain_current が median_drop より
      十分小さい、と確かめたとき。系列が多く期間が短いほど、ノイズで上がる分が大きい

    返り値：ScreenResult（列の意味はそちら）。
    時間：期間ごとに、検定 1 回（test=None なら無し）と、回帰を (compare_with の数 + 3) 回"""
    months: int = 6
    test: MosaicTest | None = field(default_factory=lambda: MosaicTest(statistic=MaxEig()))
    regression: CrossSectionalRegression | None = None
    alpha: float = 0.05
    compare_with: tuple | None = None
    gain_from: str = "previous"
    threshold: float | None = None

    def __post_init__(self):
        if self.compare_with is not None:
            if isinstance(self.compare_with, str):
                raise TypeError(f"compare_with は説明変数の名前の tuple です（{self.compare_with!r} なら ({self.compare_with!r},)）")
            object.__setattr__(self, "compare_with", tuple(self.compare_with))
        if self.test is not None and self.regression is not None and self.regression != self.test.regression:
            raise ValueError("test と一緒に渡す regression は、test.regression と同じものにしてください"
                             "（検定と説明力で、同じ回帰を使うため）")
        if self.months < 1 or 12 % self.months:
            raise ValueError(f"months は 12 を割り切る月の数です（{self.months}）")
        if self.gain_from not in ("previous", "current"):
            raise ValueError(f"gain_from は 'previous' か 'current' です（{self.gain_from!r}）")
        if self.gain_from == "current" and self.threshold is None:
            raise ValueError("gain_from='current' では、続いているかを見る threshold（|cos| の下限）が要ります")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError(f"threshold は 0 以上 1 以下の |cos| です（{self.threshold}）")

    @property
    def _regression(self) -> CrossSectionalRegression:
        if self.regression is not None:
            return self.regression
        return CrossSectionalRegression() if self.test is None else self.test.regression

    def fit(self, y: Increment, exposure: Exposure, weights: TS | None = None) -> ScreenResult:
        reg = self._regression
        idx = y.data.index
        labels = idx.year * 12 + (idx.month - 1) // self.months * self.months
        rows, factors, drops, tests, prev = {}, {}, {}, {}, None
        for label in pd.unique(labels):
            part = y._new(y.data[labels == label])
            end = part.data.index[-1]
            ef = eigen_factor(reg.fit(part, exposure).resid)
            cos = np.nan
            if prev is not None:
                cos = cosine_similarity(prev.loading, ef.loading)
                common = prev.loading.index.intersection(ef.loading.index)
                if prev.loading[common] @ ef.loading[common] < 0:                # 符号を前の期間にそろえる
                    ef = EigenFactor(-ef.loading, -ef.exposure, -ef.returns, ef.share)
            (g_prev, g_cur), d = _gains(part, exposure, [None if prev is None else prev.exposure, ef.exposure], weights,
                                        reg, self.compare_with)
            median = float(d.median())
            pvalue, significant, strength = np.nan, np.nan, np.nan
            if self.test is not None:
                tests[end] = res = self.test.fit(part, exposure, weights)
                pvalue, significant, strength = res.pvalue, bool(res.pvalue <= self.alpha), _strength(res, self.alpha)
            passed = self.test is None or significant                  # 検定しないときは、significant の条件を外す
            lasting = prev is not None and (self.threshold is None or cos >= self.threshold)
            if self.gain_from == "previous":
                important = bool(lasting and g_prev > median)
            else:
                important = bool(lasting and passed and g_cur > median)
            status = "red" if important else "amber" if passed and g_cur > median else "green"
            rows[end] = {"start": part.data.index[0], "days": len(part.data), "pvalue": pvalue,
                         "significant": significant, "strength": strength, "share": ef.share,
                         "n_effective": ef.n_effective, "cos": cos,
                         "gain_previous": g_prev, "gain_current": g_cur, "median_drop": median,
                         "important": important, "status": status}
            factors[end], drops[end], prev = ef, d, ef
        return ScreenResult(table=pd.DataFrame(rows).T.infer_objects().rename_axis("end"), factors=factors,
                            drops=pd.DataFrame(drops).T.rename_axis("end"), tests=tests, gain_from=self.gain_from)


def _strength(res, alpha: float) -> float:
    """検定の統計量 ÷ null 分布の (1 − alpha) 分位点（分位点が 0 以下なら NaN）"""
    q = float(np.quantile(res.null, 1 - alpha))
    return float(res.statistic / q) if q > 0 else np.nan
