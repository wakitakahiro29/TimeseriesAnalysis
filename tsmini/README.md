# tsmini

金融時系列のボラティリティと共分散を、「型」と「時点の規則」で安全に扱うための小さな library です。tslite から portfolio 最適化・signal などを外し、ボラティリティ・共分散の推定と、その補正（VRA・固有値調整）と評価（qlike・bias）、それに回帰（時系列・クロスセクション、10 章）を残しています。

依存は numpy、pandas、scipy、scikit-learn です（図を描くときだけ matplotlib を使います）。

**インストール**（リポジトリの一番上のフォルダで）：

```
pip install -e "./tsmini[plot]"      # 図が要らなければ pip install -e ./tsmini
```

**デモ**（この順に読むのがおすすめです）：

1. [01_explore](../demo/01_explore.ipynb)：データの癖を見つけて、推定の設定を決める
2. [02_risk](../demo/02_risk.ipynb)：予測を比べて選び、今日のリスクを出す
3. [03_factors](../demo/03_factors.ipynb)：リターンとリスクをファクターに分解する
4. [04_tests](../demo/04_tests.ipynb)：個別リターンどうしの無相関性を確かめる（素朴な t 検定が間違う理由と、モザイク検定とその検出力）
5. [05_screen](../demo/05_screen.ipynb)：足りないファクターを半期ごとに探し、重要か、何なのか、モデルに足すと直るかを分析する

**レクチャーノート**：計算の考え方と式は [lecture_notes.pdf](../docs/lecture_notes.pdf) にまとめています。

**データベースなどの表から入れるとき**：DataFrame の形、日付の意味の合わせ方、結果の出し方は 14 章にまとめています。

**docstring の一覧**：公開しているクラスと関数の docstring は [docstring.md](docstring.md) にまとめています。docstring を変えたら、リポジトリの一番上で `.venv/bin/python tsmini/scripts/docstrings.py` を実行して作り直します（古いままだとテストが落ちます）。

## 1. すぐ使う

```python
import numpy as np
from tsmini import *

ret = simulate_returns(T=1500, N=4, vol=0.2, corr=0.3, seed=1)   # SimpleReturn（日次）

est = CovEstimator(vol=EWMA(84), corr=EWMA(252)).eigen_adjust(n_sim=50).vra(halflife=42)
est              # CovEstimator(vol=EWMA(...), corr=EWMA(...)) → eigen_adjust(n_sim=50) → vra(halflife=42)

cov = est.fit(ret)                       # Cov（行 t = F_{ij,t+1|t}、1期あたり）
np.sqrt(cov.variances() * 252)           # 年率ボラティリティ

w = {n: 0.25 for n in ret.names}
qlike(cov, ret)                          # 系列ごとの qlike（小さいほど良い。正しい予測で約 2.27）
qlike(cov, ret, w)                       # portfolio の qlike
bias(cov, ret, w)                        # rolling の bias（1 なら水準が合っている）

v = VolEstimator(vol=EWMA(84)).vra().fit(ret)   # Vol（行 t = σ_{a,t+1|t}）
v.annualized()
```

## 2. 設計の原則

1. **単位**：data は常に「1期あたり」で持ちます。年率化は、型が宣言する `time_power` p に従って `annualized()`（data × P^p）の 1 か所だけで行います。
2. **時点**：index の t は「その行の値が分かった日」です。どの期間の値かは、別に `period = (a, b)` で持ちます（期間は (t + a, t + b]、a と b は自分の index の上の期の数）。予測か実現かも period で決まります。型は量の種類（return、ボラティリティ、共分散など）だけを表し、予測か実現かは表しません。予測と実現を並べるずらしは `timeline` の `realize` だけが行います。**自分で `shift` しないでください。**（8 章）
3. **継承は量の種類の 1 本の線だけ**：多重継承も interface class も使いません（`test_single_inheritance_only` で確かめています）。
4. **計算は外の関数**：型は「どんな値か」だけを持ちます。計算は外の純粋な関数に置き、使える型は関数の先頭で check します。method にするのは、その型の形に固有のもの（`Cov.variances()`、`Cov.portfolio_var()`）だけです。
5. **設定と結果を分ける**：`Estimator` は設定だけを持ち、`fit` が結果を返します。補正の手順（`steps`）を持つのは `RiskEstimator` です。補正はすべて `fn(forecast, x, **kw) -> 同じ型` の関数です。
6. **immutable**：`TS` も `Estimator` も、作ったあと中身が変わりません。

## 3. 型

```
TS (abstract)                       data は1期あたり、年率化は time_power
                         p          period（default）
├── Position             p = 0      (0, 1)    保有 w_{a,t}（時点 t で決めて (t, t+1] に持つ）
├── Increment            p = 1      (-1, 0)   期間の変化（default は実現）
│   ├── Change                      変化幅（金利、spread など）
│   └── SimpleReturn                return
├── Vol                  p = 1/2    (0, 1)    σ_a（default は 1 期先の予測）。variances(), scaled()
├── MatrixTS (abstract)             (0, 1)    各時点に行列（columns は (i, j) の組）
│   ├── Cov              p = 1      F_ij（default は 1 期先の予測）。variances(), scaled(), portfolio_var(), corr()
│   ├── Corr             p = 0
│   ├── Exposure         p = 0      X_{ak,t}（系列 a × ファクター k）。from_frames(), factors
│   └── FactorCov        p = 1/2    ファクターモデルの共分散。variances(), scaled(), portfolio_var(), to_cov()
└── Dimensionless        p = 0      (0, 0)    z、qlike など（評価の結果は実現と同じ period）
```

- **予測か実現かは period**：表の period は、型の default（よく使う方）です。予測か実現かは型ではなく period が決めるので、ほかの period を渡せば同じ型に入れられます。例：実現のボラティリティは `Vol(df, period=(-1, 0))`、return の予測は `SimpleReturn(df, period=(0, 1))`。予測と実現を区別するのは、`qlike` などの評価（`forecast` は a ≥ 0、`x` は b ≤ 0）と、`realize` の並べ方だけです。estimator の結果（`VolEstimator().fit(ret)` など）は予測なので、period (0, horizon) で返します。
- `Increment` の data は、0 のまわりで揺れる量にしてください（推定は平均を 0 とみなします）。平均が無視できないときは `EWMA(..., demean=True, unbiased=True)` を使います（5 章）。
- index は重複の無い日付（`DatetimeIndex`）です。文字列の日付や同じ日付の重複はエラーにします（並べ方が黙って狂うため）。
- 入力の data に欠損は無い前提です（前処理で埋めておきます。library は check しません）。例外はクロスセクション回帰で、系列の増減を NaN で表せます（10 章）。library が返す TS にも NaN の行はありません（推定できない最初の行は、返す前に落とします）。
- 行は、日付の古い順に並べ替えて持ちます（新しい順の data を渡しても同じ結果になります）。
- `apply(fn, cls=None)` は既定で `Dimensionless` を返します。型を保つときは `cls` を明示します。
- 外の表からどの型をどう作るか、結果をどう表に戻すかは 14 章です。

## 4. 関数

| module | 関数 | 返り値 | 中身 |
|---|---|---|---|
| timeline | `asof(src, target, strict)` | 位置の配列 | target の各時点で、src の最新の行の位置（無ければ −1） |
| timeline | `realize(forecast, realized, f_period=(0, 1), r_period=(-1, 0))` | `(DataFrame, DataFrame)` | 実現の各行（期間 (s, e]）に、分かった日が s 以前で最新の予測を並べる。予測の期間が (s, e] を含まなければ捨てる（8 章） |
| timeline | `month_ends(index)`、`periods_per_year(freq)` | | 各月の最後の時点、1年あたりの期数 P |
| evaluation | `standardize(forecast, x, w=None)` | `Dimensionless` | z_t = r_t / √(L σ²)（L は実現の期間の長さ、9 章）。`w` を渡すと portfolio（`Cov` と `FactorCov`） |
| evaluation | `bias(forecast, x, w=None, window=252)` | `Dimensionless` | rolling の √⟨z²⟩_c |
| evaluation | `qlike(forecast, x, w=None)` | `Series` | (1/T) Σ_t (z_t² − ln z_t²)。z_t = 0（return がちょうど 0）の時点は使わない（ln 0 が無限大になるため） |
| evaluation | `qlike_loss(forecast, x, w=None)` | `Dimensionless` | 時点ごとの loss L_t（rolling で見るなら `.apply(lambda d: d.rolling(252).mean())`） |
| adjust | `apply_vra(forecast, x, halflife=42)` | 入力と同じ型 | 分散を κ_t² = EWMA(B_t²) 倍する（`Vol` にも `Cov` にも使える） |
| adjust | `apply_eigen_adjust(cov, x, estimator, on="cov", dates=None, n_obs=None, n_sim=200, a=1.4, seed=0)` | 入力と同じ型 | 固有値ごとの bias を、`estimator` で推定し直す simulation で測って補正（7 章）。`dates` を渡すと、その時点だけを補正し、その時点だけを返す |
| series | `horizon_sum(x, h)` | 同じ型 | 直近 h 期の和。period (a, b) → (b − h, b)（9 章） |
| simulate | `simulate_returns(...)`、`simulate_changes(...)`、`regime_path(...)`、`sv_path(...)` | | test と example 用のダミーデータ |
| simulate | `simulate_arma(ar=[...], ma=[...])` | `Change` | ARMA。係数に行列を渡すと VAR / VARMA |
| simulate | `simulate_garch(gamma=0, dcc=None, truth=False)` | `SimpleReturn` | GARCH。`gamma` で GJR、`dcc=(a, b)` で DCC（省略すると CCC）。`truth=True` で真の `Cov` も返す |
| simulate | `simulate_bekk(A=0.25, B=0.95, truth=False)` | `SimpleReturn` | BEKK。`truth=True` で真の `Cov` も返す |

`forecast` には `Vol` か `Cov` か `FactorCov` を渡します。ほかの型は `TypeError` になります。

保有 `w` は、`{名前: 保有}` の dict か Series、予測の系列と同じ順の長さ N の配列、または `Position`（時点ごとの保有）で渡します。予測に無い系列を保有していればエラーです（黙って捨てると、リスクを小さく見積もるため）。

## 5. Estimator

```python
VolEstimator(vol=EWMA(84))                         # fit → Vol
CovEstimator(vol=EWMA(84), corr=EWMA(504))         # fit → Cov（F_ij = σ_i C_ij σ_j）
CorrEstimator(corr=EWMA(504))                      # fit → Corr（C_ij）
```

```
Estimator (abstract)                設定と fit だけ。fit が受け取る data は class ごとに決める
├── RiskEstimator (abstract)        steps（補正）と horizon
│   └── VolEstimator, CovEstimator, CorrEstimator, FactorCovEstimator（12 章）
├── TimeSeriesRegression            fit(y, factors)（10 章）
└── CrossSectionalRegression        fit(y, exposure)（10 章）
```

- `.vra(**kw)`：`VolEstimator` と `CovEstimator` にあります。`.eigen_adjust(**kw)`：`CovEstimator` と `CorrEstimator` にあります。
- 相関だけを固有値調整して `Cov` にするには、`Cov.from_var_corr(vol.variances(), corr)` で組み合わせます（`vol` は `Vol`、`corr` は `Corr`）。
- `horizon=h`（既定 1）：結果の period を (0, h) にします。数字（1 期あたりの σ²）は変えません（9 章）。
- method は補正を `steps` に足すだけで、計算は `fit(x)` で初めて行います。順番は書いた順です。
- chain の `eigen_adjust()` は、simulation の推定に「その estimator 自身」（補正の steps を除く）を使います。`CovEstimator` では必ず全期間で補正し、`dates` は渡せません。時点を絞ると返る `Cov` にその時点しか残らず、後ろの `vra` が過去の予測を使えなくなるからです。時点を絞りたいとき（例：最後の日だけ）は、`apply_eigen_adjust(cov, ret, estimator, dates=[...])` を外から呼びます。
- chain で書いても、`apply_vra(apply_eigen_adjust(cov, ret), ret)` のように外から掛けても、結果は同じです。
- `EWMA(halflife, nw_lags=0, demean=False, unbiased=False)`：指数加重。既定では平均を 0 とみなします。`demean=True` なら、同じ重みの平均 m_i を使って Γ_ij − m_i m_j にします（NW の lag の項からも引きます）。平均も同じデータから推定するので、分散は (1 − Σ_s w_s²) 倍に縮みます（w は和が 1 の重み。half-life 6 で約 6%、84 で約 0.4%）。`unbiased=True` はこれを 1 / (1 − Σw²) 倍して戻します（独立なデータで lag 0 は不偏。lag の項にも同じ倍率をかける近似です）。`unbiased` は `demean=True` のときだけ使えます。`nw_lags` > 0 で Newey–West（Bartlett weight）の補正が入ります。推定できない最初の行（warm-up）は返しません。`VolEstimator` は vol の half-life の分、`CovEstimator` は vol と corr の長いほうの half-life の分だけ短くなり、`vra()` はさらに最初の 1 行が落ちます。

## 6. 拡張

- **新しい推定法**：ボラティリティや共分散なら `RiskEstimator`（か一番近い estimator）を継承し、`_initial(x)` を書きます。行 t は時点 t までの data だけで作ります。x のほかに使う data は `_initial(self, x, vix)` のように引数を足し、`fit(ret, vix=vix)` と渡します。それ以外の推定は `Estimator` を継承し、`fit` を書きます。

```python
@dataclass(frozen=True, repr=False)
class RollingVolEstimator(RiskEstimator):
    window: int = 60
    def _initial(self, x):
        return Vol(x.data.rolling(self.window).std(), x.freq)
```

- **新しい補正**：関数 `fn(forecast, x, **kw) -> 同じ型` を書き、`_then` を呼ぶ method を estimator の子 class に足します。
- **新しい量**：量の親（`TS` か `Increment` など）を継承し、`time_power` を宣言します（期間が型の default と違えば `default_period` も）。

## 7. 固有値調整の中身

何をしたいか：推定した共分散 F_ij の固有方向は data に overfit するので、固有値が小さい方向ほどボラティリティを過小評価します。この bias を、「同じ推定法で推定し直したら、どれだけずれるか」を simulation で測って補正します。

各時点 t で、次の step を行います（i, j は系列、α は固有基底のラベル、s は simulation の path）。

1. 推定した F_ij を真の行列とみなし、n_sim 本の path を作ります。r_{s,u,i} = L_ij z_{s,u,j}（L_ik L_jk = F_ij、z は標準正規、u は path の中の時点）。
2. 各 path を、渡した `estimator` で推定し直し、最後の行の F̂^(s)_ij を得ます。補正の steps は当てません。
3. F̂^(s) の固有ベクトル w^(α)_{s,i} と固有値 λ̂^(α)_s について、本当の分散と推定した分散の比を path で平均し、倍率を決めます。

```
γ^(α) = a ( √⟨ w^(α)_{s,i} F_ij w^(α)_{s,j} / λ̂^(α)_s ⟩_s − 1 ) + 1
```

4. F_ij = Σ_α λ^(α) v^(α)_i v^(α)_j を、Σ_α (γ^(α))² λ^(α) v^(α)_i v^(α)_j に置き換えます。

- **同じ推定法で測る理由**：推定し直しに実際の推定法（EWMA の half-life、vol と corr の分け方、Newey–West）を使うので、その推定法に固有の bias を測れます。
- **path の長さ**：`n_obs=None` なら、各時点で「x の時点 t までの行数」（実際の推定と同じ長さ）にします。
- **乱数**：全時点で同じ乱数を使うので、γ^(α) は時点ごとにばらつきにくくなります。`seed` を変えると結果も変わります。
- **速さ**：`CovEstimator` は、全 path の最後の行をまとめて numpy で計算します（`fit` の最後の行と同じ値）。自分で作った estimator は path ごとに `fit` するので遅くなります。目安は、4 系列・1,250 時点で `n_sim=200` なら約 5 秒、`n_sim=50` なら約 1 秒です。

## 8. 分かった日と期間（period）

何をしたいか：「いつ分かったか」と「どの期間の値か」は別の情報です。index の t を「分かった日」に決め、期間は `period = (a, b)` で別に持ちます。行 t の値は、期間 (t + a, t + b] のものです（a, b は自分の index の上の期の数）。

| data | period | 10 日の行の期間 |
|---|---|---|
| 実現 return（default） | (-1, 0) | (9 日, 10 日] |
| 1 期先の予測（`Vol`、`Cov` の default） | (0, 1) | (10 日, 11 日] |
| 3 期先までの予測 | (0, 3) | (10 日, 13 日] |
| 公表が 2 期遅れる return | (-3, -2) | (7 日, 8 日] |

- **実現か予測か**：b ≤ 0 なら実現（期間が分かった日より前に終わる）、a ≥ 0 なら予測（期間が分かった日より後に始まる）。評価の関数は、`forecast` が予測、`x` が実現であることを確かめます。return の予測やボラティリティの実現も、同じ型で period を変えるだけで表せます。
- **並べ方**（`realize`）：実現の各行（期間 (s, e]）に、次の 2 つを満たす予測を並べます。
  1. 分かった日が s 以前のもののうち、最新のもの
  2. その予測の期間が (s, e] を含むもの（期間が終わった古い予測は使い回さない）
- **最後の予測**：予測の期間の終わりが index の外にあるときは、index の外の 1 期を、予測の index の最も長い間隔とみなします（日次なら連休の分、月次なら 31 日）。予測が終わった後の実現に、最後の予測を何年も使い回さないためです。予測が 1 行だけなら、限りなく先まで使います。
- **引き継ぎ**：`between`、`apply`、`scaled`、`corr`、補正は period をそのまま引き継ぎます。
- **作り方**：`SimpleReturn(df, "D", period=(-3, -2))` のように、constructor で渡します。省略すると型の default です。

## 9. h 期先の予測

何をしたいか：時点 t で、次の h 期間の return の和 R_{t,i} = Σ_{k=1}^{h} r_{t+k,i} の共分散を予測し、実際の h 期の和と比べます。

```python
est = CovEstimator(vol=EWMA(84, nw_lags=20), corr=EWMA(504, nw_lags=20), horizon=21)
cov21 = est.vra().fit(ret)       # 1 期あたりの F_ij、period (0, 21)
R21 = horizon_sum(ret, 21)       # 行 t は期間 (t − 21, t] の和、period (-21, 0)

qlike(cov21, R21)                # 時点 t の予測と、期間 (t, t + 21] の和を比べる
```

- **`horizon`**：結果の period を (0, h) にするだけで、数字は 1 期あたりの σ² のままです（単位の規則）。
- **Newey–West の lag**：`horizon` とは別に、`EWMA(nw_lags=...)` で決めます。定常なら、h 期の和の共分散は次のとおりです（i, j は系列、Δ は lag）。

```
⟨R_i R_j⟩_c = h [ Γ^(0)_ij + Σ_{Δ=1}^{h−1} (1 − Δ/h) (Γ^(Δ)_ij + Γ^(Δ)_ji) ]
```

  括弧の中は、`nw_lags = h − 1` の Newey–West（Bartlett weight）とちょうど同じ形です。h 期の和の共分散として正しい数字にしたいときは、`nw_lags = h − 1` にします。
- **評価**：`standardize` は、実現の期間の長さ L = b − a を使って z = R / √(L σ²) とします。1 期どうしの比較では L = 1 で、何も変わりません。予測の期間が実現の期間より短いと `ValueError` です。
- **VRA**：`fit` に渡した 1 期の return と比べて倍率を決めます。data が 1 期あたりなので、`horizon` に関係なく同じ計算です。
- **`horizon_sum`**：`SimpleReturn` は単純に足します（複利との差は無視します）。`Change` なら厳密です。

## 10. 回帰

```python
# 時系列回帰：系列 a ごとに y_{a,t} = α_a + β_ak f_{k,t} + ε_{a,t}
res = TimeSeriesRegression(nw_lags=5).fit(ret, factors)
res.alpha, res.beta, res.tstats, res.resid

# クロスセクション回帰：時点 t ごとに r_{a,t} = X_{ak,t-1} g_{k,t} + ε_{a,t}
exposure = Exposure.from_frames({"value": value, "size": size})   # それぞれ t × a の DataFrame
res = CrossSectionalRegression().fit(ret, exposure)
res.coef, res.resid                              # ファクターリターン g と残差（どちらも ret と同じ型）
res = CrossSectionalRegression().fit(ret, exposure, weights=Dimensionless(np.sqrt(mcap), period=(0, 1)))   # 重み付き

# 業種 dummy があるとき：定数項なしで回帰し、業種のリターンを「市場」と「業種の市場との差」に分ける
exposure = Exposure.from_frames({"value": value, **industry_dummies})     # 業種ごとに 0/1 の DataFrame
res = CrossSectionalRegression(intercept=False).fit(ret, exposure)
res = split_market(res, ret, exposure, list(industry_dummies), cap=Dimensionless(mcap, period=(0, 1)))
res.coef                                         # "market"、"value"、業種（時価総額加重で足すと 0）

# 2 段階：時点ごとに、先に定数項と "market" で回帰し、その残差を残りの説明変数で回帰する（どちらも同じ重み）
res = CrossSectionalRegression(first=("market",)).fit(ret, exposure, weights)

TimeSeriesRegression(nw_lags=5).fit(res.coef)    # Fama–MacBeth：g の平均（alpha）と t 値
CovEstimator().fit(res.coef)                     # ファクターの共分散
```

- **時点**：自分で `shift` しません。説明変数の period が y と同じなら同じ時点どうし、予測（例：(0, 1)）なら次の期の y と並べます。翌期を説明する signal は `Dimensionless(df, period=(0, 1))` のように渡します。
- **時系列回帰の残差**：係数を全期間で推定するので、残差は先の data を含みます。過去の予測の評価には使えません。
- **欠損**：クロスセクション回帰では、y か exposure が NaN の系列を、その時点の回帰から外します。系列の数が exposure の張る次元以下の時点（残差が 0 になる）は返しません。
- **重み**：`weights` を渡すと、時点ごとに Σ_a w_a ε_a² を最小にします（例：Barra の時価総額の平方根）。exposure と同じく、期間の初めに分かっていた値として period=(0, 1) で渡します。NaN の重みの系列は、その時点の回帰から外します。負の重みはエラーです。残差は重みを掛けない r − X g です。
- **定数項**：クロスセクション回帰は、既定で定数項 `"const"` を足します。業種 dummy のように足すと 1 になる exposure があるときは、`intercept=False` にします（定数項を入れたままでも回帰はでき、残差は同じですが、次の「共線」のとおり係数が決まりません）。
- **共線**：説明変数が共線でも回帰します。当てはめ X g と残差は 1 つに決まりますが、係数は決まらないので、列の大きさをそろえた後の係数の 2 乗和が最小の解（擬似逆行列）にして、`UserWarning` を出します。その係数はそのまま読めません。係数から共分散を推定するとき（`FactorCovEstimator`、`CovEstimator().fit(res.coef)`）も、vol と corr の half-life が違うと、共分散の予測が解の選び方で変わります（定数項と業種 dummy の例で、portfolio の分散が最大 8% 違いました）。係数を使うなら、共線にならないように説明変数を選びます。ある時点に系列が 1 つも無い説明変数（例：その日に銘柄の無い業種）は、警告せず、その時点の係数を 0 にします。残差だけを使う `MosaicTest` は、共線でもそのまま使えます。
- **2 段階の回帰（`first`）**：`first` に挙げた説明変数（定数項があれば定数項も）で先に回帰し、その残差を残りの説明変数で回帰します。重みはどちらの段も同じです。残りの説明変数の係数は「1 段目の説明変数の影響を除いた回帰」ではないので、全部を一度に入れた回帰とは、係数も残差も違います。1 段目の係数は、残りの説明変数を入れない回帰の係数そのものです。`FactorCovEstimator` や `MosaicTest`（タイルの回帰）も、渡した回帰の 2 段階に従います。
- **市場と業種（`split_market`）**：業種 dummy（各系列で足すと 1）で回帰した業種のリターン h_j を、市場 m = Σ_j c_j h_j / Σ_j c_j と、業種の市場との差 h_j − m に分けます。c_j は、その時点の回帰に使った系列のうち業種 j の系列の `cap` の和（例：時価総額。exposure と同じく period=(0, 1)）で、`cap` を渡さなければ系列の数です。定数項と業種を両方入れ、「業種のファクターリターンの時価総額加重和 = 0」という制約で解いた回帰と同じ答えになります。業種以外の係数と残差は変わりません。その時点に系列が 1 つも無い業種は、市場との差を 0 にします。回帰に渡した `ret` と `exposure` も渡します（回帰できなかった時点は結果に無いので、結果だけでは並べ直せないため）。

## 11. 探索的データ分析

```python
plot_acf(ret, lags=40)                # 左：x の自己相関、右：|x| の自己相関
plot_variance_ratio(ret, horizon=63)  # h 期の和の分散 ÷ (h × 1 期の分散)
plot_qq(ret)                          # 正規分布との QQ プロット（plot_qq(ret, cov) のように予測を渡せる）
plot_corr(ret)                        # 相関行列（似た系列を隣に並べる）
plot_lead_lag(ret, lag=1)             # 行の系列と、lag 期前の列の系列の相関

acf(ret, lags=40)                     # 図の数字は DataFrame で取れる
variance_ratio(ret, horizon=63)
qq(ret)
cross_corr(ret, lag=1)                # lag=0 なら普通の相関行列
```

- **自己相関**：左が帯から出ていれば系列相関があります。右が長く残るほど、ボラティリティの変動が長く続きます（`EWMA` の `halflife` の目安）。
- **分散比**：1 ならリスクは √h で伸びます。1 から離れていれば、h 期先の予測に `nw_lags = h − 1` が要ります（9 章）。
- **QQ プロット**：青は標準偏差で割った x、オレンジは予測ボラティリティで割った x です。オレンジが線に乗れば、裾の厚さはボラティリティの変動で説明できます。傾きが 1 から離れていれば、予測の水準がずれています。
- **先行・遅行の相関**：色が付くのは、偶然では出にくいマスだけです。ただし、本当の相関が 0 でも全体の約 5% には色が付きます。市場の時差などの系統的な並びを探してください。
- **灰色の帯**：本当の自己相関が 0 のときに、95% の確率で収まる範囲です。ボラティリティの変動を考慮しているので、ふつうは、よくある ±1.96/√T より広くなります。
- **系列の選び方**：系列ごとに描く図（自己相関、分散比、QQ プロット）は、一度に 20 系列までです。多いときは `names=["A", "B"]` で選びます。

## 12. ファクターリスクモデル

何をしたいか：銘柄が多いと、共分散を直接推定するには data が足りません（80 銘柄で 3,240 個の数字）。少数のファクターと銘柄固有の動きに分けると、安定して推定できます。

```python
est = FactorCovEstimator(factor=CovEstimator(vol=EWMA(84), corr=EWMA(252)), specific=VolEstimator(vol=EWMA(84)))
model = est.fit(ret, exposure=exposure)      # FactorCov（exposure は 10 章と同じ）

qlike(model, ret, w)                         # Cov と同じように評価できる
model.portfolio_var(w)
model.to_cov([date])                         # 最適化などで N × N の行列が要るとき
```

```
F_ij = X_ik G_kl X_jl + δ_ij s_i²      G：ファクターリターンの共分散、s：残差のボラティリティ
```

- **重み**：回帰に重みを付けるときは `est.fit(ret, exposure=exposure, weights=weights)` とします。
- **補正**：`.vra()` は全体に付けられます。固有値調整は `factor=CovEstimator().eigen_adjust()` のように、ファクターの共分散に付けます。
- **時点**：時点 t の予測には、t で分かっている最新の exposure を使います。exposure は月次でもかまいません。
- **上場したばかりの銘柄**：固有のボラティリティが推定できるまで NaN です。保有が 0 なら、portfolio のリスクは計算できます。

## 13. モザイク検定

何をしたいか：ファクターモデル r_{at} = Σ_k X_{ak} f_{kt} + ε_{at} の前提の 1 つ、「個別リターンどうしは無相関（足りないファクターが無い）」を確かめます。

```python
res = MosaicTest(statistic=MMC(), block=10, n_perm=999, n_jobs=-1).fit(ret, exposure)
res.pvalue                       # 小さければ「共通の動きが残っている」
res.statistic, res.null          # 実データの統計量と、並べ替えで作った null 分布（結果は TestResult）
MosaicTest().fit(ret, exposure, weights)   # 重み付きの回帰（10 章）
```

- **仮説**：H0 は「ε は系列の間で独立で、`block` 日の中では各系列の分布が変わらない」。ボラティリティは block をまたいで変わってかまいません。
- **手順**：block ごとに系列をランダムに D = max(2, ⌈N / (`group_size` × K)⌉) グループに分け、タイル（block × グループ）ごとにその系列だけで回帰します。null 分布は、タイルの中で日をまとめて並べ替えて作ります。
- **exposure と重み（`exposure_at`）**：既定の `"date"` は、タイルの回帰を日ごとに、その日の exposure と重みで行います。`"block_start"` は、block の初めの値を block の中で使います。`"block_start"` なら残差がタイルの ε だけで決まるので、H0 の下で p 値は正確です。`"date"` は exposure が block の中で動く分だけ正確さを失いますが、exposure の変化が十分遅ければ影響は小さく、ファクターを日ごとに正しく消せます。
- **統計量**：`MMC()`（各系列の最大の絶対相関の平均）、`QMC(quantile=0.99)`（各系列の最大の絶対相関の分位点。平均では薄まる、少数の系列のかたまりに強い）、`MaxEig()`（第 1 主成分の割合）、`SparsePCAR2(n_components, alpha)`、`VarianceRatio(weights)`（決めた portfolio のリスクの倍率。下で説明）。
- **正規化**：どの統計量も、残差を σ̂_a ŝ（系列の標準偏差と、その日の大きさ）で割ってから計算します（`VarianceRatio` は portfolio の重みを使うので、ŝ だけで割ります）。全系列に共通のボラティリティの変動があると、残差は無相関でも独立ではなく、割らないと棄却しすぎます（模擬データで、p ≤ 0.1 の割合が MMC で 0.41 → 割ると 0.09）。
- **その日の大きさ ŝ（`day_scale`）**：既定の `"tile"` は、統計量に渡す前に、タイルの中だけで ŝ_{g,t} を計算して割ります（系列ごとの大きさは残します）。タイルの行は並べ替えでもまとまって動くので、実データと並べ替えで ŝ の意味が同じになります。`"all"` は、統計量が受け取った行列の全系列から ŝ_t を計算します。並べ替えた行列では、行 t の中身がタイルごとに block 内の別の日から来るので、ŝ_t は何日かの大きさを混ぜたものになります。block の途中でボラティリティが跳ねるとき（模擬データ：ランダムな 20 日から 3 日間ボラが 3 倍）、`MaxEig` の 5% 水準の棄却率は `"all"` で 17%、`"tile"` で 6% でした。検出力（年率 2% のファクターが足りないとき）は 66% と 70% で、差はありませんでした。
- **検出力**：足りない共通ファクターを探すなら `MaxEig()` が強いです。模擬データ（200 銘柄、4 年）で、分散の 0.5% を占める足りないファクターを、`MaxEig` は 88%、`MMC` は 14% 見つけました（1% なら 100% と 65%）。見つけられるのは、loading のうち定数項と exposure で説明できない部分だけです。全銘柄に同じだけ効く動きは定数項に吸収されるので、見つかりません（モデルの間違いでもありません）。詳しくは [04_tests](../demo/04_tests.ipynb)。
- **小さなかたまり**：一部の系列だけが残差で連動する場合、模擬データ（150 銘柄、63 日、5% 水準、各 200 回）で、残差の相関 0.5 のかたまりを見つけた割合は次のとおりでした。3 銘柄：`QMC` 17%、`MMC` 7%、`MaxEig` 4%。5 銘柄：37%、14%、14%。10 銘柄：67%、46%、90%。数銘柄のかたまりなら `QMC`、10 銘柄を超えると `MaxEig` が強いです。銘柄が多いと、ノイズだけでも相関や固有値が大きく出るので、小さなかたまりは見つけにくくなります。業種などのグループごとに検定するときは、`MosaicTest().fit(SimpleReturn(ret.data[members]), exposure)` のように、系列を選んで渡します。
- **中立な portfolio のリスクの倍率（`VarianceRatio`、`principal_portfolios`）**：例えば直近 1 年を前の 3 期と残りの 1 期に分け、前の 3 期で、モデルが一番リスクを過小評価していたファクター中立な portfolio を作ります。残りの 1 期で、その portfolio の残差のリスクが、個別リスクの和より有意に大きいかを検定します。
  ```python
  past = CrossSectionalRegression().fit(ret_3q, exposure).resid       # portfolio を作るのは重みなしの回帰の残差
  W = principal_portfolios(past, exposure, n=3)   # 上位 3 本（系列 × 3、各列 Σ|w| = 1）。intercept=False なら Σw = 0 を課さない
  W = principal_portfolios(past, exposure, n=3, n_names=50)   # 読みやすくするなら、50 銘柄に絞って中立にし直す
  1 / (W**2).sum()                                # 実質の銘柄数
  res = MosaicTest(statistic=VarianceRatio(W)).fit(ret_1q, exposure)   # 統計量は 3 本の b² の最大
  VarianceRatio(W).ratios(CrossSectionalRegression().fit(ret_1q, exposure).resid)   # 報告する b²（1 本ずつ）
  ```
  - **b²**：portfolio の残差の分散が、個別リスクの和（系列が独立なときの分散）の何倍かです。独立なら 1 で、√b² − 1 がボラの過小評価の割合です。
  - **中立**：portfolio は、前の 3 期の最後の日に分かっている exposure X について X′w = 0（`intercept=True` なら Σw = 0 も）を厳密に満たします。exposure に定数の列があれば `intercept=False` で同じです。中立なので、モデルが予測するこの portfolio のリスクは個別リスクだけで、b² はモデルの予測に対する実現の倍率と読めます。中立なのはその日の exposure に対してなので、残りの 1 期に exposure が動けば少しずれます。
  - **選び方**：b²（比）が最大の中立な portfolio を選びます。リスクで大きさを決める使い方（目標リスク、最適化）では、比の過小評価がそのまま損益のリスクの過小評価になり、最適化はまさにこの方向に寄るからです。2 本目からは、それまでと直交する中で最大のものです。
  - **何に反応するか**：前の 3 期だけの動きやノイズで選ばれた portfolio は、残りの 1 期で b² ≈ 1 になり、棄却しません。反応するのは、前の 3 期から続いて残りの 1 期でも効いている動きだけです。逆に、残りの 1 期にだけ現れた動きは見えないので、それは同じ期間の `MaxEig` や `QMC` で別に調べます。
  - **棄却の大きさ**：portfolio を固定して 63 日で測ると、b² のぶれは約 √(2/63) ≈ 0.18 で、5% 水準で棄却するのは b² がおよそ 1.3 を超えるときです。この基準は銘柄数で下がりません（リスクモデルのバイアス統計量の許容幅 1 ± √(2/T) と同じ考え方です）。
  - **何本も測る**：`VarianceRatio` に DataFrame で渡すと、統計量は b² の最大になります。並べ替えでも最大を取るので、本数の分の多重検定の補正が正確にかかります。
  - **報告する b²**：全系列で回帰した残差で計算します。`res.statistic` はタイルの残差での値で、タイルの回帰が足りない loading の一部も消すので、小さめに出ます。
  - **模擬データ**（2000 銘柄、スタイル 3 つ＋定数項、小型ほどボラが大きい、前の 189 日で作り、次の 63 日で検定、5% 水準、各 100 回）。s は、足りないファクターの分散が、全体で個別分散の何倍かです。

    | 足りないもの | 上位 1 本：b²、棄却 | 上位 3 本の最大：棄却 | 50 銘柄に絞る：b²、棄却 |
    |---|---|---|---|
    | 無し | 1.00、6% | 6% | 1.02、5% |
    | 全銘柄、s = 0.1% | 1.01、7% | 7% | 1.01、4% |
    | 全銘柄、s = 0.25% | 1.81、65% | 60% | 1.14、15% |
    | 全銘柄、s = 0.5% | 5.13、100% | 100% | 1.62、57% |
    | 20 銘柄のかたまり、s = 0.25% | 1.25、19% | 14% | 1.58、52% |
    | 20 銘柄のかたまり、s = 1% | 4.95、100% | 100% | 7.00、100% |

    作る期間で見つからない弱さ（s < 1/√(銘柄数 × 日数) ≈ 0.16%）なら、portfolio はノイズになり、棄却しません。絞らない portfolio は、本当の動きが少数の銘柄のかたまりでも、推定のノイズが全銘柄に広がるので、実質 1000 銘柄ほどに見えます。絞ると、かたまりは見つけやすく読みやすくなり、全銘柄に広く載る動きは見つけにくくなります。系列ごとのボラのクラスタリング（ランダムなスパイクが 1 日に 0.7 倍で減衰）を入れても、棄却しすぎませんでした（500 銘柄で 4%）。前の 3 期だけの動き、残りの 1 期だけの動きとの比べ方は [04_tests](../demo/04_tests.ipynb) にあります。
- **自分の統計量**：残差の行列（日 × 系列、NaN は使わないマス）を受け取って数を返す関数なら渡せます。正規化は、受け取った行列から毎回計算してください。系列の並びを使う統計量は、`align(names)`（系列の名前の並びに合わせた統計量を返す）を持たせると、`MosaicTest` が呼んでから使います。
- **業種 dummy**：そのまま使えます。残差だけを使うので、定数項を入れて共線になっても結果は `intercept=False` と同じです（10 章）。タイルの系列で exposure が全部 0 の説明変数（タイルに居ない業種など）は、そのタイルの回帰から外します。
- **欠損**：block の途中で欠ける系列は、その block では使いません。
- **再現性**：`seed` が同じなら、`n_jobs` を変えても結果は同じです。

### 新しいファクターの判定（`FactorScreen`）

何をしたいか：期間ごとに、残差に共通の動き（足りないファクター）があるかを調べ、その大きさと続き方から、モデルの監視向けに red / amber / green の 3 段階に分けます。

```python
test = MosaicTest(statistic=MaxEig(), regression=CrossSectionalRegression(intercept=False))
styles = ["value", "size", "momentum"]   # 説明力を比べる説明変数（全銘柄に効くスタイル）
res = FactorScreen(months=6, test=test, compare_with=styles).fit(ret, exposure, weights)   # 半期ごと
res.table          # 期間ごと：p 値、significant、strength（検定の強さ）、share（λ_max / Σλ）、n_effective、cos、
                   #   gain_previous、gain_current、median_drop、important、status
res.important      # 重要（red）と判定した期間
res.factors[end]   # その期間の固有ファクター（loading、exposure、returns、share）
res.drops          # 期間 × compare_with の説明変数：抜いたときの R² の減少
res.tests[end]     # その期間の検定の結果（null 分布を含む）
res_b = FactorScreen(test=test, compare_with=styles, gain_from="current", threshold=0.5).fit(ret, exposure)   # B：今期の方向で判定
monitor = FactorScreen(test=None, regression=test.regression, compare_with=styles).fit(ret, exposure, weights)   # 監視：検定しない
```

1. **検定**：その期間で `test`（既定は `MaxEig` のモザイク検定）をし、p ≤ `alpha`（既定 0.05）なら `significant`（共通の動きがある）とします。`strength` は、統計量 ÷ null 分布の (1 − `alpha`) 分位点です（1 を超えるとおおむね有意）。
2. **固有ファクター（`eigen_factor`）**：重みなしの回帰の残差 ε を σ̂_a ŝ_t で割り、第 1 主成分 v（loading、Σv² = 1）を取ります。exposure は x_a = σ̂_a v_a、時系列は f_t = Σ_a v_a ε_{at} / σ̂_a（w = v / σ̂ の portfolio の残差 return）で、ε_{at} ≈ x_a f_t です。重み付きの回帰の残差は exposure の方向に見かけの相関を持つので、方向は重みなしで探します。固有ベクトルの符号は決まらないので、前の期間にそろえます。
3. **説明力（`explanatory_gain`）**：固有ファクターの exposure を足したときの、この期間の R² の上昇を、既存の説明変数（`compare_with` に挙げたもの。既定の `None` は全部）を 1 つずつ抜いたときの R² の減少の中央値（`median_drop`）と比べます。足すのが前の期間の固有ファクターなら `gain_previous`、この期間のものなら `gain_current` です。R² = 1 − Σ w ε² / Σ w y²（期間の全時点・全系列。w は `weights`）で、どの回帰も同じ時点と系列で比べます。定数項は抜く対象にしません。
4. **重要（`important`）**：既定（`gain_from="previous"`）では `gain_previous` > `median_drop` です。「前の期間に見つけたファクターをモデルに入れていたら、この期間に既存の説明変数並みに効いたか」という判定で、続いていることと大きいことを一緒に見ます。最初の期間は前の期間が無いので、重要になりません。
5. **status**：
   - **red**：重要。続いていて大きい、足りないファクターがある（モデルを直す）
   - **amber**：red ではないが、`significant` で、`gain_current` > `median_drop`。既存の説明変数並みの大きさの共通の動きが、この期間に出てきた（新しいファクターか、1 期だけの動き）。次の期間を見る
   - **green**：それ以外。共通の動きが無いか、あっても小さい

新しく出てきたファクターは、出てきた期間に amber、続けば次の期間に red になります。1 期だけの動きは amber のあと green に戻ります。`gain_current` は、その期間の残差から選んだ方向なのでノイズでも出ます（下の「なぜ前の期間の方向か」）。amber が検定で有意なことを要求するのはそのためです。前の期間との |cos|（`cosine_similarity`。片方にしか無い系列は 0）は `table` に出します。回帰（`test.regression`）は 1〜3 で同じものを使います（`first` の 2 段階も）。期間は暦で区切ります（`months=6` なら 1〜6 月と 7〜12 月）。

- **2 つの方法（`gain_from`）**：説明力をどの期間の固有ファクターで測るかで、分析の方法が 2 つあります。
  - **A：前期の方向（`"previous"`、既定）**：上の 4 のとおりです。方向を選ぶ偏りも、続いているかも、説明力 1 本でまとめて扱えます。その代わり、方向の推定のずれの分（およそ cos² 倍）だけ上昇が小さく出るので、基準が厳しくなります。
  - **B：今期の方向（`"current"`）**：重要 ＝ `significant` かつ |cos| ≥ `threshold` かつ `gain_current` > `median_drop`。推定のずれによる目減りはありません。その代わり、ノイズでも上昇が出るので 1 の検定が偏りの対策として欠かせず、1 期だけの動きも上昇が大きいので、続いているかを cos で別に見ます（`threshold` は必須）。
  - どちらも、重要と判定されるのは出てきた次の期間からです。A でも `threshold` を渡せば、cos の条件を足せます。
  - [05_screen](../demo/05_screen.ipynb) のデータで、半期では A と B の判定は同じでした。四半期にすると、共通の動きが無い 4 期すべてで `gain_current` がスタイルの中央値を超え、それを amber にせず green にしたのはモザイク検定だけでした。
- **なぜ前の期間の方向か**：同じ期間の残差から選んだ方向は、ノイズだけでも R² を上げます（選び方の偏り）。最大固有値の方向が、残差の分散のおよそ (1 + √(N/T))² / N を説明するためで、2000 銘柄、126 日なら残差の 1.24% です。模擬データ（2000 銘柄、半期 126 日、スタイル 10 ＋ 業種 60、各 20 回）では、足りないファクターが無くても、その期間の方向で全体の R² が平均 0.66% 上がりましたが、前の期間の方向では 0.05% でした。また、その期間だけの大きな動き（ショック）も、前の期間の方向では説明力が上がらないので、重要になりません。
- **推定のノイズの分だけ厳しい**：既存の説明変数の exposure は分かっていますが、新しいファクターの方向は前の期間からの推定です。方向が cos だけずれると、説明力はおよそ cos² 倍に縮みます。同じファクターを 2 回推定しても cos は 1 にならず、上の模擬データで、個別分散の 1% の足りないファクターが続くとき、隣の期間の |cos| は平均 0.53、前の期間の方向での上昇は 0.32%（その期間の方向では 1.00%）でした。ノイズだけの方向どうしの |cos| は、およそ 1/√（実質の銘柄数）で、2000 銘柄なら 0.02 程度です。
- **検定の強さ（`strength`）**：銘柄が多いと検出力がとても高く、実データでは残差に小さな構造（業種の粗さ、モデルに無い小さいファクターなど）がいつも残るので、p はどの期間も並べ替えの下限（1 / (`n_perm` + 1)。199 回なら 0.005）に張り付きがちです。そのときは p で強さの順が付かないので、`strength` で、統計量が null 分布からどれだけ離れているかを見ます。
- **検定を外す（`test=None`、監視向け）**：検定をせず、`pvalue`、`significant`、`strength` は NaN、`tests` は空です。amber（と `"current"` の重要）は、`significant` の条件を外して判定します。red（`"previous"`）はもともと検定を使わないので変わりません。並べ替えが無いので速くなります。回帰は `regression` で渡します（既定は `CrossSectionalRegression()`。`test` と一緒に渡すなら `test.regression` と同じもの）。外してよいのは、検証で (a) p がどの期間でも小さく、検定が何も選り分けていない、か (b) ノイズの期間の `gain_current` が `median_drop` より十分小さい、と確かめたときです。`gain_current` はノイズでも上がり（下の「なぜ前の期間の方向か」）、系列が多く期間が短いほど上がる分が大きくなります。[05_screen](../demo/05_screen.ipynb) の 300 銘柄・四半期では、共通の動きが無い期間でも `gain_current` がスタイルの中央値を超え、検定を外すと amber になります。
- **比べる説明変数（`compare_with`）**：業種 dummy 1 つが効くのは一部の銘柄だけなので、全銘柄の R² で見ると、1 つあたりの減少は小さくなります（上の模擬データで、全部の中央値は 0.25%、スタイルだけの中央値は 3.3%）。業種が多いと、全部の中央値は業種の減少になり、全銘柄に効く新しいファクターに有利な比べ方になります。全銘柄に効くスタイルだけを挙げると、「典型的なスタイルと同じくらい説明するか」という基準になります。抜く回帰の数も減るので、速くなります。
- **時間**：説明力は、比べる説明変数の数 ＋ 2 回の回帰をします。2000 銘柄、説明変数 70 を全部と比べると、126 日で 1 期間に 1〜2 分です。
- **分析の手順**：[05_screen](../demo/05_screen.ipynb) で、スクリーニング、証拠の強さ、説明力の中身、何のファクターか（候補の特性との相関）、続いているか、モデルに足して直るか、の順に分析します。図はライブラリ本体には入れず、ノートブックの中で `table`、`factors`、`drops`、`tests` から matplotlib で描きます（status・p 値・説明力・cos を期間ごとに並べる図、null 分布の中での実データの統計量、ある期間の説明力の棒グラフ、loading の大きい系列、候補の特性との相関、有意な期間の固有ファクターの return の累積）。有意でない期間の点は白抜きのグレーにし、期間をまたぐ線は、同じファクターが続いているとき（その期間と前の期間がどちらも有意で、前の期間との |cos| が 0.5 以上）だけ結びます。

## 14. データの入れ方と出し方

何をしたいか：データベースなどから読んだ表を tsmini の型にし、結果を表に戻します。

### 共通の規則

どの型も、中身は 1 つの `DataFrame` です。

- **index**：時点の `DatetimeIndex`。各行は「その値が**分かった日**」です（期間の終わりの日ではありません。8 章）。日付が文字列や `datetime.date` なら `pd.to_datetime` で直します。同じ日付の行を重複させません。並びは自動で古い順になります。
- **columns**：系列の名前（銘柄コード、ファクターの名前）。`Cov`、`Exposure` などの行列の量は、2 段の MultiIndex です（下の表）。
- **名前の型をそろえる**：同じ銘柄を、ある表では `"7203"`、別の表では `7203` にしないでください。別の銘柄とみなされます。回帰では、`ret` にあって `exposure` に無い銘柄は、エラーにならずに外れます（共通の銘柄が 1 つも無ければエラー）。保有に、予測に無い銘柄があればエラーです。
- **値**：1 期あたりの小数です（1% は 0.01、日次 return なら日次のまま）。年率や % にしません。年率化は `annualized()` だけで行います。
- **freq**：`"D"`、`"W"`、`"M"` か、1 年の期数（例：`365`）。年率化にだけ使います。
- **期間は行で数える**：`period` の (a, b) は、自分の index の行の数です。`SimpleReturn` の行 t は「1 つ前の行から t まで」の return です。表に無い日（休日など）があってもかまいませんが、各行の return は、必ず index の 1 つ前の日からのものにします。
- **欠損**：`VolEstimator`、`CovEstimator` などに渡す系列には、NaN を入れません（前処理で埋めるか、系列を選びます）。`TimeSeriesRegression` は NaN があるとエラーです。クロスセクション回帰、`FactorCovEstimator`、`MosaicTest` では、NaN は「その日はその銘柄が居ない」という意味です（上場前・廃止後など）。

### 表から型を作る

縦長の表（1 行が 日付 × 銘柄）から作るときの対応です。

| 量 | 縦長の表の列 | 作り方 | 型と period |
|---|---|---|---|
| 銘柄の return | date, asset, ret | `pivot(index="date", columns="asset", values="ret")` | `SimpleReturn`、(-1, 0) |
| 金利などの変化幅 | date, series, change | 同上 | `Change`、(-1, 0) |
| 外のファクターの return（時系列回帰の説明変数） | date, factor, ret | 同上（列がファクター） | `SimpleReturn`、(-1, 0) |
| 数値の exposure（value、size など） | date, asset, value, size, … | ファクターごとに pivot して `Exposure.from_frames({"value": df, ...})` | `Exposure`、(0, 1) |
| 業種 | date, asset, industry | `pd.get_dummies` で業種ごとの 0/1 にして、上の dict に足す | `Exposure`、(0, 1) |
| 回帰の重み・時価総額 | date, asset, mcap | pivot | `Dimensionless(df, period=(0, 1))` |
| 保有 | date, asset, weight | pivot | `Position`、(0, 1) |

```python
import numpy as np, pandas as pd
from tsmini import *

long["date"] = pd.to_datetime(long["date"])            # long：date, asset, ret, mcap, value, industry の縦長の表
wide = lambda col: long.pivot(index="date", columns="asset", values=col)     # t × a

ret = SimpleReturn(wide("ret"))
dummies = pd.get_dummies(long.set_index(["date", "asset"])["industry"], dtype=float)
industry = {k: dummies[k].unstack("asset") for k in dummies.columns}         # {業種: t × a の 0/1}
exposure = Exposure.from_frames({"value": wide("value"), **industry})        # t × (a, k)
cap = Dimensionless(wide("mcap"), period=(0, 1))
weights = Dimensionless(np.sqrt(wide("mcap")), period=(0, 1))

res = CrossSectionalRegression(intercept=False).fit(ret, exposure, weights)  # 業種 dummy があるので定数項なし
res = split_market(res, ret, exposure, list(industry), cap)                  # "market"、"value"、業種
model = FactorCovEstimator(factor=CovEstimator(vol=EWMA(60), corr=EWMA(120)), specific=VolEstimator(vol=EWMA(60)),
                           regression=CrossSectionalRegression(intercept=False)).fit(ret, exposure=exposure, weights=weights)
```

- **`Exposure.from_frames`**：`{ファクター: t × a の DataFrame}` を受け取り、columns を (a, k)（名前は `"a"`、`"k"`）の全組にします。表に無い組は NaN になります。業種の 0/1 も、ファクターの 1 つとして同じ dict に入れます。
- **業種**：どれが業種かは `Exposure` も回帰も区別しません。区別が要るのは `split_market` に名前を渡すときだけです（10 章）。業種 dummy を入れたら、回帰は `intercept=False` にします（定数項も入れると共線になり、係数とファクターの共分散が決まりません。10 章）。

### 日付の意味を合わせる

**自分で `shift` しないでください。**表の日付が何を意味するかを `period` で伝えれば、並べ方は library が決めます。

- **exposure、重み、時価総額**：既定は「行 d の値は d に分かり、次の期間 (d, d の次の行] の return を説明する」（period (0, 1)）です。d の終値で計算した値を d の日付で保存している表なら、そのまま渡します。
- **表が「d の return に使う値」を d の日付で保存しているとき**（d の前の日に分かった値）：`Exposure.from_frames(frames, period=(-1, 0))` のように渡します。return と同じ行に並びます。`Dimensionless(df, period=(-1, 0))` も同じです。library は、この値を「d に分かった」とみなします（実際より 1 日遅い。先の情報は使わない側）。そのため `FactorCovEstimator` の時点 t の予測には、d = t の行（t の前の日に分かった値）を使います。
- **月次の exposure**：月末の行だけの表でかまいません。次の月末の行が来るまで、その値を使います。最後の月末の値は、最も長い間隔（31 日）の間だけ使います（8 章）。
- **公表が遅れる return**：period で遅れを表します（例：2 期遅れなら (-3, -2)。8 章）。

### 結果を表に戻す

| 結果 | 型 | index | columns | 行 t の中身 |
|---|---|---|---|---|
| `res.coef` | ret と同じ（`SimpleReturn` など） | 日付 | ファクター k | 期間 (前の行, t] のファクター return |
| `res.resid` | 同上 | 日付 | 銘柄 a | 個別 return。回帰に使わなかった銘柄は NaN |
| `Vol`（`VolEstimator`） | `Vol` | 日付 | 銘柄 a | 次の期間の σ（1 期あたり。`annualized()` で年率） |
| `Cov`（`CovEstimator`） | `Cov` | 日付 | (i, j)、名前は `"i"`、`"j"` | 次の期間の F_ij（1 期あたり） |
| `FactorCov`（`FactorCovEstimator`） | `FactorCov` | 日付 | (a, k)、k は `0 … K−1` と `"specific"` | L_ak と s_a（12 章） |

```python
coef = res.coef.data.rename_axis(index="date", columns="factor").stack().rename("coef").reset_index()
resid = res.resid.data.rename_axis(index="date", columns="asset").stack().dropna().rename("resid").reset_index()
G = CovEstimator(vol=EWMA(60), corr=EWMA(120)).fit(res.coef)                 # ファクターの共分散
cov = G.data.rename_axis(index="date").stack(["i", "j"]).rename("cov").reset_index()   # date, i, j, cov
```

- **`FactorCov` の列 k はファクターの名前ではありません**：X G X' を L L' に畳み込んで持っています（L = X v √λ、G = v diag(λ) v'）。ファクターの名前付きで保存したいときは、ファクターの return（`res.coef`）、その共分散 G（上の `cov`）、exposure を別々に保存します。銘柄の分散は `model.variances()`（t × a）、N × N の行列は `model.to_cov([date])` で取れます。
- **最初の行**：推定に使える data が無い最初の時点は、結果に含みません。どの結果も、index が入力と同じとは限りません。
