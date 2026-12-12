# tsmini の docstring

このファイルは `scripts/docstrings.py` が生成します。手で編集せず、docstring を変えたら作り直してください。

```bash
.venv/bin/python tsmini/scripts/docstrings.py   # リポジトリの一番上で
```

## 目次

- [timeline](#timeline)：`PERIODS_PER_YEAR`、`asof`、`month_ends`、`periods_per_year`、`realize`
- [core](#core)：`TS`、`Dimensionless`
- [series](#series)：`Change`、`Increment`、`Position`、`SimpleReturn`、`Vol`、`horizon_sum`
- [matrix](#matrix)：`Corr`、`Cov`、`Exposure`、`FactorCov`、`MatrixTS`
- [ewma](#ewma)：`EWMA`
- [evaluation](#evaluation)：`bias`、`qlike`、`qlike_loss`、`standardize`
- [adjust](#adjust)：`apply_eigen_adjust`、`apply_vra`
- [estimators](#estimators)：`CorrEstimator`、`CovEstimator`、`Estimator`、`RiskEstimator`、`VolEstimator`
- [regression](#regression)：`CrossSection`、`CrossSectionalFit`、`CrossSectionalRegression`、`TimeSeriesFit`、`TimeSeriesRegression`、`split_market`
- [factor](#factor)：`FactorCovEstimator`
- [mosaic](#mosaic)：`MMC`、`QMC`、`MaxEig`、`MosaicTest`、`SparsePCAR2`、`TestResult`、`VarianceRatio`、`principal_portfolios`
- [screen](#screen)：`EigenFactor`、`ExplanatoryGain`、`FactorScreen`、`ScreenResult`、`cosine_similarity`、`eigen_factor`、`explanatory_gain`、`sphere_path`
- [explore](#explore)：`acf`、`acf_null_var`、`cross_corr`、`cross_corr_null_var`、`qq`、`variance_ratio`、`variance_ratio_null_var`
- [plot](#plot)：`plot_acf`、`plot_corr`、`plot_lead_lag`、`plot_qq`、`plot_sphere_path`、`plot_variance_ratio`
- [simulate](#simulate)：`regime_path`、`simulate_arma`、`simulate_bekk`、`simulate_changes`、`simulate_garch`、`simulate_returns`、`sv_path`

## package

```text
tsmini — 金融時系列のボラティリティ・共分散を、型と時点の規則で安全に扱う最小の library

design の原則
  1. 単位：data は常に「1期あたり」で持つ。年率化は time_power に従い annualized() の1か所だけ。
  2. 時点：index の t は「その行の値が分かった日」。どの期間の値かは period (a, b) で別に持つ
     （期間 (t + a, t + b]。実現の return は (-1, 0)、1期先の予測は (0, 1)）。
     型は量の種類だけを表し、予測か実現かは period で決める（型の default はよく使う方）。
     予測と実現を並べるのは timeline.realize だけ（予測の t ≤ 実現の期間の初め、かつ予測の期間が含む）。
     自分で shift しない。
  3. 継承は「量の種類」の1本の線だけ。多重継承・interface class は使わない。
  4. 型は「どんな値か」だけを持つ。計算は外の純粋な関数に置き、使える型は関数の先頭で check する。
     method にするのは、その型の形に固有のもの（Cov.variances(), Cov.portfolio_var()）だけ。
  5. 設定と結果：推定の手順（Estimator）と結果（Vol, Cov）を分ける。
     補正はすべて fn(forecast, x, **kw) -> 同じ型 の関数で、estimator には _then で足す。
  6. immutable：TS も Estimator も、作ったあと中身は変わらない。

module
  timeline     periods_per_year, asof, realize, month_ends
  core         TS, Dimensionless
  series       Position, Increment → {Change, SimpleReturn}, Vol, horizon_sum
  matrix       MatrixTS → {Cov, Corr, Exposure, FactorCov}
  ewma         EWMA(halflife, nw_lags, demean, unbiased)
  evaluation   standardize, bias, qlike, qlike_loss
  adjust       apply_vra, apply_eigen_adjust
  estimators   Estimator → RiskEstimator → {VolEstimator, CovEstimator, CorrEstimator}
  regression   Estimator → {TimeSeriesRegression, CrossSectionalRegression}, split_market
  factor       RiskEstimator → FactorCovEstimator（ファクターリスクモデル）
  mosaic       MosaicTest（統計量 MMC, QMC, MaxEig, SparsePCAR2, VarianceRatio）、検定の結果 TestResult、
               principal_portfolios
  screen       FactorScreen（新しいファクターの判定）、eigen_factor, cosine_similarity, explanatory_gain, sphere_path
  explore      acf, variance_ratio, cross_corr（と、それぞれの null_var）, qq
  plot         plot_acf, plot_variance_ratio, plot_qq, plot_corr, plot_lead_lag, plot_sphere_path（matplotlib が必要）
  simulate     simulate_returns, simulate_changes, simulate_arma, simulate_garch, simulate_bekk,
               regime_path, sv_path
```

## timeline

`tsmini/timeline.py`

```text
時間軸の扱い。時点のずれ（as-of）を扱う関数はこの module だけにある。
```

### `PERIODS_PER_YEAR`

```python
PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12}
```

### `periods_per_year(freq: Freq) -> float`

```text
1年あたりの期数 P。freq は "D" / "W" / "M" か、数（例：365、252 × 78）
```

### `asof(src: pd.Index, target, strict: bool) -> np.ndarray`

```text
target の各時点 t について、src の中で最新の時点の位置を返す（無ければ −1）。
strict=True: s < t（t より前の情報だけ）, strict=False: s ≤ t
```

### `realize(forecast: pd.DataFrame, realized: pd.DataFrame, f_period: tuple[int, int] = (0, 1), r_period: tuple[int, int] = (-1, 0)) -> tuple[pd.DataFrame, pd.DataFrame]`

```text
予測と実現を並べる。index はどちらも「値が分かった日」t、period (a, b) は期間 (t+a, t+b]
を、それぞれ自分の index の上の期の数で表したもの。

実現の行 k（期間 (s_r, e_r]）には、次の 2 つを満たす予測を並べる：
  1. 分かった日 t_f ≤ s_r の中で、最新のもの
  2. その予測の期間 (s_f, e_f] が、(s_r, e_r] を含む（s_f ≤ s_r、e_r ≤ e_f）
満たす予測が無い行は捨てる。予測の期間の終わりが index の外にあるとき（最後のほうの予測）は、
index の外の 1 期を、予測の index の最も長い間隔とみなす（予測が 1 行だけなら限りなく先）。
古い予測を、その先の実現に何年も使い回さないため。
```

### `month_ends(index: pd.Index) -> pd.Index`

```text
index の中で、各月の最後の時点
```

## core

`tsmini/core.py`

```text
base class TS と、どの型にも共通の道具。
```

### class `TS`（ABC を継承）

```text
index: 時点 t（その行の値が分かった日）の時系列。子 class は time_power を必ず宣言する。

period = (a, b)：行 t の値が、どの期間 (t + a, t + b] の値か（期の数。t からのずれ）。
・b ≤ 0：期間が分かった日より前に終わっている → 実現（例：return の default (-1, 0)）
・a ≥ 0：期間が分かった日より後に始まる → 予測（例：Vol の default (0, 1)）
型は量の種類（return、ボラティリティ、共分散など）だけを表し、予測か実現かは period で決める。
省略すると型ごとの default_period（その型でよく使う方）を使う。実現のボラティリティや return の予測も、
period を渡せば同じ型に入れられる。

immutable：data と freq は作ったあと変えられない。
・constructor に渡した DataFrame をあとで書き換えても、TS の中身は変わらない
・ts.data で受け取った DataFrame を書き換えても、TS の中身は変わらない
（どちらも pandas の Copy-on-Write による。copy は書き換えたときだけ起きる）
```

フィールドと属性：

```python
default_period: Period = (0, 0)
```

#### `time_power -> float`（property）

```text
年率化で periods_per_year ** p 倍するときの p
```

#### `data -> pd.DataFrame`（property）

（docstring なし）

#### `freq -> Freq`（property）

（docstring なし）

#### `period -> Period`（property）

```text
行 t の値の期間 (t + a, t + b] の (a, b)
```

#### `periods_per_year -> float`（property）

（docstring なし）

#### `names -> list`（property）

```text
系列の名前（銘柄 or ファクター）
```

#### `annualized() -> pd.DataFrame`

（docstring なし）

#### `between(start=None, end=None) -> 'TS'`

```text
期間を切り出す（中身の意味は変わらないので型を保つ）
```

#### `apply(fn, cls: type | None = None) -> 'TS'`

```text
fn(data) を新しい TS にする。返す型は cls で明示する（省略すると Dimensionless）。
2乗など中身の意味が変わる変換で、元の型のまま残らないようにするため。
型を保つ変換（winsorize など）は cls=type(ts) と書く。
```

### class `Dimensionless`（TS を継承）

```text
次元の無い量（比、z_t² など）。time_power = 0
```

フィールドと属性：

```python
time_power = 0
```

## series

`tsmini/series.py`

```text
1つの時点 index と、固定された系列（columns）を持つ量。
```

### class `Position`（TS を継承）

```text
行 t: 時点 t で決めて (t, t+1] に持つ保有 w_{a,t}
```

フィールドと属性：

```python
time_power = 0
default_period = (0, 1)
```

### class `Increment`（TS を継承）

```text
行 t: 期間 (t + a, t + b] の変化（return、金利の変化幅など）。default の (-1, 0) は実現 (t-1, t]。time_power = 1
0 のまわりで揺れる量であること（推定は平均を 0 とみなす）。欠損は無い前提（前処理で埋めておく）。
```

フィールドと属性：

```python
time_power = 1
default_period = (-1, 0)
```

### class `Change`（Increment を継承）

```text
行 t: 変化幅 Δy（金利、spread など）
```

### class `SimpleReturn`（Increment を継承）

```text
行 t: return r
```

### `horizon_sum(x: Increment, h: int) -> Increment`

```text
行 t：直近 h 期の和。period (a, b) の 1 期の data を、period (b − h, b) の h 期の data にする。
SimpleReturn は単純に足す（複利との差は無視する）
```

### class `Vol`（TS を継承）

```text
行 t: 期間 (t + a, t + b] の σ_a（1 期あたり）。default の (0, 1) は予測 σ_{a,t+1|t}。time_power = 1/2
```

フィールドと属性：

```python
time_power = 0.5
default_period = (0, 1)
```

#### `variances() -> pd.DataFrame`

```text
t × a : σ²_a
```

#### `scaled(k2: pd.Series) -> 'Vol'`

```text
分散を行ごとに k2 倍する（σ は √k2 倍）
```

## matrix

`tsmini/matrix.py`

```text
各時点に行列を持つ時系列（MatrixTS）と、Cov, Corr, Exposure, FactorCov。
```

### class `MatrixTS`（TS を継承）

```text
各時点 t に行列を持つ TS。data: index 時点 t, columns (行, 列) の MultiIndex。
columns は常に「行 × 列」の全組を、行優先の順に並べる（reshape で行列に戻せる）。
```

フィールドと属性：

```python
default_period = (0, 1)
```

#### `from_matrices(mats: dict, freq: Freq = 'D', names=('i', 'j'), period=None) -> 'MatrixTS'`（classmethod）

```text
{t: 行 × 列 の DataFrame} → t × (行, 列)
```

#### `names -> list`（cached_property）

```text
系列の名前（行の名前）
```

### class `Corr`（MatrixTS を継承）

```text
columns: (i, j)。行 t: 期間 (t + a, t + b] の C_ij。default の (0, 1) は予測 C_{ij,t+1|t}
```

フィールドと属性：

```python
time_power = 0
```

### class `Cov`（MatrixTS を継承）

```text
columns: (i, j)。行 t: 期間 (t + a, t + b] の F_ij（1期あたり）。default の (0, 1) は予測 F_{ij,t+1|t}
```

フィールドと属性：

```python
time_power = 1
```

#### `from_var_corr(var: pd.DataFrame, corr: Corr) -> 'Cov'`（classmethod）

```text
F_ij = σ_i C_ij σ_j （i, j について和はとらない）
```

#### `variances() -> pd.DataFrame`

```text
t × i : F_ii
```

#### `scaled(k2: pd.Series) -> 'Cov'`

```text
分散を行ごとに k2 倍する
```

#### `portfolio_var(w) -> pd.Series`

```text
行 t: σ²_P = w_{i,t} w_{j,t} F_ij（行 t の保有と行 t の F）
```

#### `corr() -> Corr`

```text
C_ij = F_ij / √(F_ii F_jj)
```

### class `Exposure`（MatrixTS を継承）

```text
columns: (a, k)。行 t: 時点 t で分かっている、系列 a のファクター k への exposure X_{ak,t}。
系列が途中で増減するときは、無い時点を NaN にしておく
```

フィールドと属性：

```python
time_power = 0
```

#### `from_frames(frames: dict, freq: Freq = 'D', period=None) -> 'Exposure'`（classmethod）

```text
{k: t × a の DataFrame} → t × (a, k)
```

#### `factors -> list`（cached_property）

```text
ファクターの名前（列の名前）
```

### class `FactorCov`（MatrixTS を継承）

```text
ファクターモデルの共分散 F_ij = Σ_k L_ik L_jk + δ_ij s_i²（1期あたり。期間は period、default (0, 1) は予測）。
columns: (a, k)。行 t: L_ak（ファクターの分）と、最後の列に s_a（"specific"、系列固有の分）。
N × N の行列を持たないので、系列が多くても使える。行列が要るときは to_cov()
```

フィールドと属性：

```python
time_power = 0.5
```

#### `variances() -> pd.DataFrame`

```text
t × a : F_aa
```

#### `scaled(k2: pd.Series) -> 'FactorCov'`

```text
分散を行ごとに k2 倍する
```

#### `portfolio_var(w) -> pd.Series`

```text
行 t: σ²_P = w_{i,t} w_{j,t} F_ij。推定できない系列（NaN）は、保有が 0 なら無視する
```

#### `to_cov(dates=None) -> Cov`

```text
N × N の Cov にする。系列が多いときは dates で時点を絞る
```

## ewma

`tsmini/ewma.py`

```text
推定の部品：EWMA + Newey–West。平均は 0 とみなすか、EWMA の平均を引く。
```

### class `EWMA`

`@dataclass(frozen=True)`

```text
Γ^(Δ)_{ij,t} = Σ_{s≤t} w_{t−s} f_{i,s} f_{j,s−Δ},  w_k ∝ 2^(−k/halflife)
F_ij = Γ^(0)_ij + Σ_{Δ=1}^{D} (1 − Δ/(D+1)) (Γ^(Δ)_ij + Γ^(Δ)_ji)   （D = nw_lags）
demean = True なら、Γ^(Δ)_ij から m_i m_j を引く（m は同じ重みの平均 Σ_{s≤t} w_{t−s} f_s）。
unbiased = True なら（demean のときだけ）、F を 1 / (1 − Σ_s w_s²) 倍する（w は和が 1 の重み）。
f が独立なら Γ^(0) は不偏になる。lag の項にも同じ倍率をかける（こちらは近似）。
Σ_s w_s² は、その系列（共分散なら系列の組）の、それまでの NaN でない data の数で決める（途中から始まる系列のため）。
行 t は時点 t までの data だけを使う。推定できない最初の行（warm-up）は返さない。
```

フィールドと属性：

```python
halflife: float
nw_lags: int = 0
demean: bool = False
unbiased: bool = False
```

#### `var(x: Increment) -> pd.DataFrame`

```text
t × a : 対角だけ計算する（N 列で済む）
```

#### `vol(x: Increment) -> Vol`

（docstring なし）

#### `cov(x: Increment) -> Cov`

```text
t × (i, j) : 行列全体（N² 列）
```

#### `last_cov(R: np.ndarray) -> np.ndarray`

```text
R: (path, 時点, 系列) → 各 path の最後の行の F_ij（cov(x) の最後の行と同じ値）
```

#### `last_var(R: np.ndarray) -> np.ndarray`

```text
R: (path, 時点, 系列) → 各 path の最後の行の分散（var(x) の最後の行と同じ値）
```

## evaluation

`tsmini/evaluation.py`

```text
予測と実現の比較。時点のずれは timeline.realize() だけで扱う。

予測として受け取るのは Vol か Cov か FactorCov（どれも variances() と scaled() を持つ）。
portfolio の評価（w を渡す）は Cov と FactorCov だけ。
```

### `standardize(forecast: Forecast, x: Increment, w=None) -> Dimensionless`

```text
行 t: z_t = r_t / √(L σ²)。L = 実現の期間の長さ（期の数）、σ² は 1 期あたりの予測分散。
w=None なら系列ごとの z_{a,t}、w を渡すと portfolio の z_t
```

### `bias(forecast: Forecast, x: Increment, w=None, window: int = 252) -> Dimensionless`

```text
行 t: 直近 window 期の b = √<z^2>_c 。1 なら水準が合っている
```

### `qlike_loss(forecast: Forecast, x: Increment, w=None) -> Dimensionless`

```text
行 t: L_t = z_t^2 − ln z_t^2（時点ごとの loss）。
z_t = 0（return がちょうど 0）の時点は NaN にして使わない（ln 0 で無限大になるため。どの予測でも同じ時点を外す）
```

### `qlike(forecast: Forecast, x: Increment, w=None) -> pd.Series`

```text
Q = (1/T) Σ_t (z_t^2 − ln z_t^2) 。小さいほど良い（正しい予測で約 2.27）。z_t = 0 の時点は使わない
```

## adjust

`tsmini/adjust.py`

```text
補正の step。すべて step(forecast, x, **kw) -> 同じ型 の形。
```

### `apply_eigen_adjust(cov: Cov | Corr, x: Increment, estimator, on: str = 'cov', dates=None, n_obs: int | None = None, n_sim: int = 200, a: float = 1.4, seed: int = 0) -> Cov | Corr`

```text
各時点 t で、推定した F_ij を真の行列とみなして n_sim 本の path を作り、同じ estimator で推定し直す。
推定し直した行列の固有方向が「本当の分散 / 推定した分散」の比でどれだけずれるかを測り、
F_ij = Σ_α λ^(α) P^(α)_ij → Σ_α (γ^(α))² λ^(α) P^(α)_ij と補正する。
n_obs=None なら、各時点で path の長さを「x の時点 t までの行数」（実際の推定と同じ長さ）にする。
on="cov": F を補正（σ_i も変わる）／ on="corr": C だけ補正（σ_i は保つ）。Corr を渡すと、いつも C を補正して Corr を返す。
dates を渡すと、その時点だけを補正し、その時点だけを返す。
```

### `apply_vra(forecast: Forecast, x: Increment, halflife: float = 42) -> Forecast`

```text
行 t: 分散を κ_t² 倍する,  κ_t² = EWMA_{s≤t} B_s²,  B_t² = (1/N) Σ_a z_{a,t}²（Vol にも Cov にも使える）
```

## estimators

`tsmini/estimators.py`

```text
設定としての推定手順。fit(x) で初めて計算する。
```

### class `Estimator`（ABC を継承）

`@dataclass(frozen=True, repr=False)`

```text
推定の設定だけを持つ。結果は fit が返す。fit が受け取る data は、class ごとに決める
```

#### `fit(*args, **kwargs)`

```text
data から推定した結果を返す
```

### class `RiskEstimator`（Estimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
ボラティリティ・共分散・相関の予測。設定に加えて、補正の手順（steps）を持つ。
horizon：何期先までの予測か。結果の period を (0, horizon) にするだけで、数字（1 期あたり）は変えない
```

フィールドと属性：

```python
steps: tuple = field(default=(), kw_only=True, repr=False)
horizon: int = field(default=1, kw_only=True, repr=False)
```

#### `fit(x: TS, **data) -> TS`

（docstring なし）

### class `VolEstimator`（RiskEstimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
σ_{a,t+1|t} を推定する。
horizon = h の予測では、EWMA の nw_lags を h − 1 にすると、h 期の和の分散として正しい数字になる
```

フィールドと属性：

```python
vol: EWMA = EWMA(84)
```

#### `vra(**kw) -> 'VolEstimator'`

（docstring なし）

### class `CovEstimator`（RiskEstimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
F_ij = σ_i C_ij σ_j 。σ は vol の EWMA、C は corr の EWMA から作る。
horizon = h の予測では、EWMA の nw_lags を h − 1 にすると、h 期の和の分散として正しい数字になる
```

フィールドと属性：

```python
vol: EWMA = EWMA(84)
corr: EWMA = EWMA(504)
```

#### `vra(**kw) -> 'CovEstimator'`

（docstring なし）

#### `eigen_adjust(**kw) -> 'CovEstimator'`

```text
全期間で固有値調整する（on, n_obs, n_sim, a, seed を渡せる）。
simulation の推定には、この estimator 自身（steps を除く）を使う。
chain の中では時点を絞れない：絞ると返る Cov にその時点しか残らず、後ろの補正（vra など）が
過去の予測を使えなくなるから。時点を絞るときは apply_eigen_adjust(cov, x, estimator, dates=...) を外から呼ぶ
```

### class `CorrEstimator`（RiskEstimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
C_ij を推定する
```

フィールドと属性：

```python
corr: EWMA = EWMA(504)
```

#### `eigen_adjust(**kw) -> 'CorrEstimator'`

```text
相関だけを固有値調整する（dates, n_obs, n_sim, a, seed を渡せる）
```

## regression

`tsmini/regression.py`

```text
回帰：時系列回帰（系列ごと）と、クロスセクション回帰（時点ごと）。
```

### class `TimeSeriesFit`

`@dataclass(frozen=True)`

```text
時系列回帰の結果（a は系列、k はファクター）。係数は全期間で 1 つ。
resid も全期間の係数で作るので、先の data を含む（過去の予測の評価には使えない）
```

フィールドと属性：

```python
alpha: pd.Series                                           # a : 1 期あたり
beta: pd.DataFrame                                         # a × k
tstats: pd.DataFrame                                       # a × (alpha, k)
resid: Increment                                           # y と同じ型
```

### class `TimeSeriesRegression`（Estimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
系列 a ごとに y_{a,t} = α_a + β_ak f_{k,t} + ε_{a,t}
t 値は Newey–West（Bartlett weight）。nw_lags = 0 なら、不均一分散だけを考慮する
```

フィールドと属性：

```python
nw_lags: int = 0
```

#### `fit(y: Increment, factors: TS | None = None) -> TimeSeriesFit`

```text
factors を省くと定数項だけの回帰（alpha は平均、tstats は平均の t 値）
```

### class `CrossSection`

`@dataclass(frozen=True)`

```text
全時点の、時点ごとの回帰。g_t = A_t r_t、残差は r_t − X_t g_t（a は系列、k は説明変数）。
回帰に使わないマス（ok が False）は、X と A を 0 にしてある
```

フィールドと属性：

```python
index: pd.Index
names: list
factors: list
R: np.ndarray                                              # t × a
X: np.ndarray                                              # t × a × k
A: np.ndarray                                              # t × k × a
ok: np.ndarray                                             # t × a : その時点の回帰に使う系列
done: np.ndarray                                           # t : 係数が決まった時点
```

#### `coef(R: np.ndarray) -> np.ndarray`

```text
t × a の R（使わないマスは何でもよい）→ t × k の係数
```

#### `resid(R: np.ndarray) -> np.ndarray`

```text
t × a の R → 同じ回帰の残差（使わないマスは NaN）
```

### class `CrossSectionalFit`

`@dataclass(frozen=True)`

```text
クロスセクション回帰の結果。どちらも y と同じ型・同じ period
```

フィールドと属性：

```python
coef: Increment                                            # t × k : ファクターリターン g_{k,t}
resid: Increment                                           # t × a : 回帰に使わなかった系列は NaN
```

### class `CrossSectionalRegression`（Estimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
時点 t ごとに y_{a,t} = X_{ak,t-1} g_{k,t} + ε_{a,t}（exposure は期間の初めに分かっていたもの）
intercept = True なら定数項 "const" を足す。業種 dummy のように、足すと 1 になる exposure があるときは False にする
（True のままでも回帰はでき、残差は同じ。ただ定数項と業種の係数は共線で決まらず、そのままでは読めない）
（市場と、業種の市場との差に分けるときは、結果を split_market に渡す）。
weights（t × a の TS）を渡すと重み付き回帰。exposure と同じく、期間の初めに分かっていた値を使う（例：時価総額の平方根）。
first：2 段階で回帰するときに、先に回帰する説明変数の名前（定数項があれば、定数項も 1 段目）。
時点ごとに、1 段目の説明変数だけで回帰し、その残差を残りの説明変数で回帰する（どちらも同じ weights）。
残りの説明変数の係数は、1 段目の説明変数を除いた回帰ではないので、全部を一度に入れた回帰とは係数も残差も違う。
空（既定）なら、全部を一度に回帰する
```

フィールドと属性：

```python
intercept: bool = True
first: tuple = ()
```

#### `solve(Z: np.ndarray, w: np.ndarray | None, factors: list) -> tuple[np.ndarray | None, bool]`

```text
1 時点の回帰：Z（系列 n × 説明変数 k、design の並び）→ (A_kn か None、共線か)。係数は g = A r。
first があれば 2 段階：g₁ = A₁ r、g₂ = A₂ (r − Z₁ g₁)
```

#### `design(X: pd.DataFrame, exposure: Exposure, names: list) -> tuple[np.ndarray, list]`

```text
exposure と同じ columns の X（t × (a, k)）を、説明変数 X_tak（定数項を含む）とその名前にする
```

#### `inputs(y: Increment, exposure: Exposure, weights: TS | None = None)`

```text
y、exposure、weights を並べる → (時点, 系列の名前, 説明変数の名前, R_ta, X_tak, W_ta か None)
```

#### `cross_section(y: Increment, exposure: Exposure, weights: TS | None = None) -> CrossSection`

```text
時点ごとの回帰を作る。y、exposure、weights が NaN の系列は、その時点の回帰から外す
```

#### `fit(y: Increment, exposure: Exposure, weights: TS | None = None) -> CrossSectionalFit`

```text
回帰できない時点（系列の数が、exposure の張る次元以下）は返さない
```

### `split_market(fit: CrossSectionalFit, y: Increment, exposure: Exposure, industries, cap: TS | None = None) -> CrossSectionalFit`

```text
業種 dummy（各系列で足すと 1）を入れた、intercept=False のクロスセクション回帰の結果 fit と、
その回帰に渡した y、exposure を受け取り、
業種の係数 h_j を、市場 m = Σ_j c_j h_j / Σ_j c_j と、業種の市場との差 g_j = h_j − m に分ける（Σ_j c_j g_j = 0）。
c_j は、その時点の回帰に使った系列のうち、業種 j の系列の cap の和（cap を渡さなければ系列の数。cap が NaN の系列は数えない）。
cap は exposure と同じく期間の初めに分かっていた値（例：時価総額）。業種以外の係数と残差は変えない。
定数項と業種を両方入れ、Σ_j c_j g_j = 0 の制約で解いた回帰と同じ答えになる。
その時点に系列が 1 つも無い業種は、g_j = 0
```

## factor

`tsmini/factor.py`

```text
ファクターリスクモデル：クロスセクション回帰から、銘柄の多い共分散を作る。
```

### class `FactorCovEstimator`（RiskEstimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
F_ij = X_ik G_kl X_jl + δ_ij s_i²。fit(x, exposure=...) で使う
G_kl：回帰で取り出したファクターリターンの共分散（factor で推定）、s_i：残差のボラティリティ（specific で推定）
回帰に重みを付けるときは fit(x, exposure=..., weights=...)
固有値調整は、factor=CovEstimator().eigen_adjust() のように、ファクターの共分散に付ける
```

フィールドと属性：

```python
factor: CovEstimator = CovEstimator()
specific: VolEstimator = VolEstimator()
regression: CrossSectionalRegression = CrossSectionalRegression()
```

#### `vra(**kw) -> 'FactorCovEstimator'`

（docstring なし）

## mosaic

`tsmini/mosaic.py`

```text
モザイク検定：ファクターモデルの残差に、系列にまたがる共通の動きが残っていないかを調べる。

r_{at} = Σ_k X_{ak} f_{kt} + ε_{at} について
  H0：ε_{at} は系列の間で独立。block（短い期間）の中では、各系列の ε の分布は変わらない
  H1：系列にまたがる共通の動き（足りないファクター）が ε に残っている
block × 系列のグループ（タイル）ごとに回帰し、タイルの中で日を並べ替えて null 分布を作る。
```

### class `MMC`

`@dataclass(frozen=True)`

```text
ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関の平均（mean maximum correlation）
```

#### `__call__(E: np.ndarray) -> float`

（docstring なし）

### class `QMC`

`@dataclass(frozen=True)`

```text
ε / (σ̂_a ŝ_t) の、各系列とほかの系列との最大の絶対相関の、quantile 分位点（quantile maximum correlation）。
平均（MMC）では薄まる、少数の系列のかたまりに強い。系列の 1 − quantile より多くが、
強く連動するかたまりに入っていると、統計量が大きくなる
```

フィールドと属性：

```python
quantile: float = 0.99
```

#### `__call__(E: np.ndarray) -> float`

（docstring なし）

### class `MaxEig`

`@dataclass(frozen=True)`

```text
ε / (σ̂_a ŝ_t) の第 1 主成分が説明する割合 λ_max / Σλ
```

#### `__call__(E: np.ndarray) -> float`

（docstring なし）

### class `SparsePCAR2`

`@dataclass(frozen=True)`

```text
ε / (σ̂_a ŝ_t) を、sparse PCA の n_components 個の成分で説明できる割合 R²
```

フィールドと属性：

```python
n_components: int = 1
alpha: float = 1.0
```

#### `__call__(E: np.ndarray) -> float`

（docstring なし）

### class `VarianceRatio`

`@dataclass(frozen=True, repr=False, eq=False)`

```text
決めた portfolio w の、残差のリスクの倍率 b² = Σ_t (Σ_a w_a ε_{at} / ŝ_t)² / Σ_t Σ_a w_a² (ε_{at} / ŝ_t)²
（ŝ_t：その日の大きさ。全系列に共通のボラティリティの変動を取り除く）。
portfolio の残差の分散が、系列が独立なとき（個別リスクの和）の何倍か。独立なら 1 のまわり。
weights：系列の名前を index にした Series（portfolio 1 本）か DataFrame（列ごとに 1 本）。
統計量は、portfolio ごとの b² の最大（モザイク検定では、並べ替えでも最大を取るので、本数の分の補正も正確）。
portfolio ごとの値は ratios。
w は検定する期間とは別の期間で決める（同じ期間の残差で選んだ portfolio は、ノイズだけでも b² が大きく出る）。
w に無い系列の重みは 0。行列（日 × 系列）を渡すときは、列の並びが w と同じ。
DataFrame や Increment を渡すと系列の名前で合わせ、MosaicTest では align で合わせる
```

フィールドと属性：

```python
weights: pd.Series | pd.DataFrame
```

#### `align(names) -> VarianceRatio`

```text
系列の並びを names に合わせる（w に無い系列は 0）
```

#### `ratios(E) -> np.ndarray | pd.Series`

```text
portfolio ごとの b²（DataFrame や Increment を渡すと、portfolio の名前を index にした Series）
```

#### `__call__(E) -> float`

（docstring なし）

### `principal_portfolios(resid: Increment, exposure: Exposure, n: int = 1, intercept: bool = True, n_names: int | None = None) -> pd.DataFrame`

```text
resid の期間で、残差のリスクの倍率 b²（VarianceRatio）が大きい、ファクター中立な portfolio を上位 n 本。
中立：resid の最後の日に分かっている exposure X について X′w = 0。intercept なら Σ_a w_a = 0 も
（exposure に定数の列がもうあれば、False でよい。入れても結果は同じ）。
b² が最大の中立な portfolio は、z = ε / (σ̂_a ŝ_t) の、X′(v / σ̂) = 0 の中での第 1 主成分 v から w = v / σ̂。
2 本目からは、それまでの v と直交する中で最大のもの。
n_names：portfolio ごとに |w_a σ̂_a| の大きい n_names 系列だけを残し、その系列の中で中立にし直す（読みやすくする）。
結果：系列 × n（列は 1, …, n）。各列 Σ_a |w_a| = 1 で、絶対値の最大の重みが正。実質の系列の数は 1 / Σ_a w_a²。
exposure の無い系列と、resid で σ̂ を計算できない系列の重みは 0。
resid は重みなしの回帰で作る（重み付きの回帰の残差には、exposure の方向に見かけの相関がある）
```

### class `TestResult`

`@dataclass(frozen=True)`

```text
残差の検定の結果
```

フィールドと属性：

```python
statistic: float                                           # 実データの S(ε̂)
null: np.ndarray                                           # 並べ替えた残差での S（並べ替えの回数だけ）
pvalue: float                                              # (1 + #{null ≥ statistic}) / (回数 + 1)
resid: Increment                                           # 統計量を計算した残差 ε̂。使わなかったマスは NaN
```

### class `MosaicTest`（Estimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
block 日ごとに、系列をランダムに D = max(2, ⌈N / (group_size × K)⌉) グループに分け（K は説明変数の数）、
タイル（block × グループ）ごとに、その系列だけで回帰して残差を作る。
exposure_at：タイルの回帰に使う exposure と weights。"date"（既定）は各日の値で日ごとに回帰する
（exposure の変化が十分遅ければ、並べ替えはほぼ正確）。"block_start" は block の初めの値を block の中で使う
（残差がタイルの ε だけで決まるので、並べ替えは正確）。
block の途中で欠ける系列は、その block では使わない。タイルの系列で exposure が全部 0 の説明変数は、そのタイルの回帰から外す。
day_scale：その日の大きさ ŝ を計算する範囲。"tile"（既定）は、統計量に渡す前にタイルの中だけで ŝ_{g,t} を
計算して割る（タイルの行は並べ替えでもまとまって動くので、実データと並べ替えで ŝ の意味が同じになる）。
"all" は、統計量の中で全系列から ŝ_t を計算する（並べ替えた行列では別々の日の大きさが混ざる）。
statistic に align(names) があれば、それで系列の並びを合わせてから使う（VarianceRatio など）
```

フィールドと属性：

```python
statistic: object = MMC()
block: int = 10
group_size: int = 5
n_perm: int = 999
seed: int = 0
n_jobs: int = 1
regression: CrossSectionalRegression = CrossSectionalRegression()
day_scale: str = "tile"
exposure_at: str = "date"
```

#### `fit(y: Increment, exposure: Exposure, weights: TS | None = None) -> TestResult`

（docstring なし）

## screen

`tsmini/screen.py`

```text
新しいファクターの判定：ファクターモデルに足りない共通の動きを期間ごとに見つけ、モデルに足すべきかを判定する
（モデルの監視向け）。

分担
  regression  ファクターモデルを推定する（クロスセクション回帰）
  mosaic      残差に共通の動きが残っているかを検定する（その期間の中で、有無だけ）
  screen      その動きが何で、どのくらい大きく、続いているかを評価し、期間ごとに red / amber / green を付ける

部品（単体でも使える）
  eigen_factor       残差 → 固有ファクター（第 1 主成分の loading、exposure、return）       何か
  explanatory_gain   新しい exposure を足したときの R² の上昇と、既存の説明変数を抜いたときの減少   どのくらい大きいか
  cosine_similarity  2 つの方向の |cos|                                                     続いているか
  sphere_path        方向の並びを球面の座標にする（図のための計算。判定には使わない）
まとめ
  FactorScreen       期間ごとに上の部品を回して判定する。結果は ScreenResult
```

### class `EigenFactor`

`@dataclass(frozen=True)`

```text
固有ファクター：残差の第 1 主成分を、ファクターモデルの 1 本のファクターの形にしたもの。ε_{at} ≈ exposure_a × returns_t。
loading と exposure の index は系列の名前、returns の index は日付。符号は決まらない（FactorScreen は前の期間にそろえる）
```

フィールドと属性：

```python
loading: pd.Series                                         # v_a：z = ε / (σ̂_a ŝ_t) の第 1 主成分（Σ v² = 1）。方向の比較に使う
exposure: pd.Series                                        # x_a = σ̂_a v_a（return の単位の exposure）。説明力の回帰に足す
returns: pd.Series                                         # f_t = Σ_a v_a ε_{at} / σ̂_a（w = v / σ̂ の portfolio の残差 return）
share: float                                               # 第 1 主成分が説明する割合 λ_max / Σλ（MaxEig と同じ値）
```

#### `n_effective -> float`（property）

```text
方向にかかわる実質の系列の数 1 / Σ v_a⁴（全系列に均等なら系列の数、1 系列だけなら 1）。
小さいほど一部の系列に偏った動き（例：あるテーマの銘柄だけ）
```

### `eigen_factor(resid: Increment) -> EigenFactor`

```text
残差から固有ファクターを作る。
resid：回帰の残差（日付 × 系列の Increment。例：CrossSectionalRegression().fit(y, exposure).resid）。
計算：系列ごとの標準偏差 σ̂_a と日ごとの大きさ ŝ_t で割った z = ε / (σ̂_a ŝ_t)（NaN のマスは 0）の、平均を引かない
第 1 主成分 v を取る。exposure は σ̂_a v_a、returns は Σ_a v_a ε_{at} / σ̂_a、share は λ_max / Σλ。
符号は、絶対値の最大の要素が正になるようにそろえる。σ̂_a を計算できない系列の loading と exposure は 0。
注意：残差は重みなしの回帰で作る（重み付きの回帰の残差には、exposure の方向に見かけの相関が出る）
```

### `cosine_similarity(a: pd.Series, b: pd.Series) -> float`

```text
2 つの方向（系列の名前が index の Series）の |cos|。0 以上 1 以下。
系列の名前で合わせ、片方にしか無い系列は 0 とする。固有ベクトルの符号は決まらないので絶対値を取る。
目安：ノイズだけの方向どうしは、およそ 1/√（実質の系列の数）。どちらかの長さが 0 なら ValueError
```

### class `ExplanatoryGain`

`@dataclass(frozen=True)`

```text
explanatory_gain の結果。新しいファクターを足したときの説明力の上昇と、既存の説明変数を 1 つ抜いたときの減少。
どちらも R² の差（0.01 = 1 パーセントポイント）
```

フィールドと属性：

```python
gain: float                                                # R²（既存 ＋ 新） − R²（既存）
drops: pd.Series                                           # index は説明変数の名前：R²（既存） − R²（既存 − k）
```

#### `median_drop -> float`（property）

```text
drops の中央値（典型的な既存の説明変数 1 つ分の説明力）
```

#### `material -> bool`（property）

```text
上昇が、既存の説明変数を抜いたときの減少の中央値を超えるか
```

### `explanatory_gain(y: Increment, exposure: Exposure, new: pd.Series, weights: TS | None = None, regression: CrossSectionalRegression = CrossSectionalRegression(), compare_with=None) -> ExplanatoryGain`

```text
新しいファクターの説明力を、既存の説明変数と同じ物差しで測る。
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
時間：回帰を (compare_with の数 + 2) 回する
```

### class `ScreenResult`

`@dataclass(frozen=True)`

```text
FactorScreen の結果。どの表も、行の index は期間の最後の日（"end"）で、時間の順。
table の列：
  start, days              期間の最初の日と日数
  pvalue, significant      検定の p 値と、p ≤ alpha か（共通の動きがあるか）
  share, n_effective       固有ファクターの λ_max / Σλ と、実質の系列の数（EigenFactor）
  cos                      前の期間の固有ファクターとの |cos|（最初の期間は NaN）
  gain_previous            前の期間の固有ファクターの exposure を足したときの R² の上昇（最初の期間は NaN）
  gain_current             その期間の固有ファクターの exposure を足したときの R² の上昇
  median_drop              compare_with の説明変数を 1 つ抜いたときの R² の減少の中央値
  important                重要か（判定は FactorScreen の gain_from による）
  status                   "red" / "amber" / "green"（FactorScreen を参照）
R² の差は 0.01 = 1 パーセントポイント
```

フィールドと属性：

```python
table: pd.DataFrame                                        # 期間 × 上の列
factors: dict                                              # 期間の最後の日 → EigenFactor（符号は前の期間にそろえてある）
drops: pd.DataFrame                                        # 期間 × compare_with の説明変数：抜いたときの R² の減少
tests: dict = field(default_factory=dict)                  # 期間の最後の日 → 検定の結果 TestResult（null 分布も）
gain_from: str = "previous"                                # important をどちらの上昇で判定したか（FactorScreen と同じ）
```

#### `important -> pd.DataFrame`（property）

```text
table のうち、重要（status が red）の期間の行
```

#### `loadings -> pd.DataFrame`（property）

```text
系列 × 期間：期間ごとの固有ファクターの loading（片方にしか無い系列は NaN。plot_sphere_path に渡せる）
```

### class `FactorScreen`（Estimator を継承）

`@dataclass(frozen=True, repr=False)`

```text
ファクターモデルに足りない共通の動きを期間ごとに見つけ、モデルに足すべきかを red / amber / green で判定する。

使い方
  test = MosaicTest(statistic=MaxEig(), regression=CrossSectionalRegression(intercept=False))
  res = FactorScreen(test=test, compare_with=["value", "size", "momentum"]).fit(ret, exposure, weights)
  res.table["status"]   # 期間ごとの red / amber / green

引数
  months        期間の長さ（12 を割り切る月の数）。暦で区切る（6 なら 1〜6 月と 7〜12 月）
  test          残差に共通の動きがあるかの検定（既定は MaxEig のモザイク検定）。test.regression を、検定、
                固有ファクター、説明力のすべてで使う
  alpha         有意水準（p ≤ alpha で significant）
  compare_with  説明力の物差しにする既存の説明変数の名前（既定の None は全部。全系列に効くスタイルだけを推奨）
  gain_from     重要の判定に使う上昇。"previous"（既定）か "current"
  threshold     前の期間との |cos| の下限。"current" では必須、"previous" でも渡せば条件に足す

期間ごとの手順（fit）
  1. 検定：test で p 値を出し、significant = p ≤ alpha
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

返り値：ScreenResult（列の意味はそちら）。
時間：期間ごとに、検定 1 回と、回帰を (compare_with の数 + 3) 回
```

フィールドと属性：

```python
months: int = 6
test: MosaicTest = field(default_factory=lambda: MosaicTest(statistic=MaxEig()))
alpha: float = 0.05
compare_with: tuple | None = None
gain_from: str = "previous"
threshold: float | None = None
```

#### `fit(y: Increment, exposure: Exposure, weights: TS | None = None) -> ScreenResult`

（docstring なし）

### `sphere_path(vectors: dict | pd.DataFrame) -> pd.DataFrame`

```text
方向の並びを、球面の上の点にする（plot_sphere_path が使う、図のための計算。判定には使わない）。
vectors：{ラベル: 系列の名前が index の Series}（並びは時間の順）か、系列 × ラベル の DataFrame
（例：ScreenResult.loadings）。片方にしか無い系列は 0。
計算：各方向を長さ 1 にし、符号を前の方向との cos が 0 以上になるように順にそろえる。全部の方向を並べた行列
（ラベル × 系列）の、平均を引かない主成分の上位 3 本に射影し、長さ 1 に直す。
返り値：ラベル × [x, y, z, captured] の DataFrame。captured は、もとの方向（長さ 1）のうち 3 本の主成分で
表せる長さ（1 に近いほど、球面の上の角度が実際の角度に近い）
```

## explore

`tsmini/explore.py`

```text
探索的データ分析の計算。図は plot にある。
```

### `acf(x: TS, lags: int = 40) -> pd.DataFrame`

```text
Δ × a : 自己相関 ρ_a(Δ) = Σ_t d_{t,a} d_{t−Δ,a} / Σ_t d_{t,a}²（d は平均を引いた x）
```

### `acf_null_var(x: TS, lags: int = 40) -> pd.DataFrame`

```text
Δ × a : 本当の自己相関が 0 のときの、ρ_a(Δ) の分散。
1/T と違い、ボラティリティが変動しても正しい
```

### `variance_ratio(x: Increment, horizon: int = 63) -> pd.DataFrame`

```text
h × a : h 期の和の分散 ÷ (h × 1 期の分散) = 1 + 2 Σ_{Δ<h} (1 − Δ/h) ρ_a(Δ)
1 なら、リスクは √h で伸びる。EWMA の nw_lags = h − 1 は、この比の分だけ分散を補正する
```

### `variance_ratio_null_var(x: Increment, horizon: int = 63) -> pd.DataFrame`

```text
h × a : 本当の自己相関が 0 のときの、variance_ratio の分散（Lo–MacKinlay）
```

### `cross_corr(x: TS, lag: int = 0) -> pd.DataFrame`

```text
a × b : 系列 a と、lag 期前の系列 b の相関。lag = 0 なら普通の相関行列
```

### `cross_corr_null_var(x: TS, lag: int = 0) -> pd.DataFrame`

```text
a × b : 本当の相関が 0 のときの、cross_corr の分散（ボラティリティが変動しても正しい）
```

### `qq(x: TS) -> pd.DataFrame`

```text
標準正規の分位点 × a : 小さい順に並べた x。x が標準正規なら、値は index と同じになる
```

## plot

`tsmini/plot.py`

```text
探索的データ分析の図。計算は explore にある。matplotlib は図を描くときだけ使う。
図の中の文字は、日本語フォントが無くても読めるように英語にする。
```

### `plot_acf(x: TS, lags: int = 40, names: list | None = None)`

```text
系列ごとに、x の自己相関（左）と |x| の自己相関（右）を描く。axes を返す。
左が帯から出る → 系列相関がある。右が長く残る → ボラティリティの変動が長く続く
```

### `plot_variance_ratio(x: Increment, horizon: int = 63, names: list | None = None)`

```text
系列ごとに variance_ratio を描く。axes を返す。
1 より上 → 期間を延ばすと、リスクが √h より速く増える（下なら遅い）
```

### `plot_qq(x: Increment, forecast: Forecast | None = None, names: list | None = None)`

```text
系列ごとに、正規分布との QQ プロットを描く。axes を返す。
青：x を全期間の標準偏差で割ったもの。オレンジ：x を予測ボラティリティで割ったもの（どちらも同じ時点）。
オレンジが線に乗る → 裾の厚さは、ボラティリティの変動で説明できる。forecast を省くと VolEstimator() で予測する
```

### `plot_corr(x: TS)`

```text
相関行列を、似た系列が隣になるように並べて描く。ax を返す
```

### `plot_lead_lag(x: TS, lag: int = 1)`

```text
行の系列と、lag 期前の列の系列の相関を描く。ax を返す。
色が付くのは、本当の相関が 0 なら 95% の確率で収まる範囲から出たマスだけ（偶然でも、全体の約 5% は色が付く）
```

### `plot_sphere_path(vectors: dict | pd.DataFrame, highlight: list | None = None, connect: list | None = None, dim: list | None = None)`

```text
方向（例：期間ごとの固有ファクターの loading）が時間とともにどう動くかを、球面の上の点と線で描く。ax を返す。
vectors：sphere_path と同じ（例：ScreenResult.loadings）。点の位置は sphere_path の x, y, z。
近い点ほど方向が似ていて、線（大円の弧）は時間の順。最初の点は輪で囲む。
highlight：オレンジにする点のラベル（例：list(res.important.index)）。
connect：前の点と線で結ぶ点のラベル（既定の None は全部。例：同じファクターが続いている期間）。
dim：白抜きのグレーにする点のラベル（例：検定で有意でない期間）。
タイトルの captured（主成分 3 本で表せる長さの最小）が 1 より小さいほど、球面の上の角度は実際の角度からずれる
（数字は cosine_similarity で確かめる）
```

## simulate

`tsmini/simulate.py`

```text
ダミーデータの生成（test と example 用）。seed で再現できる。
ボラティリティ・期待リターンは年率で指定し、data は1期あたりで返す。
```

### `regime_path(T: int, regimes: list[tuple[int, int, float]]) -> np.ndarray`

```text
ボラティリティの倍率 m_t。regimes = [(開始行, 終了行, 倍率), ...]
```

### `sv_path(T: int, halflife: float = 60, vol_of_vol: float = 0.4, seed: int = 0) -> np.ndarray`

```text
ボラティリティの倍率 m_t。ln m_t が平均に戻りながらゆっくり揺れる（<m_t²> = 1）
```

### `simulate_returns(T: int = 1000, N: int = 5, vol=0.2, mu=0.0, corr=0.3, ar: float = 0.0, vol_path: np.ndarray | None = None, tail_df: float | None = None, freq: str = 'D', start='2015-01-01', names: list | None = None, seed: int = 0) -> SimpleReturn`

```text
r_{a,t} = μ_a/P + (σ_a/√P) m_t z_{a,t}（P = 1年あたりの期数）
vol, mu は年率（数 or 長さ N）。corr は数 or N×N。ar は時間方向の AR(1) 係数。
tail_df（> 2）を渡すと、裾の厚い t 分布になる（小さいほど急変動が多い）。
```

### `simulate_changes(T: int = 240, N: int = 3, vol=1.0, mu=0.0, corr=0.3, ar: float = 0.3, season: float = 0.0, jumps: list[tuple[int, float]] = (), freq: str = 'M', start='2005-01-01', names: list | None = None, seed: int = 0) -> Change`

```text
マクロ系列（雇用者数など）の変化幅。simulate_returns に、1年周期の季節性と突発的な変化を足す。
season と jumps = [(行, 大きさ), ...] の大きさは、1期あたりの標準偏差の何倍か。
```

### `simulate_arma(T: int = 1000, N: int = 3, ar=(0.5,), ma=(), vol=0.2, corr=0.3, freq: str = 'D', start='2015-01-01', names: list | None = None, seed: int = 0) -> Change`

```text
x_t = Σ_k A_k x_{t−k} + e_t + Σ_k M_k e_{t−k}（k = 1, 2, ...）
ar = [A_1, A_2, ...]、ma = [M_1, ...]。係数が数なら ARMA、N×N の行列なら VAR / VARMA。
vol, corr は shock e_t のもの（vol は年率）。
```

### `simulate_garch(T: int = 1000, N: int = 5, vol=0.2, corr=0.3, alpha: float = 0.08, beta: float = 0.9, gamma: float = 0.0, dcc: tuple[float, float] | None = None, tail_df: float | None = None, truth: bool = False, freq: str = 'D', start='2015-01-01', names: list | None = None, seed: int = 0)`

```text
GARCH(1,1)：h_{a,t+1} = ω_a + (α + γ [r_{a,t} < 0]) r_{a,t}² + β h_{a,t}（長期の平均は vol²）
gamma > 0：下落のあとにボラティリティが上がりやすい（GJR）。
dcc=None：相関は一定（CCC）。dcc=(a, b)：相関も動く（DCC）。Q_{t+1} = (1−a−b) corr + a z_t z_t' + b Q_t
truth=True なら、(return, 真の共分散 Cov) を返す。
```

### `simulate_bekk(T: int = 1000, N: int = 5, vol=0.2, corr=0.3, A=0.25, B=0.95, tail_df: float | None = None, truth: bool = False, freq: str = 'D', start='2015-01-01', names: list | None = None, seed: int = 0)`

```text
BEKK(1,1)：H_{t+1} = W + A' r_t r_t' A + B' H_t B（長期の平均は vol と corr で決まる共分散）
A, B は数か N×N の行列。行列なら、ある系列の動きが別の系列のボラティリティに伝わる。
truth=True なら、(return, 真の共分散 Cov) を返す。
```
