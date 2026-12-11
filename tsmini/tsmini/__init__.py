"""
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
"""

from .adjust import apply_eigen_adjust, apply_vra
from .core import TS, Dimensionless
from .estimators import CorrEstimator, CovEstimator, Estimator, RiskEstimator, VolEstimator
from .evaluation import bias, qlike, qlike_loss, standardize
from .ewma import EWMA
from .explore import (acf, acf_null_var, cross_corr, cross_corr_null_var, qq, variance_ratio,
                      variance_ratio_null_var)
from .factor import FactorCovEstimator
from .matrix import Corr, Cov, Exposure, FactorCov, MatrixTS
from .mosaic import MMC, QMC, MaxEig, MosaicTest, SparsePCAR2, TestResult, VarianceRatio, principal_portfolios
from .plot import plot_acf, plot_corr, plot_lead_lag, plot_qq, plot_sphere_path, plot_variance_ratio
from .screen import (EigenFactor, ExplanatoryGain, FactorScreen, ScreenResult, cosine_similarity,
                     eigen_factor, explanatory_gain, sphere_path)
from .regression import (CrossSection, CrossSectionalFit, CrossSectionalRegression, TimeSeriesFit,
                         TimeSeriesRegression, split_market)
from .series import Change, Increment, Position, SimpleReturn, Vol, horizon_sum
from .simulate import (regime_path, simulate_arma, simulate_bekk, simulate_changes, simulate_garch,
                       simulate_returns, sv_path)
from .timeline import PERIODS_PER_YEAR, asof, month_ends, periods_per_year, realize

__all__ = [
    "TS", "Dimensionless",
    "Position", "Increment", "Change", "SimpleReturn", "horizon_sum",
    "Vol", "MatrixTS", "Cov", "Corr", "Exposure", "FactorCov",
    "EWMA", "Estimator", "RiskEstimator", "VolEstimator", "CovEstimator", "CorrEstimator",
    "FactorCovEstimator",
    "MosaicTest", "TestResult", "MMC", "QMC", "MaxEig", "SparsePCAR2", "VarianceRatio", "principal_portfolios",
    "TimeSeriesRegression", "TimeSeriesFit", "CrossSectionalRegression", "CrossSectionalFit", "CrossSection",
    "split_market",
    "FactorScreen", "ScreenResult", "EigenFactor", "ExplanatoryGain", "eigen_factor", "cosine_similarity",
    "explanatory_gain", "sphere_path",
    "standardize", "bias", "qlike", "qlike_loss",
    "apply_vra", "apply_eigen_adjust",
    "acf", "acf_null_var", "variance_ratio", "variance_ratio_null_var", "cross_corr", "cross_corr_null_var", "qq",
    "plot_acf", "plot_variance_ratio", "plot_qq", "plot_corr", "plot_lead_lag", "plot_sphere_path",
    "simulate_returns", "simulate_changes", "simulate_arma", "simulate_garch", "simulate_bekk",
    "regime_path", "sv_path",
    "PERIODS_PER_YEAR", "periods_per_year", "asof", "realize", "month_ends",
]
