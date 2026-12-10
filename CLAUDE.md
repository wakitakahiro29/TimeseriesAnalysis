# tsmini

- 設計の原則は `tsmini/README.md` の 2 章にある。コードを変える前に読む
- テスト（リポジトリの一番上で）：`.venv/bin/python -m pytest -q tsmini/tests`
- 日付を自分で `shift` しない。ずらしは `period` と `realize` に任せる
- `Estimator` と `TS` は汎用に保つ。リスク固有の機能は `RiskEstimator` 以下に置く
- 本体の依存は numpy、pandas、scipy、scikit-learn。matplotlib は `plot.py` の中だけで使う
- 機能を足したら、テストと README も更新する
- docstring を変えたら `.venv/bin/python tsmini/scripts/docstrings.py` で `tsmini/docstring.md` を作り直す
- notebook は実行済みで保存し、本文の数字を結果に合わせる
- コミットは `main` に直接してよい。プッシュは頼まれたときだけ
