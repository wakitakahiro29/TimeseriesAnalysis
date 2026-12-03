# tsmini

- 設計の原則は `tsmini/README.md` の 2 章にある。コードを変える前に読む
- テスト：`cd tsmini && ../.venv/bin/python -B -m pytest -q -p no:cacheprovider`（`-B` は、git に入っている `.pyc` を書き換えないため）
- 日付を自分で `shift` しない。ずらしは `period` と `realize` に任せる
- `Estimator` と `TS` は汎用に保つ。リスク固有の機能は `RiskEstimator` 以下に置く
- 本体の依存は numpy と pandas だけ。matplotlib は `plot.py` の中だけで使う
- 機能を足したら、テストと README も更新する
- notebook は実行済みで保存し、本文の数字を結果に合わせる
- コミットは `main` に直接してよい。プッシュは頼まれたときだけ
