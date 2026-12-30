# boatrace_predictor

6艇レースの3連単 **120通りの確率** を場ごとに推定します。LightGBM で1着、1着を条件とした2着、1・2着を条件とした3着を順に予測し、3つの確率を掛け合わせます。既定は大村（24）。多摩川（05）はローカルで学習・検証し、予測専用の台帳を使います。

予測の基準は締切5分前です。過去のデータで学習するときは後日取得した行も使えるため、評価結果を読むときは [データの取得時点](#データの取得時点) を確認してください。

| 目的 | 必要なもの | 手順 |
|---|---|---|
| 学習から評価までの動作を確認する | Python 3.13、uv | [サンプルデータで動作確認](#サンプルデータで動作確認) |
| 特徴量や購入条件を比較する | 保存済みのデータ、JupyterLab | [ノートブックで実験](#ノートブックで実験) |
| モデルを学習して1レースを予測する | 収集済みの MySQL、Docker Compose | [CLI で学習・評価・予測](#cli-で学習評価予測) |
| 当日の予測と仮想購入の精算を自動化する | 登録用モデル、収集環境、Docker Compose | [大村の仮想購入と予測配信](docs/paper.md) |

## サンプルデータで動作確認

リポジトリ直下で実行します。実データや MySQL への接続は不要です。

```sh
uv run --locked boatrace-predictor --help
uv run --locked pytest -q tests/integration
```

統合テストでは、合成データを使って学習・評価の一連の処理、保存したモデルの再読み込み、120通りの確率、予測時点より後のデータが特徴量に混ざらないことを確認します。実レースでの精度や収益性は別途検証が必要です。

## ノートブックで実験

Mac では [Jupyter.command](Jupyter.command) をダブルクリックします。ターミナルからも起動できます。

```sh
uv run --locked --group notebook jupyter lab notebooks/01_omura.ipynb
```

**データとモデルは Git 管理外です。** [01 大村](notebooks/01_omura.ipynb) の「実験設定」で次の保存先を確認し、**Run → Run All Cells** を実行します。MySQL には接続しません。

- `DATASET` には `entries.parquet`、`features.parquet`、`races.parquet` があるディレクトリを指定します。既定の `None` では自動選択します。v006 では `start_timing_labels.parquet` も必要です。
- `PAYOUTS` には確定払戻の CSV を指定します。必要な列は `race_id`、`race_date`、`combination`、`amount_yen`、`refund_entries`、`fetch_id` です。

初期設定では v008 を学習し、2025年の検証と2026年1〜11月のテストを実行します。モデル、予測、指標、購入明細は `artifacts/notebooks/experiments/<モデル>/<実行ID>/` に保存されます。

| ノート | できること |
|---|---|
| [02 特徴量重要度](notebooks/02_importance.ipynb) | 保存済みモデルで着順別の重要度を確認する。過去の実行は `RUN` で選択 |
| [03 特徴量選択](notebooks/03_feature_selection.ipynb) | 使う列を手動で選び、精度と仮想収支を比較する |
| [04 特徴量探索](notebooks/04_feature_search.ipynb) | 選んだ列の組み合わせを自動で試し、全列を使う場合と比較する |
| [05 投票比較](notebooks/05_vote_comparison.ipynb) | 8モデルの予測が何票一致したら購入するかを変えて収支を比較する |
| [06 投票条件探索](notebooks/06_vote_search.ipynb) | 一致数と予測確率の範囲を2025年で探索し、候補を2026年で確認する |
| [07 多摩川の学習](notebooks/07_tamagawa.ipynb) | 基準モデル、特徴量別の比較、派生8列の全256通りを順に実行 |
| [08 多摩川と大村の比較](notebooks/08_tamagawa_evaluation.ipynb) | 8モデルと仮想購入条件を固定し、翌年の予測精度・収支と締切前の入力を確認 |
| [09 多摩川の年別検証](notebooks/09_tamagawa_rolling.ipynb) | 年ごとに学習し直し、出走表だけを使う別モデルの予測も再現 |
| [10 多摩川の追加検証](notebooks/10_tamagawa_forward.ipynb) | 締切前の取得状況を確認し、着順別の確率補正・1着専用モデル・両場で共通の購入条件を検証 |
| [11 大村・多摩川の入力比較](notebooks/11_input_coverage.ipynb) | 両場の固定版の入力列と、同じ2日間の締切5分前の展示・気象の取得状況を確認 |

多摩川は **07 → 08 → 09 → 10** の順で実行します。各ノートの冒頭で指定したローカルの履歴と確定払戻、大村の固定版モデルが必要です。試行結果は `artifacts/notebooks/venues/05/jupyter/`、起動用のモデルは `artifacts/paper/venues/05/` に保存します。選定済みの構成が変わる場合は別の保存先を指定してください。ノートの実行で常駐処理や配信は始まりません。[多摩川の起動準備](docs/paper.md#多摩川の起動準備)も参照してください。

05・06 は別途、v011 の試行 244、220、199、49、227、255、214、69 の保存済み予測を使います。各試行の `artifacts/v011_grid/experiments/v011_derived/grid_NNN/` に `validation.parquet` と `test.parquet` が必要です。

## CLI で学習・評価・予測

### 1. 収集用 MySQL に接続する

データ収集は `boatrace_crawler` が担当します。予測側は収集テーブルを読み取り専用で参照します。既存の MySQL と同じ Docker ネットワークに接続する例です。

```sh
# .env がない場合だけ作成
test -f .env || cp .env.example .env
```

[.env.example](.env.example) を参考に、`.env` の `DOCKER_NETWORK` を MySQL が参加するネットワーク名に合わせます。`DB_HOST`、`DB_PORT`、`DB_NAME` と読み取り専用の `DB_USER`、`DB_PASSWORD` を設定してください。認証情報は Git に含めません。

```sh
docker compose build predictor
docker compose run --rm predictor db-check
docker compose run --rm predictor fetch-day --stadium 24
```

`fetch-day` は日付を省略すると、その場の最新の開催日を取得します。特定の日を調べるには `--date YYYY-MM-DD` を追加します。

<details>
<summary>別の端末からミニPCの MySQL に接続する場合</summary>

SSH の接続先を `home-server` として登録済みなら、別のターミナルでトンネルを開いておきます。

```sh
ssh -N -L 13306:127.0.0.1:3306 home-server
```

ホスト側の `.env` に次の値を設定し、接続先のデータベース名と認証情報を指定します。

```dotenv
DB_HOST=127.0.0.1
DB_PORT=13306
DATA_DIR=./data
ARTIFACT_DIR=./artifacts
```

接続確認は `uv run --locked boatrace-predictor db-check` で行います。以降も `docker compose run --rm predictor` の部分を `uv run --locked boatrace-predictor` に置き換えてホスト上で実行します。

</details>

### 2. 学習できるデータがあるか確認する

[大村のベースライン設定](configs/experiments/v001_baseline.yaml) では、2022〜2024年を学習、2025年を検証、2026年1〜11月をテストに使います。

```sh
CONFIG=configs/experiments/v001_baseline.yaml
docker compose run --rm predictor preflight --config "$CONFIG"
```

`ready_to_train=false` の場合は、出力された不足テーブル、対象期間、正解ラベルの件数、取得時点を確認します。学習期間にラベル付きの対象レースがなければ学習は始まりません。検証・テスト期間の件数も個別に確認してください。

### 3. 学習して検証期間を採点する

```sh
docker compose run --rm predictor train --config "$CONFIG"
```

出力の `run_id=` に続く値を、同じターミナルで次の `RUN_ID` に設定します。

```sh
RUN_ID='ここを学習時の実行IDに置き換える'
docker compose run --rm predictor evaluate --experiment v001_baseline \
  --run-id "$RUN_ID" --config "$CONFIG" --split validation
```

結果は `artifacts/experiments/v001_baseline/<実行ID>/` に保存されます。

| ファイル | 確認する内容 |
|---|---|
| `config.yaml`、`metadata.json` | 学習時の設定とデータの取得条件 |
| `metrics.json` | 評価対象の件数、LogLoss、的中率、精算結果 |
| `predictions/validation.parquet` | 検証期間のレースごとの予測 |
| `reports/payouts.csv` | 確定払戻による精算明細 |

特徴量や購入条件を決めたら、同じコマンドの `--split validation` を `--split test` に変更します。**同じ実行IDで再評価すると `metrics.json` は上書きされます。** 両期間の指標を比較する場合は先に検証結果を別名で保存してください。テスト結果を見て条件を変えた場合は、さらに別の期間で検証します。

### 4. 保存したモデルで1レースを予測する

日付とレース番号を、締切5分前までの取得履歴があるレースに変更してください。

```sh
docker compose run --rm predictor predict --experiment v001_baseline \
  --run-id "$RUN_ID" --stadium 24 --date 2026-12-19 --race 12 \
  --output-dir artifacts/predictions
```

ターミナルに組番数（`combinations=120`）、最も確率が高い組番（`top`）、その確率（`p`）が表示されます。全組番の予測は `artifacts/predictions/<race_id>_<run_id>.parquet` に保存されます。

## データの取得時点

| モード | 既定で使う処理 | 入力の選び方 |
|---|---|---|
| `historical`（旧名 `exploratory`） | v001 の学習・評価 | 予測時点までの履歴を優先し、足りない場合は後日取得した行も使う |
| `point_in_time`（旧名 `strict`） | `predict`、`predict-job` | `available_at_utc <= prediction_at_utc` を満たす行だけを使う |

締切前の履歴だけで実験する場合は、`preflight`、`train`、`evaluate` のすべてに `--data-mode point_in_time` を付けます。単一レースの予測は学習時のモードを引き継ぎません。

後日取得分を使ったレースは `exploratory_bulk` と記録され、当時も同じ予測を出せたかは確認できません。`dataset` で出力した `exclusions.json` の `evaluation_counts` で、締切前を再現できた `reconstructed_pre_deadline` との内訳を確認できます。

- **気象の特徴量**には展示時のデータだけを使い、結果時の気象で欠損を補いません。対象レースの本番ST・進入・着順・払戻やオッズは v001 の入力から外します。
- **回収率**は `metrics.json` の項目ごとに意味が異なります。`payouts` は予測上位の組番を確定払戻で精算した結果です。`odds` は予測時点までのオッズで期待値を計算して選んだ結果です。欠けたオッズを後の価格で補うことはありません。

## 開発と参考資料

```sh
uv run pytest
uv run ruff check src tests
```

- [実装の構成](docs/architecture.md) · [実験設定一覧](configs/experiments/) · [CLI の実装](src/boatrace_predictor/cli.py)
- [特徴量](docs/features.md) · [評価指標](docs/evaluation.md) · [データリークの防止](docs/data_leakage.md)
- [仮想購入・自動精算・MySQL 連携](docs/paper.md) · [初期設計書](documet/boatrace_predictor_design.md)
