# boatrace_predictor

ボートレース予想エージェントの学習・評価・推論基盤です。

最初の目標は、大村（場コード24）の通常の6艇レースについて、締切5分前に利用できるデータから3連単120通りの確率を出し、別の期間で精度を測ることです。過去のv8で採用した3段階のLightGBMを出発点とし、実験番号は新しく `v001` から始めます。

詳細仕様は [設計書](documet/boatrace_predictor_design.md) を参照してください。設計書の状態は初期設計案であり、ファイル構成・設定・CLIの一部は実装予定の仕様です。

大村の仮想購入は [モデル登録・予測・自動精算の運用手順](docs/paper.md) を参照してください。

## JupyterLabで学習から評価まで試す

Macでは [Jupyter.command](Jupyter.command) をダブルクリックします。ターミナルから起動する場合はリポジトリ直下で実行します。

```sh
uv run --locked --group notebook jupyter lab notebooks/01_omura.ipynb
```

[大村の実験ノート](notebooks/01_omura.ipynb) で **Run → Run All Cells** を選ぶと、初期設定のv008を学習し、2025年の検証と2026年1〜11月のテストを順に実行します。終了時はターミナルで Control+C を押し、停止を確認します。

- 学習後は [特徴量重要度ノート](notebooks/02_importance.ipynb) を開き、Run All Cells で直近の保存モデルの着順別ランキングを表示できます。過去のモデルは一覧から `RUN` を指定します。再学習は不要です。
- ステップ1でモデル（v001〜v004、v006〜v008）やLightGBMの設定を変更し、以降を再実行します。
- 学習と評価を済ませた後はステップ5と7だけで、購入条件と月別収支を再計算できます。テスト結果を見て選んだ条件は別期間での検証が必要です。
- モデル、期間別予測、指標、購入明細、グラフは `artifacts/notebooks/experiments/<モデル>/<実行ID>/` に保存します。
- この環境の後日取得データを使うローカル実験です。MySQLには接続しません。データはGit管理外です。別環境では `DATASET` に同じ期間・列構成の保存先（entries、features、racesのParquetと、v006ではstart_timing_labels.parquet）を、`PAYOUTS` に確定払戻CSV（race_id、race_date、combination、amount_yen、refund_entries、fetch_id）を指定します。

### 特徴量を選んで比較する

[Jupyter.command](Jupyter.command) から [03_feature_selection.ipynb](notebooks/03_feature_selection.ipynb) を開き、初回は Run All Cells を実行します。既に起動していた場合はサーバーを再起動してください。

1. ② のチェックを変更し、③ のセルだけ再実行します。初期値は v008 の全44列と風速2成分を外した42列です。
2. 2025年の精度、全件と絞り込み後の回収率、収支、前の試行を比較します。購入条件だけを変更した場合は予測を再利用します。
3. 選択を固定したら④ で `RUN_TEST = True` にして2026年1〜11月を確認します。

列名・条件・指標・実行IDは `artifacts/notebooks/inputs/<セッションID>/` のCSVに残ります。各モデルは実行IDを使って特徴量重要度ノートからも確認できます。

### 特徴量の組み合わせを自動探索する

[04_feature_search.ipynb](notebooks/04_feature_search.ipynb) の Run All Cells で、v008 の全44列から抽出した6案と全特徴量の基準を比較します。②で自動的に出し入れする列をチェックして③だけ再実行します。チェックしていない列は固定です。

- `TRIALS` は全特徴量を除く試行上限です。組み合わせが上限を超えると `SEED` で重複なく抽出します。全列から広く試す場合も少数の試行から始めてください。
- 初期条件は予測1位の確率が12%以上15%未満、購入300件以上、回収率100%超です。全レースで評価する場合は `RULE = '全件'` を指定します。
- 2025年の探索で条件を満たした変更案のうち、回収率が最も高い1案と基準だけを④で2026年に照合できます。繰り返し探索した結果には偶然の上振れが含まれます。
- ノートに表示される `search_*` フォルダに探索計画、試行ごとの集計（validation.csv）、採用番号、任意のテスト結果が残ります。

### 8モデルの一致数と回収率を比較する

[05_vote_comparison.ipynb](notebooks/05_vote_comparison.ipynb) を開き、Run All Cells を一度実行します。②で一致数（2〜8）、以上・ちょうど、確率の下限・上限（%）、票の数え方を変更すると、年別と通算の表が更新されます。「比較に追加」で残した設定と現在の集計・明細は③の実行で `artifacts/notebooks/votes/` に保存できます。

試行244・220・199・49・227・255・214・69の `artifacts/v011_grid/experiments/v011_derived/grid_NNN/{validation,test}.parquet` を読み込みます。これらはGit管理外です。最多票の組番が複数ある場合は除外し、購入は1レース1点100円と仮定します。

### 一致数と予測確率を自動探索する

[06_vote_search.ipynb](notebooks/06_vote_search.ipynb) は05と同じ保存済み予測を使います。初回は Run All Cells、設定変更後は①のパネルを操作して②だけ再実行します。初期値では4〜8票以上、5〜25%の範囲で上下限を1ポイント刻みにした1,050条件を比較します。

2025年に最低購入件数（初期値300件）を満たす条件を回収率順に並べ、上位と各一致数の首位について同じ条件で2026年1〜11月を確認します。全条件・候補・比較表・グラフは `artifacts/notebooks/vote_search/` に保存されます。③で順位を指定すると個別明細を出力できます。

## 位置づけ

このリポジトリが担当するのは、データセット作成、特徴量生成、学習、精度評価、推論、バックテストです。主な技術は Python、Polars、LightGBM です。

| リポジトリ | 責務 | 主な技術 |
|---|---|---|
| boatrace_crawler | 公式データの収集、取得履歴、収集用テーブルの管理 | Python、MySQL |
| boatrace_predictor | データセット作成、特徴量生成、学習、精度評価、推論、バックテスト | Python、Polars、LightGBM |
| boatrace_agent | 予測結果とレース情報を基に判断材料を説明 | Python、LLM |
| boatrace_api | レース情報と予測結果を画面へ提供 | RailsまたはFastAPI |
| boatrace_frontend | レース比較、確率・予測根拠の表示 | React、TypeScript、Mantine |

最初に稼働させるのは収集と予測の2プロジェクトです。予想の説明や画面表示は、予測結果の形式が固まってから追加します。

初期版は共有MySQLの収集用テーブルを読み取り、予測をParquetに保存します。API連携時に予測専用テーブルを追加し、書き込み権限はその範囲に限定します。

## 現状

設計書のロードマップでは、Phase 1 の完了条件を「Docker・uv・DB接続」とし、収集用テーブルを更新せず大村の1日分を取得できることとしています。

現在の実装で使えるのは、共有MySQLへの読み取り専用接続、場・日付を指定した1日分のレース取得、時点を指定したデータセット組み立て、学習前の preflight、表入力の特徴量生成、条件付き3連単120通りの確率計算、学習、評価、および合成予測に対する指標計算です。同じレースID上で実験間の LogLoss などを比較できます。`v001_baseline` の既定学習は、すでに保存されている過去行を使います。取得がレース後でも学習でき、そのレースは `exploratory_bulk` と記録し、締切前を再現した行としては扱いません。`point_in_time`（旧 `strict`）は `available_at_utc <= prediction_at_utc` を満たす行だけを使い、単一レースの `predict` と `predict-job` は CLI で明示しない限りこの経路です。学習は YAML の期間を使い、学習分割にラベル付き行が無いときは preflight と同じ理由で止まります。保存済み実行は精度評価に加え、確定払戻での精算結果を別枠に出せます。その精算は締切前オッズの回収率ではありません。オッズは学習入力ではありません。実データの精度は、履歴行と保存済みモデルが揃うまで判断しません。実データの除外件数・欠損率・精度は、履歴行が揃うまで判断しません。

## リポジトリ構成

現在のリポジトリは次の構成です。

```text
boatrace_predictor/
├── Dockerfile
├── docker-compose.yaml
├── pyproject.toml
├── uv.lock
├── .python-version
├── .env.example
├── .gitignore
├── .dockerignore
├── configs/
│   ├── base.yaml
│   ├── models/lightgbm.yaml
│   └── experiments/v001_baseline.yaml
├── src/boatrace_predictor/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── database.py
│   ├── experiment_config.py
│   ├── repositories/
│   │   ├── race.py
│   │   ├── snapshot.py
│   │   ├── odds.py
│   │   └── frames.py
│   ├── datasets/
│   │   ├── builder.py
│   │   ├── labels.py
│   │   ├── splitter.py
│   │   └── validator.py
│   ├── features/
│   │   ├── builder.py
│   │   ├── basic.py
│   │   ├── racer.py
│   │   ├── motor.py
│   │   ├── boat.py
│   │   ├── exhibition.py
│   │   ├── weather.py
│   │   └── relative.py
│   ├── models/finish_order/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   └── pipelines/
│       └── build_dataset.py
├── tests/
├── documet/
│   └── boatrace_predictor_design.md
└── README.md
```

| パス | 内容 |
|---|---|
| `configs/` | 共通設定、LightGBM設定、実験 `v001_baseline` の条件 |
| `src/boatrace_predictor/` | 設定読み込み、読み取り専用DB接続、レース取得、データセット組み立て、特徴量生成、3連単確率、指標計算、CLI |
| `tests/` | 設定・リポジトリ・取得・データセット・特徴量・確率計算・指標のテスト |
| `documet/boatrace_predictor_design.md` | 初期設計書 |
| `docs/` | 現行実装の構成、特徴量、評価、リーク規則 |
| `AGENTS.md` | エージェント向けの作業規則 |
| `data/` / `artifacts/` | 中間データとモデル・評価結果。Git管理対象外 |

設計書では、今後バックテストなどを追加する構成を示しています。現時点の構成とリーク規則は `docs/` を参照してください。実行IDからの成果物追跡は、成果物レイアウトが載るまで受け入れ確認の対象外です。

## 開発環境

| 用途 | 初期構成 |
|---|---|
| 開発環境 | Python 3.13、uv、Docker Compose |
| データ | MySQL、SQLAlchemy、PyMySQL、Polars、NumPy、Parquet |
| 学習・評価 | LightGBM、scikit-learn |
| 設定・CLI・テスト | Pydantic Settings、PyYAML、Typer、pytest、Ruff、mypy |

タイムゾーンは日本時間（`Asia/Tokyo`）で扱います。

## セットアップ

共有MySQLが参加している Docker ネットワークが必要です。`.env.example` の `DOCKER_NETWORK` はMacでの接続例で、ミニPCでは `shared-mysql` が参加するネットワーク名を指定します。

```bash
cp .env.example .env
```

`.env` の主な項目は次のとおりです。

```dotenv
DB_HOST=shared-mysql
DB_PORT=3306
DB_NAME=boatrace
DB_USER=boatrace_predictor
DB_PASSWORD=
DOCKER_NETWORK=yutaxxx_default
DATA_DIR=/app/data
ARTIFACT_DIR=/app/artifacts
LOG_LEVEL=INFO
```

実際の認証情報はローカルの `.env` に設定します。`.env`、データ、モデルは Git と Docker のビルド対象から除外します。

イメージをビルドします。

```bash
docker compose build predictor
```

Compose は CLI をエントリーポイントにし、サブコマンドを直接渡せる想定です。

## 実行

### 現在使えるコマンド

接続確認、大村の1日分取得、データセット組み立て、学習前確認、学習、評価、および保存済みモデルを使う予測ジョブ骨格です。日付を省略すると、その場で取得できる最新の開催日を使います。`dataset`、`preflight`、`train` は収集用テーブルを更新しません。`preflight` はモデルを学習せず、足りない表・期間・ラベル件数・時点条件を出します。`predict-job` は欠損モデル、欠損入力、遅延、タイムアウトを記録します。保存済みの実モデルと締切前の行が揃うまでの配線確認であり、ミニPCでの本番推論完了を意味しません。

### v001 のデータモード

| `dataset.data_mode` | 旧指定 `as_of_mode` | 入力の選び方 |
|---|---|---|
| `historical`（v001 の既定） | `exploratory` | 締切前の履歴を優先し、該当する行がない場合に保存済みの過去行（後日一括取得した番組・展示・展示時気象など）で補う。取得がレース後でも学習に使える。 |
| `point_in_time` | `strict` | 締切5分前までに利用できた履歴だけを使う。締切を復元できないレースは `missing_deadline` で除外する。 |

どちらも確定着順は正解ラベルに使います。本番ST、本番進入、着順、払戻、結果時の気象は入力に含めません。気象特徴量は `race_weather.phase = 'preview'` だけを使い、欠けた展示時気象を結果時気象で埋めません。事後訂正を含む可能性があるため、後日取得分を使ったレースは `exploratory_bulk` と記録します。締切前を再現できた `reconstructed_pre_deadline` との件数の内訳は `exclusions.json` の `evaluation_counts` で確認できます。

`configs/experiments/v001_baseline.yaml` の既定は `data_mode: historical` です。締切前の取得履歴だけで組み立てるときは YAML を `point_in_time` にするか、`--data-mode point_in_time` を指定します。単発の実験では `--data-mode` がYAMLより優先されます。従来の `--as-of-mode` も使えます。単一レースの `predict` と `predict-job` は学習設定を引き継がず、CLIで明示しない限り `point_in_time` で動きます。将来集める締切前データは、この既定学習の前提ではありません。

```bash
docker compose run --rm predictor db-check
docker compose run --rm predictor fetch-day --stadium 24 --date 2026-12-19
docker compose run --rm predictor dataset --config configs/experiments/v001_baseline.yaml
docker compose run --rm predictor dataset --config configs/experiments/v001_baseline.yaml --data-mode point_in_time
docker compose run --rm predictor dataset --config configs/experiments/v001_baseline.yaml --start-date 2024-06-01 --end-date 2024-06-01
docker compose run --rm predictor dataset --config configs/experiments/v001_baseline.yaml --no-labels
docker compose run --rm predictor preflight --config configs/experiments/v001_baseline.yaml
docker compose run --rm predictor train --config configs/experiments/v001_baseline.yaml
docker compose run --rm predictor predict-job --model-dir artifacts/models --stadium 24 --date 2026-12-19 --race 12
```

### データが揃ったあとの学習

`configs/experiments/v001_baseline.yaml` の期間は変えません。学習は 2022-01-01〜2024-12-31、検証は 2025-01-01〜2025-12-31、テストは 2026-01-01〜2026-11-30、対象は大村（場24）です。必要な収集用テーブルが入り、学習分割にラベル付きの学習可能レースが1件以上あれば、追加のパイプライン作業なしで学習できます。モーター・ボートの世代表は v001 特徴量の条件ではありません。オッズも学習入力ではありません。

保存済みの過去行で学習するときは、次の順で実行します。既定の `train` は締切前の取得を待ちません。評価には学習時に表示された `run_id` を使います。検証分割の採点も同じ既定モードです。テスト分割は CLI 既定のままです。

```bash
CONFIG=configs/experiments/v001_baseline.yaml
docker compose run --rm predictor preflight --config "$CONFIG"
docker compose run --rm predictor train --config "$CONFIG"
docker compose run --rm predictor evaluate --experiment v001_baseline --run-id "$RUN_ID" \
  --config "$CONFIG" --split validation
docker compose run --rm predictor backtest --experiment v001_baseline --run-id "$RUN_ID" \
  --config "$CONFIG" --split validation
```

締切前の取得履歴だけで検証するときは、各コマンドで `--data-mode point_in_time` を指定します。`--dataset-dir` で既存のParquetを使う場合も、作成時と同じモードを指定してください。学習時の設定は実行ごとの `config.yaml` と `metadata.json` に保存されます。`metrics.json` の `data_mode` は評価時のモードです。学習時のモードは `training_as_of_mode` に旧名称で残ります。保存済み過去行で学習した実行は `exploratory_bulk` であり、締切前を再現した学習結果ではありません。

`evaluate` は精度指標に加え、確定した3連単払戻で上位確率の組番を精算し、回収率と最大ドローダウンを `metrics.json` の `payouts` に分けて書きます。この精算は `confirmed_payout_settlement` であり、締切前オッズの回収率ではありません。払戻金額をオッズにはしません。オッズ表が空でも、払戻があるレースの精算は続けます。予測時点までのオッズがあるときだけ、`odds` に期待値選定の回収率を別に書きます。オッズは学習入力ではありません。後の倍率や締切時オッズで穴埋めしません。

`preflight` が `ready_to_train=false` のときは、同じ理由で `train` も止まります。検証期間が空でも学習自体は始まり、early stopping は使いません。テスト期間が空のときは学習後の `evaluate` が対象レースを持てません。

テストは CLI のエントリーポイントを上書きして実行します。

```bash
docker compose run --rm --entrypoint python predictor -m pytest
```

接続できないときは、読み取り専用セッションを開けずに終了します。パスワードはエラーに出しません。

### ミニPCの2025年データを読み取り専用で使う

ミニPCの MySQL スキーマ `boatrace` は、そのマシンの `127.0.0.1:3306` だけで待ち受けます。予測側は収集テーブルを更新しません。YAML の学習・検証・テスト期間は変えません。設計上の検証年は 2025 のままです。

予測プロセスが `shared-mysql` と同じ Docker ネットワークにいる場合は、これまでどおり `DB_HOST=shared-mysql` です。別のマシンから読むときは、先に SSH のローカルフォワードを張り、ホスト上の CLI を使います。Compose の外部ネットワークはミニPC上の `shared-mysql` 向けです。

```bash
ssh -N -L 13306:127.0.0.1:3306 home-server
```

ローカルの `.env` だけに接続先を書きます。パスワードはコマンド、README、Git に書きません。

```dotenv
DB_HOST=127.0.0.1
DB_PORT=13306
DB_NAME=boatrace
DB_USER=boatrace_predictor
DB_PASSWORD=
```

```bash
CONFIG=configs/experiments/v001_baseline.yaml
uv run boatrace-predictor db-check
uv run boatrace-predictor preflight --config "$CONFIG"
uv run boatrace-predictor train --config "$CONFIG"
```

保存済みの 2022-2025 行はレース後の取得なので、この学習は `historical` 既定です。行は `exploratory_bulk` であり、締切前を再現した学習ではありません。保存済みの実行IDがあるときだけ、検証分割を同じ既定モードで採点できます。

```bash
uv run boatrace-predictor evaluate --experiment v001_baseline --run-id "$RUN_ID" \
  --split validation --config "$CONFIG"
```

ミニPCのスキーマを予測プロセスが読めることが前提です。Mac の Docker MySQL（3307）は 2022-2025 を持ちません。締切前の再取得を待たずに、すでに保存されている過去行で学習します。フィクスチャのテストはライブ DB を使いません。

### 設計書の実行例（実装予定）

設計書が示す学習・評価・推論の流れです。合成データまたは組み立て済みデータセットで配線を確認できます。実データの精度とライブ推論は履歴行と締切前データが揃うまで判断しません。確定払戻の精算は締切前オッズの回収率ではありません。

```bash
CONFIG=configs/experiments/v001_baseline.yaml

# 個別に実行
docker compose run --rm predictor train --config "$CONFIG"
# 実行IDは artifacts/experiments/<experiment>/<run_id>/ に保存される

# 学習完了時に出力された実行IDを指定する
RUN_ID=20261219_010000
docker compose run --rm predictor evaluate --experiment v001_baseline --run-id "$RUN_ID"
docker compose run --rm predictor backtest --experiment v001_baseline --run-id "$RUN_ID"

# 個別実行の代わりに、データ作成・学習・評価をまとめて実行
docker compose run --rm predictor run --config "$CONFIG"

# 大村12Rの予測例
docker compose run --rm predictor predict --experiment v001_baseline --run-id "$RUN_ID" \
  --stadium 24 --date 2026-12-19 --race 12
```

## 実験設定

実験ごとにYAMLを作り、同じ学習コードで条件を切り替える方針です。初期モデルは `configs/experiments/v001_baseline.yaml` です。

- 対象場: 大村（場コード24）
- 予測時点: 締切の5分前
- 時点モード: v001 の既定は `historical`。締切前の再現は `point_in_time`。単一レース予測は明示しない限り `point_in_time`
- 学習期間: 2022-01-01 から 2024-12-31
- 検証期間: 2025-01-01 から 2025-12-31
- テスト期間: 2026-01-01 から 2026-11-30
- 特徴量: 出走表、選手、機材、展示、気象、相対値
- モデル: LightGBM、条件付き3連単（`conditional_trifecta`）

日付は両端を含みます。実際に使える期間は、取得履歴と欠損率を確認して決めます。後続の実験計画（選手の直近成績、進入コース、独自展示、本番ST予測など）は設計書の「実験設定とバージョン管理」を参照してください。

## 予測の考え方

締切5分前を基準時刻とし、その時点で利用可能な出走表・展示・気象だけを使います。対象レースの本番ST・進入・着順・払戻・結果時の気象は特徴量に含めません。オッズは基本モデルの入力から外します。一括取得した確定版データは、当時の公開状況を復元できない場合があるため、探索用の評価と締切前を再現した評価を分け、対象件数を併記します。

3連単は条件付き確率で求めます。

```text
P(i → j → k) = P(1着=i) × P(2着=j | 1着=i) × P(3着=k | 1着=i, 2着=j)
```

6艇なら 6×5×4 の120通りです。評価では同じレースの6艇を同じ期間に割り当て、検証期間で特徴量・パラメータ・補正方法を決めたあと、固定したテスト期間で評価します。主な指標は LogLoss、Brier Score、Calibration、1着的中率、3連単 Top1・5・10 的中率です。

## 開発ロードマップ

| Phase | 作業 | 完了条件 |
|---|---|---|
| 1 | Docker・uv・DB接続 | 収集用テーブルを更新せず、大村の1日分を取得できる |
| 2 | データセット生成 | レース・枠の重複がなく、学習対象外の理由を集計できる |
| 3 | 特徴量生成 | 同じ基準時刻なら学習と推論の特徴量が一致する |
| 4 | ベースライン | 通常の6艇レースで120組の確率を算出できる |
| 5 | 評価基盤 | 同じ対象レースで実験間の精度差を比較できる |
| 6 | 過去成績・独自展示 | 特徴量群を個別に切り替え、改善幅と欠損率を測れる |
| 7 | モーター・ST予測 | 過去期間で学習した補助モデルの出力を利用できる |
| 8 | バックテスト | 観測時点のオッズと確定払戻で検証できる |
| 9 | 自動推論 | ミニPCで締切前に予測し、失敗や遅延を検出できる |
| 10 | エージェント連携 | 予測確率と説明に使用するデータの出所を追跡できる |

ミニPCでの収集・推論の運用、実験成果物のディレクトリ構成、初期版の受け入れテストは設計書を参照してください。
