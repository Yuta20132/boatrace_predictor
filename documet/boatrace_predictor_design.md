# boatrace_predictor 設計書

**対象**　ボートレース予想エージェントの学習・評価・推論基盤  
**状態**　初期設計案。以下のファイル、設定、CLIは実装予定の仕様を示す。

最初の目標は、大村（場コード24）の通常の6艇レースについて、締切5分前に利用できるデータから3連単120通りの確率を出し、別の期間で精度を測ること。過去のv8で採用した3段階のLightGBMを出発点とする。今回の実験番号は新しく `v001` から始める。

## 1. プロジェクトの範囲

リポジトリ名とPythonパッケージ名は `boatrace_predictor` に統一する。最初に稼働させるのは収集と予測の2プロジェクト。予想の説明や画面表示は、予測結果の形式が固まってから追加する。

```mermaid
flowchart TD
    A["boatrace_crawler"] -->|収集データ| B[("shared-mysql")]
    B -->|時点を指定して取得| C["boatrace_predictor"]
    C -->|予測確率| D["予測結果"]
    D --> E["boatrace_agent"]
    B -->|レース情報| F["boatrace_api"]
    D --> F
    E -->|根拠と分析| F
    F --> G["boatrace_frontend"]
```

| リポジトリ | 責務 | 主な技術 |
|---|---|---|
| boatrace_crawler | 公式データの収集、取得履歴、収集用テーブルの管理 | Python、MySQL |
| boatrace_predictor | データセット作成、特徴量生成、学習、精度評価、推論、バックテスト | Python、Polars、LightGBM |
| boatrace_agent | 予測結果とレース情報を基に判断材料を説明 | Python、LLM |
| boatrace_api | レース情報と予測結果を画面へ提供 | RailsまたはFastAPI |
| boatrace_frontend | レース比較、確率・予測根拠の表示 | React、TypeScript、Mantine |

初期版は共有MySQLの収集用テーブルを読み取り、予測をParquetに保存する。API連携時に予測専用テーブルを追加し、書き込み権限はその範囲に限定する。

## 2. 初期ファイル構成

```text
boatrace_predictor/
├── AGENTS.md
├── README.md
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
│   ├── repositories/
│   │   └── race.py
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
│   │   ├── first_place.py
│   │   ├── second_place.py
│   │   ├── third_place.py
│   │   └── trifecta.py
│   ├── training/trainer.py
│   ├── inference/predictor.py
│   ├── evaluation/metrics.py
│   └── pipelines/
│       ├── build_dataset.py
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── data/
│   ├── interim/
│   ├── processed/
│   └── predictions/
├── artifacts/experiments/
├── notebooks/
├── tests/
│   ├── fixtures/
│   ├── datasets/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── integration/
└── docs/
    ├── architecture.md
    ├── features.md
    ├── evaluation.md
    └── data_leakage.md
```

| ディレクトリ | 担当する処理 |
|---|---|
| configs | 共通設定、モデル設定、実験ごとの差分。実行時に解決した設定を保存する |
| repositories | MySQLへの問い合わせ。予測の基準時刻を受け取り、利用可能な行を取得する |
| datasets | レースと艇の結合、正解ラベルの生成、期間分割、欠損・重複の検査 |
| features | 学習と推論で共有する特徴量生成。DB接続を持たず、表を受け取って返す |
| models | 各順位の確率推定、候補艇の絞り込み、組番ごとの確率計算 |
| training / inference | 学習とモデル保存、保存済みモデルの読み込みと推論 |
| evaluation | 精度指標の集計、場別・月別の比較 |
| pipelines | 各処理の順序を管理。CLIは引数を検証して処理を呼び出す |
| data / artifacts | 再生成できる中間データと、再現に必要なモデル・評価結果を分けて保管 |
| notebooks / tests / docs | 仮説検証、自動テスト、仕様と実験記録 |

## 3. データセットと特徴量

```mermaid
flowchart TD
    A["予測基準時刻を決定"] --> B["利用可能な最新の出走表・展示・気象を抽出"]
    B --> C["1レース・1枠につき1行に統合"]
    C --> D["過去成績とレース内の相対値を生成"]
    D --> E["推論用データ"]
    D --> F["学習専用の結合処理"]
    G["確定結果から生成した正解ラベル"] --> F
    F --> H["レース単位で時系列分割"]
```

### 予測時点の再現

1. 開催日は日本時間で扱い、基準時刻はその時点で把握していた締切時刻から5分を引いてUTCに変換する。変更前の締切と実際の推論時刻も記録する。
2. 各履歴の `fetch_id` から `source_fetches` を参照し、`available_at_utc <= prediction_at_utc` の範囲で最新の有効な値を選ぶ。同時刻なら取得IDで順序を固定する。
3. 展示前の欠損はNULLのまま保持する。対象レースの本番ST・進入・着順・払戻・結果時の気象を特徴量に含めない。過去走は結果が基準時刻までに利用可能だったものに限る。
4. 過去に一括取得した確定版データは、当時の公開状況が復元できない場合がある。探索用の評価と、実際の取得履歴で締切前を再現した評価を分け、対象件数を併記する。
5. 初期の学習対象は6艇が出走し、上位3艇が一意に確定したレース。欠場・中止・同着などの除外理由を集計する。推論可否は予測時点で決め、事後に判明した返還は収益評価で精算する。

### v001 の一括取得データ

`v001_baseline` の既定 `dataset.data_mode: historical` は、すでに保存されている過去行で学習する。取得がレース後でも、締切を復元できない場合に最新の有効な締切から5分を引いて基準時刻を置く。番組・展示・展示時気象などは、各レースまたは各艇で基準時刻以前の行を優先し、行がない場合に限り後日取得した最新版を使う。利用可能時刻がNULLの履歴は選ばない。気象は `phase=preview` だけを使い、欠けた展示時気象を結果時気象で埋めない。`point_in_time` は上記の時点条件を適用する。

後日取得した締切や入力を使ったレースには `exploratory_bulk` を付ける。両モードで学習期間と正解ラベルの条件は共通とする。学習に使ったモードは単一レースの予測に自動継承しない。実運用の単一レース予測は `--data-mode point_in_time` を既定とする。将来集める締切前データは、保存済み過去行の学習前提ではない。

### 特徴量と参照先

| モジュール | 特徴量の例 | 主な入力 |
|---|---|---|
| basic.py / racer.py | 枠番、級別、年齢、体重、全国・当地成績 | race_entries、entry_programs |
| motor.py / boat.py | 機材の連対率、将来は世代別の直近成績 | entry_programs、motors、boats |
| exhibition.py | 展示進入、展示ST、通常展示タイム | entry_previews |
| weather.py | 風向、風速、波高、水温 | race_weatherの展示時点の行 |
| relative.py | 同一レース内の順位、平均との差、最速艇との差 | 各艇の特徴量 |
| racer_history.py / course.py | 直近5・20・50走、コース別成績、逃げ率 | 過去のentry_programs、entry_results、race_results |
| original_exhibition.py | 一周、半周、まわり足、直線の順位 | original_exhibitions |
| start_timing.py | コース別ST平均・分散、過去の展示STと本番STの差 | 過去のentry_results、entry_previews |
| tide.py / meeting.py | 潮位変化、今節成績、得点率 | tide_observations、meetings、meeting_standings |
| interaction.py | 隣接艇とのST差、競合艇との能力差 | 各艇の特徴量 |
| comment.py | 予測前に解析済みの選手コメント評価 | racer_comments、racer_comment_analyses |

独自展示の計測区間は場によって異なるため、まずレース内順位で比較する。機材の交換世代が不明な場合は番号だけで過去走を連結しない。

## 4. 3連単の確率を求める

1着を予測した後、1着候補ごとに残る5艇の2着確率を求める。続いて1・2着の候補ペアごとに残る4艇の3着確率を求める。各段階で候補内の確率の和を1にする。

```text
P(i → j → k) = P(1着=i) × P(2着=j | 1着=i) × P(3着=k | 1着=i, 2着=j)
```

学習では確定した上位艇を条件として使う。推論では全候補に分岐する。6艇なら6×5×4の120通りとなり、同じ艇を含む組番は作らない。例として各段階が0.60、0.30、0.25なら、その組番の予測確率は4.5%になる。

### 拡張時のファイル構成

| 追加先 | 目的 |
|---|---|
| configs/datasets/{omura,all_stadiums}.yaml | 大村と全国の抽出条件を切り替える |
| repositories/{racer,motor,exhibition,weather,odds,result,prediction}.py | 取得条件の分離と予測結果の保存 |
| datasets/loader.py、features/registry.py | データセットの再利用、設定による特徴量の選択 |
| models/motor/evaluator.py | 使用選手の能力を補正したモーター評価 |
| models/start_timing/predictor.py | 本番STを回帰モデルで予測 |
| models/entry_course/predictor.py | 本番進入コースを予測 |
| models/race_pattern/predictor.py、models/upset/predictor.py | 決まり手・波乱度の予測 |
| models/{calibration,ensemble}.py | 確率補正、複数モデルの統合 |
| training/{cross_validation,hyperparameter,experiment}.py | 時系列交差検証、パラメータ探索、実験記録 |
| inference/{batch,model_loader}.py | 一括推論、モデルの選択・読み込み |
| evaluation/{calibration,feature_importance,comparison,report}.py | 確率の信頼性、特徴量の寄与、実験比較、レポート |
| backtesting/{simulator,expected_value,strategies,metrics}.py | 過去のオッズと払戻を使ったシミュレーション |
| pipelines/backtest.py、utils/{datetime,logging,storage}.py | 検証の一括実行、日時・ログ・保存処理の共通化 |

補助モデルの出力を後段の学習に使うときは、対象期間より前のデータだけで学習したモデルの予測値を使う。スタート予測の誤差は秒単位のMAE、着順予測への寄与は補助特徴量を除いた場合との比較で確認する。

## 5. 実験設定とバージョン管理

実験ごとにYAMLを作り、同じ学習コードで条件を切り替える。以下は `configs/experiments/v001_baseline.yaml` の例。日付は両端を含む。実際に使える期間は取得履歴と欠損率を確認して決める。

```yaml
experiment:
  name: v001_baseline
  description: 大村の出走表・通常展示・気象を使う初期モデル
  seed: 42
dataset:
  stadium_numbers: [24]
  prediction_minutes_before_deadline: 5
  data_mode: historical
  train: {start_date: "2022-01-01", end_date: "2024-12-31"}
  validation: {start_date: "2025-01-01", end_date: "2025-12-31"}
  test: {start_date: "2026-01-01", end_date: "2026-11-30"}
features:
  basic: true
  racer: true
  racer_history: false
  course: false
  motor: true
  boat: true
  exhibition: true
  original_exhibition: false
  start_timing: false
  weather: true
  tide: false
  meeting: false
  relative: true
  interaction: false
  comment: false
model:
  type: lightgbm
  strategy: conditional_trifecta
  config: configs/models/lightgbm.yaml
calibration:
  enabled: false
```

| 実験名 | 検証する変更 |
|---|---|
| v001_baseline | 出走表、機材連対率、通常展示、気象、相対値 |
| v002_racer_history | 選手の直近成績 |
| v003_course | 進入コース別の成績 |
| v004_motor | 世代別の機材履歴と能力補正 |
| v005_original_exhibition | 場独自の展示データ |
| v006_start_timing | 本番STの事前予測 |
| v007_interaction | 隣接艇や競合艇との相互作用 |
| v008_weather | 風の成分や潮位の変化 |
| v009_comment | 選手コメントの解析結果 |
| v010_ensemble | 複数モデルの統合 |

比較元を各実験に記録する。追加データのあるレースだけで改善して見える場合に備え、共通レースでの精度と、全対象に占める予測可能なレースの割合を一緒に報告する。

## 6. 評価とバックテスト

同じレースの6艇は必ず同じ期間に割り当てる。検証期間で特徴量・パラメータ・補正方法を決定し、最後に固定したテスト期間で評価する。テスト結果を見て再調整した場合は、未使用の期間を別途確保する。

| 観点 | 指標 | 確認内容 |
|---|---|---|
| 確率の精度 | LogLoss | 的中した組番にどれだけ確率を割り当てたか。レース単位で平均する |
| 確率の誤差 | Brier Score | 120組の予測と正解の二乗誤差をレース内で合計し、レース間で平均する |
| 確率の信頼性 | Calibration | 予測確率帯ごとの平均確率と実際の的中頻度、サンプル数 |
| 順位 | 1着的中率、3連単Top1・5・10的中率 | 確率上位の候補に実際の着順が含まれる割合 |
| 安定性 | 場別・月別の精度、欠損率 | 改善が特定の場や時期に偏っていないか |
| 収支 | 回収率、最大ドローダウン | 払戻・返還を含めた収支と資金の最大下落幅 |

オッズは基本モデルの入力から外す。予測時点までに取得できた倍率で選定し、結果確定後に実際の払戻・返還で精算する。締切前オッズがない場合は収益評価から外して件数を報告する。締切後のオッズで穴埋めしない。

## 7. 実験成果物

実験名と実行IDを分け、同じ設定で再実行しても以前の結果を保持する。

```text
artifacts/experiments/v001_baseline/20261219_010000/
├── config.yaml
├── metadata.json
├── features.json
├── metrics.json
├── models/
│   ├── first_place.txt
│   ├── second_place.txt
│   └── third_place.txt
├── predictions/test.parquet
└── reports/
    ├── evaluation.html
    ├── feature_importance.csv
    ├── calibration.png
    └── backtest.csv
```

- `config.yaml` に共通設定と実験設定を統合した値を保存する。接続パスワードは含めない。
- `metadata.json` にGitコミット、実行日時、データの識別子、対象期間、件数、除外理由、乱数シード、依存環境を記録する。
- `features.json` に特徴量名・順序・型・カテゴリの対応を保存し、推論時に照合する。
- 予測結果は1レース・1組番・1実行につき1行とする。レースID、予測基準時刻、実行ID、1〜3着の艇番、予測確率を残す。

## 8. 開発環境と実行例

| 用途 | 初期構成 | 必要に応じて追加 |
|---|---|---|
| 開発環境 | Python 3.13、uv、Docker Compose | Jupyter |
| データ | MySQL、SQLAlchemy、PyMySQL、Polars、NumPy、Parquet | — |
| 学習・評価 | LightGBM、scikit-learn | CatBoost、XGBoost、Optuna |
| 分析・実験管理 | YAML、JSON、Matplotlib | Plotly、SHAP、MLflow |
| 設定・CLI・テスト | Pydantic Settings、PyYAML、Typer、pytest、Ruff、mypy | — |

### docker-compose.yaml

Dockerfileでuvの環境をPATHに追加し、パッケージを編集可能な状態でインストールする想定。CLIをエントリーポイントにして、サブコマンドを直接渡せるようにする。

```yaml
services:
  predictor:
    build: .
    working_dir: /app
    entrypoint: ["python", "-m", "boatrace_predictor.cli"]
    env_file:
      - .env
    volumes:
      - ./src:/app/src
      - ./configs:/app/configs
      - ./tests:/app/tests
      - ./data:/app/data
      - ./artifacts:/app/artifacts
    networks: [shared]
    environment:
      TZ: Asia/Tokyo
networks:
  shared:
    external: true
    name: ${DOCKER_NETWORK}
```

### .env.example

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

ネットワーク名はMacでの接続例。ミニPCでは `shared-mysql` が参加するネットワーク名を指定する。実際の認証情報はローカルの `.env` に設定し、GitとDockerのビルド対象から除外する。データとモデルもGitの管理対象から外す。

### CLI仕様案

```bash
docker compose build predictor
CONFIG=configs/experiments/v001_baseline.yaml

# 個別に実行
docker compose run --rm predictor dataset --config "$CONFIG"
docker compose run --rm predictor train --config "$CONFIG"

# 学習完了時に出力された実行IDを指定する
RUN_ID=20261219_010000
docker compose run --rm predictor evaluate --experiment v001_baseline --run-id "$RUN_ID"
docker compose run --rm predictor backtest --experiment v001_baseline --run-id "$RUN_ID"

# 個別実行の代わりに、データ作成・学習・評価をまとめて実行
docker compose run --rm predictor run --config "$CONFIG"

# 大村12Rの予測例
docker compose run --rm predictor predict --experiment v001_baseline --run-id "$RUN_ID" \
  --stadium 24 --date 2026-12-19 --race 12

# テスト時はCLIのエントリーポイントを上書き
docker compose run --rm --entrypoint python predictor -m pytest
```

## 9. ミニPCでの運用

Dell OptiPlex 7070のUbuntu Serverで、収集と推論を別々のComposeサービスとして実行する。MacからはSSH・Tailscaleで管理する。

```mermaid
flowchart TD
    A["systemd timer"] --> B["収集コンテナ"]
    A --> C["予測コンテナ"]
    B --> D[("共有MySQL")]
    D --> C
    B --> E["HDD /data・元ファイル"]
    C --> F["NVMe・本番モデルとキャッシュ"]
    C --> G["HDD /data・Parquetと実験結果"]
    D --> H["HDD /data・DBバックアップ"]
```

上のCompose例は開発用の相対パスを使う。ミニPCでHDDへ保存する際は、ホスト側のマウント元を `/data/boatrace_predictor/data` と `/data/boatrace_predictor/artifacts` に変更する。本番モデルと一時キャッシュにはNVMe上の別ディレクトリを割り当てる。

| 実行時点 | 処理 |
|---|---|
| 毎日深夜 | 前日結果の反映後に過去成績を集計し、欠損を検査 |
| 週次・実験時 | 学習、評価、既存モデルとの比較。採用した実行IDを固定 |
| 締切5分前 | 取得済みの値で推論し、使用した時点とモデルを保存 |
| 結果確定後 | 予測と結果を照合し、払戻と返還を反映 |
| 毎日 | レポート作成、未予測レースと失敗原因の確認 |

## 10. 開発ロードマップ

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

### 初期版の受け入れテスト

- [ ] 予測時刻より後の展示や結果を追加しても、過去時点の特徴量は変わらない。
- [ ] 訓練・検証・テスト期間の間でレースIDが重複しない。
- [ ] 同一レースの6艇すべてについて特徴量の列順と型が学習時・推論時で一致する。
- [ ] 120組に重複や同じ艇の複数使用がなく、全確率が0以上1以下で総和と1の差が1e-6以内になる。
- [ ] 保存したモデルを読み直しても、同一入力で許容誤差内の確率を返す。
- [ ] 実行IDからデータ、設定、モデル、対象レース、評価結果を追跡できる。
