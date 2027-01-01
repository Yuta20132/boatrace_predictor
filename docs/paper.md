# 場別の自動予測

## 多摩川の3戦略（仮想購入専用）

ミニPCの `~/projects/boatrace_tamagawa_paper` で実行する。Aは従来の厳選条件、Bは乗り替わり補正、Cは水温・モーター整備の複合補正。締切5分前までに通常展示・気象・独自展示が揃った場合に判定し、各戦略1点100円で `ledger/paper.sqlite3` に記録する。大村の公開処理とは独立している。

```sh
docker compose --env-file ../boatrace_predictor/.env -f compose.tamagawa.yaml up -d --no-build
docker compose --env-file ../boatrace_predictor/.env -f compose.tamagawa.yaml exec -T paper python -m boatrace_predictor.paper.tamagawa status
docker compose --env-file ../boatrace_predictor/.env -f compose.tamagawa.yaml stop paper
```

学習環境でノート36の入力・過去の出力を揃えて `uv run python scripts/export_tamagawa.py` を実行すると、購入判定の一致を検証して `artifacts/tamagawa` を生成する。配備対象はこのディレクトリと `src`、`configs`、`compose.tamagawa.yaml`。台帳は配備対象から除く。全国の基礎履歴は2026年12月30日までで、翌日以降はDBから前日までの結果と展示を追加する。選手の節内調整比較と確認済み機材交換日は学習時点で固定。

## 多摩川の旧サービス（予測のみ）

[07](../notebooks/07_tamagawa.ipynb)・[08](../notebooks/08_tamagawa_evaluation.ipynb)・[09](../notebooks/09_tamagawa_rolling.ipynb) で準備したモデルを使う。この構成では仮想購入を行わない。サービスは締切5分前までの入力で予測し、専用の `artifacts/paper/venues/05/paper.sqlite3` に記録する。大村用の publish は多摩川の台帳を参照しない。

| 版 | 入力と出力 |
|---|---|
| fixed | 2026年1月固定版。出走表・展示・展示時気象を用いる8モデルの平均 |
| quarterly | 多摩川で選んだ同じ8構成を四半期ごとに再学習 |
| program | 2026年1月固定の出走表だけのモデル。`--include-program` 指定時に独立して記録 |

次の2コマンドはローカルの台帳確認とCSV出力に使う。履歴を再現する一時台帳と運用台帳は別のため、ノートの実行直後はCSVのヘッダーだけが出力される。

```sh
uv run --group notebook python -m boatrace_predictor.paper status --stadium 05 --include-program
uv run --group notebook python -m boatrace_predictor.paper predictions --stadium 05
```

当日の番組・展示・気象が収集される環境で多摩川だけを起動する場合は `docker compose up -d --build paper-tamagawa` を使う。停止は `docker compose stop paper-tamagawa`。展示値が欠ければ fixed と quarterly は見送り、program は独立に判定する。台帳とモデルは場別で、別の場のモデルを代用しない。

## 大村の仮想購入サービス

既定の paper は大村（24）のみ。実投票・外部送信なし。収集 MySQL には読み取り専用で接続する。購入判定は各戦略で独立し、1レースにつき各100円。合算運用の成績ではない。

| 台帳の戦略名 | モデル | 条件 |
|---|---|---|
| 4-B | 2026年1月版固定 | No.4-B |
| at_least_two | 2026年1月版固定 | 同じ8モデルで4-B、4-C、7-Aのうち2つ以上 |
| all_three | 1・4・7・10月に更新 | その四半期の8モデルで3つすべて |

全モデルの最上位買い目のうち最多のものを選び、同票首位は見送る。その買い目に対して4-Bと4-Cは12%以上15%未満が4票以上、7-Aは10%以上15%未満が8票必要。4-BはA1・A2が計4人以上、4-Cは全国勝率の最大差が4未満。風向番号3〜7、風速3m/sは全戦略で見送り。

## 起動と確認

リポジトリ直下で実行する。初期登録には既存の artifacts/wf_fixed/three 配下の2026-01版と当四半期版、artifacts/v011_grid/input が指す dataset が必要。別端末では初期登録済みの artifacts/paper を停止中にまとめて移す。モデルや台帳はGit管理外。

```sh
uv run python -m boatrace_predictor.paper init
docker compose up -d --build paper
docker compose exec paper python -m boatrace_predictor.paper status
docker compose logs --tail 50 paper
docker compose exec -T paper python -m boatrace_predictor.paper export > artifacts/paper/history.csv
docker compose stop paper
```

既存の predictor イメージを使う場合は --build を --no-build に替える。通常の predictor コマンドで paper は起動しない。稼働には Docker、.env の DB 接続・共有ネットワーク、別プロセスの収集系が必要。サービスは30秒間隔で当日の出走表・展示・展示時天候と未精算の結果を照会する。開催日・レース番号は日本時間、各時刻はUTC。

- heartbeat の races が0なら当日の大村レースが未登録。休催か収集停止かを収集側で確認する。health は処理の生存と四半期版の準備を確認し、入力の鮮度を保証しない。
- 締切5分前までに利用可能だった情報に限定。締切後の埋め戻しは行わない。issues に欠損・時間切れなどが残る。入力が不足する場合は締切前まで再試行する。
- 四半期初めに直近1年を早期停止用、その前の3年を学習用に使用。履歴学習のみ後日取得を許可。2026年11月までの初期履歴と以降の収集DBを結合する。月単位の欠落や学習失敗時は四半期版を保留し1時間ごとに再試行する。各月内の収集漏れは別途点検する。既存の版を上書きしない。
- 未確定は pending に残し、返還・中止は100円返還。同一取得版の3連単払戻で精算する。確定後の訂正は自動上書きしない。収集DBに履歴を保持すること。停止後でも起動時に未精算分を再照合する。
- status は戦略別件数と精算済み収支・回収率、モデルの識別子を出力。export は仮想購入分のみ。見送りを含む全予測・特徴量・取得ID・8モデル各120通りの確率は artifacts/paper/paper.sqlite3 の forecasts、購入は bets、精算は results、照合済みと未精算の一覧は history に保存する。
- 再起動は docker compose restart paper。復旧用バックアップは停止して artifacts/paper 全体をコピーする。フォルダを初期化すると重複防止の履歴も失うので既存台帳を保持する。

## MySQLへの連携

予測サービスは従来どおりSQLiteに記録する。別コンテナ publish が台帳を読み取り専用で開き、10秒ごとに未処理の予測と精算を転送する。連携が停止しても paper は動作を続ける。再起動時に台帳を再走査し、同一予測の重複登録を防ぐ。

1. crawler の migration 010 適用済みの同じDBに管理者が [sql/paper.sql](../sql/paper.sql) を適用する。
2. .env は予測・照合用の読み取り専用接続のままにする。別の .env.publish（権限600）に PUBLISH_USER と PUBLISH_PASSWORD を設定する。専用ユーザーの権限は下表の5表への SELECT と INSERT に限る。
3. paper の初期化後に以下を実行する。

```sh
docker compose up -d --build paper publish
docker compose ps paper publish
docker compose logs --tail 20 publish
```

| 表 | 保存内容 |
|---|---|
| prediction_sets | 固定版と四半期版ごとの予測ID、時刻、入力ハッシュ、使用取得ID、欠損 |
| trifecta_predictions | 8モデルの確率の算術平均、1予測120通り |
| prediction_evidence | 6艇の番組・展示・展示時気象の非欠損値。予測時点の元行と照合する |
| paper_decisions | 8モデル個別の全確率、投票、一致条件、見送り理由、戦略別仮想購入額 |
| paper_settlements | 確定結果の取得ID、精算時刻、結果、仮想購入1件あたりの払戻円 |

予測と判定は同一トランザクションで保存する。予測基準は締切5分前。締切後の初回転送は replay となり公開時刻は NULL。締切直前の処理で期限を超えた場合はロールバックし次回再試行する。通常のAPIは公開済み live だけを返す。SQLiteでの実際の保存時刻は saved_at_utc に残す。全時刻UTC。

run_id は omura-{fixed または quarterly}-mean8-v1-{モデルのSHA256}。API の ADOPTED_RUN_ID が未設定の場合は最新公開版1件がレースの代表になる。版を固定する場合は採用 run_id を指定し、四半期更新時にも見直す。平均確率の順位と各モデルの最多票による購入判定は一致しない場合がある。判定は decision.decisions を参照する。精算は結果公開後に追加する。stakes_yen のキーごとに1件と数え、未精算を外れ扱いしない。

```sql
SELECT p.prediction_id,p.race_id,p.mode,p.run_id,d.family,p.prediction_at_utc,
       p.published_at_utc,d.decision,d.stakes_yen,s.outcome,s.returned_per_bet_yen
FROM prediction_sets p JOIN paper_decisions d USING(prediction_id)
LEFT JOIN paper_settlements s USING(prediction_id)
ORDER BY p.prediction_at_utc DESC,d.family LIMIT 20;
```

boatrace_agent では compose.reader.yaml を使い read-prediction --prediction-id ID で参照する。検証用は --replay を明示する。公開済み予測の解説入力に精算情報は含めない。
