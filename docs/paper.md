# 大村の仮想購入サービス

大村（24）のみ。実投票・外部送信なし。収集 MySQL には読み取り専用で接続する。購入判定は各戦略で独立し、1レースにつき各100円。合算運用の成績ではない。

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
