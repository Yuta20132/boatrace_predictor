# Evaluation

Probability evaluation and payout backtests are separate.

## Probability metrics

`evaluate_races` scores 120 trifecta probabilities on labeled races:

- LogLoss and Brier score
- calibration bins
- first-place hit rate
- trifecta Top1, Top5, and Top10 hit rates

`compare_experiments` restricts two runs to shared race IDs. `group_metric_by_key` can group a metric by stadium or month. `evaluate` writes `metrics.json`, including a nested `odds` section that stays separate from these accuracy scores.

These metrics can be computed on synthetic probabilities. Real LogLoss for `v001_baseline` needs the YAML train, validation, and test periods.

Before training, `preflight --config configs/experiments/v001_baseline.yaml` reports missing tables, window race counts, labeled trainable counts, and as-of conditions without fitting models. The v001 default is `historical`, which can train on stored past rows fetched after the race and keeps those rows labeled `exploratory_bulk`. `--data-mode point_in_time` (legacy `--as-of-mode strict`) is the pre-deadline reconstruction path.

## Odds and payouts

Odds stay out of the base model inputs. `evaluate` and `backtest` read collector tables `trifecta_odds`, `odds_snapshots`, `payouts`, `race_results.refund_entries`, and `source_fetches`. Ticket selection uses the existing top expected-value rule on odds available by `prediction_at_utc`. Settlement uses confirmed trifecta payouts and refunds. Metrics are return rate and max drawdown. Races without pre-deadline odds leave the return evaluation and are counted. Later prices and closing snapshots (`is_closing=1`) must not fill missing odds. Historical feature assembly does not relax this odds cutoff.

Confirmed `payouts` and `race_results.refund_entries` settle a ticket after the result. They are not pre-deadline odds. Empty `odds_snapshots` or `trifecta_odds` leave every race out of the return evaluation.

A real return rate needs pre-deadline odds snapshots. Fixture probabilities and fixture payouts are wiring checks. They are not Phase 5 or Phase 8 results.
