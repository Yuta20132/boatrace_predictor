# Evaluation

Probability evaluation and payout backtests are separate.

## Probability metrics

`evaluate_races` scores 120 trifecta probabilities on labeled races:

- LogLoss and Brier score
- calibration bins
- first-place hit rate
- trifecta Top1, Top5, and Top10 hit rates

`compare_experiments` restricts two runs to shared race IDs. `group_metric_by_key` can group a metric by stadium or month. `evaluate` writes `metrics.json`, including nested `payouts` and `odds` sections that stay separate from these accuracy scores.

These metrics can be computed on synthetic probabilities. Real LogLoss for `v001_baseline` needs the YAML train, validation, and test periods.

Before training, `preflight --config configs/experiments/v001_baseline.yaml` reports missing tables, window race counts, labeled trainable counts, and as-of conditions without fitting models. The v001 default is `historical`, which can train on stored past rows fetched after the race and keeps those rows labeled `exploratory_bulk`. `--data-mode point_in_time` (legacy `--as-of-mode strict`) is the pre-deadline reconstruction path.

## Odds and payouts

Odds stay out of the base model inputs. `evaluate` and `backtest` read collector tables `payouts`, `race_results.refund_entries`, `trifecta_odds`, `odds_snapshots`, and `source_fetches`.

Return scoring uses confirmed trifecta rows in `payouts`. The ticket is the model's highest-probability combination. A hit returns `amount_yen`. A ticket that includes a boat in `race_results.refund_entries` returns the stake. Races with neither a trifecta payout nor a refund are skipped and counted. This settlement is labeled `confirmed_payout_settlement`. It is not a pre-deadline odds return. Payout amounts are not converted into odds.

The nested `odds` section still scores the existing top expected-value rule on odds available by `prediction_at_utc`. Races without pre-deadline odds leave that odds return and are counted. Later prices and closing snapshots (`is_closing=1`) must not fill missing odds. Empty `odds_snapshots` or `trifecta_odds` skip only the odds return. Historical feature assembly does not relax the odds cutoff.

Fixture probabilities and fixture payouts are wiring checks. They are not Phase 5 or Phase 8 results.
