# Evaluation

Probability evaluation and payout backtests are separate.

## Probability metrics

`evaluate_races` scores 120 trifecta probabilities on labeled races:

- LogLoss and Brier score
- calibration bins
- first-place hit rate
- trifecta Top1, Top5, and Top10 hit rates

`compare_experiments` restricts two runs to shared race IDs. `group_metric_by_key` can group a metric by stadium or month; this tree has no evaluate CLI that writes `metrics.json`.

These metrics can be computed on synthetic probabilities. Real LogLoss for `v001_baseline` needs the YAML train, validation, and test periods.

Before training, `preflight --config configs/experiments/v001_baseline.yaml` reports missing tables, window race counts, labeled trainable counts, and as-of conditions without fitting models. The v001 default is `historical`, which can train on stored past rows fetched after the race and keeps those rows labeled `exploratory_bulk`. `--data-mode point_in_time` (legacy `--as-of-mode strict`) is the pre-deadline reconstruction path.

## Odds and payouts

Odds stay out of the base model inputs. A real backtest needs pre-deadline odds snapshots and confirmed payouts and refunds. Races without pre-deadline odds leave the return evaluation and are counted. Later prices must not fill missing odds. This tree has no odds reader and no backtest engine.

Fixture probabilities and fixture payouts are wiring checks. They are not Phase 5 or Phase 8 results.
