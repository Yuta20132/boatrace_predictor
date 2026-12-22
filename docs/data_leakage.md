# Data leakage rules

The default is `dataset.data_mode: point_in_time` (legacy `as_of_mode: strict`).

## Allowed at prediction time

- Deadline and program rows available by `prediction_at_utc`
- Previews and conditions available by that time
- Weather rows with `phase=preview` that were available by that time

## Exclusions in point_in_time mode

- Target-race start timing, actual course, finish order, payouts, and result-phase weather
- Exhibition, program, or weather rows whose `available_at_utc` is after the prediction time
- Odds, as model inputs
- Past results that were not available by the prediction time

Adding a later preview or result must not change features for the earlier prediction time.

## Exploratory bulk rows

Use `--data-mode historical` (legacy `--as-of-mode exploratory`) or the matching YAML value to fill missing keys with later snapshots. Earlier eligible rows take priority. Target-race outcomes and result weather remain excluded from features. Those races stay labeled `exploratory_bulk`. They are not treated as reconstructed pre-deadline rows. Exploratory counts are reported separately from `reconstructed_pre_deadline`.

## Labels

Finish labels join only after features are built, and only when labels are requested. Inference assembly must omit finish labels. Split assignment is by race ID and date, so the six boats of one race stay in one split.
