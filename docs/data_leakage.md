# Data leakage rules

v001 training defaults to `dataset.data_mode: historical` (legacy `as_of_mode: exploratory`) so stored past rows can train when every fetch is after the race. Those races stay labeled `exploratory_bulk`. Live single-race `predict` and `predict-job` stay `point_in_time` (legacy `as_of_mode: strict`) unless a mode is set on the CLI.

## Allowed at prediction time

- Deadline and program rows available by `prediction_at_utc`
- Previews and conditions available by that time
- Weather rows with `phase=preview` that were available by that time

## Exclusions in point_in_time mode

- Target-race start timing, actual course, finish order, payouts, and result-phase weather
- Exhibition, program, or weather rows whose `available_at_utc` is after the prediction time
- Odds, as model inputs
- Missing pre-deadline odds filled from later or closing prices
- Past results that were not available by the prediction time

Adding a later preview or result must not change features for the earlier prediction time.

## Exploratory bulk rows

Historical mode fills missing keys with later snapshots of stored past rows. Earlier eligible rows take priority. Target-race outcomes and result weather remain excluded from features. Weather stays `phase=preview`; missing preview weather is not filled from result-phase weather. Those races stay labeled `exploratory_bulk`. They are not treated as reconstructed pre-deadline rows. Exploratory counts are reported separately from `reconstructed_pre_deadline`. Future pre-deadline collection is not assumed to be present.

## Labels

Finish labels join only after features are built, and only when labels are requested. Inference assembly must omit finish labels. Split assignment is by race ID and date, so the six boats of one race stay in one split.
