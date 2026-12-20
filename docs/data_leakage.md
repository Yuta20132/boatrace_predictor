# Data leakage rules

The default as-of mode is `strict`.

## Allowed at prediction time

- Deadline and program rows available by `prediction_at_utc`
- Previews and conditions available by that time
- Weather rows with `phase=preview` that were available by that time

## Not allowed as features

- Target-race start timing, actual course, finish order, payouts, and result-phase weather
- Exhibition, program, or weather rows whose `available_at_utc` is after the prediction time
- Odds, as model inputs
- Past results that were not available by the prediction time

Adding a later preview or result must not change features for the earlier prediction time.

## Exploratory bulk rows

Rows fetched after the race can be assembled only when `--as-of-mode exploratory` or the matching YAML value is set. Those races stay labeled `exploratory_bulk`. They are not treated as reconstructed pre-deadline rows. Exploratory counts are reported separately from `reconstructed_pre_deadline`.

## Labels

Finish labels join only after features are built, and only when labels are requested. Inference assembly must omit finish labels. Split assignment is by race ID and date, so the six boats of one race stay in one split.
