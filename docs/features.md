# Features

v001 features are built from assembled entry rows. The builder does not query the database.

## Enabled v001 groups

- `basic`: entry number
- `racer`: published racer rates and ST averages from the program
- `motor` / `boat`: published two-quinella and three-quinella rates from `entry_programs`
- `exhibition`: course, ST, and exhibition time from previews
- `weather`: preview-phase wind, wave, and water temperature
- `relative`: within-race rank and difference from mean and best

Empty `motors` / `boats` tables do not block v001, because those rates come from `entry_programs`. Generation-aware motor or boat history is a later data requirement.

## v002_racer_history

The four new columns measure wins over the last 5, 20 and 50 finishes and top-two finishes over the last 20. Windows use available places 1–6 at the same stadium from the training start, ordered by race date and number. Empty histories stay null.

Strict mode selects program and result versions available at prediction time. Historical mode uses final standings through the previous calendar day in Japan. The entire target day is excluded and the evaluation is labeled `exploratory_bulk`. Later corrections may be present.

To reuse an existing fully bulk v001 dataset, run `uv run python scripts/compare_v002.py data/processed/v001_baseline/<dataset-id>`. This preserves v001 features and splits, then trains v002 and scores validation and test separately.

## v003_course

This experiment adds only `course_win_rate` and `course_top2_rate` to v001. It matches the current exhibition course to the racer's earlier actual courses at the same stadium. It counts finishes 1–6 from the training start. Missing exhibition courses or empty histories yield null. Strict mode uses results available by the cutoff. Historical evaluation excludes the entire target day.

To reuse v001, export `scripts/v003_courses.sql` as TSV with headers from a read-only session. Run `uv run python scripts/compare_v002.py data/processed/v001_baseline/<dataset-id> --courses <results.tsv>`. The script checks racer identities and placings against v001 before fitting.

## Null handling

Missing previews stay null. Exhibition-only columns are not filled from results. Result-phase weather is dropped before the as-of join; only `phase=preview` is used.
