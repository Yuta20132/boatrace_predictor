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

## v004_motor

For each stadium and motor generation, use up to 20 earlier finishes in places 1–6. `motor_top2_rate_20` is the fraction in first or second. `motor_adjusted_top2_20` averages each top-two indicator minus the corresponding driver's published national top-two percentage divided by 100. Missing driver rates are excluded from that average. Both columns start empty.

Strict mode requires an explicit motor ID and uses only program and result versions available at prediction time. Historical evaluation excludes the target day. If the ID is absent, the Omura experiment groups by number within the published fleet periods below, through 2026-11-30. This proxy cannot identify individual replacements within a period.

Fleet start dates come from [2021-07-01](https://teimon.jp/motorchange/), [2022-06-30](https://boat-fan.jp/howto/page/?pstid=557), [2023-06-20](https://kyounboat.com/g1oomura71th2023/), [2024-06-19](https://omurakyotei.jp/data/motor_sp.php), [2025-06-22](https://m-kyotei.jp/wpadm/wp-content/uploads/2025/07/%E3%83%9E%E3%83%B3%E3%82%B9%E3%83%AA%E3%83%BC%EF%BC%BF599-7%E6%9C%88%E5%8F%B7%E5%87%BA%E5%8A%9B%EF%BC%88%E8%A6%8B%E9%96%8B%E3%81%8D%EF%BC%89.pdf#page=9) and [2026-05-24](https://omurakyotei.jp/data/motor.php).

Run `uv run python scripts/compare_v002.py data/processed/v001_baseline/<dataset-id> --motor` for the historical comparison.

## v011_derived

Use `VERSION = 'v011'` in notebooks 03 and 04. The notebook builds a separate dataset from v008. Notebook 03 initially compares all 52 inputs against the original 44. Notebook 04 varies only the eight new columns by default.

| Feature | Calculation |
| --- | --- |
| local_national_win_diff | Local minus national win rating |
| national_third_pct | National top-three minus top-two percentage, in percentage points |
| course_shift | Entry number minus exhibition course, positive for inward movement |
| exhibition_st_delta | Exhibition ST minus published average ST, in seconds |
| inside_win_margin / outside_win_margin | Own national win rating minus the highest on that side |
| inside_st_margin / outside_st_margin | Minimum average ST on that side minus own average ST, in seconds |

Sides follow exhibition course order within the same race. Both margins are positive for an advantage. They require a complete permutation of courses 1–6 and at least one valid opponent on the relevant side. Nonpositive win ratings and average ST are treated as unavailable for these calculations. Signed exhibition ST is preserved.
