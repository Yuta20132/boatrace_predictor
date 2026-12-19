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

## Disabled later flags

`racer_history`, `course`, `original_exhibition`, `start_timing`, `tide`, `meeting`, `interaction`, and `comment` are present in `v001_baseline.yaml` and set false. On this tree, `build_features` ignores unknown or unimplemented true flags. Enabling a later flag does not add columns until a later feature module lands.

## Null handling

Missing previews stay null. Exhibition-only columns are not filled from results. Result-phase weather is dropped before the as-of join; only `phase=preview` is used.
