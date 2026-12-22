"""Check whether an experiment can train, without fitting models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import (
    AS_OF_MODE_EXPLORATORY,
    AS_OF_MODE_STRICT,
    EVALUATION_EXPLORATORY,
    EVALUATION_RECONSTRUCTED,
)
from boatrace_predictor.datasets.splitter import assign_splits
from boatrace_predictor.experiment_config import (
    dataset_as_of_mode,
    dataset_date_bounds,
    load_experiment_config,
    parse_period,
)
from boatrace_predictor.features.registry import uses_result_history
from boatrace_predictor.repositories.snapshot import SnapshotRepository

REQUIRED_TABLES = (
    "stadiums",
    "races",
    "race_entries",
    "source_fetches",
    "race_programs",
    "entry_programs",
    "entry_previews",
    "race_weather",
    "race_conditions",
    "race_results",
    "entry_results",
)
OPTIONAL_TABLES = ("motors", "boats")
WINDOW_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class WindowCoverage:
    name: str
    start_date: date
    end_date: date
    race_count: int
    labeled_trainable: int
    reconstructed_pre_deadline: int
    exploratory_bulk: int
    missing_deadline: int
    missing_result: int

    def as_line(self) -> str:
        return (
            f"{self.name} window={self.start_date.isoformat()}..{self.end_date.isoformat()} "
            f"races={self.race_count} labeled_trainable={self.labeled_trainable} "
            f"reconstructed_pre_deadline={self.reconstructed_pre_deadline} "
            f"exploratory_bulk={self.exploratory_bulk} "
            f"missing_deadline={self.missing_deadline} missing_result={self.missing_result}"
        )


@dataclass(frozen=True)
class PreflightResult:
    experiment: str
    as_of_mode: str
    stadium_numbers: list[int]
    prediction_minutes_before_deadline: int
    required_tables_missing: list[str]
    table_row_counts: dict[str, int]
    optional_tables: dict[str, str]
    weather_preview_rows: int
    weather_result_rows: int
    windows: dict[str, WindowCoverage]
    exclusion_counts: dict[str, int]
    evaluation_counts: dict[str, int]
    strict_train_labeled: int | None
    exploratory_train_labeled: int | None
    ready_to_train: bool
    reasons: list[str]
    notes: list[str]

    def report(self) -> str:
        table_counts = ",".join(
            f"{name}={self.table_row_counts[name]}"
            for name in REQUIRED_TABLES
            if name in self.table_row_counts
        )
        optional = ",".join(f"{name}={status}" for name, status in self.optional_tables.items())
        lines = [
            f"experiment={self.experiment}",
            f"as_of_mode={self.as_of_mode}",
            f"stadium_numbers={self.stadium_numbers}",
            "as_of_rule=available_at_utc <= prediction_at_utc",
            f"prediction_minutes_before_deadline={self.prediction_minutes_before_deadline}",
            "weather_phase=preview",
            f"required_tables_missing={self.required_tables_missing}",
            f"table_row_counts={{{table_counts}}}",
            f"optional_tables={{{optional}}}",
            f"weather_preview_rows={self.weather_preview_rows}",
            f"weather_result_rows={self.weather_result_rows}",
        ]
        for name in WINDOW_NAMES:
            window = self.windows.get(name)
            if window is not None:
                lines.append(window.as_line())
        lines.extend(
            [
                f"exclusions={self.exclusion_counts}",
                f"evaluation={self.evaluation_counts}",
                f"strict_train_labeled={self.strict_train_labeled}",
                f"exploratory_train_labeled={self.exploratory_train_labeled}",
                f"ready_to_train={str(self.ready_to_train).lower()}",
            ]
        )
        if self.reasons:
            lines.append("reasons:")
            lines.extend(f"- {reason}" for reason in self.reasons)
        if self.notes:
            lines.append("notes:")
            lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines)

    def failure_reason(self) -> str:
        return self.report()


def _empty_window(name: str, start: date, end: date) -> WindowCoverage:
    return WindowCoverage(
        name=name,
        start_date=start,
        end_date=end,
        race_count=0,
        labeled_trainable=0,
        reconstructed_pre_deadline=0,
        exploratory_bulk=0,
        missing_deadline=0,
        missing_result=0,
    )


def _table_status(engine: Engine) -> tuple[list[str], dict[str, int], dict[str, str]]:
    inspector = inspect(engine)
    missing: list[str] = []
    counts: dict[str, int] = {}
    optional: dict[str, str] = {}
    with engine.connect() as conn:
        for name in REQUIRED_TABLES:
            if not inspector.has_table(name):
                missing.append(name)
                continue
            counts[name] = int(conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar() or 0)
        for name in OPTIONAL_TABLES:
            if not inspector.has_table(name):
                optional[name] = "absent"
                continue
            rows = int(conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar() or 0)
            optional[name] = f"present:{rows}"
    return missing, counts, optional


def _count_window_races(
    races: pl.DataFrame,
    stadium_numbers: list[int],
    start: date,
    end: date,
) -> int:
    if races.height == 0:
        return 0
    filtered = races.filter(
        pl.col("stadium_number").is_in(stadium_numbers)
        & (pl.col("race_date") >= start)
        & (pl.col("race_date") <= end)
    )
    return int(filtered.height)


def _window_coverage(
    name: str,
    start: date,
    end: date,
    races: pl.DataFrame,
    stadium_numbers: list[int],
    raw_race_count: int,
) -> WindowCoverage:
    if races.height == 0 or "split" not in races.columns:
        return WindowCoverage(
            name=name,
            start_date=start,
            end_date=end,
            race_count=raw_race_count,
            labeled_trainable=0,
            reconstructed_pre_deadline=0,
            exploratory_bulk=0,
            missing_deadline=0,
            missing_result=0,
        )
    split_races = races.filter(pl.col("split") == name)
    if stadium_numbers and "stadium_number" in split_races.columns:
        split_races = split_races.filter(pl.col("stadium_number").is_in(stadium_numbers))
    missing_deadline = 0
    missing_result = 0
    if split_races.height and "exclusion_reasons" in split_races.columns:
        for reasons in split_races["exclusion_reasons"].to_list():
            if not reasons:
                continue
            if "missing_deadline" in reasons:
                missing_deadline += 1
            if "missing_result" in reasons:
                missing_result += 1
    reconstructed = 0
    exploratory = 0
    if split_races.height and "evaluation_kind" in split_races.columns:
        reconstructed = int(
            split_races.filter(pl.col("evaluation_kind") == EVALUATION_RECONSTRUCTED).height
        )
        exploratory = int(
            split_races.filter(pl.col("evaluation_kind") == EVALUATION_EXPLORATORY).height
        )
    labeled = 0
    if split_races.height and "is_trainable" in split_races.columns:
        labeled = int(split_races.filter(pl.col("is_trainable")).height)
    return WindowCoverage(
        name=name,
        start_date=start,
        end_date=end,
        race_count=raw_race_count if raw_race_count else int(split_races.height),
        labeled_trainable=labeled,
        reconstructed_pre_deadline=reconstructed,
        exploratory_bulk=exploratory,
        missing_deadline=missing_deadline,
        missing_result=missing_result,
    )


def _assemble_mode(
    tables: dict[str, pl.DataFrame],
    *,
    stadium_numbers: list[int],
    prediction_minutes_before_deadline: int,
    as_of_mode: str,
    result_history: bool,
    periods: dict[str, tuple[date, date]],
) -> tuple[pl.DataFrame, dict[str, int], dict[str, int]]:
    built = build_race_dataset(
        tables,
        stadium_numbers=stadium_numbers,
        prediction_minutes_before_deadline=prediction_minutes_before_deadline,
        include_labels=True,
        result_history=result_history,
        as_of_mode=as_of_mode,
    )
    races = assign_splits(
        built.races,
        train_start=periods["train"][0],
        train_end=periods["train"][1],
        validation_start=periods["validation"][0],
        validation_end=periods["validation"][1],
        test_start=periods["test"][0],
        test_end=periods["test"][1],
    )
    return races, built.exclusion_counts, built.evaluation_counts


def _train_labeled(races: pl.DataFrame) -> int:
    if races.height == 0 or "split" not in races.columns or "is_trainable" not in races.columns:
        return 0
    return int(races.filter((pl.col("split") == "train") & pl.col("is_trainable")).height)


def _reasons_and_notes(
    *,
    as_of_mode: str,
    stadium_numbers: list[int],
    missing_tables: list[str],
    windows: dict[str, WindowCoverage],
    weather_preview_rows: int,
    strict_train_labeled: int | None,
    exploratory_train_labeled: int | None,
) -> tuple[list[str], list[str], bool]:
    reasons: list[str] = []
    notes: list[str] = []
    for name in missing_tables:
        reasons.append(f"required table missing: {name}")

    train = windows["train"]
    if train.race_count == 0:
        reasons.append(
            f"train window {train.start_date.isoformat()}..{train.end_date.isoformat()} "
            f"has 0 races for stadiums {stadium_numbers}"
        )
    elif train.labeled_trainable == 0:
        if as_of_mode == AS_OF_MODE_STRICT and train.reconstructed_pre_deadline == 0:
            reasons.append(
                "strict as-of left 0 trainable labeled races in the train window "
                "(available_at_utc <= prediction_at_utc; weather phase=preview)"
            )
        if train.missing_deadline:
            reasons.append(f"train window missing_deadline={train.missing_deadline}")
        if train.missing_result:
            reasons.append(f"train window missing_result={train.missing_result}")
        reasons.append(
            f"train window {train.start_date.isoformat()}..{train.end_date.isoformat()} "
            f"has {train.race_count} races and 0 labeled trainable races"
        )

    if train.race_count > 0 and weather_preview_rows == 0:
        reasons.append("race_weather has 0 preview rows in the experiment date range")

    if train.labeled_trainable == 0:
        reasons.append("no trainable labeled rows")

    if (
        as_of_mode == AS_OF_MODE_STRICT
        and (strict_train_labeled or 0) == 0
        and (exploratory_train_labeled or 0) > 0
    ):
        notes.append(
            "historical mode can assemble train labels from later bulk rows; "
            "pass --data-mode historical (legacy --as-of-mode exploratory). "
            "Those rows stay exploratory_bulk and are not reconstructed_pre_deadline."
        )

    validation = windows["validation"]
    if validation.labeled_trainable == 0:
        notes.append(
            f"validation window {validation.start_date.isoformat()}.."
            f"{validation.end_date.isoformat()} has 0 labeled trainable races; "
            "training can start, and early stopping is skipped"
        )
    test = windows["test"]
    if test.labeled_trainable == 0:
        notes.append(
            f"test window {test.start_date.isoformat()}..{test.end_date.isoformat()} "
            "has 0 labeled trainable races; evaluate needs that window after training"
        )
    notes.append(
        "motors and boats tables are unused by v001 features; empty generation tables "
        "do not block this baseline train"
    )

    ready = not missing_tables and train.labeled_trainable > 0
    return reasons, notes, ready


def run_preflight(
    engine: Engine,
    config_path: Path,
    *,
    as_of_mode: str | None = None,
) -> PreflightResult:
    """Report missing tables, windows, labels, and as-of conditions.

    This assembles eligibility from collector tables. It does not fit models
    and does not write collector tables.
    """
    config = load_experiment_config(config_path)
    dataset_cfg = config["dataset"]
    experiment_name = str(config["experiment"]["name"])
    mode = dataset_as_of_mode(config, as_of_mode)
    stadium_numbers = [int(v) for v in dataset_cfg["stadium_numbers"]]
    minutes = int(dataset_cfg["prediction_minutes_before_deadline"])
    periods = {name: parse_period(dataset_cfg[name]) for name in WINDOW_NAMES}
    start_date, end_date = dataset_date_bounds(config)

    missing, table_counts, optional = _table_status(engine)
    empty_windows = {
        name: _empty_window(name, periods[name][0], periods[name][1]) for name in WINDOW_NAMES
    }
    if missing:
        reasons, notes, ready = _reasons_and_notes(
            as_of_mode=mode,
            stadium_numbers=stadium_numbers,
            missing_tables=missing,
            windows=empty_windows,
            weather_preview_rows=0,
            strict_train_labeled=None,
            exploratory_train_labeled=None,
        )
        return PreflightResult(
            experiment=experiment_name,
            as_of_mode=mode,
            stadium_numbers=stadium_numbers,
            prediction_minutes_before_deadline=minutes,
            required_tables_missing=missing,
            table_row_counts=table_counts,
            optional_tables=optional,
            weather_preview_rows=0,
            weather_result_rows=0,
            windows=empty_windows,
            exclusion_counts={},
            evaluation_counts={},
            strict_train_labeled=None,
            exploratory_train_labeled=None,
            ready_to_train=ready,
            reasons=reasons,
            notes=notes,
        )

    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=stadium_numbers,
        start_date=start_date,
        end_date=end_date,
    )
    weather = tables.get("race_weather", pl.DataFrame())
    preview_rows = 0
    result_rows = 0
    if weather.height and "phase" in weather.columns:
        preview_rows = int(weather.filter(pl.col("phase") == "preview").height)
        result_rows = int(weather.filter(pl.col("phase") == "result").height)

    raw_races = tables["races"]
    assembled: dict[str, tuple[pl.DataFrame, dict[str, int], dict[str, int]]] = {}
    for candidate in (AS_OF_MODE_STRICT, AS_OF_MODE_EXPLORATORY):
        assembled[candidate] = _assemble_mode(
            tables,
            stadium_numbers=stadium_numbers,
            prediction_minutes_before_deadline=minutes,
            as_of_mode=candidate,
            result_history=uses_result_history(config["features"]),
            periods=periods,
        )

    races, exclusion_counts, evaluation_counts = assembled[mode]
    windows = {}
    for name in WINDOW_NAMES:
        start, end = periods[name]
        windows[name] = _window_coverage(
            name,
            start,
            end,
            races,
            stadium_numbers,
            _count_window_races(raw_races, stadium_numbers, start, end),
        )

    strict_train = _train_labeled(assembled[AS_OF_MODE_STRICT][0])
    exploratory_train = _train_labeled(assembled[AS_OF_MODE_EXPLORATORY][0])
    reasons, notes, ready = _reasons_and_notes(
        as_of_mode=mode,
        stadium_numbers=stadium_numbers,
        missing_tables=missing,
        windows=windows,
        weather_preview_rows=preview_rows,
        strict_train_labeled=strict_train,
        exploratory_train_labeled=exploratory_train,
    )
    return PreflightResult(
        experiment=experiment_name,
        as_of_mode=mode,
        stadium_numbers=stadium_numbers,
        prediction_minutes_before_deadline=minutes,
        required_tables_missing=missing,
        table_row_counts=table_counts,
        optional_tables=optional,
        weather_preview_rows=preview_rows,
        weather_result_rows=result_rows,
        windows=windows,
        exclusion_counts=exclusion_counts,
        evaluation_counts=evaluation_counts,
        strict_train_labeled=strict_train,
        exploratory_train_labeled=exploratory_train,
        ready_to_train=ready,
        reasons=reasons,
        notes=notes,
    )


def processed_dataset_train_failure(
    entries: pl.DataFrame,
    config: dict[str, Any],
    *,
    as_of_mode: str | None = None,
) -> str | None:
    """Return the shared empty-train reason for a processed dataset, or None."""
    mode = dataset_as_of_mode(config, as_of_mode)
    train_start, train_end = parse_period(config["dataset"]["train"])
    labeled = 0
    race_count = 0
    if entries.height and "split" in entries.columns:
        train_entries = entries.filter(pl.col("split") == "train")
        race_count = int(train_entries["race_id"].n_unique()) if train_entries.height else 0
        if train_entries.height and "is_trainable" in train_entries.columns:
            labeled = int(train_entries.filter(pl.col("is_trainable"))["race_id"].n_unique())
    if labeled > 0:
        return None
    return "\n".join(
        [
            f"as_of_mode={mode}",
            (
                f"train window={train_start.isoformat()}..{train_end.isoformat()} "
                f"races={race_count} labeled_trainable={labeled}"
            ),
            "ready_to_train=false",
            "reasons:",
            (
                f"- train window {train_start.isoformat()}..{train_end.isoformat()} "
                f"has {race_count} races and {labeled} labeled trainable races"
            ),
            "- no trainable labeled rows",
        ]
    )
