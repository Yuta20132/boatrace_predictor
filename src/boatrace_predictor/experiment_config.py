"""Helpers for reading experiment YAML used by pipelines."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from boatrace_predictor.config import load_yaml_config
from boatrace_predictor.datasets.modes import normalize_as_of_mode


def load_experiment_config(path: Path) -> dict[str, Any]:
    config = load_yaml_config(path)
    for key in ("experiment", "dataset", "features", "model"):
        if key not in config or not isinstance(config[key], dict):
            raise ValueError(f"Missing mapping '{key}' in {path}")
    return config


def parse_period(period: dict[str, Any]) -> tuple[date, date]:
    return date.fromisoformat(str(period["start_date"])), date.fromisoformat(
        str(period["end_date"])
    )


def dataset_as_of_mode(config: dict[str, Any], override: str | None = None) -> str:
    if override is not None:
        return normalize_as_of_mode(override)
    dataset = config.get("dataset", {})
    if "data_mode" not in dataset:
        return normalize_as_of_mode(dataset.get("as_of_mode"))
    mode = normalize_as_of_mode(dataset["data_mode"])
    if "as_of_mode" in dataset and normalize_as_of_mode(dataset["as_of_mode"]) != mode:
        raise ValueError("Conflicting dataset.data_mode and dataset.as_of_mode")
    return mode


def dataset_date_bounds(
    config: dict[str, Any],
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[date, date]:
    dataset = config["dataset"]
    periods = [parse_period(dataset[name]) for name in ("train", "validation", "test")]
    start = start_date if start_date is not None else min(p[0] for p in periods)
    end = end_date if end_date is not None else max(p[1] for p in periods)
    if start > end:
        raise ValueError(f"dataset start_date {start} is after end_date {end}")
    return start, end
