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
    return normalize_as_of_mode(config.get("dataset", {}).get("as_of_mode"))


def dataset_date_bounds(config: dict[str, Any]) -> tuple[date, date]:
    dataset = config["dataset"]
    periods = [parse_period(dataset[name]) for name in ("train", "validation", "test")]
    start = min(p[0] for p in periods)
    end = max(p[1] for p in periods)
    return start, end
