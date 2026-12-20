"""Reload a processed Parquet dataset written by the dataset pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class LoadedDataset:
    entries: pl.DataFrame
    races: pl.DataFrame
    features: pl.DataFrame
    exclusions: dict[str, object]
    output_dir: Path


def load_processed_dataset(path: Path) -> LoadedDataset:
    """Read entries, races, features, and exclusions from a dataset directory."""
    directory = Path(path)
    required = ("entries.parquet", "races.parquet", "features.parquet")
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(f"dataset directory {directory} is missing {missing}")
    exclusions: dict[str, object] = {}
    exclusions_path = directory / "exclusions.json"
    if exclusions_path.exists():
        payload = json.loads(exclusions_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            exclusions = payload
    return LoadedDataset(
        entries=pl.read_parquet(directory / "entries.parquet"),
        races=pl.read_parquet(directory / "races.parquet"),
        features=pl.read_parquet(directory / "features.parquet"),
        exclusions=exclusions,
        output_dir=directory,
    )
