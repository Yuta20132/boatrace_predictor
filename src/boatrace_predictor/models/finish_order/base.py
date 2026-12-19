"""Shared LightGBM helpers for finish-order models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier


@dataclass
class BinaryBooster:
    booster: lgb.Booster

    def predict_positive(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(matrix), dtype=float)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> BinaryBooster:
        return cls(lgb.Booster(model_file=str(path)))


def frame_to_matrix(frame: pl.DataFrame, feature_columns: list[str]) -> np.ndarray:
    work = frame
    missing = [c for c in feature_columns if c not in work.columns]
    if missing:
        work = work.with_columns([pl.lit(None).alias(c) for c in missing])
    matrix = work.select(feature_columns).to_numpy()
    return np.asarray(matrix, dtype=float)


def train_binary_classifier(
    features: pl.DataFrame,
    labels: list[int],
    feature_columns: list[str],
    params: dict[str, Any],
    seed: int,
) -> BinaryBooster:
    model_params = {
        key: value
        for key, value in params.items()
        if key not in {"early_stopping_rounds", "verbose", "metric"}
    }
    model_params.setdefault("objective", "binary")
    model_params["random_state"] = seed
    model_params["verbosity"] = -1
    model = LGBMClassifier(**model_params)
    model.fit(frame_to_matrix(features, feature_columns), np.asarray(labels))
    return BinaryBooster(model.booster_)


def positive_proba(
    model: BinaryBooster, features: pl.DataFrame, feature_columns: list[str]
) -> np.ndarray:
    return model.predict_positive(frame_to_matrix(features, feature_columns))
