"""Predict production start timing from pre-race exhibition features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor

from boatrace_predictor.models.finish_order.base import frame_to_matrix

DEFAULT_FEATURES = ["exhibition_st", "exhibition_time_sec", "average_st", "entry_number"]


@dataclass
class StartTimingPredictor:
    booster: lgb.Booster
    feature_columns: list[str]

    @classmethod
    def train(
        cls,
        features: pl.DataFrame,
        labels: list[float],
        feature_columns: list[str] | None = None,
        params: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> StartTimingPredictor:
        columns = feature_columns or DEFAULT_FEATURES
        model_params = dict(params or {})
        model_params.setdefault("n_estimators", 20)
        model_params.setdefault("num_leaves", 8)
        model_params.setdefault("min_child_samples", 1)
        model_params["random_state"] = seed
        model_params["verbosity"] = -1
        model = LGBMRegressor(**model_params)
        model.fit(frame_to_matrix(features, columns), np.asarray(labels, dtype=float))
        return cls(model.booster_, columns)

    def predict(self, features: pl.DataFrame) -> np.ndarray:
        return np.asarray(
            self.booster.predict(frame_to_matrix(features, self.feature_columns)),
            dtype=float,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path, feature_columns: list[str] | None = None) -> StartTimingPredictor:
        return cls(lgb.Booster(model_file=str(path)), feature_columns or DEFAULT_FEATURES)


def start_timing_mae(predicted: np.ndarray, actual: list[float]) -> float:
    target = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs(predicted - target)))
