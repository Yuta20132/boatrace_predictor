"""Predict production entry course from exhibition features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from boatrace_predictor.models.finish_order.base import frame_to_matrix

DEFAULT_FEATURES = ["exhibition_course", "exhibition_st", "entry_number"]


@dataclass
class EntryCoursePredictor:
    booster: lgb.Booster
    feature_columns: list[str]

    @classmethod
    def train(
        cls,
        features: pl.DataFrame,
        labels: list[int],
        feature_columns: list[str] | None = None,
        params: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> EntryCoursePredictor:
        columns = feature_columns or DEFAULT_FEATURES
        model_params = dict(params or {})
        model_params.setdefault("n_estimators", 20)
        model_params.setdefault("num_leaves", 8)
        model_params.setdefault("min_child_samples", 1)
        model_params["objective"] = "multiclass"
        model_params["num_class"] = 6
        model_params["random_state"] = seed
        model_params["verbosity"] = -1
        encoded = [int(label) - 1 for label in labels]
        model = LGBMClassifier(**model_params)
        model.fit(frame_to_matrix(features, columns), np.asarray(encoded))
        return cls(model.booster_, columns)

    def predict(self, features: pl.DataFrame) -> list[int]:
        raw = np.asarray(self.booster.predict(frame_to_matrix(features, self.feature_columns)))
        if raw.ndim == 1:
            indices = raw.astype(int)
        else:
            indices = np.argmax(raw, axis=1)
        return [int(index) + 1 for index in indices]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path, feature_columns: list[str] | None = None) -> EntryCoursePredictor:
        return cls(lgb.Booster(model_file=str(path)), feature_columns or DEFAULT_FEATURES)
