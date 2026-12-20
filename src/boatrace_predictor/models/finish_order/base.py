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
    eval_features: pl.DataFrame | None = None,
    eval_labels: list[int] | None = None,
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
    fit_kwargs: dict[str, Any] = {}
    early_stopping_rounds = params.get("early_stopping_rounds")
    if (
        eval_features is not None
        and eval_labels is not None
        and eval_features.height > 0
        and len(eval_labels) > 0
        and early_stopping_rounds
    ):
        fit_kwargs["eval_X"] = frame_to_matrix(eval_features, feature_columns)
        fit_kwargs["eval_y"] = np.asarray(eval_labels)
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(int(early_stopping_rounds), verbose=False),
            lgb.log_evaluation(period=0),
        ]
        metric = params.get("metric")
        if metric:
            fit_kwargs["eval_metric"] = metric
    model.fit(frame_to_matrix(features, feature_columns), np.asarray(labels), **fit_kwargs)
    return BinaryBooster(model.booster_)


def positive_proba(
    model: BinaryBooster, features: pl.DataFrame, feature_columns: list[str]
) -> np.ndarray:
    return model.predict_positive(frame_to_matrix(features, feature_columns))
