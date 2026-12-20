"""First-place probability model."""

from __future__ import annotations

from typing import Any

import polars as pl

from boatrace_predictor.models.finish_order.base import (
    BinaryBooster,
    positive_proba,
    train_binary_classifier,
)
from boatrace_predictor.models.finish_order.trifecta import normalize_candidate_probs


class FirstPlaceModel:
    def __init__(self, model: BinaryBooster, feature_columns: list[str]) -> None:
        self.model = model
        self.feature_columns = feature_columns

    @classmethod
    def train(
        cls,
        features: pl.DataFrame,
        finish_place: list[int],
        feature_columns: list[str],
        params: dict[str, Any],
        seed: int,
        eval_features: pl.DataFrame | None = None,
        eval_labels: list[int] | None = None,
    ) -> FirstPlaceModel:
        labels = [1 if place == 1 else 0 for place in finish_place]
        model = train_binary_classifier(
            features,
            labels,
            feature_columns,
            params,
            seed,
            eval_features=eval_features,
            eval_labels=eval_labels,
        )
        return cls(model, feature_columns)

    def predict_race(self, race_features: pl.DataFrame) -> dict[int, float]:
        scores = positive_proba(self.model, race_features, self.feature_columns)
        raw = {
            int(entry): float(score)
            for entry, score in zip(race_features["entry_number"].to_list(), scores, strict=True)
        }
        return normalize_candidate_probs(raw)
