"""Second-place probability model conditioned on the first-place boat."""

from __future__ import annotations

from typing import Any

import polars as pl

from boatrace_predictor.models.finish_order.base import (
    BinaryBooster,
    positive_proba,
    train_binary_classifier,
)
from boatrace_predictor.models.finish_order.trifecta import normalize_candidate_probs

CONDITION_COLUMN = "conditioned_first"


class SecondPlaceModel:
    def __init__(self, model: BinaryBooster, feature_columns: list[str]) -> None:
        self.model = model
        self.feature_columns = feature_columns

    @classmethod
    def train(
        cls,
        features: pl.DataFrame,
        labels: list[int],
        feature_columns: list[str],
        params: dict[str, Any],
        seed: int,
        eval_features: pl.DataFrame | None = None,
        eval_labels: list[int] | None = None,
    ) -> SecondPlaceModel:
        columns = feature_columns + [CONDITION_COLUMN]
        model = train_binary_classifier(
            features,
            labels,
            columns,
            params,
            seed,
            eval_features=eval_features,
            eval_labels=eval_labels,
        )
        return cls(model, columns)

    def predict_remaining(self, race_features: pl.DataFrame, first_entry: int) -> dict[int, float]:
        remaining = race_features.filter(pl.col("entry_number") != first_entry).with_columns(
            pl.lit(first_entry).alias(CONDITION_COLUMN)
        )
        scores = positive_proba(self.model, remaining, self.feature_columns)
        raw = {
            int(entry): float(score)
            for entry, score in zip(remaining["entry_number"].to_list(), scores, strict=True)
        }
        return normalize_candidate_probs(raw)
