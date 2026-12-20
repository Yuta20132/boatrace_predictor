"""Third-place probability model conditioned on first and second."""

from __future__ import annotations

from typing import Any

import polars as pl

from boatrace_predictor.models.finish_order.base import (
    BinaryBooster,
    positive_proba,
    train_binary_classifier,
)
from boatrace_predictor.models.finish_order.trifecta import normalize_candidate_probs

FIRST_COLUMN = "conditioned_first"
SECOND_COLUMN = "conditioned_second"


class ThirdPlaceModel:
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
    ) -> ThirdPlaceModel:
        columns = feature_columns + [FIRST_COLUMN, SECOND_COLUMN]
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

    def predict_remaining(
        self,
        race_features: pl.DataFrame,
        first_entry: int,
        second_entry: int,
    ) -> dict[int, float]:
        remaining = race_features.filter(
            ~pl.col("entry_number").is_in([first_entry, second_entry])
        ).with_columns(
            pl.lit(first_entry).alias(FIRST_COLUMN),
            pl.lit(second_entry).alias(SECOND_COLUMN),
        )
        scores = positive_proba(self.model, remaining, self.feature_columns)
        raw = {
            int(entry): float(score)
            for entry, score in zip(remaining["entry_number"].to_list(), scores, strict=True)
        }
        return normalize_candidate_probs(raw)
