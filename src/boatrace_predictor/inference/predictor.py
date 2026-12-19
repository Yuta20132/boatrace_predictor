"""Load saved models and emit 120 trifecta probabilities."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.models.finish_order.trifecta import (
    BOATS,
    TrifectaProbability,
    combine_conditional_trifecta,
    validate_trifecta_probs,
)
from boatrace_predictor.training.trainer import TrainedFinishOrderModels, load_finish_order_models


class TrifectaPredictor:
    def __init__(self, models: TrainedFinishOrderModels) -> None:
        self.models = models

    @classmethod
    def from_dir(cls, model_dir) -> TrifectaPredictor:
        return cls(load_finish_order_models(model_dir))

    def predict_race(self, race_features: pl.DataFrame) -> list[TrifectaProbability]:
        boats = sorted(int(v) for v in race_features["entry_number"].to_list())
        if boats != list(BOATS):
            raise ValueError("prediction requires a normal six-boat race")
        first_probs = self.models.first.predict_race(race_features)
        second_probs = {
            first: self.models.second.predict_remaining(race_features, first) for first in BOATS
        }
        third_probs = {
            (first, second): self.models.third.predict_remaining(race_features, first, second)
            for first in BOATS
            for second in BOATS
            if second != first
        }
        rows = combine_conditional_trifecta(first_probs, second_probs, third_probs)
        validate_trifecta_probs(rows)
        return rows
