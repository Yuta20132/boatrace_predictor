"""Load saved models and emit 120 trifecta probabilities."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import polars as pl

from boatrace_predictor.models.finish_order.base import frame_to_matrix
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

    def predict_batch(self, features: pl.DataFrame) -> np.ndarray:
        """One row per consecutive six boats, columns in trifecta_combinations order."""
        if not features.height or features.height % 6:
            raise ValueError("expected complete six-boat races")
        n = features.height // 6
        ids = features["race_id"].to_numpy().reshape(n, 6)
        if (
            features["race_id"].n_unique() != n
            or not (ids == ids[:, :1]).all()
            or not (features["entry_number"].to_numpy().reshape(n, 6) == BOATS).all()
        ):
            raise ValueError("expected unique races with boats ordered 1 to 6")
        columns = self.models.feature_columns
        x = frame_to_matrix(features.select(columns), columns).reshape(n, 6, -1)
        probabilities = np.ones((n, 120))
        stages = self.models.first, self.models.second, self.models.third
        for k, stage in enumerate(stages, start=1):
            # All continuations of a prefix are adjacent in permutation order.
            order = np.array(list(permutations(BOATS, k)))
            matrix = x[:, order[:, -1] - 1, :]
            if k > 1:
                prefix = np.broadcast_to(order[:, :-1], (n, len(order), k - 1))
                matrix = np.concatenate((matrix, prefix), axis=2)
            raw = stage.model.predict_positive(matrix.reshape(-1, matrix.shape[-1]))
            scores = raw.reshape(n, -1, 7 - k)
            total = scores.sum(axis=2, keepdims=True)
            conditional = np.divide(
                scores, total, out=np.full_like(scores, 1 / (7 - k)), where=total > 0
            )
            probabilities *= np.repeat(conditional.reshape(n, -1), 120 // len(order), axis=1)
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError("invalid batch probabilities")
        return probabilities / probabilities.sum(axis=1, keepdims=True)
