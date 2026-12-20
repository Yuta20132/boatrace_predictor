"""Probability calibration for trifecta combinations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    validate_trifecta_probs,
)


@dataclass
class ProbabilityCalibrator:
    model: IsotonicRegression

    @classmethod
    def fit(
        cls,
        predicted: list[float],
        hits: list[int],
    ) -> ProbabilityCalibrator:
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(np.asarray(predicted, dtype=float), np.asarray(hits, dtype=float))
        return cls(model)

    def transform_race(self, rows: list[TrifectaProbability]) -> list[TrifectaProbability]:
        raw = np.asarray([row.probability for row in rows], dtype=float)
        calibrated = np.clip(self.model.predict(raw), 0.0, 1.0)
        total = float(calibrated.sum())
        if total <= 0:
            calibrated = np.full_like(calibrated, 1.0 / len(calibrated))
        else:
            calibrated = calibrated / total
        adjusted = [
            TrifectaProbability(row.first, row.second, row.third, float(prob))
            for row, prob in zip(rows, calibrated, strict=True)
        ]
        validate_trifecta_probs(adjusted)
        return adjusted
