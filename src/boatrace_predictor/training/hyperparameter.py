"""Grid search on the validation period only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.training.trainer import train_finish_order_models


@dataclass(frozen=True)
class SearchResult:
    params: dict[str, Any]
    validation_log_loss: float
    trials: list[dict[str, Any]]


def _race_log_loss_proxy(
    models,
    features: pl.DataFrame,
    labels: dict[int, tuple[int, int, int]],
) -> float:
    from boatrace_predictor.evaluation.metrics import race_log_loss

    predictor = TrifectaPredictor(models)
    losses = []
    for race_id, actual in labels.items():
        race = features.filter(pl.col("race_id") == race_id)
        if race.height != 6:
            continue
        losses.append(race_log_loss(predictor.predict_race(race), actual))
    if not losses:
        raise ValueError("no validation races to score")
    return sum(losses) / len(losses)


def search_hyperparameters(
    train_entries: pl.DataFrame,
    train_features: pl.DataFrame,
    validation_entries: pl.DataFrame,
    validation_features: pl.DataFrame,
    feature_columns: list[str],
    base_params: dict[str, Any],
    grid: list[dict[str, Any]],
    seed: int,
) -> SearchResult:
    labels = {}
    if validation_entries.height:
        for row in validation_entries.unique(subset=["race_id"]).iter_rows(named=True):
            if row.get("first_place") is None:
                continue
            labels[int(row["race_id"])] = (
                int(row["first_place"]),
                int(row["second_place"]),
                int(row["third_place"]),
            )
    trials: list[dict[str, Any]] = []
    best_params = dict(base_params)
    best_loss = float("inf")
    for override in grid:
        params = dict(base_params)
        params.update(override)
        models = train_finish_order_models(
            train_entries,
            train_features,
            feature_columns,
            params,
            seed,
        )
        loss = _race_log_loss_proxy(models, validation_features, labels)
        trials.append({"params": params, "validation_log_loss": loss})
        if loss < best_loss:
            best_loss = loss
            best_params = params
    return SearchResult(params=best_params, validation_log_loss=best_loss, trials=trials)
