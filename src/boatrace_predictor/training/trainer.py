"""Train the three conditional finish-order models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from boatrace_predictor.models.finish_order.first_place import FirstPlaceModel
from boatrace_predictor.models.finish_order.second_place import SecondPlaceModel
from boatrace_predictor.models.finish_order.third_place import ThirdPlaceModel
from boatrace_predictor.training.samples import (
    first_place_training_frame,
    labeled_trainable_entries,
    second_place_training_frame,
    third_place_training_frame,
)


@dataclass
class TrainedFinishOrderModels:
    first: FirstPlaceModel
    second: SecondPlaceModel
    third: ThirdPlaceModel
    feature_columns: list[str]


def _filter_split(frame: pl.DataFrame, split: str) -> pl.DataFrame:
    if "split" not in frame.columns:
        return frame
    return frame.filter(pl.col("split") == split)


def train_finish_order_models(
    entries: pl.DataFrame,
    features: pl.DataFrame,
    feature_columns: list[str],
    params: dict[str, Any],
    seed: int,
    validation_entries: pl.DataFrame | None = None,
    validation_features: pl.DataFrame | None = None,
) -> TrainedFinishOrderModels:
    labeled = labeled_trainable_entries(entries, features)
    if labeled.height == 0:
        raise ValueError("no trainable labeled rows")
    first_frame, first_labels = first_place_training_frame(labeled)
    second_frame, second_labels = second_place_training_frame(labeled)
    third_frame, third_labels = third_place_training_frame(labeled)

    eval_first = eval_second = eval_third = None
    eval_first_labels = eval_second_labels = eval_third_labels = None
    if validation_entries is not None and validation_features is not None:
        try:
            labeled_val = labeled_trainable_entries(validation_entries, validation_features)
        except ValueError:
            labeled_val = labeled.head(0)
        if labeled_val.height:
            eval_first, eval_first_raw = first_place_training_frame(labeled_val)
            eval_first_labels = [1 if place == 1 else 0 for place in eval_first_raw]
            eval_second, eval_second_labels = second_place_training_frame(labeled_val)
            eval_third, eval_third_labels = third_place_training_frame(labeled_val)

    first = FirstPlaceModel.train(
        first_frame,
        first_labels,
        feature_columns,
        params,
        seed,
        eval_features=eval_first,
        eval_labels=eval_first_labels,
    )
    second = SecondPlaceModel.train(
        second_frame,
        second_labels,
        feature_columns,
        params,
        seed,
        eval_features=eval_second,
        eval_labels=eval_second_labels,
    )
    third = ThirdPlaceModel.train(
        third_frame,
        third_labels,
        feature_columns,
        params,
        seed,
        eval_features=eval_third,
        eval_labels=eval_third_labels,
    )
    return TrainedFinishOrderModels(first, second, third, feature_columns)


def select_split_frames(
    entries: pl.DataFrame,
    features: pl.DataFrame,
    split: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    split_entries = _filter_split(entries, split)
    if split_entries.height == 0:
        return split_entries, features.head(0)
    race_ids = split_entries["race_id"].unique().to_list()
    split_features = features.filter(pl.col("race_id").is_in(race_ids))
    return split_entries, split_features


def save_finish_order_models(models: TrainedFinishOrderModels, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    models.first.model.save(model_dir / "first_place.txt")
    models.second.model.save(model_dir / "second_place.txt")
    models.third.model.save(model_dir / "third_place.txt")
    (model_dir / "features.json").write_text(
        json.dumps({"feature_columns": models.feature_columns}, indent=2),
        encoding="utf-8",
    )


def save_feature_schema(
    path: Path,
    feature_columns: list[str],
    dtypes: dict[str, str],
) -> None:
    path.write_text(
        json.dumps(
            {
                "feature_columns": feature_columns,
                "dtypes": dtypes,
                "categories": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_finish_order_models(model_dir: Path) -> TrainedFinishOrderModels:
    from boatrace_predictor.models.finish_order.base import BinaryBooster

    payload = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    feature_columns = list(payload["feature_columns"])
    first = FirstPlaceModel(BinaryBooster.load(model_dir / "first_place.txt"), feature_columns)
    second = SecondPlaceModel(
        BinaryBooster.load(model_dir / "second_place.txt"),
        feature_columns + ["conditioned_first"],
    )
    third = ThirdPlaceModel(
        BinaryBooster.load(model_dir / "third_place.txt"),
        feature_columns + ["conditioned_first", "conditioned_second"],
    )
    return TrainedFinishOrderModels(first, second, third, feature_columns)
