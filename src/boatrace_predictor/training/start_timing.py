"""Expanding-window start timing predictions for the finish-order models."""

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import polars as pl

from boatrace_predictor.datasets.modes import normalize_as_of_mode
from boatrace_predictor.models.start_timing.predictor import DEFAULT_FEATURES, StartTimingPredictor
from boatrace_predictor.training.auxiliary import require_trained_before

KEYS = ["race_id", "entry_number"]
SCORE = "predicted_st"


def st_labels(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    versions = tables["race_results"].select("race_id", "fetch_id", "result_status")
    times = tables["source_fetches"].select("available_at_utc", fetch_id="id")
    return (
        versions.join(times, on="fetch_id")
        .drop_nulls("available_at_utc")
        .join(
            tables["entry_results"].select(*KEYS, "fetch_id", "actual_st"),
            on=["race_id", "fetch_id"],
            how="left",
        )
    )


def fit_start_timing(
    entries: pl.DataFrame,
    features: pl.DataFrame,
    labels: pl.DataFrame,
    train_end: date,
    mode: str,
    seed: int,
    model_dir: Path,
) -> pl.DataFrame:
    """Only prior-quarter models produce training scores. Freeze at the train boundary."""
    mode = normalize_as_of_mode(mode)
    rows = features.select("race_id", *DEFAULT_FEATURES).join(
        entries.select(*KEYS, "race_date", "split", "prediction_at_utc"),
        on=KEYS,
        validate="1:1",
        maintain_order="left",
    )
    train = rows.filter(
        (pl.col("split") == "train")
        & (pl.col("race_date") <= train_end)
        & pl.col("prediction_at_utc").is_not_null()
    )
    versions = (
        labels.join(train.select("race_id").unique(), on="race_id", how="semi")
        .drop_nulls("available_at_utc")
        .sort("available_at_utc", "fetch_id")
    )

    def fit_before(boundary: date) -> tuple[StartTimingPredictor | None, int]:
        cutoff = datetime.combine(boundary, time.min) - timedelta(hours=9)
        available = versions
        eligible = train.filter(pl.col("race_date") < boundary)
        if mode == "strict":
            available = versions.filter(pl.col("available_at_utc") < cutoff)
            eligible = eligible.filter(pl.col("prediction_at_utc") < cutoff)
        latest = available.unique("race_id", keep="last").select("race_id", "fetch_id")
        valid = available.join(latest, on=["race_id", "fetch_id"], how="semi").filter(
            pl.col("actual_st").is_finite()
            & ~pl.col("result_status")
            .fill_null("")
            .is_in(["cancelled", "canceled", "中止", "不成立"])
        )
        examples = eligible.join(valid.select(*KEYS, "actual_st"), on=KEYS, validate="1:1").sort(
            *KEYS
        )
        if examples.height < 2:
            return None, 0
        model = StartTimingPredictor.train(
            examples.select(DEFAULT_FEATURES),
            examples["actual_st"].to_list(),
            seed=seed,
            params={"n_jobs": 1, "min_child_samples": 20},
        )
        return model, examples.height

    quarters = train.with_columns(pl.col("race_date").dt.truncate("1q").alias("quarter"))
    scores = []
    folds = []
    for start in quarters["quarter"].unique().sort():
        target = quarters.filter(pl.col("quarter") == start)
        model, count = fit_before(start)
        folds.append(
            {"start": start.isoformat(), "training_rows": count, "target_rows": target.height}
        )
        if model is not None:
            scores.append(target.select(KEYS).with_columns(pl.Series(SCORE, model.predict(target))))
    if not scores:
        raise ValueError("no prior-quarter ST labels for time-ordered training")
    frozen, count = fit_before(train_end + timedelta(days=1))
    if frozen is None:
        raise ValueError("no ST labels for the final model")
    future = rows.filter(pl.col("race_date") > train_end)
    if future.height:
        scores.append(future.select(KEYS).with_columns(pl.Series(SCORE, frozen.predict(future))))
    frozen.save(model_dir / "start_timing.txt")
    (model_dir / "start_timing.json").write_text(
        json.dumps(
            {
                "train_end": train_end.isoformat(),
                "training_rows": count,
                "folds": folds,
                "features": DEFAULT_FEATURES,
                "as_of_mode": mode,
            },
            indent=2,
        )
    )
    predictions = pl.concat(scores)
    predictions.write_parquet(model_dir.parent / "start_timing_scores.parquet")
    return features.join(predictions, on=KEYS, how="left", validate="1:1", maintain_order="left")


def score_start_timing(features: pl.DataFrame, model_dir: Path, earliest: date) -> pl.DataFrame:
    metadata = json.loads((model_dir / "start_timing.json").read_text())
    require_trained_before(date.fromisoformat(metadata["train_end"]), earliest)
    model = StartTimingPredictor.load(model_dir / "start_timing.txt", metadata["features"])
    return features.with_columns(pl.Series(SCORE, model.predict(features.select(DEFAULT_FEATURES))))
