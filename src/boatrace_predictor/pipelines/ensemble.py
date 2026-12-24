"""Replay saved historical trifecta distributions on common labeled races."""

import json
from itertools import groupby
from pathlib import Path

import polars as pl

from boatrace_predictor.evaluation.comparison import compare_experiments
from boatrace_predictor.evaluation.metrics import ranked_combinations
from boatrace_predictor.experiment_config import load_experiment_config
from boatrace_predictor.models.ensemble import ensemble_trifecta
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability
from boatrace_predictor.pipelines.evaluate import _labels_from_races, _prediction_rows
from boatrace_predictor.repositories.odds import parse_trifecta_combination
from boatrace_predictor.training.artifacts import (
    git_commit,
    new_run_id,
    run_directory,
    write_metadata,
    write_resolved_config,
)

KIND = "exploratory_bulk"
CONTEXT = ["race_id", "prediction_at_utc", "evaluation_kind"]
Predictions = dict[int, list[TrifectaProbability]]


def combine_saved(
    races: pl.DataFrame, members: dict[str, pl.DataFrame], baseline: str
) -> tuple[Predictions, Predictions]:
    if len(members) < 2 or baseline not in members:
        raise ValueError("expected baseline and at least one other model")
    eligible = races.filter(pl.col("is_trainable")).select(CONTEXT)
    shared = set(eligible["race_id"])
    for name, frame in members.items():
        contexts = frame.select(CONTEXT).unique()
        if (
            set(contexts["evaluation_kind"]) != {KIND}
            or contexts.join(eligible, on=CONTEXT, how="anti").height
        ):
            raise ValueError(f"{name}: unexpected race, prediction time or evaluation kind")
        shared.intersection_update(contexts["race_id"])
    if not shared:
        raise ValueError("no common races")

    def grouped(frame: pl.DataFrame):
        rows = (
            frame.filter(pl.col("race_id").is_in(sorted(shared)))
            .sort("race_id")
            .select("race_id", "first", "second", "third", "probability")
        )
        if any(rows.null_count().row(0)):
            raise ValueError("incomplete prediction")
        for rid, group in groupby(rows.iter_rows(), key=lambda row: row[0]):
            yield rid, [TrifectaProbability(*row[1:]) for row in group]

    streams = {name: grouped(frame) for name, frame in members.items()}
    original, mixed = {}, {}
    for rid in sorted(shared):
        batch = {}
        for name, stream in streams.items():
            key, rows = next(stream)
            if key != rid:
                raise ValueError("misaligned race IDs")
            batch[name] = rows
        mixed[rid] = ensemble_trifecta(list(batch.values()))
        original[rid] = batch[baseline]
    return original, mixed


def returns(predictions: Predictions, races: pl.DataFrame, payouts: pl.DataFrame) -> list[dict]:
    keys = races.filter(pl.col("race_id").is_in(list(predictions))).select("race_id", "race_date")
    payouts = payouts.filter(pl.col("race_id").is_in(list(predictions)))
    paid = keys.join(payouts, on=["race_id", "race_date"], how="inner", validate="1:1")
    if paid.height != len(predictions):
        raise ValueError("missing confirmed payout")
    labels = _labels_from_races(races)
    totals = {k: dict(hits=0, payout_yen=0, refund_yen=0) for k in (1, 5, 10)}
    for row in paid.iter_rows(named=True):
        rid = row["race_id"]
        actual = parse_trifecta_combination(row["combination"])
        if actual != labels[rid] or not row["amount_yen"] or row["amount_yen"] < 0:
            raise ValueError(f"invalid payout for race {rid}")
        refunded = set(json.loads(row["refund_entries"]))
        if refunded.intersection(actual):
            raise ValueError("winner cannot be refunded")
        ranked = ranked_combinations(predictions[rid])
        for k, t in totals.items():
            hit = actual in ranked[:k]
            t["hits"] += int(hit)
            t["payout_yen"] += row["amount_yen"] if hit else 0
            t["refund_yen"] += 100 * sum(bool(refunded.intersection(c)) for c in ranked[:k])
    results = []
    for k, t in totals.items():
        stake = 100 * k * len(predictions)
        received = t["payout_yen"] + t["refund_yen"]
        results.append(
            dict(
                top=k,
                races=len(predictions),
                **t,
                stake_yen=stake,
                net_yen=received - stake,
                return_pct=round(100 * received / stake, 2),
            )
        )
    return results


def run_ensemble(config_path: Path, artifact_dir: Path) -> Path:
    config = load_experiment_config(config_path)
    experiment = config["experiment"]["name"]
    baseline = config["experiment"]["baseline"]
    model = config["model"]
    if (
        model["type"] != "ensemble"
        or model["strategy"] != "equal_probability_mean"
        or config["dataset"]["data_mode"] != "historical"
    ):
        raise ValueError("expected historical equal probability mean")
    runs = model["members"]
    races = pl.read_parquet(config["dataset"]["races"])
    if races["race_id"].n_unique() != len(races):
        raise ValueError("expected one row per race across splits")
    payouts = pl.read_csv(
        config["dataset"]["payouts"],
        schema_overrides={
            "race_date": pl.Date,
            "combination": pl.String,
            "refund_entries": pl.String,
        },
    )
    run = new_run_id()
    dest = run_directory(artifact_dir, experiment, run)
    summary = {}
    settlements = []
    outputs = {}
    for split in ("validation", "test"):
        target = races.filter(pl.col("split") == split)
        frames = {}
        for name, version in runs.items():
            source = run_directory(artifact_dir, name, version)
            frame = pl.read_parquet(source / "predictions" / f"{split}.parquet")
            if set(frame["run_id"]) != {version}:
                raise ValueError(f"{name}: unexpected run ID")
            frames[name] = frame
        original, mixed = combine_saved(target, frames, baseline)
        comparison = compare_experiments(original, mixed, _labels_from_races(target))
        if comparison["race_count"] != len(mixed):
            raise ValueError("missing labels for a shared race")
        predicted = _prediction_rows(mixed, target, run)
        summary[split] = dict(
            total=target.height,
            eligible=target["is_trainable"].sum(),
            common=len(mixed),
            coverage=len(mixed) / target.height,
            delta_log_loss=comparison["delta_log_loss"],
            delta_brier=comparison["delta_brier"],
            baseline_log_loss=comparison["left"]["log_loss"],
            log_loss=comparison["right"]["log_loss"],
        )
        for name, predictions in [(baseline, original), (experiment, mixed)]:
            settlements.extend(
                dict(model=name, split=split, **r) for r in returns(predictions, target, payouts)
            )
        outputs[split] = (predicted, comparison["right"])
    dest.mkdir(parents=True)
    (dest / "predictions").mkdir()
    (dest / "reports").mkdir()
    write_resolved_config(dest / "config.yaml", config)
    write_metadata(
        dest / "metadata.json",
        dict(
            experiment=experiment,
            run_id=run,
            git_commit=git_commit(),
            evaluation_kind=KIND,
            baseline=baseline,
            members=runs,
            weight=1 / len(runs),
        ),
    )
    for split, (frame, metrics) in outputs.items():
        frame.write_parquet(dest / "predictions" / f"{split}.parquet")
        (dest / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2))
    (dest / "reports/comparison.json").write_text(json.dumps(summary, indent=2))
    pl.DataFrame(settlements).write_csv(dest / "reports/trifecta_returns.csv")
    return dest
