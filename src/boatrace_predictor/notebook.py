"""Local historical experiments for the interactive notebook."""

from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import polars as pl
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from boatrace_predictor.backtesting.conditions import KIND, outcomes, settle, top_tickets
from boatrace_predictor.config import load_yaml_config
from boatrace_predictor.experiment_config import load_experiment_config, parse_period
from boatrace_predictor.features.derived import add_derived_features
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import TrainPipelineResult
from boatrace_predictor.training.artifacts import new_run_id, write_resolved_config

OUTPUT = Path("artifacts/notebooks")


def prepare(version: str, params: dict, seed: int, dataset: Path | None = None):
    ensemble = load_experiment_config(Path("configs/experiments/v010_ensemble.yaml"))
    sources = {
        name[:4]: Path("data/processed") / name / run
        for name, run in ensemble["model"]["members"].items()
    }
    sources["v001"] = Path(ensemble["dataset"]["races"]).parent
    sources["v011"] = sources["v008"]
    if version not in sources:
        raise ValueError(f"再学習できるモデルは {list(sources)} です")
    name = "v011_derived" if version == "v011" else sources[version].parent.name
    data = dataset or sources[version]
    config = load_experiment_config(Path("configs/experiments") / f"{name}.yaml")
    files = ["entries.parquet", "features.parquet", "races.parquet"]
    if config.get("auxiliary", {}).get("predict_start_timing"):
        files.append("start_timing_labels.parquet")
    for file in files:
        if not (data / file).is_file():
            raise FileNotFoundError(
                f"{data / file} がありません。DATASET に保存先を指定してください。"
            )
    races = pl.read_parquet(data / "races.parquet")
    if set(races["evaluation_kind"]) != {KIND} or set(races["stadium_number"]) != {24}:
        raise ValueError("このノートは大村の exploratory_bulk データ専用です")
    for split in ["train", "validation", "test"]:
        start, end = parse_period(config["dataset"][split])
        days = races.filter(pl.col("split") == split)["race_date"]
        if not len(days) or days.null_count() or not days.is_between(start, end).all():
            raise ValueError(f"{split} の期間が設定と一致しません")
    config["dataset"]["data_mode"] = "historical"
    config["experiment"]["seed"] = seed
    model = load_yaml_config(Path(config["model"]["config"]))
    if unknown := params.keys() - model.keys() - {"n_jobs"}:
        raise ValueError(f"未定義の設定: {sorted(unknown)}")
    run = new_run_id() + "_" + uuid4().hex[:8]
    directory = OUTPUT / "inputs" / run
    directory.mkdir(parents=True)
    if version == "v011":
        features = pl.read_parquet(data / "features.parquet")
        flags = config["features"] | {"derived": False}
        if features.columns != ["race_id", *selected_feature_columns(flags)]:
            raise ValueError("v011 の入力には v008 の保存データを指定してください")
        derived = directory / "dataset"
        derived.mkdir()
        for file in ("entries.parquet", "races.parquet"):
            copyfile(data / file, derived / file)
        add_derived_features(features).write_parquet(derived / "features.parquet")
        data = derived
    write_resolved_config(directory / "model.yaml", model | params)
    config["model"]["config"] = str((directory / "model.yaml").resolve())
    path = directory / "experiment.yaml"
    write_resolved_config(path, config)
    return path, data, races


def local_payouts(file: Path) -> tuple[Engine, pl.DataFrame]:
    if not file.is_file():
        raise FileNotFoundError(f"{file} がありません。PAYOUTS に払戻CSVのパスを指定してください。")
    payouts = pl.read_csv(
        file,
        schema_overrides={
            "race_date": pl.Date,
            "combination": pl.String,
            "refund_entries": pl.String,
        },
    )
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.exec_driver_sql("""CREATE TABLE payouts (race_id INTEGER, fetch_id INTEGER,
            combination TEXT, amount_yen INTEGER, bet_type TEXT, label TEXT)""")
        conn.exec_driver_sql("""CREATE TABLE race_results (race_id INTEGER, fetch_id INTEGER,
            refund_entries TEXT)""")
        conn.exec_driver_sql(
            "INSERT INTO payouts VALUES (?,?,?,?,'trifecta',NULL)",
            payouts.select("race_id", "fetch_id", "combination", "amount_yen").rows(),
        )
        conn.exec_driver_sql(
            "INSERT INTO race_results VALUES (?,?,?)",
            payouts.select("race_id", "fetch_id", "refund_entries").unique().rows(),
        )
    return engine, payouts


def evaluate_split(
    engine: Engine,
    trained: TrainPipelineResult,
    data: Path,
    races: pl.DataFrame,
    payouts: pl.DataFrame,
    split: str,
):
    if split not in ("validation", "test"):
        raise ValueError(split)
    root = trained.run_dir
    target = races.filter(pl.col("split") == split, pl.col("is_trainable"))
    paid = outcomes(target, payouts)
    result = run_evaluate(
        engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=root.parents[2],
        dataset_dir=data,
        config_path=root / "config.yaml",
        split=split,
        as_of_mode="exploratory",
    )
    copyfile(root / "metrics.json", root / f"metrics_{split}.json")
    for name in ("payouts", "backtest"):
        copyfile(root / "reports" / f"{name}.csv", root / "reports" / f"{name}_{split}.csv")
    frame = pl.read_parquet(root / "predictions" / f"{split}.parquet")
    bets = settle(top_tickets(frame, target, trained.run_id), paid).sort("race_date", "race_number")
    if bets["net_yen"].sum() + 100 * len(bets) != result.metrics["payouts"]["returned"]:
        raise ValueError("払戻金の照合に失敗しました")
    bets.write_csv(root / "reports" / f"top1_{split}.csv")
    metrics = {
        k: result.metrics[k]
        for k in (
            "race_count",
            "log_loss",
            "brier",
            "trifecta_top1",
            "trifecta_top5",
            "trifecta_top10",
        )
    }
    return metrics, bets
