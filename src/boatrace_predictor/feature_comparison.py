"""Compare finish-order feature subsets on a fixed notebook experiment."""

from pathlib import Path
from uuid import uuid4

import polars as pl

from boatrace_predictor import notebook
from boatrace_predictor.backtesting.conditions import summarize
from boatrace_predictor.experiment_config import load_experiment_config
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.pipelines.train import model_inputs, run_train
from boatrace_predictor.training.artifacts import new_run_id, write_resolved_config
from boatrace_predictor.training.start_timing import SCORE


class Comparison:
    def __init__(
        self,
        version: str,
        payout_file: Path,
        params: dict,
        seed: int = 42,
        dataset: Path | None = None,
    ):
        path, self.data, self.races = notebook.prepare(version, params, seed, dataset)
        self.directory = path.parent
        self.config = load_experiment_config(path)
        self.columns = selected_feature_columns(self.config["features"])
        if self.config.get("auxiliary", {}).get("predict_start_timing"):
            self.columns.append(SCORE)
        self.engine, self.payouts = notebook.local_payouts(payout_file)
        self.models = {}
        self.scores = {}

    def _evaluate(self, columns, split):
        key = tuple(columns)
        if key not in self.models:
            run_id = new_run_id() + "_" + uuid4().hex[:8]
            path = self.directory / f"{run_id}.yaml"
            model = self.config["model"] | {"input_columns": columns}
            write_resolved_config(path, self.config | {"model": model})
            self.models[key] = run_train(
                self.engine,
                path,
                dataset_dir=self.data,
                artifact_dir=notebook.OUTPUT,
                run_id=run_id,
                as_of_mode="exploratory",
            )
        trained = self.models[key]
        if (key, split) not in self.scores:
            self.scores[key, split] = notebook.evaluate_split(
                self.engine, trained, self.data, self.races, self.payouts, split
            )
        return trained, self.scores[key, split]

    def compare(self, selection: list[str], split="validation", low=0.12, high=0.15, gap=0.0):
        if split not in ("validation", "test"):
            raise ValueError(split)
        if not 0 <= low <= 1 or not 0 <= gap <= 1 or (high is not None and not low < high <= 1):
            raise ValueError("確率は0〜1、上限は下限より大きくしてください")
        if not selection:
            raise ValueError("特徴量を1列以上選択してください")
        selected = model_inputs(self.columns, selection)
        rule = (pl.col("probability") >= low) & (pl.col("gap") >= gap)
        if high is not None:
            rule &= pl.col("probability") < high
        rows = []
        for name, columns in [("全特徴量", self.columns), ("選択", selected)]:
            trained, (metrics, bets) = self._evaluate(columns, split)
            for group, tickets in [("全件", bets), ("絞り込み", bets.filter(rule))]:
                rows.append(
                    dict(
                        model=name,
                        columns=len(columns),
                        rule=group,
                        split=split,
                        run_id=trained.run_id,
                        features=",".join(columns),
                        low=low,
                        high=high,
                        gap=gap,
                        **metrics,
                        **summarize(tickets),
                    )
                )
        result = pl.DataFrame(rows).with_columns(
            (pl.col(c) - pl.col(c).first().over("rule")).alias(f"delta_{c}")
            for c in (
                "log_loss",
                "brier",
                "trifecta_top1",
                "trifecta_top5",
                "trifecta_top10",
                "return_pct",
                "net_yen",
            )
        )
        path = self.directory / f"{split}_{uuid4().hex[:8]}.csv"
        result.write_csv(path)
        return result, path
