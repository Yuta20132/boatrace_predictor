"""Bounded feature search on validation, with one fixed candidate for testing."""

from dataclasses import dataclass
from random import Random
from uuid import uuid4

import polars as pl

from boatrace_predictor.feature_comparison import Comparison
from boatrace_predictor.pipelines.train import model_inputs
from boatrace_predictor.training.artifacts import write_resolved_config


def subsets(columns: list[str], optional: list[str], trials: int, seed: int):
    """Start with all inputs, then sample distinct, nonempty subsets without replacement."""
    if not optional:
        raise ValueError("探索する列を1つ以上チェックしてください")
    varying = model_inputs(columns, optional)
    if not 1 <= trials <= 1000:
        raise ValueError("試行数は1〜1000にしてください")
    # A set bit excludes a column. Keep at least one input when all are optional.
    stop = (1 << len(varying)) - int(len(varying) == len(columns))
    masks = range(1, stop)
    picks = masks if trials >= len(masks) else Random(seed).sample(masks, trials)
    yield columns
    for mask in picks:
        excluded = {c for i, c in enumerate(varying) if mask & (1 << i)}
        yield [c for c in columns if c not in excluded]


@dataclass(frozen=True)
class SearchSettings:
    trials: int = 3
    seed: int = 42
    minimum: int = 300
    low: float = 0.12
    high: float | None = 0.15
    gap: float = 0.0
    rule: str = "絞り込み"

    def __post_init__(self):
        if self.minimum < 1 or self.rule not in ("全件", "絞り込み"):
            raise ValueError("最低購入件数は1以上、評価条件は全件または絞り込みです")

    def filters(self):
        return dict(low=self.low, high=self.high, gap=self.gap)


def rank_trials(frame: pl.DataFrame, minimum: int) -> pl.DataFrame:
    if set(frame["split"]) != {"validation"}:
        raise ValueError("探索対象はvalidationのみです")
    return frame.with_columns(
        qualified=((pl.col("bets") >= minimum) & (pl.col("net_yen") > 0)).fill_null(False)
    ).sort(
        ["qualified", "return_pct", "bets", "trial"],
        descending=[True, True, True, False],
        nulls_last=True,
    )


class FeatureSearch:
    def __init__(self, session: Comparison, optional: list[str], settings: SearchSettings):
        self.session = session
        self.settings = settings
        self.plan = list(subsets(session.columns, optional, settings.trials, settings.seed))
        self.directory = session.directory / f"search_{uuid4().hex[:8]}"
        self.directory.mkdir()
        self.winner = None
        write_resolved_config(
            self.directory / "plan.yaml",
            {
                "settings": vars(settings),
                "optional": optional,
                "trials": self.plan,
            },
        )

    def run(self, progress=print) -> pl.DataFrame:
        self.winner = None
        rows = []
        for index, columns in enumerate(self.plan):
            progress(f"{index + 1}/{len(self.plan)} ｜ {len(columns)}列を検証中")
            result, _ = self.session.compare(columns, split="validation", **self.settings.filters())
            selected = result.filter(pl.col("model") == "選択")
            row = selected.filter(pl.col("rule") == self.settings.rule).row(0, named=True)
            excluded = [c for c in self.session.columns if c not in columns]
            rows.append(
                dict(
                    row,
                    trial=index,
                    excluded=",".join(excluded),
                    all_return_pct=selected.filter(pl.col("rule") == "全件")["return_pct"][0],
                )
            )
            ranking = rank_trials(
                pl.DataFrame(rows, infer_schema_length=None), self.settings.minimum
            )
            ranking.write_csv(self.directory / "validation.csv")
        candidates = ranking.filter(pl.col("qualified"), pl.col("trial") != 0)
        if candidates.height:
            self.winner = candidates["trial"][0]
        write_resolved_config(self.directory / "selection.yaml", {"trial": self.winner})
        return ranking

    def confirm(self) -> pl.DataFrame:
        if self.winner is None:
            raise ValueError("条件を満たした変更案がないためテストを実行できません")
        result, _ = self.session.compare(
            self.plan[self.winner], split="test", **self.settings.filters()
        )
        result = result.filter(pl.col("rule") == self.settings.rule).with_columns(
            qualified=(pl.col("bets") >= self.settings.minimum) & (pl.col("net_yen") > 0)
        )
        result.write_csv(self.directory / "test.csv")
        return result
