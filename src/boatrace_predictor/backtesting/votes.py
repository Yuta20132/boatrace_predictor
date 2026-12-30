"""Replay eight saved models at adjustable probability thresholds."""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from boatrace_predictor.backtesting.conditions import settle, summarize

MODELS = (244, 220, 199, 49, 227, 255, 214, 69)
RULES = ("確率範囲内の票だけ", "一致モデル全員が範囲内", "一致モデルの平均が範囲内", "一致のみ")
PERIODS = {"2025": "validation", "2026年1〜11月": "test", "合計": None}
RESULTS = ["race_id", "race_date", "race_number", "split", "actual", "amount_yen", "refund_entries"]


def load_votes(root: Path) -> pl.DataFrame:
    parts = []
    for split, count in (("validation", 2466), ("test", 2216)):
        frames = {}
        for model in MODELS:
            path = root / f"grid_{model:03}" / f"{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"{path} がありません。8モデルの保存済み予測が必要です")
            frame = pl.read_parquet(path, columns=[*RESULTS, "ticket", "probability"])
            if len(frame) != count or set(frame["split"]) != {split}:
                raise ValueError(f"{path} の期間またはレース数が異なります")
            frames[model] = frame
        parts.append(collect_votes(frames))
    return pl.concat(parts).sort("race_date", "race_number")


def collect_votes(frames: dict[int, pl.DataFrame], *, members=MODELS) -> pl.DataFrame:
    if len(frames) != 8 or set(frames) != set(members):
        raise ValueError("8モデルすべての予測が必要です")
    paid = frames[members[0]].select(RESULTS).sort("race_id")
    if paid["race_id"].n_unique() != len(paid) or any(paid.null_count().row(0)):
        raise ValueError("レース情報に欠損または重複があります")
    predictions = []
    for model, frame in frames.items():
        if not frame.select(RESULTS).sort("race_id").equals(paid):
            raise ValueError(f"モデル {model} のレースまたは払戻が一致しません")
        probs = frame["probability"]
        if frame["ticket"].null_count() or probs.null_count() or not probs.is_between(0, 1).all():
            raise ValueError(f"モデル {model} の予測に不正な値があります")
        predictions.append(frame.select("race_id", "ticket", "probability", model=pl.lit(model)))

    # Resolve ties before applying probability filters, as in the original analysis.
    counts = (
        pl.concat(predictions)
        .group_by("race_id", "ticket", maintain_order=True)
        .agg(
            votes=pl.len(),
            probabilities=pl.col("probability"),
            models=pl.col("model").cast(pl.String).str.join(","),
            mean_p=pl.col("probability").mean(),
        )
        .filter(pl.col("votes") == pl.col("votes").max().over("race_id"))
        .filter(pl.len().over("race_id") == 1)
    )
    return settle(counts, paid)


@dataclass(frozen=True)
class VoteRule:
    low: float = 12
    high: float = 15
    method: str = RULES[0]
    mode: str = "以上"

    def __post_init__(self):
        if not 0 <= self.low < self.high <= 100:
            raise ValueError("確率は0〜100%で、上限を下限より大きくしてください")
        if self.method not in RULES or self.mode not in ("以上", "ちょうど"):
            raise ValueError("集計方法が不正です")

    def apply(self, races: pl.DataFrame) -> pl.DataFrame:
        def band(expr):
            return expr.is_between(self.low / 100, self.high / 100, closed="left")

        votes = pl.col("votes")
        inside = pl.col("in_band")
        scored = races.with_columns(
            in_band=pl.col("probabilities").list.eval(band(pl.element())).list.sum()
        )
        count = {
            RULES[0]: inside,
            RULES[1]: pl.when(inside == votes).then(votes),
            RULES[2]: pl.when(band(pl.col("mean_p"))).then(votes),
            RULES[3]: votes,
        }[self.method]
        return scored.with_columns(count=count)

    def compare(self, races: pl.DataFrame, threshold: int):
        if threshold not in range(2, 9):
            raise ValueError("一致数は2〜8で指定してください")
        scored = self.apply(races)
        summary = []
        for k in range(2, 9):
            count = pl.col("count")
            group = scored.filter(count >= k if self.mode == "以上" else count == k)
            if k == threshold:
                selected = group
            row = {"票数": k}
            for period, split in PERIODS.items():
                subset = group if split is None else group.filter(pl.col("split") == split)
                stats = summarize(subset)
                row[f"{period}件数"] = stats["bets"]
                row[f"{period}回収率"] = stats["return_pct"]
                if split is None:
                    row.update(的中=stats["hits"], 収支円=stats["net_yen"])
            summary.append(row)
        return pl.DataFrame(summary), selected
