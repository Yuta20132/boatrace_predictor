"""Racer/course form conditional on recorded escapes in prior races."""

import polars as pl

from boatrace_predictor.models.tamagawa_escape import combine, course_rates
from boatrace_predictor.models.tamagawa_national import national_rates


def escape_results(results):
    if results.select("race_id", "entry_number").is_duplicated().any():
        raise ValueError("duplicate entry results")
    good = (
        results.group_by("race_id")
        .agg(
            pl.len().alias("n"),
            (
                (pl.col("technique_label") == "逃げ").fill_null(False)
                & pl.col("technique_number").fill_null(1).eq(1)
            )
            .all()
            .alias("escape"),
            *[(pl.col("place_code") == k).sum().alias(str(k)) for k in (1, 2, 3)],
        )
        .filter(pl.col("n") == 6, "escape", *[pl.col(str(k)) == 1 for k in (1, 2, 3)])
    )
    return results.join(good.select("race_id"), on="race_id", how="semi")


def escape_rates(entries, escapes):
    """Use past actual courses. Forecast rows keep exhibition course or lane."""
    local = escapes.filter(pl.col("stadium_number") == 5)
    # Only matched prior escape results contribute. Preserve every query row.
    keys = ["race_id", "entry_number", "race_date", "racer_number"]
    rows = (
        entries.drop("finish_place", "is_trainable")
        .join(
            local.select(*keys, finish_place="place_code", actual_course="actual_course"),
            on=keys,
            how="left",
            validate="1:1",
        )
        .with_columns(is_trainable=pl.col("finish_place").is_not_null())
    )
    rates = course_rates(rows, rows)
    return national_rates(rates, escapes.filter(pl.col("stadium_number") != 5))


def apply_escape(prior, corrected, prob, stage):
    """Marginalize over unknown technique for each possible winning boat."""
    if stage not in ("both", "second", "third"):
        raise ValueError("invalid stage")
    p = corrected.reshape(-1, 6, 5, 4)
    pair = p.sum(-1)
    cond = pair / pair.sum(-1, keepdims=True), p / pair[..., None]
    return combine(prior, cond, prob, float(stage != "third"), float(stage != "second"))
