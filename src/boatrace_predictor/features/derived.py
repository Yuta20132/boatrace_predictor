"""Derived program statistics and comparisons across exhibition courses."""

import polars as pl

DERIVED_LABELS = {
    "local_national_win_diff": "当地勝率 − 全国勝率",
    "national_third_pct": "全国3着率",
    "course_shift": "展示進入の内側移動数",
    "exhibition_st_delta": "展示ST − 平均ST",
    "inside_win_margin": "内側最高勝率との差",
    "inside_st_margin": "内側最速平均STとの差",
    "outside_win_margin": "外側最高勝率との差",
    "outside_st_margin": "外側最速平均STとの差",
}


def add_derived_features(frame: pl.DataFrame) -> pl.DataFrame:
    def number(name: str) -> pl.Expr:
        if name not in frame.columns:
            return pl.repeat(None, pl.len(), dtype=pl.Float64)
        value = pl.col(name).cast(pl.Float64, strict=False)
        return pl.when(value.is_finite()).then(value)

    lane = number("exhibition_course")
    win = number("national_win_rate")
    local = number("local_win_rate")
    st = number("average_st")
    top2 = number("national_top_2_percent")
    top3 = number("national_top_3_percent")
    valid = lane.is_in([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).fill_null(False)
    complete = (
        valid.all().over("race_id")
        & (lane.n_unique().over("race_id") == 6)
        & (pl.len().over("race_id") == 6)
    )
    work = frame.with_columns(
        local_national_win_diff=pl.when((local > 0) & (win > 0)).then(local - win),
        national_third_pct=pl.when((top2 >= 0) & (top3 >= top2) & (top3 <= 100)).then(top3 - top2),
        course_shift=pl.when(valid).then(number("entry_number") - lane),
        exhibition_st_delta=pl.when(st > 0).then(number("exhibition_st") - st),
    )

    # Exclude self before comparing with the strongest / fastest on each side.
    def rival(expr: pl.Expr, reverse: bool) -> pl.Expr:
        return expr.shift(1).over("race_id", order_by=lane, descending=reverse)

    for side, reverse in (("inside", False), ("outside", True)):
        best = rival(pl.when(win > 0).then(win).cum_max().forward_fill(), reverse)
        fastest = rival(pl.when(st > 0).then(st).cum_min().forward_fill(), reverse)
        work = work.with_columns(
            pl.when(complete & (win > 0) & (best > 0)).then(win - best).alias(f"{side}_win_margin"),
            pl.when(complete & (st > 0) & (fastest > 0))
            .then(fastest - st)
            .alias(f"{side}_st_margin"),
        )
    return work
