"""Pre-race pairing, first ride and within-meet exhibition changes."""

from collections import defaultdict, deque

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

RACER = "racer_number"
DATE = "race_date"
MOTOR = "motor_number"
PAIR = ["pair_edge", "pair_count", "pair_current", "interaction"]
SWITCH = ["switch", "switch_gain", "switch_residual", "switch_turn"]
ADJUST = ["progress", "progress_turn", "today_gain", "ability", "late_ability", "rebound"]


def relative(k):
    t = pl.when(pl.col(k) > 0).then(pl.col(k).cast(pl.Float64))
    return pl.when(t.count().over("race_id") == 6).then(
        ((t.mean().over("race_id") - t) * 10).clip(-4, 4)
    )


def meet():
    return (
        pl.when(pl.col("meeting_id").is_not_null())
        .then(pl.col("meeting_id").cast(pl.String))
        .when(pl.col("day_number").is_between(1, 12))
        .then((pl.col(DATE) - pl.duration(days=pl.col("day_number") - 1)).cast(pl.String))
    )


def adjustment(query, raw):
    if set(raw["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected 24 venues")
    by = ["stadium_number", "meet", RACER, MOTOR]
    daily = (
        raw.with_columns(relative("exhibition_time_sec").alias("edge"), meet().alias("meet"))
        .filter(
            pl.col(MOTOR) > 0,
            pl.col(RACER) > 0,
            pl.col("meet").is_not_null(),
            pl.col("edge").is_not_null(),
        )
        .group_by(*by, DATE)
        .agg(pl.col("edge").mean(), pl.col("day_number").first())
        .sort(DATE)
    )
    # Use exactly one paired observation per meet and motor: day 3 versus day 1.
    initial = daily.filter(pl.col("day_number") == 1).select(
        *by, first=pl.col("edge"), start=pl.col(DATE)
    )
    later = (
        daily.filter(pl.col("day_number") == 3)
        .join(initial, on=by, validate="1:1")
        .filter(pl.col(DATE) > pl.col("start"))
        .with_columns(gain=pl.col("edge") - pl.col("first"), n=pl.lit(1, dtype=pl.Int64))
    )
    q = _prior(query.select(*KEY, DATE, RACER), later, [RACER], ["gain", "n"], "adj_")
    return q.with_columns((pl.col("adj_gain") / (pl.col("adj_n") + 10)).alias("ability")), later


def history(frame, stats, resets, known):
    rows = (
        frame.with_columns(
            relative("exhibition_time_sec").alias("speed"),
            relative("turn_time_sec").alias("turn"),
            meet().alias("meet"),
        )
        .join(stats.select(*KEY, "ability", "adj_n"), on=KEY, validate="1:1")
        .sort(DATE, "race_number", "entry_number")
    )
    riders = defaultdict(lambda: deque(maxlen=60))
    motors = defaultdict(lambda: deque(maxlen=30))
    paired = defaultdict(list)
    series = defaultdict(list)
    records = []

    def avg(seq, shrink=0):
        return sum(seq) / (len(seq) + shrink) if seq else 0.0

    for (day,), group in rows.partition_by(DATE, as_dict=True, maintain_order=True).items():
        pending = []
        # Only the earlier assignment is used intraday, never its result or times.
        assigned = {}
        for motor_id, first_day in known.items():
            if day == first_day:
                motors.pop(motor_id, None)
                for cache in (paired, series):
                    for k in [k for k in cache if k[0] == motor_id]:
                        del cache[k]
        for rid, boat, r, m, meeting, d, s, t, ability, count in group.select(
            *KEY, RACER, MOTOR, "meet", "day_number", "speed", "turn", "ability", "adj_n"
        ).iter_rows():
            valid = bool(r and r > 0 and m and m > 0)
            past = list(motors[m]) if valid else []
            pair = paired[m, r] if valid else []
            prior = series[m, r, meeting] if valid and meeting else []
            previous = assigned.get(m, past[-1][0] if past else None)
            changed = valid and previous is not None and previous != r
            if valid:
                assigned[m] = r
            rider = avg(riders[r], 10)
            motor = avg([v for who, v, _ in past if v is not None and who != r], 5)
            last = [v for who, v, _ in past[-5:] if v is not None]
            turns = [v for who, _, v in past[-5:] if v is not None]
            residual = s - rider - motor if s is not None else 0.0
            first = [v for di, v, _ in prior if di == 1 and v is not None]
            ft = [v for di, _, v in prior if di == 1 and v is not None]
            seq = [v for di, v, _ in prior if di and di > 1 and v is not None]
            turn_seq = [v for di, _, v in prior if di and di > 1 and v is not None]
            gain = s - avg(first) if s is not None and first else 0.0
            records.append(
                (
                    rid,
                    boat,
                    count,
                    len(prior),
                    len(pair),
                    avg(pair, 5),
                    min(len(pair), 10) / 10,
                    residual if pair else 0.0,
                    rider * motor,
                    int(changed),
                    s - avg(last) if changed and last and s is not None else 0.0,
                    residual if changed else 0.0,
                    t - avg(turns) if changed and turns and t is not None else 0.0,
                    avg(seq) - avg(first) if first and seq else 0.0,
                    avg(turn_seq) - avg(ft) if ft and turn_seq else 0.0,
                    gain,
                    ability,
                    ability if d and d >= 3 else 0.0,
                    ability * max(0.0, -avg(first)),
                )
            )
            if valid:
                pending.append((m, r, meeting, d, s, t, residual))
        if day in resets:
            motors.clear()
            paired.clear()
            series.clear()
        for m, r, meeting, d, s, t, residual in pending:
            motors[m].append((r, s, t))
            if s is not None:
                riders[r].append(s)
                paired[m, r].append(residual)
            if meeting:
                series[m, r, meeting].append((d, s, t))
    return pl.DataFrame(
        records,
        schema=[*KEY, "adj_n", "meet_n", "pair_n", *PAIR, *SWITCH, *ADJUST],
        orient="row",
        infer_schema_length=None,
    )


def features(frame, stats, mode):
    cols = {"pair": PAIR, "switch": SWITCH, "adjust": ADJUST, "all": PAIR + SWITCH + ADJUST}[mode]
    x = (
        frame.select(KEY)
        .join(stats, on=KEY, maintain_order="left", how="left", validate="1:1")
        .select(cols)
        .to_numpy()
        .astype(float)
        .reshape(-1, 6, len(cols))
    )
    if not np.isfinite(x).all():
        raise ValueError("missing pairing history")
    return x[:, SECOND], x[:, THIRD]
