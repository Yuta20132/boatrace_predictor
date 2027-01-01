"""Pre-race cooling, motor form and conditional placing features for Tamagawa."""

from collections import defaultdict, deque

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

MOTOR = [
    "cool_speed",
    "cool_gain",
    "cool_now",
    "late_speed",
    "late_podium",
    "late_second",
    "late_third",
]
RACER = ["fall_second", "fall_third", "water_second", "water_third"]


def motors(frame, resets):
    """Race-relative straight speed and last 20 starts within inferred generations."""
    history = defaultdict(lambda: deque(maxlen=20))
    temps = deque(maxlen=7)
    last = None
    out = []
    work = frame.sort("race_date", "race_number", "entry_number")
    speed = pl.col("straight_time_sec").cast(pl.Float64)
    work = work.with_columns(t=pl.when(speed > 0).then(speed))
    work = work.with_columns(
        edge=((pl.col("t").mean().over("race_id") - pl.col("t")) / 0.1).clip(-3, 3).fill_null(0.0)
    )
    for day, rows in work.partition_by("race_date", as_dict=True, maintain_order=True).items():
        today = day[0]
        lag = np.mean(temps) if temps else None
        age = (today - last).days if last else 0
        late = float(age >= 150)
        pending = []
        for rid, boat, motor, temp, edge, place, ok in rows.select(
            *KEY, "motor_number", "water_temperature_c", "edge", "finish_place", "is_trainable"
        ).iter_rows():
            drop = (
                max(0.0, float(lag) - float(temp)) if lag is not None and temp is not None else 0.0
            )
            cool = min(drop / 2.0, 1.5)
            prev = history[motor] if motor is not None else []
            cold = [r[0] for r in prev if r[1] >= 0.5]
            trend = sum(cold) / (len(cold) + 5)
            mean = sum(r[0] for r in prev) / (len(prev) + 5)

            def rate(places, base, prev=prev):
                return (sum(r[2] in places for r in prev) - len(prev) * base) / (len(prev) + 10) * 5

            out.append(
                (
                    rid,
                    boat,
                    age,
                    drop,
                    len(prev),
                    len(cold),
                    trend * cool,
                    (trend - mean) * cool,
                    edge * cool,
                    late * mean,
                    late * rate((1, 2, 3), 0.5),
                    late * rate((2,), 1 / 6),
                    late * rate((3,), 1 / 6),
                )
            )
            if ok and motor is not None and place is not None:
                pending.append((motor, (edge, cool, place)))
        if today in resets:
            history.clear()
            last = today
        for motor, item in pending:
            history[motor].append(item)
        daily = rows["water_temperature_c"].cast(pl.Float64).mean()
        if daily is not None:
            temps.append(daily)
    return pl.DataFrame(
        out, schema=[*KEY, "estimated_days", "drop_c", "runs", "cold_runs", *MOTOR], orient="row"
    )


def racers(frame, national):
    """National autumn and local water-band form, shrunk to course peers."""
    if set(national["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected 24 venues")
    ordered = frame.sort(KEY)
    band = pl.col("water_temperature_c").cast(pl.Float64).floordiv(5).cast(pl.Int32).alias("band")
    q = ordered.select(*KEY, "race_date", "racer_number", band).with_columns(
        course=pl.Series(courses(ordered).ravel())
    )
    autumn = national.filter(pl.col("race_date").dt.month().is_between(9, 11))
    water = frame.filter(
        pl.col("is_trainable"), pl.col("water_temperature_c").is_not_null()
    ).with_columns(band, place_code=pl.col("finish_place"))
    for prefix, part, group in [("fall", autumn, ["course"]), ("water", water, ["course", "band"])]:
        h = part.filter(
            pl.col("actual_course").is_between(1, 6),
            pl.col("racer_number") > 0,
            pl.col("place_code").is_not_null(),
        ).with_columns(
            course=pl.col("actual_course").cast(pl.Int64),
            n=pl.lit(1, dtype=pl.Int64),
            second=(pl.col("place_code") == 2).cast(pl.Int64),
            third=(pl.col("place_code") == 3).cast(pl.Int64),
        )
        for tag, keys in [("pool", group), ("own", [*group, "racer_number"])]:
            q = _prior(q, h, keys, ["n", "second", "third"], prefix + "_" + tag + "_")
        for label in ["second", "third"]:
            pool = (pl.col(prefix + "_pool_" + label) + 1) / (pl.col(prefix + "_pool_n") + 6)
            n = pl.col(prefix + "_own_n")
            q = q.with_columns(
                ((pl.col(prefix + "_own_" + label) - pool * n) / (n + 12) * 10).alias(
                    prefix + "_" + label
                )
            )
    return q.select(*KEY, "fall_own_n", "water_own_n", *RACER).sort(KEY)


def features(frame, stats, group="full"):
    cols = {"motor": MOTOR, "racer": RACER, "full": MOTOR + RACER}[group]
    x = (
        frame.select(KEY)
        .join(stats, on=KEY, validate="1:1", maintain_order="left", how="left")
        .select(cols)
        .to_numpy()
        .reshape(-1, 6, len(cols))
    )
    if not np.isfinite(x).all():
        raise ValueError("missing history")
    return x[:, SECOND], x[:, THIRD]


def blend(prior, conditional, a, b):
    if not 0 <= a <= 1 or not 0 <= b <= 1:
        raise ValueError("invalid weight")
    joint = prior.reshape(-1, 6, 5, 4)
    win = joint.sum((2, 3))
    pair = joint.sum(3)
    second = (1 - a) * pair / win[..., None] + a * conditional[0]
    third = (1 - b) * joint / pair[..., None] + b * conditional[1]
    return (win[..., None, None] * second[..., None] * third).reshape(-1, 120)
