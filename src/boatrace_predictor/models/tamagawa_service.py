"""Motor-specific pre-race trends and changes following recorded replacements."""

from collections import defaultdict, deque

import numpy as np
import polars as pl

from boatrace_predictor.datasets.asof import select_latest_with_exploratory_fallback
from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

TIMES = ["exhibition_time_sec", "straight_time_sec", "turn_time_sec", "lap_time_sec"]
SERVICE = [
    "parts",
    "prop",
    "recent_change",
    "recovery",
    "immediate",
    "late_service",
    "repeat",
    "missing_service",
]
TREND = [
    "recent",
    "slope",
    "delta",
    "straight_trend",
    "turn_trend",
    "lap_trend",
    "late_delta",
    "late_slope",
    "late_slump",
    "late_form",
]


def attach_service(frame, raw, *, historical=False):
    fetches = raw.select(pl.col("fetch_id").alias("id"), "available_at_utc").unique()
    dates = frame.select("race_id", "prediction_at_utc").unique()
    selected = select_latest_with_exploratory_fallback(
        raw.select(
            *KEY, "fetch_id", "parts_changed_count", "propeller_changed", "exhibition_time_sec"
        ),
        fetches,
        KEY,
        dates,
        allow_after_prediction=historical,
    )
    return frame.join(selected.drop("fetch_id"), on=KEY, how="left", validate="1:1")


def history(frame, resets, known):
    # Only a fully observed six-boat comparison contributes a speed measurement.
    cols = []
    for k in TIMES:
        t = pl.when(pl.col(k) > 0).then(pl.col(k).cast(pl.Float64))
        cols.append(
            pl.when(t.count().over("race_id") == 6)
            .then((t.mean().over("race_id") - t).clip(-0.5, 0.5))
            .alias(k)
        )
    rows = frame.with_columns(cols).sort("race_date", "race_number", "entry_number")
    records = []
    logs = defaultdict(lambda: deque(maxlen=30))
    start = None
    for (day,), group in rows.partition_by("race_date", maintain_order=True, as_dict=True).items():
        pending = []
        for rid, boat, motor, parts, prop, place, ok, *times in group.select(
            *KEY,
            "motor_number",
            "parts_changed_count",
            "propeller_changed",
            "finish_place",
            "is_trainable",
            *TIMES,
        ).iter_rows():
            confirmed = known.get(motor)
            if confirmed == day:
                logs[motor].clear()
            official = confirmed is not None and confirmed <= day
            origin = confirmed if official else start
            age = (day - origin).days if origin else None
            late = int(age is not None and age >= 150)
            past = list(logs[motor]) if motor is not None else []
            changed = bool((parts or 0) > 0 or prop)
            last = next((i for i, r in enumerate(reversed(past), 1) if r[1]), None)

            def mean(seq, k=0):
                a = [r[0][k] for r in seq if r[0][k] is not None]
                return sum(a) / len(a) if len(a) >= 2 else None

            def difference(a, b):
                return (a - b) * 10 if a is not None and b is not None else 0.0

            recent = mean(past[-5:])
            prev = mean(past[-20:-5])
            trends = [difference(mean(past[-5:], k), mean(past[-20:-5], k)) for k in range(4)]
            seq = [r[0][0] for r in past[-10:] if r[0][0] is not None]
            slope = 0.0
            if len(seq) >= 4:
                axis = np.arange(len(seq)) - (len(seq) - 1) / 2
                slope = float(axis @ seq / (axis @ axis) * 50)
            post = last is not None and last <= 5
            prior = mean(past[-last - 5 : -last]) if post else None
            gain = difference(mean(past[-last:]), prior) if post else 0.0
            immediate = difference(times[0], recent) if changed else 0.0
            fresh = int(changed or post)
            trend = trends[0]
            form = sum((int(r[2] <= 3) - 0.5) for r in past[-10:] if r[2] is not None) / 5
            records.append(
                (
                    rid,
                    boat,
                    age,
                    official,
                    len(past),
                    last,
                    times[0],
                    recent,
                    prev,
                    min(parts or 0, 3),
                    int(prop or 0),
                    int(post),
                    gain,
                    immediate,
                    late * fresh,
                    sum(r[1] for r in past[-10:]),
                    int(parts is None and prop is None),
                    (recent or 0.0) * 10,
                    slope,
                    *trends,
                    late * trend,
                    late * slope,
                    late * max(-trend, 0.0),
                    late * form,
                )
            )
            if motor is not None:
                pending.append((motor, (times, changed, place if ok else None)))
        if day in resets:
            logs.clear()
            start = day
        for motor, item in pending:
            logs[motor].append(item)
    return pl.DataFrame(
        records,
        schema=[
            *KEY,
            "days",
            "official",
            "history_n",
            "since_change",
            "edge_sec",
            "last5_sec",
            "previous15_sec",
            *SERVICE,
            *TREND,
        ],
        orient="row",
        infer_schema_length=None,
    )


def features(frame, stats, mode="both"):
    cols = {"service": SERVICE, "trend": TREND, "both": SERVICE + TREND}[mode]
    h = frame.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")
    x = h.select(cols).to_numpy().astype(float).reshape(-1, 6, len(cols))
    if not np.isfinite(x).all():
        raise ValueError("missing motor history")
    return x[:, SECOND], x[:, THIRD]
