"""Compare outside runners and estimate when one third-place pick suffices."""

import numpy as np
import polars as pl
from scipy.special import softmax

from boatrace_predictor.models.tamagawa import KEY, ORDER
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import THIRD
from boatrace_predictor.models.tamagawa_tactics import classifier
from boatrace_predictor.models.tamagawa_trailer import features, masks


def history(entries, raw):
    if set(raw["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected all venues")
    part = raw.filter(
        pl.col("actual_course").is_between(4, 6),
        pl.col("racer_number") > 0,
        pl.col("place_code").is_not_null(),
    ).select(
        "race_date",
        "racer_number",
        n=pl.lit(1, dtype=pl.Int64),
        third=(pl.col("place_code") == 3).cast(pl.Int64),
        podium=pl.col("place_code").is_between(1, 3).cast(pl.Int64),
    )
    query = entries.select(*KEY, "race_date", "racer_number")
    cols = ["n", "third", "podium"]
    q = _prior(query, part, [], cols, "pool_")
    q = _prior(q, part, ["racer_number"], cols, "outer_")
    for k in cols[1:]:
        mean = (pl.col("pool_" + k) + 1) / (pl.col("pool_n") + 4)
        q = q.with_columns(
            ((pl.col("outer_" + k) + 20 * mean) / (pl.col("outer_n") + 20)).alias(k + "_rate")
        )
    return q.sort(KEY)


def design(frame, z, trail, stats):
    h = frame.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")
    x = features(frame, z, trail)
    speed, pace, motor = x[..., 9], x[..., 3], x[..., 7]
    values = [
        x[..., 1],
        pace,
        speed,
        motor,
        x[..., 5],
        x[..., 6],
        x[..., 14],
        x[..., 15],
        speed * pace,
        speed * motor,
        pace * motor,
        -courses(frame)[:, THIRD],
    ]
    for k in ["third_rate", "podium_rate"]:
        values.append(h[k].to_numpy().reshape(-1, 6)[:, THIRD])
    data = np.stack(values, axis=-1)
    if not np.isfinite(data).all():
        raise ValueError("missing history")
    inside, outer = masks(frame)
    return data, outer, inside & (outer.sum(-1) >= 2)


def fit(data, outer, active, orders):
    lookup = {tuple(t): k for k, t in enumerate(ORDER + 1)}
    i, j, k = np.unravel_index([lookup[tuple(row)] for row in orders], (6, 5, 4))
    n = np.arange(len(i))
    valid = active[n, i, j] & outer[n, i, j, k]
    rivals = outer[n, i, j] & valid[:, None]
    rivals[n, k] = False
    diff = (data[n, i, j, k][:, None] - data[n, i, j])[rivals]
    if not len(diff):
        raise ValueError("no outside pairs")
    return classifier(0.015).fit(np.vstack([diff, -diff]), np.repeat([1, 0], len(diff)))


def predict(model, data, outer, active):
    # Linear paired differences give a utility per candidate up to a common offset.
    utility = model.decision_function(data.reshape(-1, data.shape[-1])).reshape(outer.shape)
    score = np.where(outer, utility, -1e6)
    probs = softmax(score, axis=-1)
    top = score.argmax(-1)
    runner = np.argsort(-score, axis=-1)[..., 1]

    def take(idx):
        return np.take_along_axis(data, idx[..., None, None], axis=-2).squeeze(-2)

    leader = take(top)
    diff = leader - take(runner)
    fields = [1, 2, 3, 6, 12, 13]
    context = np.concatenate(
        [
            leader[..., fields],
            diff[..., fields],
            probs.max(-1)[..., None],
            outer.sum(-1)[..., None],
        ],
        axis=-1,
    )
    return probs, np.where(active[..., None], context, 0)


def race_features(p, weight, context):
    """Aggregate plausible race paths without using the observed finish."""
    third = p @ np.eye(6)[ORDER[:, 2]]
    sorted_p = np.sort(third, axis=1)
    total = weight.sum((1, 2))
    avg = np.einsum("nij,nijk->nk", weight, context) / total[:, None].clip(1e-12)
    return np.column_stack([sorted_p[:, -1], sorted_p[:, -1] - sorted_p[:, -2], total, avg]), third
