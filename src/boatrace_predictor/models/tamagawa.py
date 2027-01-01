"""Research model for Tamagawa. One conditional logit over the 120 tickets."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_softmax

from boatrace_predictor.datasets.asof import select_latest_with_exploratory_fallback
from boatrace_predictor.models.finish_order.trifecta import trifecta_combinations

TIMES = ["lap_time_sec", "turn_time_sec", "straight_time_sec"]
KEY = ["race_id", "entry_number"]
ORDER = np.asarray(list(trifecta_combinations())) - 1
# A ticket chooses one boat for each of the three positions.
DESIGN = np.eye(6)[ORDER].reshape(120, 18)
BASE = [
    "national_win_rate",
    "national_top_2_percent",
    "national_top_3_percent",
    "local_win_rate",
    "motor_top_2_percent",
    "boat_top_2_percent",
    "average_st",
    "exhibition_time_sec",
    "exhibition_st",
    "exhibition_course",
    "rank_number",
    "age",
    "weight_kg",
    "flying_count",
]


def attach(entries, features, original, *, historical=False):
    if any(set(f["stadium_number"]) != {5} for f in (entries, original)):
        raise ValueError("Tamagawa only")
    races = entries.select("race_id", "race_date", "race_number", "prediction_at_utc").unique()
    if races["race_id"].n_unique() != len(races):
        raise ValueError("ambiguous race")
    raw = original.join(races, on=["race_id", "race_date", "race_number"], how="semi")
    fetches = raw.select(pl.col("fetch_id").alias("id"), "available_at_utc").unique()
    if fetches["id"].n_unique() != len(fetches):
        raise ValueError("ambiguous timestamp")
    selected = select_latest_with_exploratory_fallback(
        raw.select(*KEY, "fetch_id", *TIMES), fetches, KEY, races, allow_after_prediction=historical
    )
    return features.join(
        selected.select(*KEY, *TIMES, "fetch_id"), on=KEY, how="left", validate="1:1"
    ).sort(KEY)


def matrix(frame, *, original):
    n = len(frame) // 6
    if not n or len(frame) != 6 * n or frame["race_id"].n_unique() != n:
        raise ValueError("incomplete races")
    ids = frame["race_id"].to_numpy().reshape(n, 6)
    if (
        not (ids == ids[:, :1]).all()
        or not (frame["entry_number"].to_numpy().reshape(n, 6) == np.arange(1, 7)).all()
    ):
        raise ValueError("unordered boats")
    cols = BASE + (TIMES if original else [])
    x = frame.select(cols).cast(pl.Float64).to_numpy().reshape(n, 6, -1)
    valid = np.isfinite(x)
    for col in (TIMES if original else []) + [
        "exhibition_time_sec",
        "average_st",
        "local_win_rate",
    ]:
        valid[:, :, cols.index(col)] &= x[:, :, cols.index(col)] > 0

    # Within-race contrasts. A missing measurement contributes no comparison.
    def mean(a):
        return np.where(valid, a, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(1)

    delta = np.where(valid, x - mean(x), 0.0)
    z = delta / np.sqrt(mean(delta**2)).clip(1e-8)
    lane = np.broadcast_to(np.eye(6), (n, 6, 6))
    inner = np.zeros_like(z)
    inner[:, 1:] = z[:, :-1]
    return np.concatenate(
        [
            lane,
            z,
            z * lane[:, :, :1],
            inner,
            delta[:, :, [0]].clip(-5, 5),
            delta[:, :, [9]].clip(-5, 5),
        ],
        axis=2,
    )


@dataclass
class Joint:
    coef: np.ndarray
    bias: np.ndarray

    def predict(self, x):
        scores = (x @ self.coef.T).transpose(0, 2, 1).reshape(len(x), 18) @ DESIGN.T + self.bias
        return np.exp(log_softmax(scores, axis=1))

    @classmethod
    def fit(cls, x, y, penalty):
        if len(x) != len(y) or penalty <= 0 or not np.isfinite(x).all():
            raise ValueError("invalid training inputs")
        dim = x.shape[-1]
        rows = np.arange(len(x))
        if np.asarray(y).shape != (len(x),) or not np.isin(y, np.arange(120)).all():
            raise ValueError("invalid ticket")

        def unpack(w):
            return cls(w[:-120].reshape(3, dim), w[-120:])

        # Shrink rare ticket effects more strongly than shared boat features.
        reg = np.full(3 * dim + 120, float(penalty))
        reg[-120:] *= 4
        reg[:-120].reshape(3, dim)[:, :6] *= 0.1

        def objective(w):
            model = unpack(w)
            err = model.predict(x)
            loss = -np.log(err[rows, y]).sum()
            err[rows, y] -= 1
            ds = (err @ DESIGN).reshape(-1, 3, 6)
            grad = np.einsum("nkb,nbd->kd", ds, x)
            return loss + 0.5 * (reg * w) @ w, np.r_[grad.ravel(), err.sum(0)] + reg * w

        opt = minimize(
            objective,
            np.zeros(len(reg)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1200, "ftol": 1e-8},
        )
        if not opt.success:
            raise ValueError(opt.message)
        return unpack(opt.x)
