"""Rolling form from completed days across all venues."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from boatrace_predictor.models.tamagawa import KEY, ORDER
from boatrace_predictor.models.tamagawa_national import Correction

WINDOWS = (30, 60, 90)


def recent_form(entries, results):
    if results.select(KEY).is_duplicated().any():
        raise ValueError("duplicate results")
    hist = results.filter(
        pl.col("racer_number") > 0, pl.col("actual_course").is_between(1, 6)
    ).sort("racer_number", "race_date", "race_number", "race_id")
    if not len(hist):
        raise ValueError("no valid starts")

    def key(frame):
        return frame["racer_number"].to_numpy().astype(np.int64) * 1_000_000 + frame[
            "race_date"
        ].to_numpy().astype("datetime64[D]").astype(np.int64)

    ends = np.searchsorted(key(hist), key(entries), side="left")
    course = (
        entries.select(
            pl.when(pl.col("exhibition_course").is_between(1, 6))
            .then(pl.col("exhibition_course"))
            .otherwise(pl.col("entry_number"))
        )
        .to_series()
        .to_numpy()
    )
    racers = entries["racer_number"].to_numpy()
    rid = hist["racer_number"].to_numpy()
    actual = hist["actual_course"].to_numpy()
    place = hist["place_code"].to_numpy()
    timing = hist["actual_st"].to_numpy()
    chunks = []
    for start in range(0, len(entries), 4096):
        sl = slice(start, start + 4096)
        ix = ends[sl, None] - np.arange(1, 91)
        ok = ix >= 0
        ix = ix.clip(min=0)
        ok &= rid[ix] == racers[sl, None]
        same = ok & (actual[ix] == course[sl, None])
        st = timing[ix]
        features = {}
        for w in WINDOWS:
            use = same[:, :w]
            n = use.sum(1)
            features[f"n{w}"] = n
            for k in [1, 2, 3]:
                hits = (use & (place[ix[:, :w]] == k)).sum(1)
                features[f"rate{k}_{w}"] = (hits + 1) / (n + 6)
            for prefix, mask in [("course", use), ("all", ok[:, :w])]:
                t = st[:, :w]
                good = mask & np.isfinite(t)
                count = good.sum(1)
                avg = np.where(good, t, 0).sum(1) / count.clip(min=1)
                var = np.where(good, (t - avg[:, None]) ** 2, 0).sum(1) / (count - 1).clip(min=1)
                features[f"{prefix}_mean{w}"] = np.where(count > 0, avg, 0.16)
                features[f"{prefix}_sd{w}"] = np.where(count > 1, np.sqrt(var), 0.07)
                for name, indicator in [("early", t < 0), ("late", t >= 0.25)]:
                    features[f"{prefix}_{name}{w}"] = (good & indicator).sum(1) / (count + 4)
        chunks.append(pl.DataFrame(features))
    return entries.select(KEY).hstack(pl.concat(chunks))


def design(frame, mode, windows=WINDOWS):
    if mode not in ("rates", "start", "combined"):
        raise ValueError("invalid mode")
    data = []
    for w in windows:
        if mode != "start":
            data.extend((frame[f"rate{k}_{w}"].to_numpy() - 1 / 6) * 6 for k in [1, 2, 3])
        if mode != "rates":
            for prefix in ("course", "all"):
                for name, center, scale in [
                    ("mean", 0.16, 0.05),
                    ("sd", 0.07, 0.04),
                    ("early", 0, 0.04),
                    ("late", 0, 0.15),
                ]:
                    data.append((frame[f"{prefix}_{name}{w}"].to_numpy() - center) / scale)
    x = np.column_stack(data).clip(-4, 4)
    if not np.isfinite(x).all() or not np.array_equal(
        frame["entry_number"].to_numpy(), np.tile(np.arange(1, 7), len(x) // 6)
    ):
        raise ValueError("invalid race order")
    return x.reshape(-1, 6, len(data))


@dataclass
class Recent:
    winner: np.ndarray
    places: Correction

    @classmethod
    def fit(cls, p, x, rows, penalty):
        places = Correction.fit(p, x, rows, penalty)
        tickets = {"-".join(map(str, t)): i for i, t in enumerate(ORDER + 1)}
        y = np.array([tickets[t] // 20 for t in rows["actual"]])
        base = np.log(p.reshape(-1, 6, 20).sum(2))
        n = np.arange(len(y))

        def objective(w):
            lp = log_softmax(base + x @ w, axis=1)
            err = np.exp(lp)
            err[n, y] -= 1
            return -lp[n, y].sum() + penalty * (w @ w) / 2, np.einsum(
                "nb,nbd->d", err, x
            ) + penalty * w

        fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise ValueError(fit.message)
        return cls(fit.x, places)

    def predict(self, p, x, stage):
        if stage not in ("winner", "places", "both"):
            raise ValueError("invalid stage")
        adjusted = p if stage == "winner" else self.places.predict(p, x)
        if stage == "places":
            return adjusted
        joint = adjusted.reshape(-1, 6, 20)
        base = joint.sum(2)
        win = softmax(np.log(base) + x @ self.winner, axis=1)
        return (joint * (win / base)[:, :, None]).reshape(-1, 120)
