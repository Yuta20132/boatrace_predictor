"""Pre-race probabilities for start gaps, a lane-two wall proxy and tactics."""

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boatrace_predictor.models.tamagawa_tactics import LABELS, classifier, distribution, inputs

# Challenger starts at least .03 seconds ahead of the inner boat.
PAIRS = ((1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (4, 3), (5, 4))


def start_labels(st, courses):
    """Only for training and evaluation. Missing observations are unknown."""
    if st.shape != courses.shape or st.ndim != 2 or st.shape[1] != 6:
        raise ValueError("expected six boats")
    known = np.isfinite(st[:, :4]).all(1) & np.isfinite(courses[:, :4]).all(1)
    wall = (
        (courses[:, 0] == 1)
        & (courses[:, 1] == 2)
        & (st[:, 1] >= 0)
        & (st[:, 1] <= st[:, 0] + 0.050000001)
        & (st[:, 1] <= np.minimum(st[:, 2], st[:, 3]) + 0.030000001)
    )
    labels = [np.where(known, wall, np.nan)]
    for outer, inner in PAIRS:
        gap = st[:, inner] - st[:, outer]
        labels.append(np.where(np.isfinite(gap), gap >= 0.029999999, np.nan))
    return np.column_stack(labels)


def start_inputs(frame, recent):
    """Recent is aligned by race and entry before this call."""
    if len(frame) != len(recent) or not frame.select("race_id", "entry_number").equals(
        recent.select("race_id", "entry_number")
    ):
        raise ValueError("unaligned recent form")
    cols = [
        "average_st",
        "exhibition_st",
        "exhibition_course",
        "flying_count",
        "exhibition_time_sec",
        "national_win_rate",
    ]
    x = frame.select(cols).to_numpy().astype(float).reshape(-1, 6, len(cols))
    history = (
        recent.select(
            [
                f"{kind}_{stat}{w}"
                for w in (30, 60, 90)
                for kind in ("all", "course")
                for stat in ("mean", "sd")
            ]
        )
        .to_numpy()
        .reshape(-1, 6, 12)
    )
    data = np.concatenate([x, history], axis=2)
    contrast = data[:, :, [0, 1, 6, 7, 14, 15]]
    gaps = np.stack([contrast[:, i] - contrast[:, j] for i, j in PAIRS], axis=1)
    return np.column_stack([data.reshape(len(x), -1), gaps.reshape(len(x), -1)])


@dataclass
class Start:
    times: object
    binary: list

    @classmethod
    def fit(cls, x, st, courses):
        labels = start_labels(st, courses)
        complete = np.isfinite(st).all(1)
        times = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=2500))
        times.fit(x[complete], st[complete])
        models = []
        for y in labels.T:
            valid = np.isfinite(y)
            models.append(classifier(0.001).fit(x[valid], y[valid].astype(int)))
        return cls(times, models)

    def predict(self, x):
        st = self.times.predict(x)
        probs = np.column_stack([m.predict_proba(x)[:, 1] for m in self.binary])
        gaps = np.stack([st[:, i] - st[:, j] for i, j in PAIRS], axis=1)
        return np.column_stack([probs, st, gaps])


def method_inputs(x, formation):
    wall = formation[:, 0]
    return np.column_stack(
        [
            x,
            formation,
            wall * formation[:, 3],
            wall * formation[:, 4],
            (1 - wall) * np.maximum(formation[:, 3], formation[:, 4]),
        ]
    )


@dataclass
class Lineup:
    start: Start
    method: object
    control: object
    wall_rate: float

    @classmethod
    def fit(cls, frame, recent, st, courses, methods, dates):
        if len(dates) != len(methods) or any(d.year not in (2022, 2023, 2024) for d in dates):
            raise ValueError("expected 2022-24 training races")
        x = start_inputs(frame, recent)
        base = inputs(frame)
        y = np.array([LABELS.index(t) for t in methods])
        periods = np.array([d.year * 2 + int(d.month > 6) for d in dates])
        use = periods > periods.min()
        for period in sorted(set(periods[use])):
            before = periods < period
            nxt = periods == period
            pred = Start.fit(x[before], st[before], courses[before]).predict(x[nxt])
            if period == periods[use].min():
                oof = np.zeros((len(x), pred.shape[1]))
            oof[nxt] = pred
        if not use.any():
            raise ValueError("need multiple training periods")
        return cls(
            Start.fit(x, st, courses),
            classifier(0.002).fit(method_inputs(base[use], oof[use]), y[use]),
            classifier(0.002).fit(base[use], y[use]),
            float(np.nanmean(start_labels(st, courses)[:, 0])),
        )

    def predict(self, frame, recent):
        z = self.start.predict(start_inputs(frame, recent))
        base = inputs(frame)
        return (
            z,
            distribution(self.method, method_inputs(base, z), 6),
            distribution(self.control, base, 6),
        )


def reweight(prior, posterior, original, proposed, strength):
    """Update winner mass via predicted method likelihood ratios."""
    if not 0 <= strength <= 1 or not (original > 0).all() or not (proposed >= 0).all():
        raise ValueError("invalid technique adjustment")
    ratio = 1 + strength * (proposed / original - 1)
    scale = np.einsum("nwm,nm->nw", posterior, ratio)
    p = prior.reshape(-1, 6, 20) * scale[:, :, None]
    return (p / p.sum((1, 2), keepdims=True)).reshape(-1, 120)
