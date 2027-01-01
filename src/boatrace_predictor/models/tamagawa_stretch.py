"""Predict a late-start/finish reversal proxy, not an observed first-mark pass."""

from dataclasses import dataclass

import numpy as np

from boatrace_predictor.models.tamagawa import BASE, TIMES, matrix
from boatrace_predictor.models.tamagawa_lineup import PAIRS
from boatrace_predictor.models.tamagawa_tactics import classifier


def reversals(st, course, finish):
    """Adjacent lanes in normal order, legal starts and two classified finishes."""
    if st.shape != course.shape or st.shape != finish.shape or st.ndim != 2 or st.shape[1] != 6:
        raise ValueError("expected aligned six-boat races")
    valid = (course == np.arange(1, 7)) & np.isfinite(st) & (st >= 0) & np.isin(finish, range(1, 7))
    known = valid[:, 1:] & valid[:, :-1] & (np.diff(finish, axis=1) != 0)
    return np.where(known, (np.diff(st, axis=1) > 0) & (np.diff(finish, axis=1) < 0), np.nan)


def design(frame, formation):
    x = matrix(frame, original=True)
    if formation.shape[0] != len(x) or not np.isfinite(formation).all():
        raise ValueError("unaligned formation")

    def z(col):
        return x[:, :, 6 + (BASE + TIMES).index(col)]

    wall = np.broadcast_to(formation[:, 0, None], (len(x), 5))
    lead = formation[:, [1 + PAIRS.index((i, i - 1)) for i in range(1, 6)]]
    gap = np.diff(formation[:, 8:14], axis=1)

    def delta(v):
        return np.diff(v, axis=1)

    base = np.stack(
        [
            wall,
            lead,
            gap,
            delta(z("national_win_rate")),
            delta(z("motor_top_2_percent")),
            -delta(z("exhibition_time_sec")),
            delta(z("exhibition_course")),
        ],
        axis=2,
    )
    lane = np.broadcast_to(np.eye(5), (len(x), 5, 5))
    straight, turn, lap = [
        -delta(z(col)) for col in ("straight_time_sec", "turn_time_sec", "lap_time_sec")
    ]
    extra = np.stack(
        [
            straight,
            turn,
            lap,
            straight * (1 - lead),
            straight * gap,
            turn * lead,
            straight * turn,
            (1 - wall) * straight,
            wall * turn,
        ],
        axis=2,
    )
    return np.concatenate([lane, base], axis=2), extra


@dataclass
class Stretch:
    plain: object
    full: object
    frequency: np.ndarray

    @classmethod
    def fit(cls, frame, formation, y):
        base, extra = design(frame, formation)
        if y.shape != base.shape[:2]:
            raise ValueError("unaligned outcomes")
        ok = np.isfinite(y)

        def fit_one(a):
            return classifier(0.005).fit(a[ok], y[ok].astype(int))

        return cls(
            fit_one(base), fit_one(np.concatenate([base, extra], axis=2)), np.nanmean(y, axis=0)
        )

    def predict(self, frame, formation):
        base, extra = design(frame, formation)

        def predict_one(model, a):
            return model.predict_proba(a.reshape(-1, a.shape[2]))[:, 1].reshape(-1, 5)

        plain = predict_one(self.plain, base)
        full = predict_one(self.full, np.concatenate([base, extra], axis=2))
        return plain, full, extra


def boat_effects(plain, full, extra):
    """Signed advantage relative to each adjacent opponent."""
    gap = (full - plain) * 50
    pair = np.concatenate([gap[:, :, None], extra], axis=2)
    pad = np.zeros_like(pair[:, :1])
    outer = np.concatenate([pad, pair], axis=1)
    inner = np.concatenate([pair, pad], axis=1)
    return np.concatenate([outer, inner], axis=2)
