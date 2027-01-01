"""Tamagawa pre-race forecasts of technique, winning boat and lane-one defeat."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boatrace_predictor.models.tamagawa import TIMES, matrix

LABELS = ("逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ")
BOAT = [
    "national_win_rate",
    "national_top_2_percent",
    "local_win_rate",
    "rank_number",
    "average_st",
    "flying_count",
    "motor_top_2_percent",
    "exhibition_course",
    "exhibition_time_sec",
    "exhibition_st",
    *TIMES,
]
WEATHER = ["tailwind_mps", "crosswind_mps", "wave_height_cm", "water_temperature_c"]


def inputs(f):
    # Validate 1–6 ordering and compute contrasts using only this race.
    relative = matrix(f, original=True)
    boats = f.select(BOAT).cast(pl.Float64).to_numpy().reshape(-1, 6, len(BOAT))
    weather = f.select(WEATHER).to_numpy()[::6]
    # Boat 1 vs 2, vs strongest challenger, and gaps on either side of an attacker.
    win, st = boats[:, :, 0], boats[:, :, 4]
    gap = np.column_stack(
        [
            win[:, 0] - win[:, 1],
            win[:, 0] - np.max(win[:, 1:], axis=1),
            st[:, 0] - st[:, 1],
            st[:, 0] - np.min(st[:, 1:], axis=1),
            np.diff(win, axis=1),
            np.diff(st, axis=1),
        ]
    )
    return np.column_stack([boats.reshape(len(boats), -1), relative[:, 0, 6:23], weather, gap])


def classifier(c):
    penalty = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(**penalty, max_iter=1500, random_state=42),
    )


def distribution(model, x, width):
    out = np.zeros((len(x), width))
    out[:, model.classes_] = model.predict_proba(x)
    return out


@dataclass
class Tactics:
    loss: object
    method: object
    winner: object

    @classmethod
    def fit(cls, f, winners, methods, c):
        x = inputs(f)
        if (
            len(x) != len(winners)
            or len(x) != len(methods)
            or not np.isin(winners, range(1, 7)).all()
        ):
            raise ValueError("invalid winners")
        y = np.asarray(winners) - 1
        t = np.array([LABELS.index(label) for label in methods])
        # Observed technique is used here only. At inference marginalize over all six.
        conditional = np.column_stack([x, 10 * np.eye(6)[t]])
        return cls(
            classifier(c).fit(x, (y != 0).astype(int)),
            classifier(c).fit(x, t),
            classifier(c).fit(conditional, y),
        )

    def predict(self, f):
        x = inputs(f)
        defeat = distribution(self.loss, x, 2)[:, 1]
        technique = distribution(self.method, x, 6)
        win = np.zeros_like(technique)
        for i in range(6):
            conditional = np.column_stack([x, np.broadcast_to(10 * np.eye(6)[i], (len(x), 6))])
            win += technique[:, i, None] * distribution(self.winner, conditional, 6)
        return defeat, technique, win


def update(p, defeat, win, loss_weight, method_weight):
    """Change first-place mass while preserving P(second,third | first)."""
    if not (0 <= loss_weight <= 1 and 0 <= method_weight <= 1):
        raise ValueError("invalid weights")
    joint = p.reshape(-1, 6, 20)
    prior = joint.sum(axis=2)
    if win.shape != prior.shape or defeat.shape != (len(prior),) or (prior <= 0).any():
        raise ValueError("invalid probabilities")
    new = prior * (1 - method_weight) + win * method_weight
    remaining = new[:, 1:].sum(axis=1)
    if (remaining <= 0).any():
        raise ValueError("empty challenger distribution")
    loss = remaining * (1 - loss_weight) + defeat * loss_weight
    new[:, 0] = 1 - loss
    new[:, 1:] *= (loss / remaining)[:, None]
    return (joint * (new / prior)[:, :, None]).reshape(-1, 120)
