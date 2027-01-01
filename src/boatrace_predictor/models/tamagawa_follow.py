"""Conditional runner-up and third-place effects behind a makuri winner."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from boatrace_predictor.models.tamagawa import BASE, ORDER, TIMES, matrix
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def courses(frame):
    raw = frame["exhibition_course"].to_numpy().astype(float).reshape(-1, 6)
    lanes = np.arange(1, 7)
    ok = (np.sort(raw, axis=1) == lanes).all(1)
    return np.where(ok[:, None], raw, lanes).astype(int)


def design(frame, formation):
    x = matrix(frame, original=True)
    if formation.shape[0] != len(x) or formation.shape[1] < 14 or not np.isfinite(formation).all():
        raise ValueError("invalid formation")
    lane = courses(frame)

    def z(k):
        return x[:, :, 6 + (BASE + TIMES).index(k)]

    def diff(a):
        return a[:, None, :] - a[:, :, None]

    dist = diff(lane)
    speed = -z("straight_time_sec")
    turn = -z("turn_time_sec")
    timing = formation[:, 8:14]
    close = np.exp(-np.abs(diff(timing)) / 0.03)
    shape = dist.shape
    factors = np.stack(
        [
            np.ones(shape),
            diff(timing) / 0.03,
            close,
            diff(speed),
            diff(turn),
            np.broadcast_to(z("national_win_rate")[:, None, :], shape),
            np.broadcast_to(z("motor_top_2_percent")[:, None, :], shape),
            np.broadcast_to(-z("lap_time_sec")[:, None, :], shape),
            np.broadcast_to(formation[:, 0, None, None], shape),
            close * diff(speed),
        ],
        axis=-1,
    )
    links = np.concatenate(
        [factors * (dist == 1)[..., None], factors * (dist >= 2)[..., None]], axis=-1
    )
    i = np.arange(6)[:, None]
    second = links[:, i, SECOND]
    third = links[:, i[:, :, None], THIRD]
    outside2 = dist[:, i, SECOND] > 0
    outside3 = dist[:, i[:, :, None], THIRD] > 0
    extra = np.stack(
        [
            outside3 & outside2[..., None],
            outside3 & (lane[:, THIRD] > lane[:, SECOND][..., None]) & outside2[..., None],
        ],
        axis=-1,
    )
    return second, np.concatenate([third, extra], axis=-1)


@dataclass
class Follow:
    second: np.ndarray
    third: np.ndarray

    @classmethod
    def fit(cls, prior, features, paid, methods, penalty, *, technique="まくり"):
        if (
            set(paid["split"]) != {"validation"}
            or {d.year for d in paid["race_date"]} != {2025}
            or len(prior) != len(paid)
            or len(methods) != len(paid)
            or not penalty > 0
        ):
            raise ValueError("expected aligned 2025 data")
        ix = np.flatnonzero(np.asarray(methods) == technique)
        if not len(ix):
            raise ValueError(
                "no makuri races" if technique == "まくり" else f"no {technique} races"
            )
        tickets = {"-".join(map(str, t)): i for i, t in enumerate(ORDER + 1)}
        i, j, k = np.unravel_index([tickets[t] for t in paid["actual"].to_numpy()[ix]], (6, 5, 4))
        p = prior.reshape(-1, 6, 5, 4)

        def solve(base, x, target):
            logits = np.log(base)
            n = np.arange(len(ix))

            def obj(w):
                lp = log_softmax(logits + x @ w, axis=1)
                err = np.exp(lp)
                err[n, target] -= 1
                return -lp[n, target].sum() + penalty * (w @ w) / 2, np.einsum(
                    "nc,ncf->f", err, x
                ) + penalty * w

            fit = minimize(obj, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
            if not fit.success:
                raise ValueError(fit.message)
            return fit.x

        return cls(
            solve(p[ix, i].sum(-1), features[0][ix, i], j),
            solve(p[ix, i, j], features[1][ix, i, j], k),
        )

    def conditional(self, prior, features):
        p = prior.reshape(-1, 6, 5, 4)
        return (
            softmax(np.log(p.sum(-1)) + features[0] @ self.second, axis=-1),
            softmax(np.log(p) + features[1] @ self.third, axis=-1),
        )


def outside_probabilities(frame, cond):
    lane = courses(frame)
    second, third = cond
    outer2 = lane[:, SECOND] > lane[:, :, None]
    outer3 = lane[:, THIRD] > lane[:, :, None, None]
    joint = second[..., None] * third
    return np.stack(
        [
            (second * outer2).sum(-1),
            (joint * outer3).sum((2, 3)),
            (joint * (outer2[..., None] | outer3)).sum((2, 3)),
        ],
        axis=-1,
    )
