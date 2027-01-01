"""Makuri-specific effects for boats 5/6 behind 4 and boat 1 inside the winner."""

import numpy as np

from boatrace_predictor.models.tamagawa import BASE, TIMES, matrix
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def design(frame, formation):
    x = matrix(frame, original=True)
    if formation.shape[0] != len(x) or formation.shape[1] < 14 or not np.isfinite(formation).all():
        raise ValueError("invalid formation")
    lane = courses(frame)
    st = formation[:, 8:14]
    wall = formation[:, 0]

    def z(name):
        return x[:, :, 6 + (BASE + TIMES).index(name)]

    straight = -z("straight_time_sec")
    turn = -z("turn_time_sec")
    lap = -z("lap_time_sec")
    skill = z("national_win_rate")
    motor = z("motor_top_2_percent")

    def build(candidate):
        winner = np.arange(6).reshape((6,) + (1,) * (candidate.ndim - 1))
        gap = (st[:, candidate] - st[:, winner]) / 0.03
        close = np.exp(-np.abs(gap))

        def expand(a):
            return a.reshape((-1,) + (1,) * candidate.ndim)

        outer = (winner == 3) & (candidate >= 4)
        inner = (candidate == 0) & (
            lane[:, winner] > lane[:, 0].reshape((-1,) + (1,) * candidate.ndim)
        )
        pair = expand(np.exp(-np.abs(st[:, 4] - st[:, 5]) / 0.03))
        common = np.stack(
            [
                np.ones_like(gap),
                gap,
                close,
                straight[:, candidate] - straight[:, winner],
                turn[:, candidate],
                lap[:, candidate],
                skill[:, candidate],
                motor[:, candidate],
                np.broadcast_to(expand(wall), gap.shape),
            ],
            axis=-1,
        )
        # A separate intercept for each outside boat, and relative timing of 5 and 6.
        linkage = np.stack(
            [
                np.broadcast_to(candidate == 5, gap.shape),
                np.broadcast_to(pair, gap.shape),
                (st[:, candidate] - expand((st[:, 4] + st[:, 5]) / 2)) / 0.03,
                np.broadcast_to(expand(straight[:, 3]), gap.shape) * close,
            ],
            axis=-1,
        )
        outside = np.concatenate([common, linkage], axis=-1) * outer[..., None]
        inside = (
            np.concatenate(
                [
                    common,
                    (turn[:, candidate] - turn[:, winner])[..., None],
                    (turn[:, candidate] * expand(wall))[..., None],
                ],
                axis=-1,
            )
            * inner[..., None]
        )
        if candidate.ndim == 3:
            other = SECOND[:, :, None]
            outside = np.concatenate(
                [
                    outside,
                    np.broadcast_to(
                        np.stack([outer & (other >= 4), outer & (other == 0)], axis=-1),
                        (len(x), 6, 5, 4, 2),
                    ),
                ],
                axis=-1,
            )
            inside = np.concatenate([inside, (inner & (other >= 4))[..., None]], axis=-1)
        return outside, inside

    return tuple(zip(build(SECOND), build(THIRD), strict=True))


def as_prior(p, conditional):
    mass = p.reshape(-1, 6, 20).sum(-1)
    second, third = conditional
    return (mass[:, :, None, None] * second[..., None] * third).reshape(-1, 120)


def event_probabilities(conditional):
    """P(boat takes 2nd/3rd | winning boat, makuri), and both outside boats following 4."""
    second, third = conditional
    joint = second[..., None] * third
    result = {}
    for boat in (1, 5, 6):
        s = SECOND == boat - 1
        t = THIRD == boat - 1
        result[boat] = np.stack([(second * s).sum(2), (joint * t).sum((2, 3))], axis=2)
    pair = (SECOND[3, :, None] >= 4) & (THIRD[3] >= 4)
    return result, (joint[:, 3] * pair).sum((1, 2))


def swap_design(frame):
    from boatrace_predictor.models.tamagawa import ORDER

    i, j, k = ORDER.T
    lane = courses(frame)
    inside = lane[:, i] > lane[:, 0, None]
    return np.stack(
        [
            inside * ((j == 0).astype(int) - (k == 0).astype(int)),
            np.broadcast_to((i == 3) * ((j == 5).astype(int) - (k == 5).astype(int)), inside.shape),
            np.broadcast_to((i == 3) * ((j == 4).astype(int) - (k == 4).astype(int)), inside.shape),
        ],
        axis=2,
    )


def split_order(p, design, coef):
    """Redistribute within each unordered pair, keeping the winner and pair mass."""
    from scipy.special import expit

    from boatrace_predictor.models.tamagawa import ORDER

    lookup = {tuple(row): idx for idx, row in enumerate(ORDER)}
    rev = [lookup[i, k, j] for i, j, k in ORDER]
    other = p[:, rev]
    return (p + other) * expit(np.log(p / other) + design @ coef)


def fit_order(p, design, paid, methods):
    from scipy.optimize import minimize

    from boatrace_predictor.models.tamagawa import ORDER

    if set(paid["split"]) != {"validation"} or {d.year for d in paid["race_date"]} != {2025}:
        raise ValueError("expected 2025 validation")
    ix = np.flatnonzero(np.asarray(methods) == "まくり")
    tickets = {"-".join(map(str, t)): i for i, t in enumerate(ORDER + 1)}
    actual = [tickets[t] for t in paid["actual"].to_numpy()[ix]]
    if not len(ix):
        raise ValueError("no makuri outcomes")

    def objective(coef):
        pred = split_order(p[ix], design[ix], coef)
        return -np.log(pred[np.arange(len(ix)), actual]).sum() + 5 * (coef @ coef)

    fit = minimize(objective, np.zeros(3), method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x
