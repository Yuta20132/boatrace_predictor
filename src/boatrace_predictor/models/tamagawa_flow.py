"""Race-dependent weights for Tamagawa conditional place models."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from boatrace_predictor.models.tamagawa import BASE, TIMES, matrix


def scenarios(frame):
    """Pre-race contrasts. Positive speed values indicate faster boats."""
    z = matrix(frame, original=True)

    def column(name):
        return z[:, :, 6 + (BASE + TIMES).index(name)]

    ability = column("national_win_rate")
    speed = -(column("average_st") + column("exhibition_st")) / 2
    turn = -(column("turn_time_sec") + column("lap_time_sec")) / 2
    power = (
        column("motor_top_2_percent") - column("straight_time_sec") - column("exhibition_time_sec")
    ) / 3
    defending = (ability + turn + speed) / 3
    attack = (speed + power) / 2
    course = frame["exhibition_course"].to_numpy().reshape(-1, 6).astype(float)
    moved = ((course >= 1) & (course <= 6) & (course != np.arange(1, 7))).any(1)
    return np.column_stack(
        [
            defending[:, 0],
            defending[:, 1],
            turn[:, 0] - turn[:, 1],
            attack[:, 2:4].max(1) - attack[:, :2].max(1),
            attack[:, 4:].max(1) - attack[:, 2:4].max(1),
            ability[:, 2:].max(1) - ability[:, :2].max(1),
            moved,
        ]
    ).clip(-2, 2)


@dataclass
class Flow:
    offsets: np.ndarray
    coef: np.ndarray

    @classmethod
    def fit(cls, mix, validation, x, penalty, center):
        if x.shape != (len(validation), 7) or not np.isfinite(x).all():
            raise ValueError("invalid scenarios")
        if center.shape != (2, 6) or not ((center > 0) & (center < 1)).all():
            raise ValueError("invalid center")
        offsets = logit(center)
        coef = []
        for offset, (base, delta) in zip(offsets, mix.targets(validation, penalty), strict=True):

            def objective(flat, offset=offset, base=base, delta=delta):
                r = expit(offset + x @ flat.reshape(7, 6))
                prob = base + (delta * r).sum(1)
                loss = -np.log(prob).sum() + penalty * (flat @ flat) / 2
                gradient = x.T @ (-delta * r * (1 - r) / prob[:, None])
                return loss, gradient.ravel() + penalty * flat

            fit = minimize(objective, np.zeros(42), jac=True, method="L-BFGS-B")
            if not fit.success:
                raise ValueError(fit.message)
            coef.append(fit.x.reshape(7, 6))
        return cls(offsets, np.stack(coef))

    def ratios(self, x):
        return expit(self.offsets + np.einsum("nf,pfk->npk", x, self.coef))
