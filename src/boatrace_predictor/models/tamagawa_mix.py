"""Learn technique-specific mixing weights on past validation races only."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from boatrace_predictor.models.tamagawa import ORDER, matrix
from boatrace_predictor.models.tamagawa_places import _conditional


@dataclass
class Mix:
    race_ids: np.ndarray
    winner: np.ndarray
    second: np.ndarray
    third: np.ndarray
    delta2: np.ndarray
    delta3: np.ndarray

    @classmethod
    def prepare(cls, frame, prior, places, weights):
        x = matrix(frame, original=True)
        n = len(x)
        if (
            prior.shape != (n, 120)
            or weights.shape != (n, 6, 6)
            or (prior <= 0).any()
            or (weights < 0).any()
            or not np.allclose(prior.sum(1), 1)
            or not np.allclose(weights.sum(2), 1)
        ):
            raise ValueError("invalid input distribution")
        p = prior.reshape(n, 6, 5, 4)
        pair = p.sum(-1)
        winner = pair.sum(-1)
        second = pair / winner[:, :, None]
        third = p / pair[:, :, :, None]
        s = np.stack([_conditional(x, w, 1) for w in places.second[1:]], axis=-1)
        t = np.stack([_conditional(x, w, 2) for w in places.third[1:]], axis=-1)
        # Same posterior as Places.predict: condition on each candidate runner-up.
        posterior = weights[:, :, None, :] * s
        posterior /= posterior.sum(-1, keepdims=True)
        return cls(
            frame["race_id"].to_numpy()[::6],
            winner,
            second,
            third,
            weights[:, :, None, :] * (s - second[..., None]),
            posterior[:, :, :, None, :] * (t - third[..., None]),
        )

    def predict(self, ratios):
        ratios = np.asarray(ratios)
        if (
            ratios.shape not in ((2, 6), (len(self.winner), 2, 6))
            or not ((ratios >= 0) & (ratios <= 1)).all()
        ):
            raise ValueError("expected 2 x 6 ratios in [0,1]")
        ratios = np.broadcast_to(ratios, (len(self.winner), 2, 6))
        second = self.second + np.einsum("nijk,nk->nij", self.delta2, ratios[:, 0])
        third = self.third + np.einsum("nijkl,nl->nijk", self.delta3, ratios[:, 1])
        return (self.winner[:, :, None, None] * second[..., None] * third).reshape(-1, 120)

    def subset(self, mask):
        return Mix(
            self.race_ids[mask],
            self.winner[mask],
            self.second[mask],
            self.third[mask],
            self.delta2[mask],
            self.delta3[mask],
        )

    def targets(self, validation, penalty):
        if (
            len(validation) != len(self.winner)
            or set(validation["split"]) != {"validation"}
            or {d.year for d in validation["race_date"]} != {2025}
            or not np.isfinite(penalty)
            or penalty <= 0
            or not np.array_equal(validation["race_id"].to_numpy(), self.race_ids)
        ):
            raise ValueError("expected aligned 2025 validation races")
        tickets = {"-".join(map(str, row)): idx for idx, row in enumerate(ORDER + 1)}
        actual = [tickets[t] for t in validation["actual"]]
        rows = np.arange(len(validation))
        i, j, k = np.unravel_index(actual, (6, 5, 4))

        return (
            (self.second[rows, i, j], self.delta2[rows, i, j]),
            (self.third[rows, i, j, k], self.delta3[rows, i, j, k]),
        )

    def fit(self, validation, penalty, center=(0.25, 0.5)):
        targets = self.targets(validation, penalty)

        def solve(base, delta, anchor):
            def objective(r):
                prob = base + delta @ r
                loss = -np.log(prob).sum() + 0.5 * penalty * np.square(r - anchor).sum()
                return loss, -(1 / prob) @ delta + penalty * (r - anchor)

            fit = minimize(
                objective, np.full(6, anchor), bounds=[(0, 1)] * 6, jac=True, method="L-BFGS-B"
            )
            if not fit.success:
                raise ValueError(fit.message)
            return fit.x

        return np.stack(
            [
                solve(*targets[0], center[0]),
                solve(*targets[1], center[1]),
            ]
        )
