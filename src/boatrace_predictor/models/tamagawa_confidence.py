"""Pre-race confidence for the single most likely trifecta, with a skip decision."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boatrace_predictor.models.tamagawa_tactics import classifier


def confidence(p):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 120
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("invalid ticket probabilities")
    n = np.arange(len(p))
    i, j, k = np.unravel_index(p.argmax(1), (6, 5, 4))
    joint = p.reshape(-1, 6, 5, 4)
    win = joint.sum((2, 3))
    second = joint[n, i].sum(-1) / win[n, i, None]
    third = joint[n, i, j] / joint[n, i, j].sum(1, keepdims=True)
    columns = {}
    for name, dist, choice in [("first", win, i), ("second", second, j), ("third", third, k)]:
        chosen = dist[n, choice]
        rivals = dist.copy()
        rivals[n, choice] = 0
        columns[name] = chosen
        columns[name + "_gap"] = chosen - rivals.max(1)
        columns[name + "_entropy"] = -(dist * np.log(dist.clip(1e-15))).sum(1) / np.log(
            dist.shape[1]
        )
    a, b, c = (columns[key] for key in ("first", "second", "third"))
    columns.update(
        joint=a * b * c,
        weakest=np.minimum(np.minimum(a, b), c),
        pair=a * b,
        tail=b * c,
        ticket_gap=p.max(1) - np.partition(p, -2, axis=1)[:, -2],
    )
    return columns


@dataclass
class Decision:
    hit_model: object
    payout_model: object
    method: str
    threshold: float

    @classmethod
    def fit(cls, p, hit, payout):
        x = np.column_stack(list(confidence(p).values()))
        y = np.asarray(hit, dtype=bool)
        amounts = np.asarray(payout, dtype=float)
        if (
            y.shape != (len(x),)
            or amounts.shape != y.shape
            or not 0 < y.sum() < len(y)
            or (amounts[y] <= 0).any()
        ):
            raise ValueError("invalid settlement")
        # Estimate relative payoff on hits. Only training labels contain payouts.
        payoff = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        payoff.fit(x[y], np.log(amounts[y] / 100.0))
        return cls(classifier(0.01).fit(x, y.astype(int)), payoff, "hit_score", 1.0)

    def scores(self, p):
        cols = confidence(p)
        x = np.column_stack(list(cols.values()))
        hit = self.hit_model.predict_proba(x)[:, 1]
        multiplier = np.exp(self.payout_model.predict(x))
        return dict(
            **cols, hit_score=hit, payout_index=multiplier, balanced=hit * np.sqrt(multiplier)
        )

    def predict(self, p):
        scores = self.scores(p)
        return scores[self.method] >= self.threshold
