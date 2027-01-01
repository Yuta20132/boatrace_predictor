"""Conditional 2nd and 3rd place models for each Tamagawa winning technique."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from boatrace_predictor.models.tamagawa import ORDER, matrix
from boatrace_predictor.models.tamagawa_tactics import LABELS, distribution, inputs

# For each winner, the 5 remaining boats and each subsequent set of 4 boats.
SECOND = ORDER[::4, 1].reshape(6, 5)
THIRD = ORDER[:, 2].reshape(6, 5, 4)


def technique_given_winner(tactics, frame):
    """Bayes weights P(method | candidate winner, pre-race data)."""
    x = inputs(frame)
    method = distribution(tactics.method, x, 6)
    joint = []
    for k in range(6):
        features = np.column_stack([x, np.broadcast_to(10 * np.eye(6)[k], (len(x), 6))])
        joint.append(method[:, k, None] * distribution(tactics.winner, features, 6))
    p = np.stack(joint, axis=2)
    return p / p.sum(2, keepdims=True)


def _fit(x, order, place, penalty, center):
    # Lane-pair offsets account for the boats already occupying earlier positions.
    if not len(x):
        return center.copy()
    prefix = order[:, :place]
    rows = np.arange(len(x))
    mask = np.zeros((len(x), 6))
    mask[rows[:, None], prefix] = -np.inf
    dim = x.shape[-1]
    context = np.eye(6)[prefix].reshape(len(x), -1)
    target = order[:, place]

    def objective(flat):
        logits = x @ flat[:dim] + context @ flat[dim:].reshape(-1, 6) + mask
        lp = log_softmax(logits, axis=1)
        error = np.exp(lp)
        error[rows, target] -= 1
        delta = flat - center
        grad = np.r_[np.einsum("nb,nbd->d", error, x), (context.T @ error).ravel()]
        return -lp[rows, target].sum() + penalty * 0.5 * (delta @ delta), grad + penalty * delta

    result = minimize(objective, center, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def _conditional(x, w, place):
    width = x.shape[-1]
    boat = x @ w[:width]
    offset = w[width:].reshape(place, 6, 6)
    if place == 1:
        return softmax(boat[:, SECOND] + offset[0, np.arange(6)[:, None], SECOND], axis=-1)
    pair = offset[0, np.arange(6)[:, None, None], THIRD] + offset[1, SECOND[:, :, None], THIRD]
    return softmax(boat[:, THIRD] + pair, axis=-1)


@dataclass
class Places:
    second: np.ndarray
    third: np.ndarray

    @classmethod
    def fit(cls, frame, finish, methods, penalty=80.0):
        x = matrix(frame, original=True)
        y = np.asarray(finish)
        if (
            y.shape != (len(x), 3)
            or not np.issubdtype(y.dtype, np.integer)
            or not np.isin(y, range(1, 7)).all()
            or (np.diff(np.sort(y), axis=1) == 0).any()
            or len(methods) != len(x)
            or penalty <= 0
        ):
            raise ValueError("invalid training races")
        labels = np.array([LABELS.index(m) for m in methods])
        fitted = []
        for place in [1, 2]:
            base = _fit(x, y - 1, place, 15.0, np.zeros(x.shape[-1] + 36 * place))
            variants = [
                _fit(x[labels == k], y[labels == k] - 1, place, penalty, base) for k in range(6)
            ]
            fitted.append(np.stack([base, *variants]))
        return cls(*fitted)

    def predict(self, frame, weights):
        """Return P(second,third | winner) averaged over the same latent method."""
        x = matrix(frame, original=True)
        if weights is None:
            return _conditional(x, self.second[0], 1)[..., None] * _conditional(x, self.third[0], 2)
        if (
            weights.shape != (len(x), 6, 6)
            or (weights < 0).any()
            or not np.allclose(weights.sum(2), 1)
        ):
            raise ValueError("invalid technique weights")
        result = np.zeros((len(x), 6, 5, 4))
        for k in range(6):
            second = _conditional(x, self.second[k + 1], 1)
            third = _conditional(x, self.third[k + 1], 2)
            result += weights[:, :, k, None, None] * second[..., None] * third
        return result


def blend(prior, conditional, second_weight, third_weight):
    """Blend only the requested stages, preserving the previous winner marginal."""
    if not (0 <= second_weight <= 1 and 0 <= third_weight <= 1):
        raise ValueError("invalid weights")
    if (
        prior.ndim != 2
        or prior.shape[1] != 120
        or conditional.shape != (len(prior), 6, 5, 4)
        or (prior <= 0).any()
        or (conditional <= 0).any()
        or not np.allclose(prior.sum(1), 1)
        or not np.allclose(conditional.sum((2, 3)), 1)
    ):
        raise ValueError("invalid distribution")
    p = prior.reshape(-1, 6, 5, 4)
    win = p.sum((2, 3), keepdims=True)
    pair = p.sum(3, keepdims=True)
    second = conditional.sum(3, keepdims=True)
    a = (1 - second_weight) * pair / win + second_weight * second
    b = (1 - third_weight) * p / pair + third_weight * conditional / second
    return (win * a * b).reshape(-1, 120)
