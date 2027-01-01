import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD, Places, blend


def test_weighting_preserves_earlier_places():
    rng = np.random.default_rng(51)
    p = rng.dirichlet(np.ones(120), size=10)
    conditional = rng.dirichlet(np.ones(20), size=(10, 6)).reshape(10, 6, 5, 4)
    np.testing.assert_allclose(blend(p, conditional, 0, 0), p)
    prior = p.reshape(-1, 6, 5, 4)
    second = blend(p, conditional, 0.25, 0).reshape(prior.shape)
    third = blend(p, conditional, 0, 0.5).reshape(prior.shape)
    np.testing.assert_allclose(second.sum((2, 3)), prior.sum((2, 3)))
    np.testing.assert_allclose(third.sum(3), prior.sum(3))
    np.testing.assert_allclose(
        second / second.sum(3, keepdims=True), prior / prior.sum(3, keepdims=True)
    )
    with pytest.raises(ValueError):
        blend(p, conditional * 2, 0.25, 0.5)


def test_method_specific_order_and_unseen_fallback():
    n = 30
    frame = pl.DataFrame(
        dict(
            race_id=np.repeat(np.arange(n), 6),
            entry_number=np.tile(np.arange(1, 7), n),
            **{c: np.ones(n * 6) for c in BASE + TIMES},
        )
    )
    y = np.array([[1, 2, 3], [1, 4, 5]] * (n // 2))
    model = Places.fit(frame, y, ["逃げ", "差し"] * (n // 2), 1)
    row = frame.head(6)

    def one(i):
        return model.predict(row, np.broadcast_to(np.eye(6)[i], (1, 6, 6)))

    for i, (s, t) in enumerate([(2, 3), (4, 5)]):
        prob = one(i)
        np.testing.assert_allclose(prob.sum((2, 3)), 1)
        a, b = np.unravel_index(prob[0, 0].argmax(), (5, 4))
        assert (SECOND[0, a] + 1, THIRD[0, a, b] + 1) == (s, t)
    np.testing.assert_allclose(one(5), model.predict(row, None))
    mixed = model.predict(
        row.with_columns(technique_label=pl.lit("抜き")), np.full((1, 6, 6), 1 / 6)
    )
    np.testing.assert_allclose(mixed, np.mean([one(i) for i in range(6)], axis=0))
    with pytest.raises(ValueError):
        Places.fit(row, [[1, 1, 3]], ["逃げ"])
