import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_tactics import LABELS, WEATHER, Tactics, update


def test_pre_race_model_ignores_race_results():
    rng = np.random.default_rng(5)
    n = 36
    f = pl.DataFrame(
        dict(
            race_id=np.repeat(np.arange(n), 6),
            entry_number=np.tile(np.arange(1, 7), n),
            **{col: rng.uniform(1, 5, n * 6) for col in BASE + TIMES + WEATHER},
        )
    )
    model = Tactics.fit(f, np.tile(np.arange(1, 7), 6), list(LABELS) * 6, 0.002)
    a = model.predict(f)
    b = model.predict(
        f.with_columns(
            technique_label=pl.lit("逃げ"),
            winner=pl.lit(1),
            actual_st=pl.lit(0.01),
            actual_course=pl.lit(1),
        )
    )
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y)
    assert np.all((a[0] >= 0) & (a[0] <= 1))
    for probabilities in a[1:]:
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    with pytest.raises(ValueError):
        model.predict(f.reverse())


def test_reweight_only_first_place_and_conserve_probability():
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.ones(120), size=5)
    w = rng.dirichlet(np.ones(6), size=5)
    d = np.linspace(0.1, 0.9, 5)
    np.testing.assert_allclose(update(p, d, w, 0, 0), p)
    after = update(p, d, w, 1, 0.2).reshape(-1, 6, 20)
    np.testing.assert_allclose(after[:, 0].sum(1), 1 - d)
    np.testing.assert_allclose(after.sum((1, 2)), 1)
    before = p.reshape(-1, 6, 20)
    np.testing.assert_allclose(
        after / after.sum(2, keepdims=True), before / before.sum(2, keepdims=True)
    )
    with pytest.raises(ValueError):
        update(p, d, w, 1.1, 0)
