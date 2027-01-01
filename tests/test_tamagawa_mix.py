from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_mix import Mix
from boatrace_predictor.models.tamagawa_places import Places, blend


@pytest.fixture
def data():
    n = 16
    rng = np.random.default_rng(55)
    frame = pl.DataFrame(
        dict(
            race_id=np.repeat(np.arange(n), 6),
            entry_number=np.tile(np.arange(1, 7), n),
            **{c: np.ones(n * 6) for c in BASE + TIMES},
        )
    )
    model = Places.fit(frame, np.array([[1, 2, 3], [1, 4, 5]] * 8), ["逃げ", "差し"] * 8, 1)
    prior = rng.dirichlet(np.ones(120), size=n)
    w = rng.dirichlet(np.ones(6), size=(n, 6))
    return frame, prior, model, w


def test_common_and_one_hot(data):
    f, p, model, w = data
    mix = Mix.prepare(*data)
    for a, b in [(0, 0), (0.25, 0.5), (1, 1)]:
        ratios = np.repeat([[a], [b]], 6, axis=1)
        np.testing.assert_allclose(mix.predict(ratios), blend(p, model.predict(f, w), a, b))
    w[:] = np.eye(6)[1]
    ratios = np.ones((2, 6))
    ratios[:, 1] = 0
    np.testing.assert_allclose(Mix.prepare(*data).predict(ratios), p)
    with pytest.raises(ValueError):
        mix.predict(ratios + 1)


def test_fit_only_aligned_validation(data):
    mix = Mix.prepare(*data)
    rows = pl.DataFrame(
        dict(race_id=mix.race_ids, split="validation", race_date=date(2025, 1, 1), actual="1-2-3")
    )
    start = np.repeat([[0.25], [0.5]], 6, axis=1)
    ratios = mix.fit(rows, 25)
    p = mix.predict(ratios)
    np.testing.assert_allclose(p.reshape(-1, 6, 20).sum(2), mix.winner)
    assert np.log(p[:, 0]).sum() >= np.log(mix.predict(start)[:, 0]).sum()
    for bad in [
        rows.reverse(),
        rows.with_columns(split=pl.lit("test")),
        rows.with_columns(race_date=pl.lit(date(2026, 1, 1))),
    ]:
        with pytest.raises(ValueError, match="validation"):
            mix.fit(bad, 1)


def test_dynamic_weights_and_no_result_inputs(data):
    from boatrace_predictor.models.tamagawa_flow import Flow, scenarios

    f, p, model, w = data
    x = scenarios(f)
    changed = f.with_columns(
        exhibition_course=pl.col("entry_number"),
        national_win_rate=pl.when(pl.col("race_id") % 2 == 0)
        .then(pl.col("entry_number"))
        .otherwise(1),
    )
    x = scenarios(changed)
    assert not np.array_equal(x[0], x[1])
    np.testing.assert_array_equal(
        x, scenarios(changed.with_columns(technique_label=pl.lit("逃げ"), actual=pl.lit("1-2-3")))
    )
    mix = Mix.prepare(*data)
    rows = pl.DataFrame(
        dict(race_id=mix.race_ids, split="validation", race_date=date(2025, 1, 1), actual="1-2-3")
    )
    anchor = np.repeat([[0.25], [0.5]], 6, axis=1)
    flow = Flow.fit(mix, rows, x, 4, anchor)
    r = flow.ratios(x)
    assert np.all((r > 0) & (r < 1)) and not np.allclose(r[0], r[1])
    np.testing.assert_allclose(r[1], anchor)
    pred = mix.predict(r)
    for i in range(len(rows)):
        np.testing.assert_allclose(pred[i], mix.predict(r[i])[i])
    np.testing.assert_allclose(pred.reshape(-1, 6, 20).sum(2), mix.winner)
    with pytest.raises(ValueError):
        Flow.fit(mix, rows.reverse(), x, 4, anchor)
    with pytest.raises(ValueError):
        mix.predict(r[:-1])
