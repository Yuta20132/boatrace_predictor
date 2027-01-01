import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_four import as_prior, design, event_probabilities
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def test_target_boats_and_inside_by_exhibition():
    f = pl.DataFrame(
        dict(
            race_id=np.repeat([10, 20], 6),
            entry_number=np.tile(np.arange(1, 7), 2),
            **{k: np.ones(12) for k in BASE + TIMES},
        )
    ).with_columns(exhibition_course=pl.Series([1, 2, 3, 4, 5, 6, 5, 2, 3, 4, 1, 6]))
    z = np.full((2, 21), 0.12)
    (s, t), (i, j) = design(f, z)
    assert not s[:, [0, 1, 2, 4, 5]].any()
    np.testing.assert_array_equal(s[0, 3, :, 0], SECOND[3] >= 4)
    np.testing.assert_array_equal(t[1, 3, :, :, 0], THIRD[3] >= 4)
    np.testing.assert_array_equal(i[0, 3, :, 0], SECOND[3] == 0)
    assert not i[1, 3].any() and not j[1, 3].any()
    assert i[1, 5].any()
    for orig, changed in zip(
        design(f, z),
        design(f.with_columns(actual_course=pl.lit(4), finish_place=pl.lit(2)), z),
        strict=True,
    ):
        for a, b in zip(orig, changed, strict=True):
            np.testing.assert_array_equal(a, b)


def test_joint_five_six_counts_both_orders_and_preserves_winner():
    s = np.full((2, 6, 5), 0.2)
    t = np.full((2, 6, 5, 4), 0.25)
    events, pair = event_probabilities((s, t))
    np.testing.assert_allclose(pair, 0.1)
    np.testing.assert_allclose(events[1][:, 0], 0)
    np.testing.assert_allclose(events[5][:, 3], 0.2)
    p = np.random.default_rng(24).dirichlet(np.ones(120), size=2)
    adjusted = as_prior(p, (s, t))
    np.testing.assert_allclose(adjusted.reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2))


def test_swap_preserves_unordered_ticket_and_non_targets():
    from boatrace_predictor.models.tamagawa import ORDER
    from boatrace_predictor.models.tamagawa_four import split_order, swap_design

    f = pl.DataFrame(dict(exhibition_course=[1, 2, 3, 4, 5, 6]))
    design = swap_design(f)
    p = np.random.default_rng(21).dirichlet(np.ones(120), size=1)
    q = split_order(p, design, np.array([-0.5, 0.3, 0.1]))
    lookup = {tuple(row): idx for idx, row in enumerate(ORDER)}
    rev = [lookup[i, k, j] for i, j, k in ORDER]
    np.testing.assert_allclose(p + p[:, rev], q + q[:, rev])
    np.testing.assert_allclose(p[:, 0:20], q[:, 0:20])
    assert q[0, lookup[3, 0, 1]] < p[0, lookup[3, 0, 1]]
