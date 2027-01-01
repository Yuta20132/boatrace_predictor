import numpy as np
import pytest

from boatrace_predictor.models.tamagawa_confidence import Decision, confidence


def test_ticket_confidence_conditions_on_chosen_prefix():
    p = np.zeros((1, 6, 5, 4))
    p[0, 0] = 0.55 / 20
    p[0, 2, 3] = [0.2, 0.1, 0.05, 0.1]
    f = confidence(p.reshape(1, 120))
    np.testing.assert_allclose(f["first"], 0.45)
    np.testing.assert_allclose(f["first_gap"], -0.1)
    np.testing.assert_allclose(f["second"], 1.0)
    np.testing.assert_allclose(f["third"], 0.2 / 0.45)
    np.testing.assert_allclose(f["joint"], 0.2)
    with pytest.raises(ValueError):
        confidence(np.ones((1, 120)))


def test_gate_scores_are_independent_of_other_queries_and_losing_payouts():
    rng = np.random.default_rng(31)
    p = rng.dirichlet(np.ones(120), size=80)
    y = np.arange(len(p)) % 5 == 0
    model = Decision.fit(p, y, np.where(y, 600, 0))
    other = Decision.fit(p, y, np.where(y, 600, 999))
    model.method = "balanced"
    model.threshold = 0.45
    np.testing.assert_allclose(model.scores(p)["joint"], p.max(1))
    np.testing.assert_allclose(model.scores(p)["balanced"], other.scores(p)["balanced"])
    np.testing.assert_array_equal(model.predict(p)[:5], model.predict(p[:5]))
