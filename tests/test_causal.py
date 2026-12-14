import pytest
import numpy as np
from causallens import (
    CausalGraph,
    CausalDataset,
    StructuralCausalModel,
    PropensityEstimator,
    IPWEstimator,
    MatchingEstimator,
    SLearner,
    TLearner,
    XLearner,
    DoublyRobustEstimator,
    SensitivityAnalyzer,
    balance,
)


def test_paths():
    g = CausalGraph([("X", "T"), ("X", "Y"), ("T", "Y"), ("T", "C"), ("Y", "C")])
    assert list(g.adjustment("T", "Y")) == [("X",)]
    assert "C" in g.roles("T", "Y")["colliders"]
    with pytest.raises(ValueError):
        g.add_edge("Y", "X")
    g = CausalGraph([("A", "C"), ("B", "C")])
    assert g.separated("A", "B") and not g.separated("A", "B", ["C"])


def test_trial():
    s = StructuralCausalModel(2000)
    d = s.sample()
    np.testing.assert_allclose(s.intervene(1) - s.intervene(0), s.effect)
    w = IPWEstimator().weights(d)
    assert balance(d, w)["ess"] < len(w)
    assert PropensityEstimator().fit(d).diagnostics(d)["outside"] < 0.2
    for est in [
        MatchingEstimator(),
        IPWEstimator(),
        SLearner(),
        TLearner(),
        XLearner(),
        DoublyRobustEstimator(),
    ]:
        assert abs(est.estimate(d).ate - 2) < 0.32
        if hasattr(est, "splits"):
            for a, b in est.splits(d):
                assert not set(a) & set(b)
    lo, hi = SensitivityAnalyzer().run(d, repeats=10)["bootstrap"]
    assert lo < hi


def test_invalid():
    with pytest.raises(ValueError):
        CausalDataset([[1], [2]], [0, 2], [1, 1])


def test_feed():
    from causallens.experiment import trial
    import os

    if not os.getenv("RUN_FEED"):
        pytest.skip("Opt in to network dataset")
    d = trial()
    assert len(d.y) == 22 and DoublyRobustEstimator().estimate(d).ate > 0
