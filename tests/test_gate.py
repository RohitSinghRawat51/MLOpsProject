import numpy as np

from gate import diebold_mariano, should_promote


def test_identical_models_are_not_promoted():
    e = np.abs(np.random.default_rng(0).normal(size=500))
    assert diebold_mariano(e, e) == (0.0, 1.0)
    assert not should_promote(e, e)["promote"]


def test_clearly_better_challenger_is_promoted():
    rng = np.random.default_rng(1)
    champion = np.abs(rng.normal(1.0, 0.3, 700))
    result = should_promote(champion, champion * 0.8)
    assert result["promote"] and result["gain"] > 0.15


def test_significant_but_tiny_gain_is_rejected():
    rng = np.random.default_rng(2)
    champion = np.abs(rng.normal(1.0, 0.3, 5000))
    result = should_promote(champion, champion * 0.97)    # 3% better: significant, below the 5% margin
    assert result["p_value"] < 0.05 and not result["promote"]


def test_worse_challenger_is_never_promoted():
    rng = np.random.default_rng(3)
    champion = np.abs(rng.normal(1.0, 0.3, 700))
    assert not should_promote(champion, champion * 1.3)["promote"]