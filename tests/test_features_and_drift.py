import numpy as np
import pandas as pd

from drift import calculate_psi
from features import build_feature_table
from inject_drift import inject_drift
from serve import FEATURES, features_from_history

TARGET = "Global_active_power"


def hourly_frame(hours=24 * 40):
    idx = pd.date_range("2010-01-01", periods=hours, freq="h")
    values = np.random.default_rng(0).uniform(0.2, 3.0, hours)
    return pd.DataFrame({TARGET: values}, index=idx)


def test_served_features_match_training_features():
    """Train/serve skew check: features built from raw history must equal features.py."""
    hourly = hourly_frame()
    table = build_feature_table(hourly)
    t = table.index[500]
    history = hourly.loc[:t, TARGET].iloc[:-1].values[-168:]
    built = features_from_history(t, history)
    np.testing.assert_allclose(
        built.iloc[0].astype(float).values, table.loc[t, FEATURES].astype(float).values
    )


def test_psi_of_a_sample_with_itself_is_zero():
    x = np.random.default_rng(1).normal(size=2000)
    assert calculate_psi(x, x) < 1e-9


def test_sudden_drift_scales_only_after_start():
    hourly = hourly_frame()
    drifted = inject_drift(hourly, "sudden", "2010-01-20", magnitude=0.5)
    before = hourly.index < "2010-01-20"
    assert np.allclose(drifted.loc[before, TARGET], hourly.loc[before, TARGET])
    assert np.allclose(drifted.loc[~before, TARGET], hourly.loc[~before, TARGET] * 1.5)


def test_shift_drift_moves_the_daily_pattern_later():
    hourly = hourly_frame()
    drifted = inject_drift(hourly, "shift", "2010-01-20", shift_hours=3)
    t = pd.Timestamp("2010-01-25 12:00")
    assert drifted.loc[t, TARGET] == hourly.loc[t - pd.Timedelta(hours=1 * 3), TARGET]