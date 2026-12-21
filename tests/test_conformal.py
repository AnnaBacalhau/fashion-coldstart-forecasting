"""Step 7 - conformal intervals reach their nominal coverage on exchangeable data."""

import numpy as np
import pytest

from fashion_coldstart.conformal import SplitConformal


@pytest.mark.parametrize("level", [0.5, 0.8])
def test_coverage_close_to_nominal(level):
    rng = np.random.default_rng(0)
    yhat = rng.uniform(1, 20, size=(4000, 12))
    y = rng.poisson(yhat).astype(float)  # same process for calibration and test
    cp = SplitConformal((0.5, 0.8)).fit(y[:2000], yhat[:2000])
    lo, hi = cp.interval(yhat[2000:], level)
    cov = np.mean((y[2000:] >= lo) & (y[2000:] <= hi))
    assert cov == pytest.approx(level, abs=0.04)


def test_lower_bound_never_negative():
    cp = SplitConformal().fit(
        np.array([[0.0, 5.0]]).repeat(10, 0), np.array([[3.0, 1.0]]).repeat(10, 0)
    )
    lo, _ = cp.interval(np.array([[0.5, 0.5]]), 0.8)
    assert (lo >= 0).all()


def test_wider_interval_for_higher_level():
    rng = np.random.default_rng(1)
    yhat = rng.uniform(1, 10, size=(500, 3))
    y = rng.poisson(yhat).astype(float)
    cp = SplitConformal().fit(y, yhat)
    lo50, hi50 = cp.interval(yhat, 0.5)
    lo80, hi80 = cp.interval(yhat, 0.8)
    assert ((hi80 - lo80) >= (hi50 - lo50) - 1e-12).all()
