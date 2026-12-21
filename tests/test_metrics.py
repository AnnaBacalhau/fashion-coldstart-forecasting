"""Step 8 - metrics checked on hand-computed examples."""

import numpy as np
import pytest

from fashion_coldstart import metrics as M


def test_wape_matches_hand_computation():
    # |10-8| + |0-1| + |5-5| = 3 ; total actual = 15 -> 20 %
    assert M.wape([10, 0, 5], [8, 1, 5]) == pytest.approx(20.0)


def test_mae_and_bias_signs():
    assert M.mae([1, 3], [2, 1]) == pytest.approx(1.5)
    assert M.bias([10, 10], [12, 12]) == pytest.approx(20.0)  # over-forecast -> positive
    assert M.bias([10, 10], [5, 5]) == pytest.approx(-50.0)


def test_coverage_counts_bounds_as_inside():
    assert M.coverage([1, 2, 3, 4], [1, 0, 4, 0], [1, 5, 5, 3]) == pytest.approx(0.5)


def test_business_cost_weights_over_and_under_stock():
    c = M.business_cost(y=[10, 10], order=[12, 7], cost_overstock=1, cost_stockout=3)
    assert c["overstock_units"] == 2 and c["stockout_units"] == 3
    assert c["cost"] == pytest.approx(2 * 1 + 3 * 3)


def test_newsvendor_orders_above_median_when_stockouts_cost_more():
    assert M.newsvendor_quantile(1, 1) == pytest.approx(0.5)
    assert M.newsvendor_quantile(1, 4) == pytest.approx(0.8)


def test_wape_is_zero_for_perfect_forecast():
    y = np.array([3.0, 0.0, 7.0])
    assert M.wape(y, y) == 0.0
