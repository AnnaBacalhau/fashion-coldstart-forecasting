"""Step 8 - Evaluation metrics and the simulated business cost.

All functions take arrays of the same shape: y = actual sales, yhat = forecast.
"""

import numpy as np


def wape(y, yhat) -> float:
    """Weighted Absolute Percentage Error, in % (erreur absolue pondérée).

    sum|y - yhat| / sum(y). Same formula as the Visuelle 2.0 authors' code.
    Robust to the many zero weeks, unlike MAPE (which divides by each y).
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100 * np.abs(y - yhat).sum() / y.sum())


def mae(y, yhat) -> float:
    """Mean Absolute Error (erreur absolue moyenne), in units."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def bias(y, yhat) -> float:
    """Bias (biais), in %: > 0 means we forecast too much (over-forecast)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100 * (yhat - y).sum() / y.sum())


def coverage(y, lower, upper) -> float:
    """Share of actual values inside the interval [lower, upper] (taux de couverture)."""
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def business_cost(y, order, cost_overstock: float = 1.0, cost_stockout: float = 1.0) -> dict:
    """Simulated cost of ordering `order` units when `y` units are demanded.

    overstock (surstock)       = units ordered but not sold  -> unsold stock, markdowns, waste
    stock-out (rupture)        = units demanded but missing  -> lost sales
    Costs are per unit, in arbitrary money units; only their RATIO matters.
    """
    y, order = np.asarray(y, float), np.asarray(order, float)
    over = np.clip(order - y, 0, None).sum()
    under = np.clip(y - order, 0, None).sum()
    return {
        "overstock_units": float(over),
        "stockout_units": float(under),
        "cost": float(cost_overstock * over + cost_stockout * under),
    }


def newsvendor_quantile(cost_overstock: float, cost_stockout: float) -> float:
    """Best quantile to order at (critical ratio of the newsvendor problem).

    If a missing unit costs more than an unsold one, order above the median.
    Example: stock-out 2, overstock 1 -> order the 2/3 quantile.
    """
    return cost_stockout / (cost_stockout + cost_overstock)


def compare_by_product(long, methods=None):
    """Product by product, on the 12-week total: who wins, who loses, and on which products.

    `long` has one row per method x product x week (forecast, actual).
    Returns two tables:
    - shares: % of products where each method is the best / the worst of the compared
      methods (smallest / largest absolute error), and where it forecasts too low;
    - by_quarter: total absolute error and mean signed error (forecast - actual) for
      four groups of products cut by their actual 12-week sales (quartiles).
    """
    import pandas as pd

    t = long.groupby(["product_id", "method"])[["forecast", "actual"]].sum().reset_index()
    if methods is not None:
        t = t[t["method"].isin(methods)]
    t["abs_error"] = (t["forecast"] - t["actual"]).abs()
    t["signed_error"] = t["forecast"] - t["actual"]
    err = t.pivot(index="product_id", columns="method", values="abs_error")
    fc = t.pivot(index="product_id", columns="method", values="forecast")
    actual = t.drop_duplicates("product_id").set_index("product_id")["actual"].reindex(err.index)
    shares = (
        pd.DataFrame(
            {
                "best_%": err.idxmin(axis=1).value_counts(normalize=True) * 100,
                "worst_%": err.idxmax(axis=1).value_counts(normalize=True) * 100,
                "too_low_%": fc.lt(actual, axis=0).mean() * 100,
            }
        )
        .fillna(0.0)
        .rename_axis("method")
        .reset_index()
    )
    labels = ["Q1 smallest sellers", "Q2", "Q3", "Q4 best sellers"]
    quarter = pd.qcut(actual, 4, labels=labels)
    t["sales_quarter"] = t["product_id"].map(quarter)
    by_quarter = (
        t.groupby(["sales_quarter", "method"], observed=True)
        .agg(abs_error_total=("abs_error", "sum"), mean_signed_error=("signed_error", "mean"))
        .reset_index()
    )
    med = actual.groupby(quarter, observed=True).median().rename("median_actual_12w")
    by_quarter = by_quarter.merge(med, left_on="sales_quarter", right_index=True)
    return shares, by_quarter
