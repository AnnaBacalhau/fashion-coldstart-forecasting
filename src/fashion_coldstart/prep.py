"""Turn the long sales table into model-ready matrices."""

import numpy as np
import pandas as pd

from fashion_coldstart.config import HORIZON_WEEKS


def product_curves(sales: pd.DataFrame, product_ids=None) -> pd.DataFrame:
    """12-week sales curve per product (all stores and sizes added up).

    Returns a DataFrame: index = product_id, columns = weeks 0..11.
    """
    curves = sales.pivot_table(
        index="product_id", columns="week", values="units", aggfunc="sum", fill_value=0.0
    ).reindex(columns=range(HORIZON_WEEKS), fill_value=0.0)
    if product_ids is not None:
        curves = curves.reindex(pd.Index(product_ids), fill_value=0.0)
    curves.columns.name = "week"
    return curves.astype(float)


def size_curves(sales: pd.DataFrame, products: pd.DataFrame, product_ids) -> pd.DataFrame:
    """Share of units per size, by category, learned from `product_ids` only (no leakage)."""
    s = sales[sales["product_id"].isin(product_ids)].merge(
        products[["product_id", "category"]], on="product_id"
    )
    by = s.groupby(["category", "size"])["units"].sum()
    return (by / by.groupby(level=0).transform("sum")).unstack(fill_value=0.0)


def size_level_actuals(sales: pd.DataFrame, product_ids) -> pd.DataFrame:
    """Actual units per product x size x week (all stores added up)."""
    s = sales[sales["product_id"].isin(product_ids)]
    return s.groupby(["product_id", "size", "week"], as_index=False)["units"].sum()


def allocate_to_sizes(
    forecast: np.ndarray, product_ids, products: pd.DataFrame, shares: pd.DataFrame
) -> pd.DataFrame:
    """Split a product-level forecast into sizes with the category size curve (top-down).

    Returns a long table: product_id, size, week, forecast.
    """
    cats = products.set_index("product_id").loc[list(product_ids), "category"]
    overall = shares.mean(axis=0)  # fallback for a category never seen in training
    rows = []
    for i, pid in enumerate(product_ids):
        share = shares.loc[cats[pid]] if cats[pid] in shares.index else overall
        for size, sh in share.items():
            for w in range(forecast.shape[1]):
                rows.append((pid, size, w, float(forecast[i, w] * sh)))
    return pd.DataFrame(rows, columns=["product_id", "size", "week", "forecast"])


def item_shop_eval(forecast: np.ndarray, product_ids, sales: pd.DataFrame, train_ids):
    """Split product forecasts across shops, to evaluate at the paper's item x shop level.

    Assumption: the list of shops receiving a product (allocation plan / plan
    d'allocation) is decided before launch, so it is known. Each shop gets a share
    proportional to its past sales (training products only), renormalised over the
    shops of that product.

    Returns (actual, forecast) arrays of shape (n_item_shop_pairs, 12).
    """
    s_train = sales[sales["product_id"].isin(train_ids)]
    shop_weight = s_train.groupby("store_id")["units"].sum()
    shop_weight = shop_weight / shop_weight.sum()
    pos = {pid: i for i, pid in enumerate(product_ids)}
    s = sales[sales["product_id"].isin(pos)]
    actual = s.pivot_table(
        index=["product_id", "store_id"],
        columns="week",
        values="units",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(columns=range(forecast.shape[1]), fill_value=0.0)
    pairs = actual.index.to_frame(index=False)
    w = pairs["store_id"].map(shop_weight).fillna(shop_weight.min()).to_numpy()
    w = w / pd.Series(w).groupby(pairs["product_id"].to_numpy()).transform("sum").to_numpy()
    rows = pairs["product_id"].map(pos).to_numpy()
    return actual.to_numpy(float), forecast[rows] * w[:, None]


def item_shop_split_check(product_ids, sales: pd.DataFrame, train_ids) -> pd.DataFrame:
    """How much item x shop error comes from the shop split alone? (diagnostic)

    Gives the split a PERFECT product forecast (the real weekly sales of each product):
    - "our_shop_split": shares from past shop sales, as in item_shop_eval;
    - "perfect_shop_totals": each shop's real 12-week share of the product. Not
      achievable before launch; it measures the week-to-week noise inside a shop.
    Any WAPE left is due to the split, not to the product forecast.
    """
    from fashion_coldstart.metrics import mae, wape

    product_ids = list(product_ids)
    Y = product_curves(sales, product_ids).to_numpy()
    y_is, f_is = item_shop_eval(Y, product_ids, sales, train_ids)
    s = sales[sales["product_id"].isin(product_ids)]
    act = s.pivot_table(
        index=["product_id", "store_id"],
        columns="week",
        values="units",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(columns=range(Y.shape[1]), fill_value=0.0)
    tot = act.sum(axis=1)
    share = (tot / tot.groupby(level=0).transform("sum")).fillna(0.0).to_numpy()
    pos = {pid: i for i, pid in enumerate(product_ids)}
    rows = [pos[p] for p in act.index.get_level_values(0)]
    f_perfect = Y[rows] * share[:, None]
    a = act.to_numpy(float)
    return pd.DataFrame(
        [
            {
                "product_forecast": "perfect",
                "shop_split": "our_shop_split",
                "WAPE_%": wape(y_is, f_is),
                "MAE": mae(y_is, f_is),
            },
            {
                "product_forecast": "perfect",
                "shop_split": "perfect_shop_totals",
                "WAPE_%": wape(a, f_perfect),
                "MAE": mae(a, f_perfect),
            },
            {
                "product_forecast": "-",
                "shop_split": "share_of_zero_item_shop_weeks_%",
                "WAPE_%": float(100 * (a == 0).mean()),
                "MAE": float(a.mean()),
            },
        ]
    )
