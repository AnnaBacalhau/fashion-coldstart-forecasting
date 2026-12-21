"""A small FAKE dataset with the same tables as Visuelle 2.0.

Used ONLY by the tests and to try the app without the real data.
Its numbers mean nothing and must never be reported as results.
"""

import numpy as np
import pandas as pd

from fashion_coldstart.config import HORIZON_WEEKS, SEED

SEASONS = ["SS17", "AW17", "SS18", "AW18", "SS19", "AW19"]
CATEGORIES = ["shirt", "dress", "trousers", "jacket"]
COLORS = ["black", "white", "red"]
FABRICS = ["cotton", "linen", "wool"]
SIZES = ["S", "M", "L", "XL"]
SIZE_SHARES = {  # each category has its own size curve
    "shirt": [0.2, 0.35, 0.3, 0.15],
    "dress": [0.3, 0.4, 0.2, 0.1],
    "trousers": [0.15, 0.35, 0.35, 0.15],
    "jacket": [0.1, 0.3, 0.35, 0.25],
}


def _season_start(season: str) -> pd.Timestamp:
    year = 2000 + int(season[2:])
    return pd.Timestamp(year=year, month=2 if season.startswith("SS") else 8, day=1)


def make_synthetic(
    n_products: int = 120, n_stores: int = 5, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (products, sales, gtrends, embeddings).

    `embeddings` imitates image embeddings: one row per product, correlated
    with the product's attributes so that "similar" products sell similarly.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_products):
        season = SEASONS[i % len(SEASONS)]
        start = _season_start(season)
        rows.append(
            {
                "product_id": f"P{i:04d}",
                "season": season,
                "release_date": start + pd.Timedelta(weeks=int(rng.integers(0, 8))),
                "category": CATEGORIES[rng.integers(len(CATEGORIES))],
                "color": COLORS[rng.integers(len(COLORS))],
                "fabric": FABRICS[rng.integers(len(FABRICS))],
                "price": float(rng.uniform(0.2, 1.0)),
                "image_path": f"{season}/P{i:04d}.png",
            }
        )
    products = pd.DataFrame(rows)

    # Product "appeal" depends on attributes, so attributes carry signal.
    cat_effect = dict(zip(CATEGORIES, [1.0, 1.5, 0.8, 0.6], strict=True))
    col_effect = dict(zip(COLORS, [1.3, 1.0, 0.7], strict=True))
    weeks = np.arange(HORIZON_WEEKS)
    sales_rows = []
    for p in products.itertuples():
        level = 4 * cat_effect[p.category] * col_effect[p.color] * (1.2 - p.price / 2)
        decay = np.exp(-weeks / rng.uniform(4, 9))  # sales fade after launch
        for store in range(n_stores):
            store_level = level * rng.uniform(0.6, 1.4)
            for size, share in zip(SIZES, SIZE_SHARES[p.category], strict=True):
                mean = store_level * share * decay
                units = rng.poisson(mean)  # counts: often 0 per size (intermittent)
                discount = np.where(weeks >= 8, rng.uniform(0, 0.4), 0.0)
                for w in weeks:
                    sales_rows.append(
                        (p.product_id, store, size, int(w), float(units[w]), float(discount[w]))
                    )
    sales = pd.DataFrame(
        sales_rows, columns=["product_id", "store_id", "size", "week", "units", "discount"]
    )

    dates = pd.date_range("2016-01-04", "2020-06-29", freq="W-MON")
    keywords = CATEGORIES + COLORS + FABRICS
    gtrends = pd.DataFrame(
        [
            (d, k, 50 + 30 * np.sin(2 * np.pi * d.day_of_year / 365 + j) + rng.normal(0, 5))
            for j, k in enumerate(keywords)
            for d in dates
        ],
        columns=["date", "keyword", "value"],
    )

    attr_codes = pd.get_dummies(products[["category", "color", "fabric"]]).to_numpy(float)
    projection = rng.normal(size=(attr_codes.shape[1], 16))
    embeddings = attr_codes @ projection + rng.normal(0, 0.3, size=(n_products, 16))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return products, sales, gtrends, embeddings.astype(np.float32)
