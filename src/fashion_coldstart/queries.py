"""Step 2 - DuckDB database and the five business SQL queries.

DuckDB is an in-process analytical database (base de données analytique
embarquée): no server, it queries pandas tables or Parquet files directly
with SQL, and is fast on a laptop.
"""

import duckdb
import pandas as pd

from fashion_coldstart.schema import (
    GTRENDS_COLUMNS,
    PRODUCT_COLUMNS,
    SALES_COLUMNS,
    check_columns,
)


def connect(
    products: pd.DataFrame,
    sales: pd.DataFrame,
    gtrends: pd.DataFrame | None = None,
    path: str = ":memory:",
) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB database holding the canonical tables."""
    check_columns(products, PRODUCT_COLUMNS, "products")
    check_columns(sales, SALES_COLUMNS, "sales")
    con = duckdb.connect(path)
    con.register("products_df", products)
    con.register("sales_df", sales)
    con.execute("CREATE OR REPLACE TABLE products AS SELECT * FROM products_df")
    con.execute("CREATE OR REPLACE TABLE sales AS SELECT * FROM sales_df")
    if gtrends is not None:
        check_columns(gtrends, GTRENDS_COLUMNS, "gtrends")
        con.register("gtrends_df", gtrends)
        con.execute("CREATE OR REPLACE TABLE gtrends AS SELECT * FROM gtrends_df")
    return con


# Q1 - Which categories sell most, and in which season?
SALES_BY_CATEGORY_SEASON = """
SELECT p.category, p.season,
       COUNT(DISTINCT p.product_id)                       AS n_products,
       SUM(s.units)                                       AS units,
       SUM(s.units) / COUNT(DISTINCT p.product_id)        AS units_per_product
FROM sales s JOIN products p USING (product_id)
GROUP BY p.category, p.season
ORDER BY p.category, p.season
"""

# Q2 - What share of units is sold at a discount (markdown)?
DISCOUNT_SHARE = """
SELECT p.category,
       SUM(CASE WHEN s.discount > 0 THEN s.units ELSE 0 END) / NULLIF(SUM(s.units), 0)
           AS share_units_discounted,
       AVG(CASE WHEN s.discount > 0 THEN s.discount END)  AS mean_discount_when_discounted
FROM sales s JOIN products p USING (product_id)
WHERE s.discount IS NOT NULL
GROUP BY p.category
ORDER BY share_units_discounted DESC
"""

# Q3 - Size curve: how are units split across sizes in each category?
SIZE_CURVE = """
SELECT p.category, s.size,
       SUM(s.units) / SUM(SUM(s.units)) OVER (PARTITION BY p.category) AS share
FROM sales s JOIN products p USING (product_id)
GROUP BY p.category, s.size
ORDER BY p.category, s.size
"""

# Q4 - Sell-through in weeks 1-2: share of the 12-week sales already sold in the first 2 weeks.
EARLY_SELL_THROUGH = """
WITH per_product AS (
    SELECT product_id,
           SUM(CASE WHEN week < 2 THEN units ELSE 0 END) AS units_w1_2,
           SUM(units)                                    AS units_12w
    FROM sales GROUP BY product_id
)
SELECT p.category,
       AVG(units_w1_2 / NULLIF(units_12w, 0)) AS mean_share_first_2_weeks,
       MEDIAN(units_w1_2 / NULLIF(units_12w, 0)) AS median_share_first_2_weeks
FROM per_product JOIN products p USING (product_id)
GROUP BY p.category
ORDER BY mean_share_first_2_weeks DESC
"""

# Q5 - Store coverage: in how many stores is each product sold?
STORE_COVERAGE = """
WITH per_product AS (
    SELECT product_id, COUNT(DISTINCT store_id) AS n_stores
    FROM sales WHERE units > 0 GROUP BY product_id
)
SELECT p.category,
       AVG(n_stores) AS mean_stores_per_product,
       MIN(n_stores) AS min_stores,
       MAX(n_stores) AS max_stores
FROM per_product JOIN products p USING (product_id)
GROUP BY p.category
ORDER BY mean_stores_per_product DESC
"""

# Q3b - Launch curve: share of the 12-week sales made in each week since launch, by category.
# Replaces the size curve on Visuelle 2.0, which has no size information.
LAUNCH_CURVE = """
SELECT p.category, s.week,
       SUM(s.units) / SUM(SUM(s.units)) OVER (PARTITION BY p.category) AS share
FROM sales s JOIN products p USING (product_id)
GROUP BY p.category, s.week
ORDER BY p.category, s.week
"""

BUSINESS_QUERIES = {
    "sales_by_category_season": SALES_BY_CATEGORY_SEASON,
    "discount_share": DISCOUNT_SHARE,
    "size_curve": SIZE_CURVE,
    "launch_curve": LAUNCH_CURVE,
    "early_sell_through": EARLY_SELL_THROUGH,
    "store_coverage": STORE_COVERAGE,
}


def run_business_queries(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Run the business queries and return one DataFrame per query."""
    return {name: con.execute(sql).df() for name, sql in BUSINESS_QUERIES.items()}


if __name__ == "__main__":
    # uv run python -m fashion_coldstart.queries --data visuelle
    import argparse

    from fashion_coldstart.config import REPORTS_DIR

    ap = argparse.ArgumentParser(description="Run the 5 business queries and save them as CSV.")
    ap.add_argument("--data", choices=["synthetic", "visuelle"], default="synthetic")
    args = ap.parse_args()
    if args.data == "synthetic":
        from fashion_coldstart.synthetic import make_synthetic

        products, sales, gtrends, _ = make_synthetic()
    else:
        from fashion_coldstart.visuelle import load_canonical

        products, sales, gtrends, _ = load_canonical()
    out = REPORTS_DIR / "results" / "queries"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in run_business_queries(connect(products, sales, gtrends)).items():
        df.to_csv(out / f"{name}_{args.data}.csv", index=False)
        print(f"\n== {name} ==\n{df.round(3).head(15).to_string(index=False)}")
