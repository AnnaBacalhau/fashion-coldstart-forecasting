"""Adapter: raw Visuelle 2.0 files -> the canonical tables (see schema.py).

Checked against the real files on 2026-12-21 (`python -m fashion_coldstart.visuelle describe`):

- sales.csv (106,850 rows = item x shop): external_code (product), retail (shop), season,
  category, color, fabric, image_path, release_date (per shop!), restock, and weekly
  units "0".."11" since the shop's release date. RAW units (the stfore_*.csv files are the
  same rows divided by 53 = stfore_sales_norm_scalar.npy, and split by the authors).
- price_discount_series.csv: same item x shop rows; weekly discount "0".."11" (0..0.88)
  and a max-normalised price.
- vis2_gtrends_data.csv: weekly (Mondays) Google Trends, one column per category / color /
  fabric value, 2015-10-05 .. 2019-12-16. Every attribute value has a column.
- images/<AI|PE><yy>/<code>.png: one photo per product (AI = autumn-winter, PE = spring-summer).
- NO size information in any file (customer_data.csv has no size either): size-level
  evaluation is impossible on this dataset.

Choices made here (and why):
- product release_date = FIRST launch over all shops (the same product launches on
  different dates in different shops, 4 weeks apart on median).
- product weekly sales = sum over shops of "week w since the shop's own launch".
- negative weekly units (returns, 3,386 of 1.28 M values) are clipped at 0: we forecast demand.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fashion_coldstart.config import RAW_DIR
from fashion_coldstart.schema import PRODUCT_COLUMNS, SALES_COLUMNS

ROOT = RAW_DIR / "visuelle2"  # folder created by unzipping visuelle2.zip
IMAGES_DIR = ROOT / "images"
WEEKS = [str(i) for i in range(12)]


def describe(root: Path = ROOT, max_cols: int = 40) -> None:
    """Step 2, part 1: print every file of the dataset with its shape and columns."""
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and "images" not in p.parts and not p.name.startswith(".")
    )
    n_images = sum(1 for _ in (root / "images").rglob("*.png")) if (root / "images").exists() else 0
    print(f"{root}: {len(files)} data files, {n_images} images\n")
    for f in files:
        size_mb = f.stat().st_size / 1e6
        if f.suffix == ".csv":
            head = pd.read_csv(f, nrows=5)
            n_rows = sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1
            cols = list(head.columns)
            more = f" ... (+{len(cols) - max_cols})" if len(cols) > max_cols else ""
            print(f"- {f.relative_to(root)}  [{size_mb:.1f} MB, {n_rows} rows, {len(cols)} cols]")
            print(f"    columns: {cols[:max_cols]}{more}")
            print("    first row:", head.iloc[0].to_dict() if len(head) else "{}")
        elif f.suffix == ".npy":
            print(f"- {f.relative_to(root)}  [{size_mb:.3f} MB] value: {np.load(f).ravel()[:5]}")
        else:
            print(f"- {f.relative_to(root)}  [{size_mb:.3f} MB]")


def load_canonical(root: Path = ROOT, with_embeddings: bool = False, verbose: bool = True):
    """Return (products, sales, gtrends, embeddings) in the canonical format."""
    raw = pd.read_csv(root / "sales.csv", parse_dates=["release_date"]).drop(
        columns=["Unnamed: 0"], errors="ignore"
    )
    disc = pd.read_csv(root / "price_discount_series.csv")
    disc[["external_code", "retail"]] = disc[["external_code", "retail"]].astype(int)
    raw["product_id"] = raw["external_code"].astype(int).astype(str)

    n_neg = int((raw[WEEKS] < 0).to_numpy().sum())
    raw[WEEKS] = raw[WEEKS].clip(lower=0)

    price = disc.groupby("external_code")["price"].median()
    first = raw.sort_values("release_date").drop_duplicates("product_id")
    products = pd.DataFrame(
        {
            "product_id": first["product_id"],
            "season": first["season"],
            "release_date": first["release_date"],  # first launch over all shops
            "category": first["category"].astype(str),
            "color": first["color"].astype(str),
            "fabric": first["fabric"].astype(str),
            "price": first["external_code"].map(price).to_numpy(float),
            "image_path": first["image_path"].astype(str),
        }
    )[PRODUCT_COLUMNS].reset_index(drop=True)

    units = raw.melt(
        id_vars=["product_id", "external_code", "retail"],
        value_vars=WEEKS,
        var_name="week",
        value_name="units",
    )
    discount = disc.melt(
        id_vars=["external_code", "retail"],
        value_vars=WEEKS,
        var_name="week",
        value_name="discount",
    )
    long = units.merge(discount, on=["external_code", "retail", "week"], how="left")
    sales = pd.DataFrame(
        {
            "product_id": long["product_id"],
            "store_id": long["retail"].astype(int),
            "size": "ALL",  # Visuelle 2.0 has no size information
            "week": long["week"].astype(int),
            "units": long["units"].astype(float),
            "discount": long["discount"].astype(float),
        }
    )[SALES_COLUMNS]

    gt = pd.read_csv(root / "vis2_gtrends_data.csv", parse_dates=["date"])
    gtrends = gt.melt(id_vars="date", var_name="keyword", value_name="value")

    if verbose:
        print(
            f"Visuelle 2.0: {len(products)} products, {sales['store_id'].nunique()} shops, "
            f"{len(raw)} item-shop rows; {n_neg} negative weekly values (returns) clipped at 0"
        )
    emb = None
    if with_embeddings:
        from fashion_coldstart.embeddings import load_or_compute

        emb = load_or_compute(products, IMAGES_DIR)
    return products, sales, gtrends, emb


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "describe":
        describe()
    else:
        print("usage: python -m fashion_coldstart.visuelle describe")
