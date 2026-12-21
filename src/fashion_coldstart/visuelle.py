"""Adapter: raw Visuelle 2.0 files -> the canonical tables (see schema.py).

STATUS: written BEFORE the data was available, from the authors' public code
(github.com/HumaticsLAB/visuelle2.0-code). The file and column names below are
what that code uses; they MUST be checked against the real files with:

    uv run python -m fashion_coldstart.visuelle describe

What the authors' code tells us (dataset.py):
- stfore_train.csv / stfore_test.csv: one row per item x shop ("retail" = shop id),
  with columns image_path, release_date, category, color, fabric, and as LAST 13
  columns: one restock/stock column followed by the 12 weekly sales.
- vis2_gtrends_data.csv: Google Trends, dates as index, one column per keyword.
- sales are divided by a scalar stored in stfore_sales_norm_scalar.npy.
- images/ + image_path: the product photos.
Sizes are aggregated in these files (the paper: sale = sum over sizes), so the
size-level part of the project needs another file - to be found in the download.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fashion_coldstart.config import RAW_DIR
from fashion_coldstart.schema import PRODUCT_COLUMNS, SALES_COLUMNS

ROOT = RAW_DIR / "visuelle2"  # folder created by unzipping visuelle2.zip
IMAGES_DIR = ROOT / "images"


def describe(root: Path = ROOT, max_cols: int = 40) -> None:
    """Step 2, part 1: print every file of the dataset with its shape and columns."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and "images" not in p.parts)
    n_images = sum(1 for _ in (root / "images").rglob("*")) if (root / "images").exists() else 0
    print(f"{root}: {len(files)} data files, {n_images} entries under images/\n")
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
            print(
                f"- {f.relative_to(root)}  [{size_mb:.3f} MB] value/shape: {np.load(f).ravel()[:5]}"
            )
        else:
            print(f"- {f.relative_to(root)}  [{size_mb:.1f} MB]")


def _season_from_date(d: pd.Timestamp) -> str:
    """Assumption to verify: SS collections launch Jan-Jun, AW collections Jul-Dec."""
    return ("SS" if d.month <= 6 else "AW") + f"{d.year % 100:02d}"


def load_canonical(root: Path = ROOT, with_embeddings: bool = False):
    """Return (products, sales, gtrends, embeddings) in the canonical format.

    The authors' own train/test files are re-joined: we make our own season split.
    """
    parts = [
        pd.read_csv(root / f, parse_dates=["release_date"])
        for f in ("stfore_train.csv", "stfore_test.csv")
    ]
    raw = pd.concat(parts, ignore_index=True)
    week_cols = list(raw.columns[-12:])
    norm = root / "stfore_sales_norm_scalar.npy"
    scale = float(np.load(norm)) if norm.exists() else 1.0  # back to units

    # Product id: the image path identifies a product (one photo per product).
    raw["product_id"] = raw.get("external_code", raw["image_path"]).astype(str)
    first = raw.sort_values("release_date").drop_duplicates("product_id")
    products = pd.DataFrame(
        {
            "product_id": first["product_id"],
            "season": first.get("season", first["release_date"].map(_season_from_date)),
            "release_date": first["release_date"],
            "category": first["category"].astype(str),
            "color": first["color"].astype(str),
            "fabric": first["fabric"].astype(str),
            "price": first["price"] if "price" in first else np.nan,
            "image_path": first["image_path"].astype(str),
        }
    )[PRODUCT_COLUMNS].reset_index(drop=True)

    long = raw.melt(
        id_vars=["product_id", "retail"], value_vars=week_cols, var_name="wk", value_name="units"
    )
    long["week"] = long["wk"].map({c: i for i, c in enumerate(week_cols)})
    sales = pd.DataFrame(
        {
            "product_id": long["product_id"],
            "store_id": long["retail"].astype(int),
            "size": "ALL",
            "week": long["week"].astype(int),
            "units": long["units"].astype(float) * scale,
            "discount": np.nan,
        }
    )[SALES_COLUMNS]

    gt_path = root / "vis2_gtrends_data.csv"
    gtrends = None
    if gt_path.exists():
        gt = pd.read_csv(gt_path, index_col=0, parse_dates=True)
        gtrends = (
            gt.rename_axis("date")
            .reset_index()
            .melt(id_vars="date", var_name="keyword", value_name="value")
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
