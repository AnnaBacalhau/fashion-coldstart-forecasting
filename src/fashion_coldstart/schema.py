"""The three standard ("canonical") tables used by every step of the project.

All modelling code works on these tables only. A single adapter module
(`visuelle.py`) translates the raw Visuelle 2.0 files into them, so if the raw
format changes, only that module changes.

products  - one row per product (what is known BEFORE launch)
    product_id   str        unique product code
    season       str        e.g. "SS18" (spring-summer 2018) or "AW18" (autumn-winter 2018)
    release_date datetime   first day on sale
    category     str        e.g. "long sleeve"
    color        str
    fabric       str
    price        float      max-normalised price (may be NaN)
    image_path   str        path relative to the images folder

sales     - one row per product x store x size x week since launch
    product_id   str
    store_id     int
    size         str        "ALL" when the data is not split by size
    week         int        0 .. 11, weeks since release_date
    units        float      units sold that week
    discount     float      discount rate 0..1 (NaN if unknown)

gtrends   - one row per Google Trends keyword x date
    date         datetime   start of the week
    keyword      str        a category, color or fabric value
    value        float      search interest
"""

PRODUCT_COLUMNS = [
    "product_id",
    "season",
    "release_date",
    "category",
    "color",
    "fabric",
    "price",
    "image_path",
]
SALES_COLUMNS = ["product_id", "store_id", "size", "week", "units", "discount"]
GTRENDS_COLUMNS = ["date", "keyword", "value"]

ATTRIBUTE_COLUMNS = ["category", "color", "fabric"]


def season_key(season: str) -> int:
    """Chronological sort key for a season label: SS18 < AW18 < SS19.

    Spring-summer comes before autumn-winter within the same year.
    """
    kind, year = season[:2].upper(), int(season[2:])
    if kind not in ("SS", "AW"):
        raise ValueError(f"Unknown season label: {season!r}")
    return year * 2 + (0 if kind == "SS" else 1)


def check_columns(df, expected: list[str], name: str) -> None:
    """Fail early, with a clear message, if a table misses a column."""
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Table {name!r} is missing columns: {missing}")
