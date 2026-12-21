"""Step 5 - Features known BEFORE launch (pas de fuite: only pre-launch information).

- product attributes (category, color, fabric) as one-hot columns
- price and launch month
- Google Trends: level and recent change of each attribute's searches over
  the 52 weeks BEFORE the release date
- image embeddings (CLIP), passed in as an array aligned with products
"""

import numpy as np
import pandas as pd

from fashion_coldstart.schema import ATTRIBUTE_COLUMNS


def gtrends_features(products: pd.DataFrame, gtrends: pd.DataFrame | None) -> pd.DataFrame:
    """For each attribute: mean interest over 52 weeks before launch and its last-12-week change."""
    out = pd.DataFrame(index=products["product_id"])
    if gtrends is None or gtrends.empty:
        return out
    series = {k: g.set_index("date")["value"].sort_index() for k, g in gtrends.groupby("keyword")}
    for attr in ATTRIBUTE_COLUMNS:
        level, change = [], []
        for p in products.itertuples():
            s = series.get(getattr(p, attr))
            if s is None:
                level.append(np.nan)
                change.append(np.nan)
                continue
            # Strictly before the release date: the future is not known at order time.
            window = s[
                (s.index < p.release_date) & (s.index >= p.release_date - pd.Timedelta(weeks=52))
            ]
            level.append(window.mean() if len(window) else np.nan)
            change.append(window.iloc[-12:].mean() - window.mean() if len(window) else np.nan)
        out[f"gt_{attr}_level"] = level
        out[f"gt_{attr}_change"] = change
    return out


class FeatureBuilder:
    """Fitted on training products, then applied to any product (same columns)."""

    def fit(self, products: pd.DataFrame) -> "FeatureBuilder":
        self.levels_ = {c: sorted(products[c].astype(str).unique()) for c in ATTRIBUTE_COLUMNS}
        return self

    def tabular(self, products: pd.DataFrame, gtrends: pd.DataFrame | None = None) -> pd.DataFrame:
        X = pd.DataFrame(index=products["product_id"])
        for c, levels in self.levels_.items():
            values = products[c].astype(str).to_numpy()
            for lv in levels:  # unseen values -> all zeros (honest cold start)
                X[f"{c}={lv}"] = (values == lv).astype(float)
        X["price"] = products["price"].to_numpy(float)
        X["launch_month"] = products["release_date"].dt.month.to_numpy(float)
        gt = gtrends_features(products, gtrends)
        return X.join(gt) if not gt.empty else X
