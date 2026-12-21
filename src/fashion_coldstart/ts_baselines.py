"""Step 4 - Classical time-series baselines (statsforecast): ARIMA, ETS, Croston.

Problem: a new product has no past sales, so ARIMA/ETS cannot be fitted on it.
Solution (top-down / approche descendante), done per category:

1. Build the category's calendar-time series: for each week, units sold by
   all past products of the category divided by the number of those products
   on sale that week ("sales per active product"). It captures seasonality
   and trend of the category's demand.
2. Fit ARIMA / ETS / Croston on that series, using ONLY weeks before the first
   launch of the products being forecast (no leakage).
3. Forecast the series over the new product's 12 calendar weeks, and use its
   ratio to the historical mean to scale the category's average launch curve.

Croston is meant for intermittent demand (demande intermittente: many zero
weeks). It is applied to the category x size series, where zeros are frequent.
"""

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, CrostonClassic

from fashion_coldstart.config import HORIZON_WEEKS

MODEL_NAMES = {
    "AutoARIMA": "arima",
    "AutoETS": "ets",
    "CrostonClassic": "croston",
    "Chronos": "chronos_category",
}


def _week_start(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("W-SUN").dt.start_time  # Monday of the week


def calendar_series(
    sales: pd.DataFrame, products: pd.DataFrame, product_ids, by: list[str], cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Per-active-product weekly series, in statsforecast format (unique_id, ds, y)."""
    p = products[products["product_id"].isin(product_ids)][
        ["product_id", "category", "release_date"]
    ]
    s = sales.merge(p, on="product_id")
    s["ds"] = _week_start(s["release_date"]) + pd.to_timedelta(7 * s["week"], unit="D")
    s = s[s["ds"] < cutoff]  # only weeks already observed when we must forecast
    grp = s.groupby(by + ["ds"])
    units = grp["units"].sum()
    active = grp["product_id"].nunique()
    df = (units / active).rename("y").reset_index()
    df["unique_id"] = df[by].astype(str).agg("|".join, axis=1)
    # Weeks with NO product on sale (gap between collections) are unknown demand,
    # not zero demand: fill them by linear interpolation so every series is regular.
    # (Filling with 0 made ETS forecast ~0 after an off-season gap.)
    full = []
    for uid, g in df.groupby("unique_id"):
        idx = pd.date_range(g["ds"].min(), cutoff - pd.Timedelta(days=1), freq="W-MON")
        g = g.set_index("ds").reindex(idx).rename_axis("ds").reset_index()
        g["unique_id"] = uid
        g["y"] = g["y"].interpolate(limit_direction="both")
        full.append(g[["unique_id", "ds", "y"]])
    return pd.concat(full, ignore_index=True)


def _forecast(series: pd.DataFrame, horizon: int, models) -> pd.DataFrame:
    sf = StatsForecast(models=models, freq="W-MON", n_jobs=1)
    fc = sf.forecast(df=series, h=horizon)
    return fc.reset_index() if "unique_id" not in fc.columns else fc


class TopDownTS:
    """ARIMA / ETS (product level) and Croston (size level) cold-start baselines."""

    def fit(self, products, Y, sales, train_ids, **_):
        self.products_, self.sales_, self.train_ids_ = products, sales, pd.Index(train_ids)
        cats = products.set_index("product_id").loc[train_ids, "category"].to_numpy()
        self.cat_curve_ = pd.DataFrame(np.asarray(Y, float), index=cats).groupby(level=0).mean()
        self.overall_curve_ = np.asarray(Y, float).mean(axis=0)
        return self

    def predict_all(
        self, new_products: pd.DataFrame, history_ids, chronos=None
    ) -> dict[str, np.ndarray]:
        """Forecasts (n_new, 12) for 'arima', 'ets', 'croston' (and 'chronos_category').

        `chronos`: optional ChronosForecaster, run zero-shot on the same category series.

        `history_ids` = products whose sales may be used as context (all launched
        before `new_products`); the context is cut at the first new launch.
        """
        cutoff = _week_start(new_products["release_date"]).min()
        last_needed = _week_start(new_products["release_date"]).max() + pd.Timedelta(
            weeks=HORIZON_WEEKS
        )
        horizon = int((last_needed - cutoff).days // 7) + 1
        allp = pd.concat([self.products_, new_products]).drop_duplicates("product_id")

        cat_series = calendar_series(self.sales_, allp, history_ids, ["category"], cutoff)
        fc = _forecast(cat_series, horizon, [AutoARIMA(), AutoETS()])
        size_series = calendar_series(self.sales_, allp, history_ids, ["category", "size"], cutoff)
        fc_size = _forecast(size_series, horizon, [CrostonClassic()])
        # Croston per size, added up over sizes = category-level Croston forecast.
        fc_size["category"] = fc_size["unique_id"].str.split("|").str[0]
        croston = fc_size.groupby(["category", "ds"], as_index=False)["CrostonClassic"].sum()
        croston["unique_id"] = croston["category"]

        tables = [("AutoARIMA", fc), ("AutoETS", fc), ("CrostonClassic", croston)]
        if chronos is not None:
            groups = list(cat_series.groupby("unique_id"))
            med = chronos.median([g["y"].to_numpy() for _, g in groups], horizon)
            dates = pd.date_range(cutoff, periods=horizon, freq="W-MON")
            chron = pd.DataFrame(
                [
                    (uid, d, med[i, j])
                    for i, (uid, _) in enumerate(groups)
                    for j, d in enumerate(dates)
                ],
                columns=["unique_id", "ds", "Chronos"],
            )
            tables.append(("Chronos", chron))

        hist_mean = cat_series.groupby("unique_id")["y"].mean()
        out = {}
        for col, table in tables:
            lookup = table.set_index(["unique_id", "ds"])[col]
            preds = []
            for p in new_products.itertuples():
                curve = (
                    self.cat_curve_.loc[p.category].to_numpy()
                    if p.category in self.cat_curve_.index
                    else self.overall_curve_
                )
                start = _week_start(pd.Series([p.release_date])).iloc[0]
                weeks = [start + pd.Timedelta(weeks=w) for w in range(HORIZON_WEEKS)]
                if p.category in hist_mean.index and hist_mean[p.category] > 0:
                    level = np.array([lookup.get((p.category, d), np.nan) for d in weeks])
                    ratio = np.nan_to_num(level / hist_mean[p.category], nan=1.0)
                else:
                    ratio = np.ones(HORIZON_WEEKS)  # unseen category: no trend information
                preds.append(np.clip(curve * ratio, 0, None))
            out[MODEL_NAMES[col]] = np.vstack(preds)
        return out
