"""End-to-end experiment: split -> fit every method -> conformal intervals -> evaluation.

Run:
    uv run python -m fashion_coldstart.pipeline --data synthetic   # fake data, quick check
    uv run python -m fashion_coldstart.pipeline --data visuelle    # real data

Outputs:
    reports/results/metrics_<data>.csv   comparison table (one row per method)
    reports/results/*_by_*.csv           coverage by category and by size, cost sensitivity
    data/processed/predictions_<data>.parquet  forecasts + intervals (used by the app)
    MLflow runs in mlflow.db + ./mlartifacts (one run per method)
"""

import argparse
import time

import numpy as np
import pandas as pd

from fashion_coldstart import metrics as M
from fashion_coldstart.config import PROCESSED_DIR, REPORTS_DIR, set_seed
from fashion_coldstart.conformal import SplitConformal
from fashion_coldstart.models import CategoryAverage, GradientBoosting, KNNAnalogues
from fashion_coldstart.prep import (
    allocate_to_sizes,
    item_shop_eval,
    item_shop_split_check,
    product_curves,
    size_curves,
    size_level_actuals,
)
from fashion_coldstart.split import leakage_report, make_season_split
from fashion_coldstart.ts_baselines import TopDownTS

LEVELS = (0.5, 0.8)
COST_RATIOS = [(1, 1), (1, 2), (1, 4), (2, 1)]  # (overstock, stock-out) cost per unit


def _sub(products, ids):
    return products.set_index("product_id").loc[ids].reset_index()


def fit_predict_all(products, sales, gtrends, emb, split, use_chronos=True, log=print):
    """Return {method: {"calib": (n_calib,12), "test": (n_test,12)}} and the ids."""
    ids = split.ids(products)
    P = {k: _sub(products, v) for k, v in ids.items()}
    # Embedding rows aligned with the product order of each part (None if no images).
    E = dict.fromkeys(P)
    if emb is not None:
        pos = pd.Series(np.arange(len(products)), index=products["product_id"])
        E = {k: emb[pos[P[k]["product_id"]].to_numpy()] for k in P}
    Y = {k: product_curves(sales, P[k]["product_id"]).to_numpy() for k in P}

    preds, timings = {}, {}
    for model in (
        CategoryAverage(),
        KNNAnalogues(),
        GradientBoosting(loss="log"),
        GradientBoosting(loss="poisson"),
    ):
        t = time.time()
        model.fit(P["train"], Y["train"], emb=E["train"], gtrends=gtrends)
        preds[model.name] = {
            part: model.predict(P[part], emb=E[part], gtrends=gtrends) for part in ("calib", "test")
        }
        timings[model.name] = time.time() - t
        log(f"  {model.name}: {timings[model.name]:.1f}s")
        if model.name == "knn_analogues":
            knn = model

    chronos = None
    if use_chronos:
        from fashion_coldstart.chronos_model import ChronosForecaster, chronos_trends_forecast

        chronos = ChronosForecaster()

    t = time.time()
    ts = TopDownTS().fit(products, Y["train"], sales=sales, train_ids=ids["train"])
    ts_calib = ts.predict_all(P["calib"], history_ids=ids["train"], chronos=chronos)
    ts_test = ts.predict_all(
        P["test"], history_ids=ids["train"].append(ids["calib"]), chronos=chronos
    )
    for name in ts_calib:
        preds[name] = {"calib": ts_calib[name], "test": ts_test[name]}
    timings["top_down_ts"] = time.time() - t
    log(f"  statsforecast{' + chronos' if chronos else ''}: {timings['top_down_ts']:.1f}s")

    if chronos is not None and gtrends is not None:
        t = time.time()
        preds["chronos_trends"] = {
            part: chronos_trends_forecast(
                chronos, P[part], gtrends, knn.predict(P[part], emb=E[part])
            )
            for part in ("calib", "test")
        }
        timings["chronos_trends"] = time.time() - t
        log(f"  chronos_trends: {timings['chronos_trends']:.1f}s")
    return preds, P, Y, timings


def evaluate(preds, P, Y, products, sales, split):
    """Metrics table, coverage by category/size, cost sensitivity, long predictions."""
    train_ids = split.ids(products)["train"]
    shares = size_curves(sales, products, train_ids)
    size_true = size_level_actuals(sales, P["test"]["product_id"])
    y_test, y_cal = Y["test"], Y["calib"]
    rows, by_cat, by_size, costs, long = [], [], [], [], []

    for name, p in preds.items():
        cp = SplitConformal(LEVELS).fit(y_cal, p["calib"])  # weekly intervals
        cp_tot = SplitConformal(LEVELS).fit(  # 12-week total, for ordering
            y_cal.sum(1, keepdims=True), p["calib"].sum(1, keepdims=True)
        )
        yhat = p["test"]
        row = {
            "method": name,
            "WAPE_%": M.wape(y_test, yhat),
            "MAE": M.mae(y_test, yhat),
            "bias_%": M.bias(y_test, yhat),
            "WAPE_total_12w_%": M.wape(y_test.sum(1), yhat.sum(1)),
        }
        for lv in LEVELS:
            lo, hi = cp.interval(yhat, lv)
            row[f"coverage_{int(lv * 100)}"] = M.coverage(y_test, lo, hi)
            lo_t, hi_t = cp_tot.interval(yhat.sum(1, keepdims=True), lv)
            row[f"coverage_total_{int(lv * 100)}"] = M.coverage(
                y_test.sum(1, keepdims=True), lo_t, hi_t
            )
            for cat, mask in P["test"].groupby("category").indices.items():
                by_cat.append(
                    {
                        "method": name,
                        "level": lv,
                        "category": cat,
                        "n_products": len(mask),
                        "coverage": M.coverage(y_test[mask], lo[mask], hi[mask]),
                    }
                )
            # Size level: allocate forecast and interval bounds with the train size curve.
            pids = P["test"]["product_id"].tolist()
            f = allocate_to_sizes(yhat, pids, products, shares)
            f["lo"] = allocate_to_sizes(lo, pids, products, shares)["forecast"]
            f["hi"] = allocate_to_sizes(hi, pids, products, shares)["forecast"]
            m = f.merge(size_true, on=["product_id", "size", "week"], how="left").fillna(
                {"units": 0}
            )
            for size, g in m.groupby("size"):
                by_size.append(
                    {
                        "method": name,
                        "level": lv,
                        "size": size,
                        "coverage": M.coverage(g["units"], g["lo"], g["hi"]),
                        "WAPE_%": M.wape(g["units"], g["forecast"]),
                    }
                )
        if sales["size"].nunique() > 1:  # Visuelle 2.0 has no sizes: column omitted
            row["WAPE_size_%"] = M.wape(m["units"], m["forecast"])
        # Item x shop level, as in the Visuelle 2.0 paper (see docs/visuelle2_paper_notes.md).
        y_is, f_is = item_shop_eval(yhat, P["test"]["product_id"].tolist(), sales, train_ids)
        row["WAPE_item_shop_%"] = M.wape(y_is, f_is)
        row["MAE_item_shop"] = M.mae(y_is, f_is)
        rows.append(row)

        for c_over, c_under in COST_RATIOS:
            tau = M.newsvendor_quantile(c_over, c_under)
            order = cp_tot.quantile_forecast(yhat.sum(1, keepdims=True), tau)[:, 0]
            c = M.business_cost(y_test.sum(1), order, c_over, c_under)
            costs.append(
                {
                    "method": name,
                    "cost_overstock": c_over,
                    "cost_stockout": c_under,
                    "order_quantile": tau,
                    **c,
                }
            )

        lo80, hi80 = cp.interval(yhat, 0.8)
        lo50, hi50 = cp.interval(yhat, 0.5)
        for i, pid in enumerate(P["test"]["product_id"]):
            for w in range(yhat.shape[1]):
                long.append(
                    (
                        name,
                        pid,
                        w,
                        yhat[i, w],
                        lo50[i, w],
                        hi50[i, w],
                        lo80[i, w],
                        hi80[i, w],
                        y_test[i, w],
                    )
                )

    metrics = pd.DataFrame(rows).sort_values("WAPE_%").reset_index(drop=True)
    long = pd.DataFrame(
        long,
        columns=[
            "method",
            "product_id",
            "week",
            "forecast",
            "lo50",
            "hi50",
            "lo80",
            "hi80",
            "actual",
        ],
    )
    return metrics, pd.DataFrame(by_cat), pd.DataFrame(by_size), pd.DataFrame(costs), long


def run(data: str = "synthetic", use_chronos: bool = True, track: bool = True, log=print):
    set_seed()
    if data == "synthetic":
        from fashion_coldstart.synthetic import make_synthetic

        products, sales, gtrends, emb = make_synthetic()
    else:
        from fashion_coldstart.visuelle import load_canonical

        products, sales, gtrends, emb = load_canonical(with_embeddings=True)

    split = make_season_split(products)
    log(f"Split: train={split.train_seasons} calib={split.calib_seasons} test={split.test_seasons}")
    log(f"  date cut-offs: calib >= {split.calib_cutoff}, test >= {split.test_cutoff}")
    n = {k: len(v) for k, v in split.ids(products).items()}
    log(f"  products kept: {n}; excluded by the date rule: {split.excluded(products)}")
    leaks = leakage_report(products, split)
    for w in leaks:
        log(f"  LEAKAGE CHECK: {w}")

    preds, P, Y, timings = fit_predict_all(products, sales, gtrends, emb, split, use_chronos, log)
    metrics, by_cat, by_size, costs, long = evaluate(preds, P, Y, products, sales, split)

    out = REPORTS_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / f"metrics_{data}.csv", index=False)
    by_cat.to_csv(out / f"coverage_by_category_{data}.csv", index=False)
    by_size.to_csv(out / f"coverage_by_size_{data}.csv", index=False)
    costs.to_csv(out / f"business_cost_{data}.csv", index=False)
    # Diagnostic for the paper comparison: error of the shop split with a perfect product forecast.
    check = item_shop_split_check(P["test"]["product_id"], sales, split.ids(products)["train"])
    check.to_csv(out / f"item_shop_split_check_{data}.csv", index=False)
    log(check.round(2).to_string(index=False))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    long.to_parquet(PROCESSED_DIR / f"predictions_{data}.parquet")
    # Product by product: where each main method wins or loses (12-week totals).
    main = ["category_average", "gradient_boosting", "gradient_boosting_poisson", "knn_analogues"]
    shares, by_quarter = M.compare_by_product(long, [m for m in main if m in preds])
    shares.to_csv(out / f"method_shares_{data}.csv", index=False)
    by_quarter.to_csv(out / f"error_by_sales_quarter_{data}.csv", index=False)

    if track:
        from fashion_coldstart.tracking import log_runs

        log_runs(data, split, metrics, timings, leaks, out)
    log(metrics.round(3).to_string(index=False))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", choices=["synthetic", "visuelle"], default="synthetic")
    ap.add_argument("--no-chronos", action="store_true", help="skip the Chronos-Bolt methods")
    ap.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    a = ap.parse_args()
    run(a.data, use_chronos=not a.no_chronos, track=not a.no_mlflow)
