"""Steps 2, 4, 5 - queries and models run and behave sensibly (on FAKE data)."""

import numpy as np
import pytest

from fashion_coldstart.models import CategoryAverage, GradientBoosting, KNNAnalogues
from fashion_coldstart.prep import allocate_to_sizes, item_shop_eval, product_curves, size_curves
from fashion_coldstart.queries import connect, run_business_queries
from fashion_coldstart.split import make_season_split
from fashion_coldstart.ts_baselines import TopDownTS


@pytest.fixture(scope="module")
def parts(synth):
    p = synth["products"]
    ids = make_season_split(p).ids(p)
    P = {k: p.set_index("product_id").loc[v].reset_index() for k, v in ids.items()}
    pos = {pid: i for i, pid in enumerate(p["product_id"])}
    E = {k: synth["emb"][[pos[x] for x in P[k]["product_id"]]] for k in P}
    Y = {k: product_curves(synth["sales"], P[k]["product_id"]).to_numpy() for k in P}
    return ids, P, E, Y


def test_five_business_queries_return_rows(synth):
    con = connect(synth["products"], synth["sales"], synth["gtrends"])
    results = run_business_queries(con)
    assert len(results) == 6  # 5 + launch curve (Visuelle has no sizes)
    assert all(len(df) > 0 for df in results.values())
    shares = results["size_curve"].groupby("category")["share"].sum()
    assert np.allclose(shares, 1.0)  # size shares add up to 100 % per category


def test_product_curves_shape(synth):
    curves = product_curves(synth["sales"])
    assert curves.shape == (synth["products"].shape[0], 12)
    assert curves.to_numpy().sum() == pytest.approx(synth["sales"]["units"].sum())


@pytest.mark.parametrize(
    "model",
    [CategoryAverage(), KNNAnalogues(k=5), GradientBoosting(), GradientBoosting(loss="poisson")],
)
def test_models_predict_non_negative_12_weeks(parts, synth, model):
    ids, P, E, Y = parts
    model.fit(P["train"], Y["train"], emb=E["train"], gtrends=synth["gtrends"])
    pred = model.predict(P["test"], emb=E["test"], gtrends=synth["gtrends"])
    assert pred.shape == (len(P["test"]), 12)
    assert (pred >= 0).all() and np.isfinite(pred).all()


def test_knn_returns_k_neighbours_from_train_only(parts):
    ids, P, E, Y = parts
    knn = KNNAnalogues(k=5).fit(P["train"], Y["train"], emb=E["train"])
    idx, sim = knn.neighbours(P["test"], emb=E["test"])
    assert idx.shape == (len(P["test"]), 5)
    assert idx.max() < len(P["train"])  # indices point into the training set
    assert (np.diff(sim, axis=1) <= 1e-9).all()  # sorted from most to least similar


def test_top_down_ts_baselines(parts, synth):
    ids, P, E, Y = parts
    ts = TopDownTS().fit(
        synth["products"], Y["train"], sales=synth["sales"], train_ids=ids["train"]
    )
    out = ts.predict_all(P["calib"], history_ids=ids["train"])
    assert set(out) == {"arima", "ets", "croston"}
    for pred in out.values():
        assert pred.shape == (len(P["calib"]), 12)
        assert (pred >= 0).all() and np.isfinite(pred).all()


def test_size_allocation_preserves_totals(parts, synth):
    ids, P, E, Y = parts
    shares = size_curves(synth["sales"], synth["products"], ids["train"])
    pids = P["test"]["product_id"].tolist()
    f = allocate_to_sizes(Y["test"], pids, synth["products"], shares)
    assert f["forecast"].sum() == pytest.approx(Y["test"].sum())


def test_item_shop_split_preserves_product_totals(parts, synth):
    ids, P, E, Y = parts
    pids = P["test"]["product_id"].tolist()
    actual, f = item_shop_eval(Y["test"], pids, synth["sales"], ids["train"])
    assert f.sum() == pytest.approx(Y["test"].sum())
    assert actual.sum() == pytest.approx(Y["test"].sum())
