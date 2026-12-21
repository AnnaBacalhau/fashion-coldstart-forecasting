"""Step 3 - the split must never let the model see the future."""

import pandas as pd
import pytest

from fashion_coldstart.schema import season_key
from fashion_coldstart.split import SeasonSplit, leakage_report, make_season_split


def test_season_key_orders_chronologically():
    assert sorted(["AW18", "SS19", "SS18", "AW17"], key=season_key) == [
        "AW17",
        "SS18",
        "AW18",
        "SS19",
    ]


def test_split_puts_latest_season_in_test(synth):
    split = make_season_split(synth["products"])
    assert split.test_seasons == ["AW19"]
    assert split.calib_seasons == ["SS19"]
    assert "AW19" not in split.train_seasons


def test_no_leakage_on_clean_split(synth):
    split = make_season_split(synth["products"])
    assert leakage_report(synth["products"], split) == []


def test_every_train_product_launches_before_every_test_product(synth):
    p = synth["products"]
    ids = make_season_split(p).ids(p)
    dates = p.set_index("product_id")["release_date"]
    assert dates[ids["train"]].max() < dates[ids["test"]].min()


def test_leakage_is_detected_when_a_train_product_launches_late(synth):
    p = synth["products"].copy()
    s = make_season_split(p)
    late = p.index[p["season"] == s.train_seasons[-1]][0]
    p.loc[late, "release_date"] = pd.Timestamp("2030-01-01")  # a "train" product from the future
    labels_only = SeasonSplit(s.train_seasons, s.calib_seasons, s.test_seasons)  # no date rule
    assert any("on or after" in w for w in leakage_report(p, labels_only))


def test_date_cutoff_excludes_late_launcher(synth):
    p = synth["products"].copy()
    s0 = make_season_split(p)
    late = p.index[p["season"] == s0.train_seasons[-1]][0]
    p.loc[late, "release_date"] = pd.Timestamp("2030-01-01")
    s = make_season_split(p)
    assert p.loc[late, "product_id"] not in s.ids(p)["train"]
    assert s.excluded(p)["train"] >= 1
    assert not any("on or after" in w for w in leakage_report(p, s))


def test_too_few_seasons_raises(synth):
    p = synth["products"][synth["products"]["season"].isin(["SS17", "AW17"])]
    with pytest.raises(ValueError):
        make_season_split(p)
