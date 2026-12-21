"""Shared test data: the small FAKE dataset (never real results)."""

import pytest

from fashion_coldstart.synthetic import make_synthetic


@pytest.fixture(scope="session")
def synth():
    products, sales, gtrends, emb = make_synthetic(n_products=60, n_stores=3)
    return {"products": products, "sales": sales, "gtrends": gtrends, "emb": emb}
