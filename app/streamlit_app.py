"""Step 10 - Demo app: pick a test product, see its image, its analogues and every forecast.

First run the pipeline (it writes the predictions), then:
    uv run streamlit run app/streamlit_app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fashion_coldstart.config import PROCESSED_DIR
from fashion_coldstart.models import KNNAnalogues
from fashion_coldstart.prep import product_curves
from fashion_coldstart.split import make_season_split

st.set_page_config(page_title="Cold-start fashion forecasting", layout="wide")


DATA_AUTHORS = "Geri Skenderi, Christian Joppi, Matteo Denitto, Berniero Scarpa and Marco Cristani"
DATA_REPO = "https://github.com/HumaticsLAB/visuelle2.0-code"
DATA_PAGE = "https://humaticslab.github.io/forecasting/visuelle"
PAPER = "https://arxiv.org/abs/2204.06972"
LICENCE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"


def attribution(compact: bool = False) -> str:
    """Credit required by the CC BY-NC-SA 4.0 licence: authors, source, licence, changes."""
    if compact:
        return (
            f"**Data:** [Visuelle 2.0]({DATA_PAGE}) by {DATA_AUTHORS} "
            f"([HumaticsLAB repository]({DATA_REPO}) · [paper]({PAPER})), "
            f"licensed under [CC BY-NC-SA 4.0]({LICENCE})."
        )
    return (
        f"**Data source:** [Visuelle 2.0]({DATA_PAGE})  \n"
        f"**Authors:** {DATA_AUTHORS}  \n"
        f"**Repository:** [HumaticsLAB/visuelle2.0-code]({DATA_REPO})  \n"
        "**Paper:** [The Multi-Modal Universe of Fast-Fashion: "
        f"The Visuelle 2.0 Benchmark]({PAPER}) (CVPR Workshops 2022)  \n"
        f"**Licence:** [CC BY-NC-SA 4.0]({LICENCE}), non-commercial use  \n"
        "**Changes made here:** weekly sales added up over shops per product, returns set to 0; "
        "forecasts and intervals computed by this project and shared under the same licence."
    )


def show_image(images_dir, rel_path):
    """Show a product photo; some files of the dataset are corrupted, so never crash."""
    if images_dir is None:
        return
    path = images_dir / rel_path
    try:
        st.image(str(path), width="stretch")
    except Exception:
        st.caption("(image not readable)")


@st.cache_data
def load(data: str):
    if data == "synthetic":
        from fashion_coldstart.synthetic import make_synthetic

        products, sales, _, emb = make_synthetic()
        images_dir = None
    else:
        from fashion_coldstart.visuelle import IMAGES_DIR, load_canonical

        products, sales, _, emb = load_canonical(with_embeddings=True)
        images_dir = IMAGES_DIR
    preds = pd.read_parquet(PROCESSED_DIR / f"predictions_{data}.parquet")
    return products, sales, emb, preds, images_dir


available = [
    d for d in ("visuelle", "synthetic") if (PROCESSED_DIR / f"predictions_{d}.parquet").exists()
]
if not available:
    st.error(
        "No predictions found. Run: uv run python -m fashion_coldstart.pipeline --data visuelle"
    )
    st.stop()

with st.sidebar.expander("Data credits and licence", expanded=True):
    st.markdown(attribution())

data = st.sidebar.selectbox("Dataset", available)
if data == "synthetic":
    st.warning("SYNTHETIC data: fake products and numbers, only to demonstrate the app.")
products, sales, emb, preds, images_dir = load(data)

split = make_season_split(products)
ids = split.ids(products)
test = products.set_index("product_id").loc[ids["test"]].reset_index()
labels = (
    test["product_id"] + " - " + test["category"] + ", " + test["color"] + ", " + test["fabric"]
)
choice = st.sidebar.selectbox("Test product (launched in the test season)", labels.tolist())
pid = choice.split(" - ")[0]
prod = test.set_index("product_id").loc[pid]

methods = sorted(preds["method"].unique())
preferred = ["category_average", "gradient_boosting", "knn_analogues"]
shown = st.sidebar.multiselect(
    "Methods", methods, default=[m for m in preferred if m in methods] or methods[:3]
)
level = st.sidebar.radio("Interval", ["80 %", "50 %"])
lo_col, hi_col = ("lo80", "hi80") if level == "80 %" else ("lo50", "hi50")

st.title("Forecasting a garment that has never been sold")
st.info(attribution(compact=True), icon="📚")
left, right = st.columns([1, 2])
with left:
    st.subheader(pid)
    show_image(images_dir, prod["image_path"])
    st.write(
        {
            "season": prod["season"],
            "release": str(prod["release_date"].date()),
            "category": prod["category"],
            "color": prod["color"],
            "fabric": prod["fabric"],
            "price (normalised)": round(float(prod["price"]), 3),
        }
    )

with right:
    p = preds[(preds["product_id"] == pid) & (preds["method"].isin(shown))]
    fig, ax = plt.subplots(figsize=(8, 4))
    actual = p.drop_duplicates("week").sort_values("week")
    ax.plot(actual["week"] + 1, actual["actual"], "k-o", lw=2, label="actual sales")
    for m, g in p.groupby("method"):
        g = g.sort_values("week")
        line = ax.plot(g["week"] + 1, g["forecast"], "--", label=m)[0]
        ax.fill_between(g["week"] + 1, g[lo_col], g[hi_col], color=line.get_color(), alpha=0.15)
    ax.set_xlabel("week since launch")
    ax.set_ylabel("units sold (all stores)")
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8)
    st.pyplot(fig)

    tot = p.groupby("method")[["forecast", lo_col, hi_col, "actual"]].sum().round(0)
    tot.columns = ["12-week forecast", f"low ({level})", f"high ({level})", "actual"]
    st.caption(
        "12-week totals. Interval totals are sums of weekly bounds (wider than a total interval)."
    )
    st.dataframe(tot)

st.subheader("Analogues: the most similar past products (kNN on image + attributes)")
train = products.set_index("product_id").loc[ids["train"]].reset_index()
pos = pd.Series(np.arange(len(products)), index=products["product_id"])
E_train = emb[pos[train["product_id"]].to_numpy()] if emb is not None else None
E_new = emb[[pos[pid]]] if emb is not None else None
knn = KNNAnalogues(k=6).fit(
    train, product_curves(sales, train["product_id"]).to_numpy(), emb=E_train
)
idx, sim = knn.neighbours(test[test["product_id"] == pid], emb=E_new)
cols = st.columns(6)
for col, j, s in zip(cols, idx[0], sim[0], strict=True):
    a = train.iloc[j]
    with col:
        show_image(images_dir, a["image_path"])
        st.caption(
            f"{a['product_id']} · {a['category']}, {a['color']}\n"
            f"similarity {s:.2f}\n12w sales {knn.Y_[j].sum():.0f}"
        )
