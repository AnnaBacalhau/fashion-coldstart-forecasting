"""Online demo: pick a new product, see its photo, its analogues and every forecast.

Light version of app/streamlit_app.py, for deployment: it reads precomputed files
(data/*.parquet, images/) made by `python -m fashion_coldstart.build_demo`, so it
needs neither the raw dataset nor the modelling libraries.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:  # inside the main project
    from fashion_coldstart.credits import attribution
except ImportError:  # inside the deployed demo repository (credits.py copied next to this file)
    from credits import attribution

HERE = Path(__file__).resolve().parent
DATA, IMAGES = HERE / "data", HERE / "images"

st.set_page_config(page_title="Cold-start fashion forecasting", layout="wide")


@st.cache_data
def load():
    products = pd.read_parquet(DATA / "products.parquet")
    preds = pd.read_parquet(DATA / "predictions.parquet")
    analogues = pd.read_parquet(DATA / "analogues.parquet")
    return products, preds, analogues


def show_image(rel_path):
    """Show a product photo; one file of the dataset is corrupted, so never crash."""
    path = IMAGES / str(rel_path)
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.caption("(image not available)")


products, preds, analogues = load()
test = products[products["part"] == "test"].sort_values("product_id")
by_id = products.set_index("product_id")

with st.sidebar.expander("Data credits and licence", expanded=True):
    st.markdown(attribution())

labels = (
    test["product_id"] + " - " + test["category"] + ", " + test["color"] + ", " + test["fabric"]
)
choice = st.sidebar.selectbox("New product (test season AW19)", labels.tolist())
pid = choice.split(" - ")[0]
prod = by_id.loc[pid]

methods = sorted(preds["method"].unique())
preferred = ["category_average", "gradient_boosting", "knn_analogues"]
shown = st.sidebar.multiselect(
    "Methods", methods, default=[m for m in preferred if m in methods] or methods[:3]
)
level = st.sidebar.radio("Interval", ["80 %", "50 %"])
lo_col, hi_col = ("lo80", "hi80") if level == "80 %" else ("lo50", "hi50")

st.title("Forecasting a garment that has never been sold")
st.info(attribution(compact=True), icon="📚")
st.markdown(
    "Each product below was **never sold** when the forecast was made: the models only used what "
    "was known before launch (photo, attributes, price, Google Trends, past products). "
    "The black line is what really happened."
)

left, right = st.columns([1, 2])
with left:
    st.subheader(pid)
    show_image(prod["image_path"])
    st.write(
        {
            "season": prod["season"],
            "release": str(pd.Timestamp(prod["release_date"]).date()),
            "category": prod["category"],
            "color": prod["color"],
            "fabric": prod["fabric"],
        }
    )

with right:
    p = preds[(preds["product_id"] == pid) & (preds["method"].isin(shown))]
    fig, ax = plt.subplots(figsize=(8, 4))
    actual = preds[preds["product_id"] == pid].drop_duplicates("week").sort_values("week")
    ax.plot(actual["week"] + 1, actual["actual"], "k-o", lw=2, label="actual sales")
    for m, g in p.groupby("method"):
        g = g.sort_values("week")
        line = ax.plot(g["week"] + 1, g["forecast"], "--", label=m)[0]
        ax.fill_between(g["week"] + 1, g[lo_col], g[hi_col], color=line.get_color(), alpha=0.15)
    ax.set_xlabel("week since launch")
    ax.set_ylabel("units sold (all shops)")
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8)
    st.pyplot(fig)

    tot = p.groupby("method")[["forecast", lo_col, hi_col, "actual"]].sum().round(0)
    tot.columns = ["12-week forecast", f"low ({level})", f"high ({level})", "actual"]
    st.caption("12-week totals. Interval totals are sums of weekly bounds.")
    st.dataframe(tot)

st.subheader("Analogues: the most similar past products (image + attributes)")
a = analogues[analogues["product_id"] == pid].sort_values("rank")
cols = st.columns(max(len(a), 1))
for col, row in zip(cols, a.itertuples(), strict=False):
    info = by_id.loc[row.analogue_id]
    with col:
        show_image(info["image_path"])
        st.caption(
            f"{row.analogue_id} · {info['category']}, {info['color']}\n"
            f"similarity {row.similarity:.2f}\n12w sales {row.sales_12w:.0f}"
        )
