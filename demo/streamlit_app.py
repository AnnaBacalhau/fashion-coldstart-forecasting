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
band_choices = shown + ["none"]
band_default = "gradient_boosting" if "gradient_boosting" in shown else band_choices[0]
band = st.sidebar.selectbox(
    "Shade the interval of",
    band_choices,
    index=band_choices.index(band_default),
    help="One interval at a time: overlapping shaded areas mix their colours and are hard to read.",
)
level = st.sidebar.radio("Interval", ["80 %", "50 %"])
lo_col, hi_col = ("lo80", "hi80") if level == "80 %" else ("lo50", "hi50")
# Fixed colour per method, so a method keeps its colour when others are added or removed.
order = preferred + [m for m in methods if m not in preferred]  # default trio: blue, orange, green
COLORS = dict(zip(order, plt.get_cmap("tab10").colors, strict=False))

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
        ax.plot(g["week"] + 1, g["forecast"], "--", color=COLORS[m], label=f"forecast: {m}")
        if m == band:
            ax.fill_between(
                g["week"] + 1,
                g[lo_col],
                g[hi_col],
                color=COLORS[m],
                alpha=0.2,
                label=f"{level} interval of {m}",
            )
    ax.set_xlabel("week since launch")
    ax.set_ylabel("units sold (all shops)")
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8)
    st.pyplot(fig)
    with st.expander("How to read this chart", expanded=True):
        st.markdown(
            "- **Black line**: what the product really sold each week (known now, not at launch).\n"
            "- **Dashed lines**: each method's forecast, made before launch.\n"
            f"- **Shaded area**: the {level} prediction interval of the method chosen in the "
            f"sidebar. If the method is honest, about {level} of the black points fall inside "
            "its interval over many products (conformal prediction, calibrated on season SS19).\n"
            "- Black points **above** the shaded area: the method forecast too little for this "
            "product (risk of stock-out); **below**: too much (risk of unsold stock).\n"
            "- A wide area means the method is unsure: for a product never sold, that is honest."
        )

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
