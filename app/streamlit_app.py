"""Step 10 - Demo app: pick a test product, see its image, its analogues and every forecast.

First run the pipeline (it writes the predictions), then:
    uv run streamlit run app/streamlit_app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fashion_coldstart.config import PROCESSED_DIR
from fashion_coldstart.credits import attribution
from fashion_coldstart.models import KNNAnalogues
from fashion_coldstart.prep import product_curves
from fashion_coldstart.split import make_season_split

st.set_page_config(page_title="Cold-start fashion forecasting", layout="wide")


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
    ax.set_ylabel("units sold (all stores)")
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
