"""Figures for the README, drawn from the result files (no number is typed by hand).

    uv run python -m fashion_coldstart.figures

Writes reports/figures/*.png. Product photos are NOT included (dataset licence).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fashion_coldstart.config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # reference palette, slots 1-2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE = "category_average"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def wape_by_method(results):
    m = pd.read_csv(results / "metrics_visuelle.csv").sort_values("WAPE_%", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [INK2 if n == BASELINE else BLUE for n in m["method"]]
    ax.barh(m["method"], m["WAPE_%"], color=colors, height=0.6)
    for y, v in enumerate(m["WAPE_%"]):
        ax.text(v + 1, y, f"{v:.1f}", va="center", fontsize=9, color=INK)
    _style(ax)
    ax.set_xlabel("WAPE on the AW19 test season, % (lower is better)", color=INK2)
    ax.set_title("Forecast error per method (grey = naive category average)", color=INK, loc="left")
    fig.tight_layout()
    return fig


def cost_vs_baseline(results):
    c = pd.read_csv(results / "business_cost_visuelle.csv")
    c["ratio"] = c["cost_overstock"].astype(str) + ":" + c["cost_stockout"].astype(str)
    p = c.pivot(index="method", columns="ratio", values="cost")
    rel = (p / p.loc[BASELINE] - 1) * 100
    rel = rel.drop(index=BASELINE)
    panels = [("1:1", "unsold unit = missed sale"), ("1:4", "missed sale costs 4x more")]
    order = rel.sort_values("1:1").index
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (ratio, label) in zip(axes, panels, strict=True):
        v = rel.loc[order, ratio]
        ax.barh(order, v, color=[BLUE if x < 0 else ORANGE for x in v], height=0.6)
        ax.axvline(0, color=INK2, lw=1)
        for y, x in enumerate(v):
            ax.text(
                x + (0.8 if x >= 0 else -0.8),
                y,
                f"{x:+.1f}",
                va="center",
                ha="left" if x >= 0 else "right",
                fontsize=8,
                color=INK,
            )
        _style(ax)
        ax.set_title(f"cost ratio {ratio}: {label}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("cost vs category average, %", color=INK2)
        lim = max(abs(v).max() * 1.3, 5)
        ax.set_xlim(-lim, lim)
    fig.suptitle(
        "Simulated ordering cost (blue = cheaper than the naive baseline)",
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def example_forecast(method="gradient_boosting"):
    """A TYPICAL product: its 12-week error is the median for `method` (not cherry-picked)."""
    pr = pd.read_parquet(PROCESSED_DIR / "predictions_visuelle.parquet")
    g = pr[pr["method"] == method]
    err = g.groupby("product_id").apply(
        lambda d: np.abs(d["forecast"] - d["actual"]).sum() / max(d["actual"].sum(), 1),
        include_groups=False,
    )
    pid = (err - err.median()).abs().idxmin()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    actual = g[g["product_id"] == pid].sort_values("week")
    weeks = actual["week"] + 1
    for name, color in ((method, BLUE), (BASELINE, ORANGE)):
        d = pr[(pr["method"] == name) & (pr["product_id"] == pid)].sort_values("week")
        ax.fill_between(weeks, d["lo80"], d["hi80"], color=color, alpha=0.15, lw=0)
        ax.plot(weeks, d["forecast"], color=color, lw=2, label=f"{name} (80 % interval shaded)")
    ax.plot(weeks, actual["actual"], color=INK, lw=2, marker="o", ms=4, label="actual sales")
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("week since launch", color=INK2)
    ax.set_ylabel("units, all shops", color=INK2)
    ax.set_title(f"Product {pid} (test season AW19, typical error)", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    return fig, pid


if __name__ == "__main__":
    results = REPORTS_DIR / "results"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    wape_by_method(results).savefig(FIGURES_DIR / "wape_by_method.png", dpi=150)
    cost_vs_baseline(results).savefig(FIGURES_DIR / "cost_vs_baseline.png", dpi=150)
    fig, pid = example_forecast()
    fig.savefig(FIGURES_DIR / "example_forecast.png", dpi=150)
    print(f"Figures written to {FIGURES_DIR} (example product {pid})")
