"""Step 6 - Chronos-Bolt, a time-series foundation model (modèle de fondation), zero-shot.

Chronos-Bolt (Amazon, 2024) was pre-trained on many public time series. Zero-shot
(sans entraînement) = we use it as-is: give it the past of a series, it returns
quantile forecasts of the future. It cannot see a product that has no past, so
we give it two kinds of context:

1. "chronos_category": the category's sales per active product (same series as
   the ARIMA/ETS baselines) -> a fair "foundation model vs classical" comparison.
2. "chronos_trends": the product's Google Trends (mean of its category, color and
   fabric searches over the 52 weeks before launch). Chronos forecasts the next
   12 weeks of interest; this relative change scales the analogues' (kNN) curve.
"""

import numpy as np
import pandas as pd

from fashion_coldstart.config import HORIZON_WEEKS, SEED
from fashion_coldstart.schema import ATTRIBUTE_COLUMNS

MODEL_ID = "amazon/chronos-bolt-small"


class ChronosForecaster:
    def __init__(self, model_id: str = MODEL_ID):
        import torch
        from chronos import BaseChronosPipeline

        torch.manual_seed(SEED)
        self.pipe = BaseChronosPipeline.from_pretrained(
            model_id, device_map="cpu", torch_dtype=torch.float32
        )

    def median(self, contexts: list[np.ndarray], horizon: int) -> np.ndarray:
        """Median forecast (n_series, horizon) for a list of 1-D context arrays."""
        import torch

        tensors = [torch.tensor(np.asarray(c, np.float32)) for c in contexts]
        out = []
        for start in range(0, len(tensors), 256):
            q, _ = self.pipe.predict_quantiles(
                tensors[start : start + 256], prediction_length=horizon, quantile_levels=[0.5]
            )
            out.append(q[..., 0].numpy())
        return np.vstack(out)


def trends_context(
    products: pd.DataFrame, gtrends: pd.DataFrame, weeks: int = 52
) -> list[np.ndarray]:
    """Per product: mean of its attributes' Google Trends over the `weeks` before launch."""
    series = {k: g.set_index("date")["value"].sort_index() for k, g in gtrends.groupby("keyword")}
    contexts = []
    for p in products.itertuples():
        parts = []
        for attr in ATTRIBUTE_COLUMNS:
            s = series.get(getattr(p, attr))
            if s is not None:
                w = s[s.index < p.release_date].iloc[-weeks:]
                if len(w) == weeks:
                    parts.append(w.to_numpy(float))
        contexts.append(np.mean(parts, axis=0) if parts else np.ones(weeks))
    return contexts


def chronos_trends_forecast(
    chronos: ChronosForecaster,
    products: pd.DataFrame,
    gtrends: pd.DataFrame,
    knn_curves: np.ndarray,
) -> np.ndarray:
    """kNN curve x (Chronos-forecast interest / recent interest), per week."""
    ctx = trends_context(products, gtrends)
    fut = chronos.median(ctx, HORIZON_WEEKS)
    recent = np.array([c[-HORIZON_WEEKS:].mean() for c in ctx])[:, None]
    ratio = np.where(recent > 0, fut / np.maximum(recent, 1e-9), 1.0)
    return np.clip(knn_curves * np.clip(ratio, 0.2, 5.0), 0, None)  # cap extreme ratios
