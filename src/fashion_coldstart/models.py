"""Steps 4-5 - Cold-start forecasters (no sales history for the new product).

Every model has the same interface:
    fit(products_train, Y_train, ...)  - Y_train: (n_train, 12) weekly units
    predict(products_new, ...) -> (n_new, 12) forecast
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor

from fashion_coldstart.config import SEED
from fashion_coldstart.features import FeatureBuilder


class CategoryAverage:
    """Naive baseline: a new product sells like the average past product of its category."""

    name = "category_average"

    def fit(self, products, Y, **_):
        df = pd.DataFrame(Y, index=products["category"].to_numpy())
        self.by_cat_ = df.groupby(level=0).mean()
        self.overall_ = df.mean(axis=0).to_numpy()
        return self

    def predict(self, products, **_):
        return np.vstack(
            [
                self.by_cat_.loc[c].to_numpy() if c in self.by_cat_.index else self.overall_
                for c in products["category"]
            ]
        )


class KNNAnalogues:
    """Analogue forecasting (produits analogues): average curve of the k most similar past products.

    Similarity = cosine similarity on [image embedding, attributes], each block
    standardised and weighted so that neither dominates. k=11 as in the paper.
    """

    name = "knn_analogues"

    def __init__(self, k: int = 11, image_weight: float = 0.5):
        self.k, self.image_weight = k, image_weight

    def _vectors(self, products, emb):
        blocks = []
        tab = self.fb_.tabular(products)
        attrs = tab[[c for c in tab.columns if "=" in c]].to_numpy()  # one-hot attributes only
        blocks.append((1 - self.image_weight) * attrs / np.sqrt(max(attrs.shape[1], 1)))
        if emb is not None:
            e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            blocks.append(self.image_weight * e)
        v = np.hstack(blocks)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)

    def fit(self, products, Y, emb=None, **_):
        self.fb_ = FeatureBuilder().fit(products)
        self.train_ids_ = products["product_id"].to_numpy()
        self.V_ = self._vectors(products, emb)
        self.Y_ = np.asarray(Y, float)
        return self

    def neighbours(self, products, emb=None):
        """Indices (into the training set) and similarities of the k nearest analogues."""
        sim = self._vectors(products, emb) @ self.V_.T
        idx = np.argsort(-sim, axis=1)[:, : self.k]
        return idx, np.take_along_axis(sim, idx, axis=1)

    def predict(self, products, emb=None, **_):
        idx, _ = self.neighbours(products, emb)
        return self.Y_[idx].mean(axis=1)


class GradientBoosting:
    """Gradient boosting (boosting de gradient) on pre-launch features.

    One HistGradientBoostingRegressor per week. Two loss options:
    - "log"     : squared error on log(1 + units), so best-sellers do not dominate.
                  Drawback: back-transforming a mean of logs UNDER-forecasts the mean
                  (retransformation bias / biais de retransformation).
    - "poisson" : Poisson deviance on raw units, made for counts; unbiased in the mean.
    Image embeddings are compressed with PCA (16 dimensions) to keep it small on CPU.
    """

    def __init__(self, n_pca: int = 16, use_knn_feature: bool = True, loss: str = "log"):
        if loss not in ("log", "poisson"):
            raise ValueError(f"loss must be 'log' or 'poisson', got {loss!r}")
        self.n_pca, self.use_knn_feature, self.loss = n_pca, use_knn_feature, loss
        self.name = "gradient_boosting" if loss == "log" else "gradient_boosting_poisson"

    def _X(self, products, emb, gtrends, fit=False):
        X = self.fb_.tabular(products, gtrends).to_numpy(float)
        parts = [X]
        if emb is not None:
            if fit:
                self.pca_ = PCA(
                    n_components=min(self.n_pca, emb.shape[1], len(emb)), random_state=SEED
                )
                self.pca_.fit(emb)
            parts.append(self.pca_.transform(emb))
        if self.use_knn_feature:
            # The analogue forecast as an extra feature. During fit we use
            # leave-one-out neighbours (k+1, drop self) to avoid leakage.
            if fit:
                knn_k1 = KNNAnalogues(self.knn_.k + 1, self.knn_.image_weight).fit(
                    products, self.knn_.Y_, emb
                )
                idx, _ = knn_k1.neighbours(products, emb)
                loo = np.array(
                    [[j for j in row if j != i][: self.knn_.k] for i, row in enumerate(idx)]
                )
                knn_pred = self.knn_.Y_[loo].mean(axis=1)
            else:
                knn_pred = self.knn_.predict(products, emb)
            parts.append(np.log1p(knn_pred))
        return np.hstack(parts)

    def fit(self, products, Y, emb=None, gtrends=None, **_):
        self.fb_ = FeatureBuilder().fit(products)
        if self.use_knn_feature:
            self.knn_ = KNNAnalogues().fit(products, Y, emb)
        X = self._X(products, emb, gtrends, fit=True)
        Y = np.asarray(Y, float)
        target = np.log1p(Y) if self.loss == "log" else Y
        loss = "squared_error" if self.loss == "log" else "poisson"
        self.models_ = [
            HistGradientBoostingRegressor(
                loss=loss, max_iter=200, learning_rate=0.05, random_state=SEED
            ).fit(X, target[:, w])
            for w in range(Y.shape[1])
        ]
        return self

    def predict(self, products, emb=None, gtrends=None, **_):
        X = self._X(products, emb, gtrends)
        pred = np.column_stack([m.predict(X) for m in self.models_])
        return np.clip(np.expm1(pred) if self.loss == "log" else pred, 0, None)
