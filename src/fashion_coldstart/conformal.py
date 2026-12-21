"""Step 7 - Prediction intervals with split conformal prediction (prédiction conforme).

Idea: a model trained on the training seasons predicts the CALIBRATION season,
whose true sales we know. The errors made there tell us how wide an interval
must be so that, e.g., 80 % of true values fall inside. No assumption on the
error distribution is needed; the only assumption is that calibration and test
products are "exchangeable" (similar enough). We measure whether it holds.

We use normalised absolute residuals |y - yhat| / (yhat + 1): products with
bigger forecasts get wider intervals (heteroscedasticity / hétéroscédasticité).
One quantile per forecast week, because errors grow with the horizon.
"""

import numpy as np


class SplitConformal:
    def __init__(self, levels=(0.5, 0.8)):
        self.levels = tuple(levels)

    @staticmethod
    def _scale(yhat):
        return np.asarray(yhat, float) + 1.0

    def fit(self, y_calib, yhat_calib) -> "SplitConformal":
        y, yhat = np.asarray(y_calib, float), np.asarray(yhat_calib, float)
        scores = np.abs(y - yhat) / self._scale(yhat)  # (n, weeks)
        n = scores.shape[0]
        self.q_ = {}
        for level in self.levels:
            # Finite-sample correction: the ceil((n+1)*level)/n empirical quantile.
            q = min(np.ceil((n + 1) * level) / n, 1.0)
            self.q_[level] = np.quantile(scores, q, axis=0, method="higher")
        return self

    def interval(self, yhat, level):
        """(lower, upper) arrays, same shape as yhat; lower is clipped at 0 (no negative sales)."""
        yhat = np.asarray(yhat, float)
        half = self.q_[level] * self._scale(yhat)
        return np.clip(yhat - half, 0, None), yhat + half

    def quantile_forecast(self, yhat, tau: float):
        """Forecast at quantile tau (e.g. for ordering), from the symmetric intervals.

        tau = 0.5 -> the point forecast; tau = 0.9 -> upper end of the 80 % interval.
        """
        if abs(tau - 0.5) < 1e-9:
            return np.asarray(yhat, float)
        level = min(self.levels, key=lambda lv: abs((1 + lv) / 2 - max(tau, 1 - tau)))
        lower, upper = self.interval(yhat, level)
        return upper if tau > 0.5 else lower
