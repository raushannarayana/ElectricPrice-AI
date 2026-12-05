import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class DropPrefix(BaseEstimator, TransformerMixin):
    """Drops sequence-channel columns (``seq_*``) for tabular models. Stateless apart from remembered column names."""

    def __init__(self, prefix: str = "seq_"):
        self.prefix = prefix

    def fit(self, X, y=None):
        self.keep_ = [c for c in X.columns if not c.startswith(self.prefix)]
        return self

    def transform(self, X):
        return X[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.keep_)


from sklearn.base import RegressorMixin, clone  # noqa: E402


class LevelAdjusted(BaseEstimator, RegressorMixin):
    """Predicts the deviation from a leakage-safe level feature (trailing mean ending at the forecast origin).

    y_hat = level(X) + f(X).  The level column only uses data that is known at forecast time, so the adjustment
    is a target transformation, not leakage. It lets tree models handle slowly drifting price levels.
    """

    def __init__(self, estimator=None, base_col: str = "price_roll_mean_168"):
        self.estimator = estimator
        self.base_col = base_col

    def _base(self, X):
        b = X[self.base_col].to_numpy(float)
        return np.where(np.isnan(b), self.fallback_, b)

    def fit(self, X, y):
        y = np.asarray(y, float)
        col = X[self.base_col].to_numpy(float)
        self.fallback_ = float(np.nanmedian(col)) if np.isfinite(col).any() else float(np.nanmedian(y))
        self.model_ = clone(self.estimator).fit(X, y - self._base(X))
        return self

    def predict(self, X):
        return self.model_.predict(X) + self._base(X)
