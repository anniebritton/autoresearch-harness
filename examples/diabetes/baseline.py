"""Frozen baseline: ridge regression on standardized features. Never tuned on validation."""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(fit_x, fit_y, feature_names):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)).fit(fit_x, fit_y)


def predict(model, x, feature_names):
    return model.predict(x)
