"""Frozen baseline: L2 logistic regression on standardized features. Never tuned on validation."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(fit_x, fit_y, feature_names):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)
    ).fit(fit_x, fit_y)


def predict(model, x, feature_names):
    return np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
