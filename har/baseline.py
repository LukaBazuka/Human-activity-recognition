"""Simple model to compare with: logistic regression on summary statistics."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summary_features(x):
    """Mean, std, min and max of each channel: 9 x 4 = 36 numbers per window."""
    return np.concatenate([x.mean(axis=2), x.std(axis=2), x.min(axis=2), x.max(axis=2)], axis=1)


def train_baseline(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(summary_features(x), y)
