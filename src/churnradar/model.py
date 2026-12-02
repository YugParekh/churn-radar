import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .features import build_preprocessor


def build_pipeline():
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def train(X, y, test_size=0.2, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    pipe = build_pipeline().fit(X_tr, y_tr)
    return pipe, X_te, y_te


def evaluate(pipe, X, y, top_frac=0.1):
    scores = pipe.predict_proba(X)[:, 1]
    k = max(1, int(len(y) * top_frac))
    top_idx = np.argsort(scores)[::-1][:k]
    return {
        "roc_auc": round(roc_auc_score(y, scores), 4),
        "pr_auc": round(average_precision_score(y, scores), 4),
        "precision_at_top_decile": round(float(y.iloc[top_idx].mean()), 4),
        "base_churn_rate": round(float(y.mean()), 4),
    }


def save(pipe, path):
    joblib.dump(pipe, path)


def load(path):
    return joblib.load(path)
