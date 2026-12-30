"""Logistic regression churn model: training, metrics, JSON persistence."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .features import FEATURE_NAMES


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def train_test_split(X, y, test_size: float = 0.2, seed: int = 42):
    indices = list(range(len(X)))
    random.Random(seed).shuffle(indices)
    cut = int(round(len(X) * (1 - test_size)))
    train, test = indices[:cut], indices[cut:]
    return [X[i] for i in train], [X[i] for i in test], [y[i] for i in train], [y[i] for i in test]


def roc_auc(y_true, scores) -> float:
    """Rank-based area under the ROC curve. Ties get the average rank."""
    pairs = sorted(zip(scores, y_true), key=lambda pair: pair[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = average_rank
        i = j + 1
    n_pos = sum(1 for label in y_true if label == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def evaluate(y_true, probabilities, threshold: float = 0.5) -> dict:
    """Compute accuracy, precision, recall, F1 and ROC AUC."""
    predictions = [1 if p >= threshold else 0 for p in probabilities]
    tp = sum(1 for t, p in zip(y_true, predictions) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, predictions) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, predictions) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, predictions) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc(y_true, probabilities),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


class ChurnModel:
    """Logistic regression trained with gradient descent on standardised features."""

    def __init__(self, lr: float = 0.1, epochs: int = 600, l2: float = 0.001):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.means_: list[float] = []
        self.stds_: list[float] = []
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, X, y):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        n, d = len(X), len(X[0])
        self.means_ = [sum(row[j] for row in X) / n for j in range(d)]
        self.stds_ = []
        for j in range(d):
            variance = sum((row[j] - self.means_[j]) ** 2 for row in X) / n
            self.stds_.append(math.sqrt(variance) or 1.0)
        Z = self._scale(X)
        self.weights_ = [0.0] * d
        self.bias_ = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for row, target in zip(Z, y):
                error = _sigmoid(self.bias_ + sum(w * x for w, x in zip(self.weights_, row))) - target
                grad_b += error
                for j in range(d):
                    grad_w[j] += error * row[j]
            self.bias_ -= self.lr * grad_b / n
            for j in range(d):
                self.weights_[j] -= self.lr * (grad_w[j] / n + self.l2 * self.weights_[j])
        return self

    def _scale(self, X):
        return [
            [(row[j] - self.means_[j]) / self.stds_[j] for j in range(len(self.means_))]
            for row in X
        ]

    def predict_proba(self, X) -> list[float]:
        if not self.weights_:
            raise ValueError("Model is not fitted yet")
        return [
            _sigmoid(self.bias_ + sum(w * x for w, x in zip(self.weights_, row)))
            for row in self._scale(X)
        ]

    def predict(self, X, threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def feature_importance(self) -> list[tuple[str, float]]:
        """Feature weights ordered by absolute value (standardised inputs)."""
        pairs = list(zip(FEATURE_NAMES, self.weights_))
        return sorted(pairs, key=lambda pair: abs(pair[1]), reverse=True)

    def to_dict(self) -> dict:
        return {
            "features": FEATURE_NAMES,
            "means": self.means_,
            "stds": self.stds_,
            "weights": self.weights_,
            "bias": self.bias_,
            "hyperparameters": {"lr": self.lr, "epochs": self.epochs, "l2": self.l2},
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ChurnModel":
        if payload.get("features") != FEATURE_NAMES:
            raise ValueError("Model file was trained on different features")
        model = cls(**payload.get("hyperparameters", {}))
        model.means_ = payload["means"]
        model.stds_ = payload["stds"]
        model.weights_ = payload["weights"]
        model.bias_ = payload["bias"]
        return model

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChurnModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
