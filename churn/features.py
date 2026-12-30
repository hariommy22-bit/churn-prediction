"""Turn raw customer rows into model features and targets."""
from __future__ import annotations

from .data import CONTRACTS

NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "late_payments", "has_online_security"]
FEATURE_NAMES = NUMERIC + [f"contract_{name}" for name in CONTRACTS]


def encode(row: dict) -> list[float]:
    """Encode one customer row as a numeric feature vector."""
    values = [float(row[name]) for name in NUMERIC]
    values.extend(1.0 if row["contract_type"] == name else 0.0 for name in CONTRACTS)
    return values


def build_dataset(rows: list[dict]) -> tuple[list[list[float]], list[int]]:
    """Return X (feature vectors) and y (churn labels)."""
    return [encode(row) for row in rows], [int(row["churn"]) for row in rows]
