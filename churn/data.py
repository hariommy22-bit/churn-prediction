"""Synthetic telco churn dataset: generation and CSV reading."""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

CONTRACTS = ["month-to-month", "one_year", "two_year"]
TEXT_COLUMNS = {"customer_id", "contract_type"}
FLOAT_COLUMNS = {"monthly_charges"}
INT_COLUMNS = {"tenure_months", "support_calls", "late_payments", "has_online_security", "churn"}


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def churn_probability(row: dict) -> float:
    """True churn rate used to label the synthetic data."""
    z = (
        -3.0
        - 0.045 * row["tenure_months"]
        + 0.030 * row["monthly_charges"]
        + 0.22 * row["support_calls"]
        + 0.35 * row["late_payments"]
        - 0.55 * row["has_online_security"]
        + 1.1 * (row["contract_type"] == "month-to-month")
        - 0.6 * (row["contract_type"] == "two_year")
    )
    return _sigmoid(z)


def generate_rows(n: int = 3000, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = {
            "customer_id": f"C{i:05d}",
            "tenure_months": rng.randint(1, 72),
            "monthly_charges": round(rng.uniform(20.0, 110.0), 2),
            "support_calls": rng.randint(0, 8),
            "late_payments": rng.randint(0, 5),
            "has_online_security": 1 if rng.random() < 0.35 else 0,
            "contract_type": rng.choices(CONTRACTS, weights=[6, 2.5, 2.0])[0],
        }
        row["churn"] = 1 if rng.random() < churn_probability(row) else 0
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict]:
    """Read a customer CSV and convert numeric columns to numbers."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row = {}
            for key, value in raw.items():
                if key in TEXT_COLUMNS:
                    row[key] = value
                elif key in FLOAT_COLUMNS:
                    row[key] = float(value)
                elif key in INT_COLUMNS:
                    row[key] = int(float(value))
                else:
                    row[key] = value
            rows.append(row)
    return rows
