"""Command line interface: python -m churn <generate|train|predict>."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import generate_rows, read_csv, write_csv
from .features import build_dataset, encode
from .model import ChurnModel, evaluate, train_test_split


def cmd_generate(args) -> int:
    rows = generate_rows(args.rows, args.seed)
    write_csv(rows, args.out)
    churn_rate = sum(row["churn"] for row in rows) / len(rows)
    print(f"Wrote {len(rows)} rows to {args.out} (churn rate {churn_rate:.1%})")
    return 0


def cmd_train(args) -> int:
    rows = read_csv(args.data)
    if not rows:
        print(f"error: no rows in {args.data}")
        return 2
    X, y = build_dataset(rows)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, seed=args.seed)
    model = ChurnModel(lr=args.lr, epochs=args.epochs, l2=args.l2).fit(X_train, y_train)
    metrics = evaluate(y_test, model.predict_proba(X_test), threshold=args.threshold)
    model.save(args.model)

    print(f"Trained on {len(X_train)} rows, tested on {len(X_test)} rows")
    print(f"Saved model to {args.model}")
    print()
    print("| metric | value |")
    print("| --- | --- |")
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"| {name} | {metrics[name]:.3f} |")
    print()
    print("Top features (standardised weight):")
    for name, weight in model.feature_importance():
        print(f"  {name:<22} {weight:+.3f}")

    if args.report:
        lines = ["# Churn model report", "", f"- Data: `{args.data}`", f"- Rows: {len(rows)}",
                 f"- Train / test: {len(X_train)} / {len(X_test)}", f"- Threshold: {args.threshold}", "",
                 "| metric | value |", "| --- | --- |"]
        lines += [f"| {name} | {metrics[name]:.3f} |" for name in ("accuracy", "precision", "recall", "f1", "roc_auc")]
        lines += ["", "## Feature weights", "", "| feature | weight |", "| --- | --- |"]
        lines += [f"| {name} | {weight:+.3f} |" for name, weight in model.feature_importance()]
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote report to {args.report}")
    return 0


def cmd_predict(args) -> int:
    try:
        model = ChurnModel.load(args.model)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot load model: {exc}")
        return 2
    try:
        rows = read_csv(args.input)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot read input: {exc}")
        return 2
    if not rows:
        print(f"error: no rows in {args.input}")
        return 2

    probabilities = model.predict_proba([encode(row) for row in rows])
    output_rows = []
    for row, probability in zip(rows, probabilities):
        output_rows.append({**row, "churn_probability": round(probability, 4),
                            "churn_prediction": 1 if probability >= args.threshold else 0})
    write_csv(output_rows, args.output)
    high_risk = sum(int(row["churn_prediction"]) for row in output_rows)
    print(f"Scored {len(rows)} customers -> {args.output}")
    print(f"Predicted to churn: {high_risk} ({high_risk / len(rows):.1%})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churn", description="Customer churn prediction pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="Generate a synthetic churn dataset.")
    p.add_argument("--rows", type=int, default=3000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/churn.csv")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="Train a model and print test metrics.")
    p.add_argument("--data", default="data/churn.csv")
    p.add_argument("--model", default="models/churn_model.json")
    p.add_argument("--report", default="reports/metrics.md")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--l2", type=float, default=0.001)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Score a CSV of customers.")
    p.add_argument("--model", default="models/churn_model.json")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="predictions.csv")
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
