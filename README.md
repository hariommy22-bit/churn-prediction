# churn-prediction

![CI](https://github.com/hariommy22-bit/churn-prediction/actions/workflows/ci.yml/badge.svg)

An end-to-end customer churn pipeline in pure Python: generate data, train a
model, check test metrics, save the model as JSON and score new customers.
No dependencies, no pickle files.

## Pipeline

```
generate  ->  data CSV  ->  features  ->  logistic regression  ->  model JSON
                                              |
                                              v
                                   metrics report (markdown)
                                              |
                                              v
                            predict  ->  scored customers CSV
```

## Quickstart

Requires Python 3.10 or newer. Nothing to install.

```bash
# 1. Make a reproducible synthetic dataset (3,000 customers)
python -m churn generate --rows 3000 --out data/churn.csv

# 2. Train, evaluate and write a report
python -m churn train --data data/churn.csv --model models/churn_model.json --report reports/metrics.md

# 3. Score customers
python -m churn predict --model models/churn_model.json --input data/churn.csv --output predictions.csv
```

Example training output on 3,000 generated rows:

| metric | value |
| --- | --- |
| accuracy | 0.758 |
| precision | 0.713 |
| recall | 0.610 |
| f1 | 0.657 |
| roc_auc | 0.831 |

Top features learned by the model: `monthly_charges` (+), `tenure_months` (-),
`late_payments` (+), `support_calls` (+), `contract_two_year` (-).

## What is inside

- **`churn/data.py`** makes a realistic synthetic telco table. Each customer
  gets a churn label from a known probability rule, so you can check that the
  model finds the right signals. About 40% of customers churn.
- **`churn/features.py`** encodes numeric columns plus one-hot contract type.
- **`churn/model.py`** is logistic regression trained with gradient descent on
  standardised features. Metrics: accuracy, precision, recall, F1, ROC AUC.
  Models save to plain JSON and refuse to load if the feature list changed.
- **`churn/cli.py`** exposes `generate`, `train` and `predict`, with a threshold
  option when recall matters more than precision.

## Input columns for prediction

`customer_id, tenure_months, monthly_charges, support_calls, late_payments, has_online_security, contract_type`

`contract_type` is one of `month-to-month`, `one_year`, `two_year`.
The `churn` column is optional in prediction input.

## Project layout

```
churn/
  data.py       synthetic data, CSV read and write
  features.py   feature encoding
  model.py      model, metrics, JSON save and load
  cli.py        generate / train / predict
tests/          unit tests
```

## License

MIT
