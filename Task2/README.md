# Task2 - Closed-form Regression

This task predicts a target value using the closed-form formula:

y = (a ** 2) + b

Training validates the formula on training data, and prediction applies the same formula to new data.

## Setup

```bash
cd Task2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project layout

- data/: input CSVs (train.csv, hidden_test.csv)
- src/: formula and helper utilities
- outputs/: prediction outputs
- notebooks/: exploration
- train.py: sanity check on training data
- predict.py: generate predictions for new data

## Train (sanity check)

```bash
python train.py --train-path data/train.csv
```

Common options:

- --a-col "6" (default)
- --b-col "7" (default)
- --target-col target (default)
- --tol 1e-12

## Predict

```bash
python predict.py \
  --data-path data/hidden_test.csv \
  --output-path outputs/predictions.csv
```

Optional:

- --a-col "6"
- --b-col "7"
- --output-col target

## Data format

- Input CSVs must include columns for a and b.
- Column names are treated as strings; defaults are "6" and "7".
- Training CSV also needs the target column (default: target).
- Values are cast to float before computing predictions.

