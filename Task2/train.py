import argparse

import numpy as np

from src.formula import predict, DEFAULT_A_COL, DEFAULT_B_COL
from src.utils import load_csv, require_column


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify closed-form solution.")
    p.add_argument("--train-path", required=True, help="Path to train.csv")
    p.add_argument("--target-col", default="target", help="Target column (default: target)")
    p.add_argument("--a-col", default=DEFAULT_A_COL, help='Column "a" (default: "6")')
    p.add_argument("--b-col", default=DEFAULT_B_COL, help='Column "b" (default: "7")')
    p.add_argument("--tol", type=float, default=1e-12, help="Allowed max abs error (float rounding, default: 1e-12)")
    return p.parse_args()


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate_fit(y: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    r = compute_rmse(y, y_pred)
    max_abs = float(np.max(np.abs(y - y_pred)))
    return r, max_abs


def enforce_tolerance(y: np.ndarray, y_pred: np.ndarray, max_abs: float, tol: float) -> None:
    if max_abs <= tol:
        return

    worst = int(np.argmax(np.abs(y - y_pred)))
    raise ValueError(
        f"Sanity check failed: max_abs_error={max_abs:.3e} > tol={tol:.3e}. "
        f"Worst row={worst}, y={y[worst]}, y_pred={y_pred[worst]}"
    )


def main() -> None:
    args = parse_args()

    a_col, b_col, target_col = args.a_col, args.b_col, args.target_col

    df = load_csv(args.train_path)
    require_column(df, a_col, "input CSV")
    require_column(df, b_col, "input CSV")
    require_column(df, target_col, "input CSV")

    y = df[target_col].astype(float).to_numpy()
    y_pred = predict(df, a_col=a_col, b_col=b_col).to_numpy(dtype=float)

    r, max_abs = evaluate_fit(y, y_pred)
    enforce_tolerance(y, y_pred, max_abs, args.tol)

    print("OK")
    print("RMSE (train):", r)
    print("Max abs error (train):", max_abs)


if __name__ == "__main__":
    main()
