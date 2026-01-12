import argparse
from pathlib import Path

import pandas as pd

from src.formula import predict, DEFAULT_A_COL, DEFAULT_B_COL
from src.utils import load_csv, require_column


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict using model.")
    p.add_argument("--data-path", required=True, help="Path to hidden_test.csv")
    p.add_argument("--output-path", required=True, help="Where to write predictions.csv")
    p.add_argument("--a-col", default=DEFAULT_A_COL, help='Column "a" (default: "6")')
    p.add_argument("--b-col", default=DEFAULT_B_COL, help='Column "b" (default: "7")')
    p.add_argument("--output-col", default="target", help="Output column name (default: target)")
    return p.parse_args()


def save_predictions(path: str, preds, col_name: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({col_name: preds}).to_csv(out_path, index=False)
    return out_path


def main() -> None:
    args = parse_args()

    a_col, b_col = args.a_col, args.b_col

    df = load_csv(args.data_path)
    require_column(df, a_col, "input CSV")
    require_column(df, b_col, "input CSV")

    preds = predict(df, a_col=a_col, b_col=b_col)

    out_path = save_predictions(args.output_path, preds, args.output_col)
    print("Wrote predictions:", out_path)


if __name__ == "__main__":
    main()
