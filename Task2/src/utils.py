import json
from pathlib import Path

import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str)
    return df


def require_column(df: pd.DataFrame, col: str, where: str) -> None:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in {where}")

