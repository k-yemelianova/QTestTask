import pandas as pd

DEFAULT_A_COL = "6"
DEFAULT_B_COL = "7"


def predict(df: pd.DataFrame, a_col: str = DEFAULT_A_COL, b_col: str = DEFAULT_B_COL) -> pd.Series:
    """
    Closed-form prediction:
        y = (a ** 2) + b
    """
    a = df[a_col].astype(float)
    b = df[b_col].astype(float)
    return (a ** 2) + b
