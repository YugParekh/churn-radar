from pathlib import Path
import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "telco.csv"


def load_customers(path=DEFAULT_PATH):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["Churn"])


def split_xy(df):
    return df.drop(columns=["customerID", "churn"]), df["churn"]
