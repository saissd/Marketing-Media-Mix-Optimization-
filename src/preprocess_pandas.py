import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw.csv"
TRAIN = ROOT / "data" / "processed_train.csv"
TEST = ROOT / "data" / "processed_test.csv"

def adstock_series(x, alpha=0.6):
    y = np.zeros_like(x, dtype=float)
    carry = 0.0
    for i, xi in enumerate(x):
        carry = alpha*carry + xi
        y[i] = carry
    return y

def main():
    df = pd.read_csv(RAW, parse_dates=["week"])
    df = df.sort_values("week").reset_index(drop=True)

    spend_cols = [c for c in df.columns if c.startswith("spend_")]
    for c in spend_cols:
        df[f"{c}_lag1"] = df[c].shift(1).fillna(method="bfill")
        df[f"{c}_adstock"] = adstock_series(df[c].values/100_000.0, alpha=0.6)

    # Train/test split
    split_idx = int(len(df)*0.8)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    train.to_csv(TRAIN, index=False)
    test.to_csv(TEST, index=False)
    print(f"Wrote {TRAIN} and {TEST}")

if __name__ == "__main__":
    main()
