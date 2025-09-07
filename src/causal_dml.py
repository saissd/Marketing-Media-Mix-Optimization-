import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed_train.csv"
TEST = ROOT / "data" / "processed_test.csv"

def main():
    try:
        from econml.dml import LinearDML
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LassoCV
    except Exception as e:
        print("econml not installed; skipping causal_dml:", e)
        return

    train = pd.read_csv(TRAIN, parse_dates=["week"])
    test = pd.read_csv(TEST, parse_dates=["week"])

    # Example: treat 'spend_search' as treatment, others as controls
    if "spend_search" not in train.columns:
        print("No spend_search column; skipping causal_dml.")
        return

    y = train["sales"].values
    T = train[["spend_search"]].values
    controls = [c for c in train.columns if c.startswith("spend_") and c != "spend_search"] + ["promo", "holiday"]
    X = train[controls].values

    est = LinearDML(model_y=RandomForestRegressor(n_estimators=200, min_samples_leaf=10),
                    model_t=LassoCV(cv=3), discrete_treatment=False, random_state=42)
    est.fit(y, T, X=X)
    te = est.effect(test[controls].values)
    print("Average Treatment Effect of search spend on sales (per unit):", np.mean(te))

if __name__ == "__main__":
    main()
