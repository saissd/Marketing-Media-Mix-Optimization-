import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed_train.csv"
TEST = ROOT / "data" / "processed_test.csv"
MODELDIR = ROOT / "models"
MODELDIR.mkdir(exist_ok=True)

def features_and_target(df: pd.DataFrame):
    y = df["sales"].values
    X_cols = [c for c in df.columns if c.startswith("spend_")]
    # keep lags & adstock as features
    X_cols = [c for c in df.columns if c.startswith("spend_")] + ["promo", "holiday"]
    # drop raw baseline leakage
    if "baseline" in df.columns:
        pass  # we do not include it as a feature
    X = df[X_cols].copy()
    return X, y, X_cols

def evaluate(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    nd = np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1e-8))
    return {"rmse": float(rmse), "r2": float(r2), "normalized_deviation": float(nd)}

def main():
    train = pd.read_csv(TRAIN, parse_dates=["week"])
    test = pd.read_csv(TEST, parse_dates=["week"])

    Xtr, ytr, cols = features_and_target(train)
    Xte, yte, _ = features_and_target(test)

    # Simple numeric pipeline
    preproc = ColumnTransformer([("num", StandardScaler(), cols)], remainder="drop")
    model = RidgeCV(alphas=np.logspace(-3, 3, 21))
    pipe = Pipeline(steps=[("prep", preproc), ("model", model)])
    pipe.fit(Xtr, ytr)

    pred_tr = pipe.predict(Xtr)
    pred_te = pipe.predict(Xte)
    m_tr = evaluate(ytr, pred_tr)
    m_te = evaluate(yte, pred_te)

    # ROI proxy via one-at-a-time marginal effect around test mean spend
    # NOTE: This is a rough heuristic for demo purposes.
    base = Xte.mean(axis=0)
    base_pred = float(pipe.predict(pd.DataFrame([base]))[0])
    roi = {}
    for c in [c for c in cols if c.startswith("spend_") and ("lag" not in c) and ("adstock" not in c)]:
        bump = base.copy()
        delta = max(1000.0, 0.01*max(1.0, base[c]))  # add small spend delta
        bump[c] = base[c] + delta
        bump_pred = float(pipe.predict(pd.DataFrame([bump]))[0])
        incr = max(0.0, bump_pred - base_pred)
        roi[c] = float(incr / delta)  # sales per extra $

    metrics = {
        "train": m_tr,
        "test": m_te,
        "roi_proxy": roi,
        "features": cols,
    }

    with open(ROOT / "data" / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(pipe, MODELDIR / "model.pkl")
    print("Saved metrics.json and models/model.pkl")

if __name__ == "__main__":
    main()
