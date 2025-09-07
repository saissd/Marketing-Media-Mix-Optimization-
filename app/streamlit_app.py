import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.title("Marketing Media Mix Optimization")

st.header("Model Metrics")
metrics_path = ROOT / "data" / "metrics.json"
if metrics_path.exists():
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    st.json(metrics)
else:
    st.warning("Run the pipeline first to generate metrics.json")

st.header("Optimized Budget")
opt_path = ROOT / "data" / "optimized_budget.csv"
if opt_path.exists():
    df = pd.read_csv(opt_path)
    st.dataframe(df)
else:
    st.info("Run optimization to see results.")
