# Marketing Media Mix Optimization

End‑to‑end, lightweight Media Mix Modeling (MMM) project: synthetic data generation, preprocessing (Pandas by default, Spark optional),
baseline regression, optional causal DoubleML, and budget optimization with a concave response. Includes a small Streamlit dashboard.

## Project layout
```
marketing_media_mix_optimization/
├─ src/
│  ├─ generate_data.py
│  ├─ preprocess_pandas.py
│  ├─ preprocess_spark.py        # optional
│  ├─ modeling_regression.py
│  ├─ causal_dml.py              # optional (skips if `econml` not installed)
│  └─ optimize_budget.py
├─ app/
│  └─ streamlit_app.py
├─ data/                         # generated at runtime
├─ requirements.txt
└─ run.sh
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run.sh
# Artifacts:
#  - data/raw.csv
#  - data/processed_train.csv / data/processed_test.csv
#  - data/metrics.json
#  - data/optimized_budget.csv
#  - models/model.pkl
```

## Streamlit (optional)

```bash
streamlit run app/streamlit_app.py
```

## Notes
- `preprocess_spark.py` demonstrates a Spark path but is **not** used in `run.sh`.
- `causal_dml.py` will **gracefully skip** if `econml` (or `doubleml`) is not installed.
