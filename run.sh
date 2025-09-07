#!/usr/bin/env bash
set -e
python src/generate_data.py
python src/preprocess_pandas.py
python src/modeling_regression.py
python src/optimize_budget.py
echo "Done. See data/metrics.json and data/optimized_budget.csv"
