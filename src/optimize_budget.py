import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "data" / "metrics.json"
OUT = ROOT / "data" / "optimized_budget.csv"

# Concave response curve per channel: y = a*(1 - exp(-b*spend))
# We'll derive 'a' from current contribution and 'b' from roi_proxy scale
def main():
    with open(METRICS, "r") as f:
        metrics = json.load(f)
    roi = metrics["roi_proxy"]
    channels = list(roi.keys())
    if not channels:
        print("No channels found for optimization; aborting.")
        return

    # baseline spend guess (arbitrary)
    base_spend = np.array([50_000.0]*len(channels))
    total_budget = float(base_spend.sum())  # keep same total for demonstration

    # set parameters
    # scale 'b' with roi; set 'a' as potential max contribution per channel
    b = np.array([max(1e-8, v)*1e-3 for v in roi.values()])
    a = np.array([20000 + 10000*i for i in range(len(channels))], dtype=float)  # arbitrary increasing caps

    def total_gain(x):
        # negative for minimizer
        return -np.sum(a*(1 - np.exp(-b*x)))

    cons = ({"type": "eq", "fun": lambda x: np.sum(x) - total_budget},)
    bounds = [(0.0, 200_000.0) for _ in channels]

    x0 = base_spend.copy()
    res = minimize(total_gain, x0, bounds=bounds, constraints=cons, method="SLSQP", options={"maxiter": 200})
    if not res.success:
        print("Optimizer did not converge:", res.message)

    best = res.x if res.success else x0
    df = pd.DataFrame({"channel": channels, "optimized_spend": best})
    OUT.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT}")

if __name__ == "__main__":
    main()
