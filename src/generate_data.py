import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw.csv"
np.random.seed(42)

# Config
weeks = 156  # 3 years weekly
channels = ["tv", "social", "search", "display", "email"]
base_budget = np.array([120_000, 60_000, 80_000, 40_000, 20_000], dtype=float)

# Generate seasonal + trend demand signal
t = np.arange(weeks)
season = 1.0 + 0.2*np.sin(2*np.pi*t/52.0)
trend = 1.0 + 0.001*t
noise = np.random.normal(0, 0.05, size=weeks)
baseline_demand = 1000*season*trend*(1+noise)

# Weekly spend with some noise and occasional shocks
spend = np.vstack([
    base_budget[i]*(1 + 0.15*np.sin(2*np.pi*(t+i*7)/52.0) + 0.25*np.random.randn(weeks))
    for i in range(len(channels))
]).T
spend = np.clip(spend, 0, None)

# Adstock (geometric decay) + saturation (Hill function)
def adstock(x, alpha=0.6):
    y = np.zeros_like(x)
    carry = 0.0
    for i, xi in enumerate(x):
        carry = alpha*carry + xi
        y[i] = carry
    return y

def saturation(x, k=2.0, s=0.5):
    # Hill-type: y = k * x / (x + s)
    return k * x / (x + s + 1e-8)

channel_effects = []
for j in range(len(channels)):
    a = adstock(spend[:, j]/100_000.0, alpha=0.6 - 0.1*j/len(channels))
    sat = saturation(a, k=0.8 + 0.4*np.random.rand(), s=0.3 + 0.3*np.random.rand())
    channel_effects.append(sat)

channel_effects = np.vstack(channel_effects).T

# True sales: baseline + sum of channel effects + promo + holiday shocks
promo = (np.random.rand(weeks) < 0.10).astype(float)
holidays = ((t % 52) == 51).astype(float)  # last week of year
sales = baseline_demand*(1 + 0.15*promo + 0.12*holidays) + 5000*channel_effects.sum(axis=1)

df = pd.DataFrame({
    "week": pd.date_range("2021-01-04", periods=weeks, freq="W-MON"),
    "promo": promo,
    "holiday": holidays,
    "baseline": baseline_demand,
    "sales": sales,
})
for i, ch in enumerate(channels):
    df[f"spend_{ch}"] = spend[:, i]

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print(f"Wrote {OUT}")
