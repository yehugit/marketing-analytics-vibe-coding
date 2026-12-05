# Chapter 21: the season mix model (no priors) translated to Python.
# Run from inside the capstone folder: python3 translate_capstone.py
import numpy as np, pandas as pd
from scipy.optimize import minimize

d = pd.read_csv("data/larchmont_weekly.csv")
woy = ((d["week"] - 1) % 52) + 1
sin52, cos52 = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)

def adstock(x, lam):
    a = np.zeros(len(x)); a[0] = x[0]
    for t in range(1, len(x)):
        a[t] = x[t] + lam * a[t - 1]
    return a

def components(p):
    lam = 1 / (1 + np.exp(-p[5]))
    b = np.exp(p[6::2]); K = np.exp(p[7::2])
    base = p[0] + p[1] * sin52 + p[2] * cos52 + p[3] * d["holiday"] + p[4] * d["price"]
    xs = [adstock(d["tv"].to_numpy(), lam), d["search"], d["social"], d["display"]]
    return base, [b[i] * x / (x + K[i]) for i, x in enumerate(xs)]

def sse(p):
    base, ch = components(p)
    return float(np.sum((d["sales"] - base - sum(ch)) ** 2))

p0 = np.array([d["sales"].mean(), 0, 0, 100, -50, 0.0,
               np.log(300), np.log(150), np.log(100), np.log(60),
               np.log(150), np.log(80), np.log(100), np.log(80)])
m = [np.mean(adstock(d["tv"].to_numpy(), 0.6)), d["search"].mean(), d["social"].mean(), d["display"].mean()]
bounds = [(None, None)] * 5 + [(np.log(0.01 / 0.99), np.log(0.95 / 0.05))]
for mi in m:
    bounds += [(np.log(1), np.log(3000)), (np.log(0.25 * mi), np.log(4 * mi))]

spend = d[["tv", "search", "social", "display"]].sum().to_numpy()
def per_dollar(p):
    _, ch = components(p)
    return np.array([c.sum() for c in ch]) / spend

def report(label, res):
    lam = 1 / (1 + np.exp(-res.x[5]))
    r2 = 1 - res.fun / np.sum((d["sales"] - d["sales"].mean()) ** 2)
    print(f"{label:34s} R2 {r2:.3f} carryover {lam:.2f} per dollar", np.round(per_dollar(res.x), 2))

# 1. Faithful translation: bounded L-BFGS-B, several starts, keep the best
rng = np.random.default_rng(1)
best = None
for s in range(5):
    start = p0.copy()
    if s > 0:
        start[5:] += rng.normal(0, 0.5, 9)
    r = minimize(lambda p: sse(p) / (2 * 35 ** 2), start, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 5000})
    if best is None or r.fun < best.fun:
        best = r
best.fun = sse(best.x)
report("Bounded, 5 starts (faithful)", best)

# 2. The assistant's quick version: minimize() with its defaults (BFGS, no bounds, one start)
r2_ = minimize(sse, p0)
report("Default minimize, no bounds", r2_)
lam = 1 / (1 + np.exp(-r2_.x[5]))
print("   K values:", np.round(np.exp(r2_.x[7::2]), 1), " converged:", r2_.success, "-", r2_.message)
