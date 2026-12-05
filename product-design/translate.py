# Same pooled conjoint model in Python: a faithful translation and a tempting shortcut.
# Run from this folder: python3 translate.py
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

cbc = pd.read_csv("data/cbc_choices.csv")
cbc["price_usd"] = cbc["price"].str.replace("[$,]", "", regex=True).astype(float)
X = pd.DataFrame({
    "rivetta": (cbc.brand == "Rivetta").astype(float), "corwin": (cbc.brand == "Corwin").astype(float),
    "range70": (cbc.range == 70).astype(float), "range100": (cbc.range == 100).astype(float),
    "middrive": (cbc.motor == "Mid-drive").astype(float), "light": (cbc.weight == 50).astype(float),
    "price100": cbc.price_usd / 100})
Xv, y = X.to_numpy(), cbc.chosen.to_numpy()
task = (cbc.resp.astype(str) + "_" + cbc.task.astype(str)).to_numpy()
codes = pd.factorize(task)[0]

def neg_ll(b):
    v = Xv @ b
    vmax = np.zeros(codes.max() + 1); np.maximum.at(vmax, codes, v)
    ev = np.exp(v - vmax[codes])
    den = np.bincount(codes, weights=ev)
    return -np.sum(np.log(ev[y == 1] / den[codes][y == 1]))

faithful = minimize(neg_ll, np.zeros(X.shape[1]), method="BFGS").x

# Shortcut an assistant might write: treat each row as a yes/no outcome
shortcut = LogisticRegression(max_iter=2000).fit(Xv, y)          # default: L2 penalty, C = 1
out = pd.DataFrame({"term": X.columns, "faithful_scipy": faithful.round(3),
                    "binary_sklearn": shortcut.coef_[0].round(3)})
out["wtp_range100_faithful"] = np.nan
print(out.drop(columns="wtp_range100_faithful").to_string(index=False))
w = lambda b: -b[3] / b[6] * 100
print(f"WTP 100 vs 40 miles: faithful ${w(faithful):.0f}, binary shortcut ${w(shortcut.coef_[0]):.0f}")

# pandas get_dummies on the price labels: which level becomes the base?
d = pd.get_dummies(cbc["price"], prefix="price", drop_first=True)
print("pandas price dummies kept:", list(d.columns), "(dropped:", sorted(cbc.price.unique())[0], ")")

# Market simulator with each set of coefficients (base market of the chapter)
mk = pd.DataFrame({"rivetta": [0, 1, 0], "corwin": [0, 0, 1], "range70": [1, 0, 0], "range100": [0, 1, 0],
                   "middrive": [1, 0, 0], "light": [0, 1, 0], "price100": [15, 24, 9]}).to_numpy(float)
def shares(b):
    v = mk @ b; e = np.exp(v - v.max()); return 100 * e / e.sum()
print("Base-market shares, faithful:", shares(faithful).round(1))
print("Base-market shares, binary shortcut:", shares(shortcut.coef_[0]).round(1))
