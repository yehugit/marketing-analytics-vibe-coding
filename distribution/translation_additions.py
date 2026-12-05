# Chapter 15: Python translation of the store choice and lead scoring analyses.
# Run from inside the distribution folder (after store_choice.R and lead_scoring.R):
#   python3 translation_additions.py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression

# ---- Huff model ----
obs = pd.read_csv("data/huff_trips.csv")
stores = pd.read_csv("data/huff_stores.csv")
trips = obs[stores["store"].tolist()].to_numpy()
D = np.sqrt((obs["x"].to_numpy()[:, None] - stores["x"].to_numpy()[None, :]) ** 2 +
            (obs["y"].to_numpy()[:, None] - stores["y"].to_numpy()[None, :]) ** 2)
D = np.maximum(D, 0.5)

def negll(par):
    a, lam = par
    u = a * np.log(stores["sqft"].to_numpy())[None, :] - lam * np.log(D)
    u = u - u.max(axis=1, keepdims=True)
    P = np.exp(u)
    P = P / P.sum(axis=1, keepdims=True)
    return -(trips * np.log(P)).sum()

fit = minimize(negll, x0=[1.0, 1.0], method="L-BFGS-B", bounds=[(0.01, 5), (0.01, 5)])
print("Huff: alpha %.3f, lambda %.3f (true 1.0, 2.0)" % tuple(fit.x))

# a common translation slip: distance in the denominator without the log, i.e. exp(-lambda * d)
def negll_exp(par):
    a, lam = par
    u = a * np.log(stores["sqft"].to_numpy())[None, :] - lam * D
    u = u - u.max(axis=1, keepdims=True)
    P = np.exp(u)
    P = P / P.sum(axis=1, keepdims=True)
    return -(trips * np.log(P)).sum()
fit_e = minimize(negll_exp, x0=[1.0, 1.0], method="L-BFGS-B", bounds=[(0.01, 5), (0.01, 5)])
print("Exponential-decay version: alpha %.3f, decay %.3f per mile (log-likelihood %.1f vs %.1f)"
      % (fit_e.x[0], fit_e.x[1], -fit_e.fun, -fit.fun))

# new-store forecast under each fitted model (same tracts and spending as store_choice.R)
hh = obs["hh"].to_numpy(); spend = hh * 1200
new = pd.DataFrame({"store": ["Own: Millbrook (new)"], "x": [11], "y": [14], "sqft": [35], "own": [True]})
s2 = pd.concat([stores, new], ignore_index=True)
D2 = np.maximum(np.sqrt((obs["x"].to_numpy()[:, None] - s2["x"].to_numpy()[None, :]) ** 2 +
                        (obs["y"].to_numpy()[:, None] - s2["y"].to_numpy()[None, :]) ** 2), 0.5)
def shares(s, Dm, a, lam, form):
    dist_term = np.log(Dm) if form == "power" else Dm
    u = a * np.log(s["sqft"].to_numpy())[None, :] - lam * dist_term
    u = u - u.max(axis=1, keepdims=True); P = np.exp(u); return P / P.sum(axis=1, keepdims=True)
def net_gain(a, lam, form):
    own1 = stores["own"].to_numpy(); own2 = s2["own"].to_numpy()
    before = (shares(stores, D, a, lam, form) * spend[:, None]).sum(axis=0)
    after = (shares(s2, D2, a, lam, form) * spend[:, None]).sum(axis=0)
    return after[-1] / 1e6, (after[own2].sum() - before[own1].sum()) / 1e6
print("New store sales and net gain ($M): power %.2f, %.2f; exponential %.2f, %.2f"
      % (net_gain(*fit.x, "power") + net_gain(*fit_e.x, "exp")))

# ---- lead scoring ----
leads = pd.read_csv("data/leads.csv")
train = leads[leads["arrival"] <= 18].copy()
train["log_emp"] = np.log(train["employees"])
m = smf.logit("won ~ log_emp + fit_industry + web_visits + contacts + C(source)", data=train).fit(disp=0)
X = pd.get_dummies(train[["log_emp", "fit_industry", "web_visits", "contacts", "source"]],
                   columns=["source"], drop_first=True).astype(float)
sk = LogisticRegression(max_iter=5000).fit(X, train["won"])          # default: L2 penalty, C = 1
sk_none = LogisticRegression(penalty=None, max_iter=5000).fit(X, train["won"])
names = ["log_emp", "fit_industry", "web_visits", "contacts"]
idx = [list(X.columns).index(v) for v in names]
out = pd.DataFrame({"true": [0.35, 0.9, 0.12, 0.45],
                    "statsmodels": m.params[names].round(3).values,
                    "sklearn_default": np.round(sk.coef_[0][idx], 3),
                    "sklearn_no_penalty": np.round(sk_none.coef_[0][idx], 3)}, index=names)
print(out)
