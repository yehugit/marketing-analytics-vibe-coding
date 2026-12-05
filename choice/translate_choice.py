# translate_choice.py
# Python translation of the chapter's logit and purchase-count analyses.
# Run from inside the choice folder:  python3 translate_choice.py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
import statsmodels.api as sm

brands = ["Tallow Creek", "Northmoor", "Pinebarrow", "Saltcrest"]
pu = pd.read_csv("data/purchases.csv").sort_values(["household_id", "week"], kind="stable")
pr = pd.read_csv("data/prices.csv")
hh = pd.read_csv("data/households.csv")

def build(pu, grouped=True):
    pu = pu.copy()
    if grouped:
        pu["last_brand"] = pu.groupby("household_id")["brand"].shift(1)
    else:
        pu["last_brand"] = pu["brand"].shift(1)      # crosses household boundaries
    y2 = pu[(pu.week > 52) & pu.last_brand.notna()].reset_index(drop=True)
    P = np.column_stack([y2.week.map(pr[pr.brand == b].set_index("week").price) for b in brands])
    PR = np.column_stack([y2.week.map(pr[pr.brand == b].set_index("week").promo) for b in brands])
    y = y2.brand.map({b: i for i, b in enumerate(brands)}).to_numpy()
    last = np.column_stack([(y2.last_brand == b).astype(float) for b in brands])
    v = hh.set_index("household_id").loc[y2.household_id,
        ["viewed_tallow_creek", "viewed_northmoor", "viewed_pinebarrow", "viewed_saltcrest"]].to_numpy().copy()
    v[np.arange(len(y)), y] = 1
    v[v.sum(axis=1) == 0, :] = 1
    return y, [P, PR, last], v

def fit_mnl(y, X, avail):
    n = len(y); k = len(X)
    Y = np.zeros((n, 4)); Y[np.arange(n), y] = 1
    def parts(th):
        V = np.tile(np.r_[0, th[:3]], (n, 1))
        for i in range(k):
            V = V + th[3 + i] * X[i]
        V = np.where(avail == 1, V, -np.inf)
        m = V.max(axis=1, keepdims=True)
        E = np.exp(V - m)
        return V, E / E.sum(axis=1, keepdims=True), m[:, 0] + np.log(E.sum(axis=1))
    def nll(th):
        V, Pr, lse = parts(th)
        return -(V[np.arange(n), y] - lse).sum()
    def grad(th):
        V, Pr, lse = parts(th)
        R = Y - Pr
        return -np.r_[R.sum(axis=0)[1:], [(R * x).sum() for x in X]]
    res = minimize(nll, np.zeros(3 + k), jac=grad, method="BFGS")
    return res.x

y, X, av = build(pu)
b = fit_mnl(y, X[:2], av)
print("Page-view model, Python:", np.round(b, 3))
b_last = fit_mnl(y, X, av)
print("With last purchase (groupby shift):", np.round(b_last, 3))
y_u, X_u, av_u = build(pu, grouped=False)
b_bad = fit_mnl(y_u, X_u, av_u)
print("With last purchase (shift without groupby):", np.round(b_bad, 3),
      " occasions:", len(y_u), "vs", len(y))

# Purchase counts in year 2
counts = pu[pu.week > 52].groupby("household_id").size().reindex(hh.household_id, fill_value=0).to_numpy()
mu = counts.mean()
nbm = sm.NegativeBinomial(counts, np.ones(len(counts))).fit(disp=0)
alpha = nbm.params[1]
r = 1 / alpha
print(f"statsmodels NegativeBinomial: alpha {alpha:.3f}  -> shape r = 1/alpha = {r:.3f}")
mu4 = mu * 4 / 52
p_right = r / (r + mu4)          # scipy's p is the success probability
p_wrong = mu4 / (r + mu4)        # the complement, a common slip
print(f"Four-week reach, scipy nbinom(n=r, p=r/(r+mu)): {1 - stats.nbinom.pmf(0, r, p_right):.3f}")
print(f"Four-week reach, scipy nbinom(n=r, p=mu/(r+mu)): {1 - stats.nbinom.pmf(0, r, p_wrong):.3f}")
print(f"Four-week reach, Poisson: {1 - np.exp(-mu4):.3f}")
