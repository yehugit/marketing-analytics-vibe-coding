# Chapter 3: the ad stock estimation of ch03_adstock_estimate.R, translated to Python.
# Three versions: a faithful translation and two translations an assistant
# might plausibly write, each with one silent difference.
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

d = pd.read_csv("data/mossgrove_weekly.csv")
grid = np.round(np.arange(0, 0.951, 0.01), 2)
MARGIN = 0.35

def adstock_loop(spend, lam):
    stock = np.zeros(len(spend))
    stock[0] = spend[0]
    for t in range(1, len(spend)):
        stock[t] = spend[t] + lam * stock[t - 1]
    return stock

def adstock_ewm(spend, lam):
    # pandas exponentially weighted mean with its default settings
    return pd.Series(spend).ewm(alpha=1 - lam).mean().to_numpy()

def fit(adstock_fn, use_formula=True):
    best = None
    for lam in grid:
        x = adstock_fn(d["spend"].to_numpy(dtype=float), lam)
        if use_formula:
            m = smf.ols("sales ~ adstock + holiday", data=d.assign(adstock=x)).fit()
        else:
            X = np.column_stack([x, d["holiday"]])   # no constant added
            m = sm.OLS(d["sales"], X).fit()
        if best is None or m.ssr < best[1]:
            best = (lam, m.ssr, m)
    lam, _, m = best
    beta = m.params.iloc[1] if use_formula else m.params.iloc[0]
    per_dollar = beta / (1 - lam)
    return lam, beta, per_dollar, per_dollar * MARGIN - 1

rows = {
    "faithful (loop, formula with intercept)": fit(adstock_loop, True),
    "sm.OLS without add_constant": fit(adstock_loop, False),
    "pandas ewm with default settings": fit(adstock_ewm, True),
}
out = pd.DataFrame(rows, index=["lambda", "beta", "sales_per_dollar", "roi"]).T
print(out.round(3).to_string())

# Why the ewm version differs: with adjust=True, ewm divides by the sum of the
# weights, so it is an average of past spending, not an accumulated stock.
s = np.array([100.0, 100.0, 0, 0])
print("\nSpending of 100 in weeks 1 and 2, lambda = 0.5")
print("loop:               ", adstock_loop(s, 0.5))
print("ewm default:        ", adstock_ewm(s, 0.5).round(2))
print("ewm adjust=False:   ", pd.Series(s).ewm(alpha=0.5, adjust=False).mean().to_numpy())

# Break-even click-through rate with scipy, for comparison with uniroot in R
from scipy.optimize import brentq
def roi(ctr, impressions=2_000_000, price_per_k=6.0, cvr=0.035, profit=22.0):
    cost = impressions / 1000 * price_per_k
    return (impressions * ctr * cvr * profit - cost) / cost
print("\nBreak-even click-through rate (brentq): %.4f%%" % (100 * brentq(roi, 0, 0.05)))
