# Chapter 4: the interaction model of analysis_regression.R, translated to Python.
# Run from inside the regression/ folder: python3 translate_regression.py
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

w = pd.read_csv("data/weekly_sales.csv")
w["lp"] = np.log(w["price"] / 3.99)
w["li"] = np.log(w["income_k"] / 65)
w["log_units"] = np.log(w["units"])
w["log1p_ad"] = np.log1p(w["ad_spend"])
w["lp_display"] = w["lp"] * w["display"]

# 1. Formula interface, West as reference: should match R exactly
f = ("log_units ~ lp * display + feature + log1p_ad + li"
     " + C(region, Treatment(reference='West')) + holiday")
m1 = smf.ols(f, data=w).fit()
print("1. formula, West reference")
print(m1.params.round(4).to_string())

# 2. The translation an assistant might write: get_dummies (all four regions) + add_constant
X2 = pd.concat([w[["lp", "display", "feature", "log1p_ad", "li", "holiday", "lp_display"]],
                pd.get_dummies(w["region"], dtype=float)], axis=1)
X2 = sm.add_constant(X2)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    m2 = sm.OLS(w["log_units"], X2).fit()
print("\n2. get_dummies (no drop) + add_constant")
print(m2.params.round(4).to_string())
print("smallest eigenvalue of X'X:", "%.3g" % np.linalg.eigvalsh(X2.T @ X2).min())
print("warnings raised during fit:", len(caught))
print("South minus West from this fit:", round(m2.params["South"] - m2.params["West"], 4))

# 3. Another plausible translation: drop_first=True but no add_constant
X3 = pd.concat([w[["lp", "display", "feature", "log1p_ad", "li", "holiday", "lp_display"]],
                pd.get_dummies(w["region"], drop_first=True, dtype=float)], axis=1)
m3 = sm.OLS(w["log_units"], X3).fit()
print("\n3. get_dummies(drop_first=True), no constant")
print(m3.params.round(4).to_string())
print("R-squared reported:", round(m3.rsquared, 4), " (formula model:", round(m1.rsquared, 4), ")")

# 4. Prediction for the new store-week, confidence vs prediction interval
new = pd.DataFrame({"lp": [np.log(3.49 / 3.99)], "display": [1], "feature": [1],
                    "log1p_ad": [np.log1p(25)], "li": [np.log(70 / 65)],
                    "region": ["West"], "holiday": [0]})
sf = m1.get_prediction(new).summary_frame(alpha=0.05)
print("\n4. prediction (log scale)")
print(sf.round(4).to_string())
print("95% range for units:", np.round(np.exp(sf[["obs_ci_lower", "obs_ci_upper"]].values), 0))
