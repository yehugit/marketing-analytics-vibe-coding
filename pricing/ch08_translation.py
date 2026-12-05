# Chapter 8: the same analyses in Python. Run from the ch08 folder.
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.optimize import minimize, minimize_scalar

d = pd.read_csv("data/cobbleford_weekly.csv")

# log-log demand with temperature (formula interface adds the intercept)
ll = smf.ols("np.log(units) ~ np.log(price) + temp_f", data=d).fit()
print("Formula log-log elasticity:", round(ll.params["np.log(price)"], 4))

# the same model with the array interface and no add_constant()
X = d[["price", "temp_f"]].copy()
X["price"] = np.log(X["price"])
no_const = sm.OLS(np.log(d["units"]), X).fit()
print("sm.OLS without constant, elasticity:", round(no_const.params["price"], 4))
with_const = sm.OLS(np.log(d["units"]), sm.add_constant(X)).fit()
print("sm.OLS with add_constant, elasticity:", round(with_const.params["price"], 4))

# cost-driven price changes, two steps
s1 = smf.ols("np.log(price) ~ np.log(unit_cost) + temp_f", data=d).fit()
d["log_price_from_cost"] = s1.fittedvalues
s2 = smf.ols("np.log(units) ~ log_price_from_cost + temp_f", data=d).fit()
e = s2.params["log_price_from_cost"]
c_bar = d["unit_cost"].mean()
print("Cost-driven elasticity:", round(e, 4), " best price:", round(c_bar * e / (e + 1), 3))

# ice cream maker: demand with a step at $100, then the best price
m = pd.read_csv("data/maker_price_test.csv")
m["at_or_above_100"] = (m["price"] >= 100).astype(int)
k = smf.ols("units ~ price + at_or_above_100", data=m).fit().params
def maker_profit(p, pod=0.0):
    p = float(np.atleast_1d(p)[0])
    q = max(k["Intercept"] + k["price"] * p + k["at_or_above_100"] * (p >= 100), 0.0)
    return (p - 75 + pod) * q
neg = lambda p: -maker_profit(p)
r1 = minimize(neg, x0=[89.99])                       # default method (BFGS)
print("minimize from 89.99:", round(r1.x[0], 2), " profit", round(-r1.fun))
r2 = minimize_scalar(neg, bounds=(60, 160), method="bounded")
print("minimize_scalar bounded 60-160:", round(r2.x, 3), " profit", round(-r2.fun))
grid = np.arange(60, 160.001, 0.01)
prof = np.array([maker_profit(p) for p in grid])
print("grid best:", round(grid[prof.argmax()], 2), " profit", round(prof.max()))
r3 = minimize_scalar(lambda p: -maker_profit(p, 120), bounds=(40, 160), method="bounded")
print("tie-in best price:", round(r3.x, 2), " total profit", round(-r3.fun))
