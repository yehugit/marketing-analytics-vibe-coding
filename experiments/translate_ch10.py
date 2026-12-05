# Chapter 10: the same tests in Python, with Python's defaults.
# Run from this folder: python3 translate_ch10.py
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

# Store promotion test: difference in store-level changes
st = pd.read_csv("data/store_promotion.csv")
st["change"] = st["units_during"] - st["units_before"]
t_chg = st.loc[st.promo == 1, "change"].to_numpy()
c_chg = st.loc[st.promo == 0, "change"].to_numpy()
lift = t_chg.mean() - c_chg.mean()
res_default = stats.ttest_ind(t_chg, c_chg)                  # equal variances assumed
res_welch = stats.ttest_ind(t_chg, c_chg, equal_var=False)   # matches R's default
print(f"Store lift estimate: {lift:.2f}")
print(f"scipy default (equal variances): t = {res_default.statistic:.3f}, p = {res_default.pvalue:.2e}")
print(f"scipy equal_var=False (Welch):   t = {res_welch.statistic:.3f}, p = {res_welch.pvalue:.2e}")
ci_d = res_default.confidence_interval(0.95)
ci_w = res_welch.confidence_interval(0.95)
print(f"95% CI default: {ci_d.low:.2f} to {ci_d.high:.2f}; Welch: {ci_w.low:.2f} to {ci_w.high:.2f}")

# Coupon test: two-proportion test
cp = pd.read_csv("data/coupon_test.csv")
g = cp.groupby("coupon")["bought"].agg(["sum", "count"])
count = np.array([g.loc[1, "sum"], g.loc[0, "sum"]])
nobs = np.array([g.loc[1, "count"], g.loc[0, "count"]])
z, p = proportions_ztest(count, nobs)       # no continuity correction
print(f"Coupon lift: {100 * (count[0] / nobs[0] - count[1] / nobs[1]):.2f} points")
print(f"statsmodels proportions_ztest: z = {z:.3f}, p = {p:.2e}")
chi2, p_cc, _, _ = stats.chi2_contingency(
    np.array([count, nobs - count]).T, correction=True)
print(f"scipy chi2_contingency (correction=True, like R prop.test): p = {p_cc:.2e}")

# Checkout test at day 6, the day the manager stopped
ck = pd.read_csv("data/checkout_test.csv").iloc[:6]
cnt = np.array([ck.orders_b.sum(), ck.orders_a.sum()])
nob = np.array([ck.visitors_b.sum(), ck.visitors_a.sum()])
z6, p6 = proportions_ztest(cnt, nob)
_, p6_cc, _, _ = stats.chi2_contingency(np.array([cnt, nob - cnt]).T, correction=True)
print(f"Checkout day 6: statsmodels p = {p6:.4f}; with continuity correction p = {p6_cc:.4f}")

# Sample ratio check on the product page test
pp = pd.read_csv("data/product_page_test.csv")
counts = pp.group.value_counts().sort_index().to_numpy()
chi, p_srm = stats.chisquare(counts)
print(f"Sample ratio check: counts {counts}, p = {p_srm:.2e}")

# The 20 region-by-age cells: how many cross p < 0.05 under each default?
rows = []
for (reg, age), d in cp.groupby(["region", "age_group"]):
    gg = d.groupby("coupon")["bought"].agg(["sum", "count"])
    c = np.array([gg.loc[1, "sum"], gg.loc[0, "sum"]])
    n = np.array([gg.loc[1, "count"], gg.loc[0, "count"]])
    _, p_nc = proportions_ztest(c, n)
    _, p_c, _, _ = stats.chi2_contingency(np.array([c, n - c]).T, correction=True)
    rows.append((reg, age, p_nc, p_c))
cells = pd.DataFrame(rows, columns=["region", "age_group", "p_no_correction", "p_correction"])
print("Cells with p < 0.05 without correction:", int((cells.p_no_correction < 0.05).sum()))
print("Cells with p < 0.05 with correction:   ", int((cells.p_correction < 0.05).sum()))
print(cells.sort_values("p_correction").head(6).round(4).to_string(index=False))
