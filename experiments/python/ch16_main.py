# Chapter 16: Did It Work? Main analyses in Python.
# Cobblemere Supply is a fictional retailer; all data are simulated.
# Run from inside the experiments folder: python3 python/ch16_main.py
# Writes figures/fig16_1_peeking_py.png, figures/fig16_2_cells_py.png and
# figures/fig16_3_regret_py.png.
# The bandit and monitoring simulations take a few minutes.
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (confint_proportions_2indep, proportion_effectsize,
                                          proportions_ztest)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 100)


def hr(title):
    print(f"\n==== {title} ====")


# ---------------------------------------------------------------
hr("1. Stratified random assignment of 120 stores")
stores = pd.read_csv("data/store_promotion.csv")[["store_id", "size"]]
rng = np.random.default_rng(1003)
stores["promo"] = 0
for s in ["small", "medium", "large"]:
    idx = stores.index[stores["size"] == s]
    pick = rng.choice(idx, size=round(len(idx) / 3), replace=False)
    stores.loc[pick, "promo"] = 1
print(pd.crosstab(stores["size"], stores["promo"]))

# ---------------------------------------------------------------
hr("2. Sample size and power")
h = proportion_effectsize(0.0352, 0.032)
n_10 = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.80)
h5 = proportion_effectsize(0.0336, 0.032)
n_5 = NormalIndPower().solve_power(effect_size=h5, alpha=0.05, power=0.80)
print(f"Per group for 3.2% -> 3.52%: {n_10:.0f} visitors")
print(f"Per group for 3.2% -> 3.36%: {n_5:.0f} visitors")
print(f"Days at 4,000 per group per day: {n_10 / 4000:.1f} and {n_5 / 4000:.1f}")

rng = np.random.default_rng(2011)


def sim_power(n, p1, p2, reps=2000):
    y1 = rng.binomial(n, p1, reps)
    y2 = rng.binomial(n, p2, reps)
    pooled = (y1 + y2) / (2 * n)
    z = (y2 - y1) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
    return np.mean(2 * stats.norm.sf(np.abs(z)) < 0.05)


n80 = int(np.ceil(n_10))
print(f"Simulated power at n = {n80}: {sim_power(n80, 0.032, 0.0352):.3f}")
print(f"Simulated power at n = {round(n80 / 2)}: {sim_power(round(n80 / 2), 0.032, 0.0352):.3f}")
print(f"Simulated false positive rate at n = {n80}, no effect: "
      f"{sim_power(n80, 0.032, 0.032):.3f}")

# ---------------------------------------------------------------
hr("3. Checkout test after 28 days")
z, p = proportions_ztest([3573, 3516], [111749, 111849])
low, high = confint_proportions_2indep(3573, 111749, 3516, 111849, method="wald")
print(f"Rates: new {100 * 3573 / 111749:.3f}%, old {100 * 3516 / 111849:.3f}%")
print(f"z = {z:.3f}, p = {p:.4f}")
print(f"95% CI for the difference: {100 * low:.3f} to {100 * high:.3f} points")

# ---------------------------------------------------------------
hr("4. Product page test: the naive analysis")
pp = pd.read_csv("data/product_page_test.csv")
tab = pp.groupby("group").agg(visitors=("converted", "size"), orders=("converted", "sum"),
                              rate=("converted", "mean"))
tab["rate"] = (100 * tab["rate"]).round(3)
print(tab)
t, c = tab.loc["new_page"], tab.loc["control"]
z, p = proportions_ztest([t.orders, c.orders], [t.visitors, c.visitors])
low, high = confint_proportions_2indep(t.orders, t.visitors, c.orders, c.visitors, method="wald")
print(f"Lift {t.rate - c.rate:.3f} points, p = {p:.4f}, 95% CI {100 * low:.3f} to {100 * high:.3f} points")

hr("5. Sample ratio check")
chi, p_srm = stats.chisquare([c.visitors, t.visitors])
print(f"Visitors {c.visitors:.0f} vs {t.visitors:.0f}; share in new page "
      f"{t.visitors / (t.visitors + c.visitors):.4f}; chi-square p = {p_srm:.2e}")

hr("6. Balance check")
print(pp.groupby("group").agg(old_app_share=("old_app", "mean"),
                              mean_prior_orders=("prior_orders", "mean"))
      .round({"old_app_share": 4, "mean_prior_orders": 3}))

hr("7. Current-app visitors only")
pn = pp[pp["old_app"] == 0]
tabn = pn.groupby("group").agg(visitors=("converted", "size"), orders=("converted", "sum"),
                               rate=("converted", "mean"))
tabn["rate"] = (100 * tabn["rate"]).round(3)
print(tabn)
t, c = tabn.loc["new_page"], tabn.loc["control"]
print(f"Ratio check among current-app visitors: p = {stats.chisquare(tabn['visitors']).pvalue:.3f}")
z, p = proportions_ztest([t.orders, c.orders], [t.visitors, c.visitors])
low, high = confint_proportions_2indep(t.orders, t.visitors, c.orders, c.visitors, method="wald")
print(f"Lift {t.rate - c.rate:.3f} points, p = {p:.3f}, 95% CI {100 * low:.3f} to {100 * high:.3f} points")

# ---------------------------------------------------------------
hr("8. Checkout test: daily looks")
ck = pd.read_csv("data/checkout_test.csv")
cum = ck[["visitors_a", "orders_a", "visitors_b", "orders_b"]].cumsum()
ck["old_rate"] = (100 * cum.orders_a / cum.visitors_a).round(2)
ck["new_rate"] = (100 * cum.orders_b / cum.visitors_b).round(2)
ck["p_value"] = [proportions_ztest([r.orders_b, r.orders_a], [r.visitors_b, r.visitors_a])[1]
                 for r in cum.itertuples()]
show = ck[["day", "old_rate", "new_rate", "p_value"]].round(3)
print(show[show.day.isin([1, 2, 3, 4, 5, 6, 7, 8, 14, 21, 28])].to_string(index=False))
print("First day with p < 0.05:", int(ck.day[ck.p_value < 0.05].iloc[0]))

# ---------------------------------------------------------------
hr("9. Peeking: 2,000 tests with no true effect")
rng = np.random.default_rng(2010)
n_sim, days = 2000, 28
na = rng.poisson(4000, (n_sim, days)); nb = rng.poisson(4000, (n_sim, days))   # visitors per day
ya = rng.binomial(na, 0.032); yb = rng.binomial(nb, 0.032)                     # orders, no true effect
ca, cb = ya.cumsum(axis=1), yb.cumsum(axis=1)
va, vb = na.cumsum(axis=1), nb.cumsum(axis=1)
pooled = (ca + cb) / (va + vb)
z = (cb / vb - ca / va) / np.sqrt(pooled * (1 - pooled) * (1 / va + 1 / vb))
look_p = 2 * stats.norm.sf(np.abs(z))          # one row per test, one column per day
crossed = (look_p < 0.05).any(axis=1)
first_day = np.argmax(look_p < 0.05, axis=1) + 1
print(f"Declared a winner, one look at day 28:      {100 * np.mean(look_p[:, 27] < 0.05):.1f}%")
print(f"Declared a winner, weekly looks (4):        "
      f"{100 * np.mean((look_p[:, [6, 13, 20, 27]] < 0.05).any(axis=1)):.1f}%")
print(f"Declared a winner, daily looks (28):        {100 * crossed.mean():.1f}%")
print(f"Of daily-look false winners, share found by day 7: "
      f"{100 * np.mean(first_day[crossed] <= 7):.1f}%")
print(f"Per-look threshold that keeps daily peeking at 5%: "
      f"{np.quantile(look_p.min(axis=1), 0.05):.4f}")

# Figure 16.1: cumulative share of no-effect tests declared winners by day
share = [100 * np.mean(crossed & (first_day <= d)) for d in range(1, days + 1)]
fig, ax = plt.subplots(figsize=(6.5, 3.8), facecolor="white")
ax.step(range(1, days + 1), share, where="post", color="black", linewidth=1.6)
ax.axhline(5, linestyle="--", color="grey")
ax.text(27, 6.3, "5% promised", ha="right", fontsize=10)
ax.set_xlabel("Day of the test", fontsize=11)
ax.set_ylabel("No-effect tests declared winners (%)", fontsize=11)
ax.set_xlim(1, days); ax.set_ylim(0, max(share) + 3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig16_1_peeking_py.png", dpi=246, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------
hr("10. Monitoring rules: 4,000 tests with no effect and 4,000 with a 0.2-point lift")
tau = 0.004   # plausible spread of the lift: 0.4 points


def msprt_p(diff, s2):
    lam = np.sqrt(s2 / (s2 + tau**2)) * np.exp(tau**2 * diff**2 / (2 * s2 * (s2 + tau**2)))
    return np.minimum.accumulate(np.minimum(1, 1 / lam), axis=-1)


looks = np.array([7, 14, 21, 28]) - 1
pocock_z = 2.361                                   # Pocock, 4 looks, two-sided 5%
obf_z = 2.024 * np.sqrt(4 / np.arange(1, 5))       # O'Brien-Fleming, 4 looks


def first_stop(hit, days_index=None):              # day of the first look that crossed, NaN if none
    idx = np.argmax(hit, axis=1)
    day = ((idx if days_index is None else days_index[idx]) + 1).astype(float)
    day[~hit.any(axis=1)] = np.nan
    return day


def monitor(lift, reps=4000, days=28, base=0.032):
    na = rng.poisson(4000, (reps, days)); nb = rng.poisson(4000, (reps, days))
    ya = rng.binomial(na, base); yb = rng.binomial(nb, base + lift)
    NA, NB, YA, YB = na.cumsum(1), nb.cumsum(1), ya.cumsum(1), yb.cumsum(1)
    pa, pb = YA / NA, YB / NB
    pooled = (YA + YB) / (NA + NB)
    z = (pb - pa) / np.sqrt(pooled * (1 - pooled) * (1 / NA + 1 / NB))
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame({
        "once_day28": np.where(p[:, 27] < 0.05, 28.0, np.nan),
        "daily_peek": first_stop(p < 0.05),
        "pocock_wk": first_stop(np.abs(z[:, looks]) > pocock_z, looks),
        "obf_wk": first_stop(np.abs(z[:, looks]) > obf_z, looks),
        "always_valid": first_stop(msprt_p(pb - pa, pa * (1 - pa) / NA + pb * (1 - pb) / NB) < 0.05)})


rng = np.random.default_rng(1606)
null_runs, alt_runs = monitor(0), monitor(0.002)
print(pd.DataFrame({"false_winners_pct": 100 * null_runs.notna().mean(),
                    "power_pct": 100 * alt_runs.notna().mean(),
                    "mean_stop_day_when_found": alt_runs.mean()}).round(2))

cum = ck[["visitors_a", "orders_a", "visitors_b", "orders_b"]].cumsum()
pa, pb = cum.orders_a / cum.visitors_a, cum.orders_b / cum.visitors_b
avp = msprt_p((pb - pa).to_numpy(),
              (pa * (1 - pa) / cum.visitors_a + pb * (1 - pb) / cum.visitors_b).to_numpy())
print(f"Opening checkout test, always-valid p on days 6, 14, 28: "
      f"{avp[5]:.3f} {avp[13]:.3f} {avp[27]:.3f}; minimum {avp.min():.3f}")

# ---------------------------------------------------------------
hr("11. Store promotion test")
st = pd.read_csv("data/store_promotion.csv")
st["change"] = st["units_during"] - st["units_before"]
print(st.groupby("promo").agg(stores=("change", "size"), before=("units_before", "mean"),
                              during=("units_during", "mean"), sd_change=("change", "std"),
                              mean_change=("change", "mean")).round(2))
t_chg, c_chg = st.change[st.promo == 1], st.change[st.promo == 0]
during_gap = st.units_during[st.promo == 1].mean() - st.units_during[st.promo == 0].mean()
did = t_chg.mean() - c_chg.mean()
res = stats.ttest_ind(t_chg, c_chg, equal_var=False)
ci = res.confidence_interval(0.95)
print(f"Before-after, test stores only: {t_chg.mean():.2f}")
print(f"During period, test minus control: {during_gap:.2f}")
print(f"Difference in differences: {did:.2f}")
print(f"Welch t-test: t = {res.statistic:.3f}, df = {res.df:.1f}, p = {res.pvalue:.2e}, "
      f"95% CI {ci.low:.2f} to {ci.high:.2f}")

hr("12. Return on the promotion")
margin, promo_days, cost = 2.10, 28, 900


def roi(lift):
    return (lift * margin * promo_days - cost) / cost


for label, lift in [("estimate", did), ("low end", ci.low), ("high end", ci.high)]:
    print(f"Return at {label} {lift:.2f}: {100 * roi(lift):.1f}%")
print(f"Break-even lift: {cost / (margin * promo_days):.2f} units a day")

# ---------------------------------------------------------------
hr("13. Coupon test: overall")
cp = pd.read_csv("data/coupon_test.csv")
ov = cp.groupby("coupon").agg(customers=("bought", "size"), buyers=("bought", "sum"),
                              rate=("bought", "mean"))
ov["rate"] = (100 * ov["rate"]).round(2)
print(ov)
z, p = proportions_ztest(ov.buyers[[1, 0]], ov.customers[[1, 0]])
low, high = confint_proportions_2indep(ov.buyers[1], ov.customers[1], ov.buyers[0],
                                       ov.customers[0], method="wald")
print(f"Lift {ov.rate[1] - ov.rate[0]:.2f} points, p = {p:.1e}, "
      f"95% CI {100 * low:.2f} to {100 * high:.2f} points")

hr("14. Searching 20 region-by-age cells")


rows = []
for (region, age), d in cp.groupby(["region", "age_group"]):
    a = d.groupby("coupon")["bought"].agg(["size", "sum"])
    p = proportions_ztest(a["sum"][[1, 0]], a["size"][[1, 0]])[1]
    lift = 100 * (a["sum"][1] / a["size"][1] - a["sum"][0] / a["size"][0])
    rows.append({"region": region, "age_group": age, "customers": a["size"].sum(),
                 "lift": round(lift, 2), "p_value": round(p, 4)})
cells = pd.DataFrame(rows).sort_values("p_value")
print(cells.head(5).to_string(index=False))
print(f"Cells with p < 0.05: {(cells.p_value < 0.05).sum()} of {len(cells)}")
win = cells[cells.p_value < 0.05]
wc = cp.merge(win[["region", "age_group"]])
wr = wc.groupby("coupon")["bought"].mean()
print(f"Winning cells: {len(wc)} customers, pooled observed lift {100 * (wr[1] - wr[0]):.2f} points; "
      f"average of the four cell lifts {win.lift.mean():.2f}")
print(f"Smallest p-value {cells.p_value.min():.4f} vs Bonferroni threshold {0.05 / 20:.4f}")
print(f"P(at least one p < 0.05 in 20 independent null tests): {100 * (1 - 0.95**20):.1f}%")

# What Went Wrong box: per-cell power
# the simulation's truth: 30% of customers buy at 6% without the coupon and 11% with it, the rest at 22%
p0, p1 = 0.30 * 0.06 + 0.70 * 0.22, 0.30 * 0.11 + 0.70 * 0.22
n_arm = len(cp) / 20 / 2
se0 = np.sqrt(2 * ((p0 + p1) / 2) * (1 - (p0 + p1) / 2) / n_arm)
se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n_arm)
cell_power = stats.norm.cdf((p1 - p0 - stats.norm.ppf(0.975) * se0) / se1)
print(f"Per-cell power with about {n_arm:.0f} customers per arm: {100 * cell_power:.1f}%; "
      f"expected cells with p < 0.05: {20 * cell_power:.1f} of 20")

# Figure 16.2: lift and 95% interval in each cell, sorted by lift
g = cp.groupby(["region", "age_group", "coupon"])["bought"].agg(["size", "mean"]).unstack()
lift = 100 * (g[("mean", 1)] - g[("mean", 0)])
se = 100 * np.sqrt((g["mean"] * (1 - g["mean"]) / g["size"]).sum(axis=1))
fc = pd.DataFrame({"lift": lift, "lo": lift - 1.96 * se, "hi": lift + 1.96 * se}).sort_values("lift")
fc.index = [f"{r} {a}" for r, a in fc.index]
print(f"Figure 16.2: intervals excluding 0: {(fc.lo > 0).sum()}; "
      f"intervals containing the true 1.5: {((fc.lo < 1.5) & (fc.hi > 1.5)).sum()} of 20")
fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor="white")
ypos = np.arange(len(fc))
ax.axvline(0, color="grey", linewidth=0.8)
ax.axvline(1.5, color="black", linestyle="--", linewidth=1)
ax.hlines(ypos, fc.lo, fc.hi, color="black", linewidth=1.2)
flag = (fc.lo > 0).to_numpy()
ax.plot(fc.lift[~flag], ypos[~flag], "o", mfc="white", mec="black", label="Interval includes 0")
ax.plot(fc.lift[flag], ypos[flag], "o", color="black", label="Interval excludes 0")
ax.text(1.6, -0.9, "true lift, every cell", fontsize=9)
ax.set_yticks(ypos)
ax.set_yticklabels(fc.index, fontsize=9)
ax.set_ylim(-1.5, len(fc) - 0.5)
ax.set_xlabel("Lift in purchase rate (percentage points)", fontsize=11)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig16_2_cells_py.png", dpi=246, facecolor="white")
plt.close(fig)

hr("15. Do the cells differ? Likelihood ratio test")
cp["cell"] = cp["region"] + " " + cp["age_group"]
m0 = smf.logit("bought ~ coupon + C(cell)", data=cp).fit(disp=0)
m1 = smf.logit("bought ~ coupon * C(cell)", data=cp).fit(disp=0)
lr = 2 * (m1.llf - m0.llf)
df_lr = int(m1.df_model - m0.df_model)
print(f"Coupon effect differs across the 20 cells? LR chi-square = {lr:.1f} on {df_lr} df, "
      f"p = {stats.chi2.sf(lr, df_lr):.3f}")

# ---------------------------------------------------------------
hr("16. Lapsed versus active customers")


rows = []
for lapsed, d in cp.groupby("lapsed"):
    a = d.groupby("coupon")["bought"].agg(["size", "sum"])
    r0, r1 = a["sum"][0] / a["size"][0], a["sum"][1] / a["size"][1]
    p = proportions_ztest(a["sum"][[1, 0]], a["size"][[1, 0]])[1]
    low, high = confint_proportions_2indep(a["sum"][1], a["size"][1], a["sum"][0],
                                           a["size"][0], method="wald")
    rows.append({"lapsed": lapsed, "customers": a["size"].sum(),
                 "rate_no_coupon": round(100 * r0, 2), "rate_coupon": round(100 * r1, 2),
                 "lift": round(100 * (r1 - r0), 2), "ci_low": round(100 * low, 2),
                 "ci_high": round(100 * high, 2), "p_value": f"{p:.2e}"})
print(pd.DataFrame(rows).to_string(index=False))
a = cp.groupby(["lapsed", "coupon"])["bought"].agg(["size", "mean"])
lift_l = a["mean"][1, 1] - a["mean"][1, 0]
lift_a = a["mean"][0, 1] - a["mean"][0, 0]
var = (a["mean"] * (1 - a["mean"]) / a["size"]).sum()
zint = (lift_l - lift_a) / np.sqrt(var)
print(f"Difference in lifts (lapsed minus active): {100 * (lift_l - lift_a):.2f} points, "
      f"z = {zint:.2f}, p = {2 * stats.norm.sf(abs(zint)):.1e}")
m2a = smf.logit("bought ~ coupon + lapsed", data=cp).fit(disp=0)
m2 = smf.logit("bought ~ coupon * lapsed", data=cp).fit(disp=0)
lr2 = 2 * (m2.llf - m2a.llf)
print(f"Coupon effect differs by lapsed status? LR chi-square = {lr2:.1f} on 1 df, "
      f"p = {stats.chi2.sf(lr2, 1):.2e}")

hr("17. Gain per 1,000 customers mailed")
cp["net_margin"] = 0.40 * cp["order_value"] - 8 * cp["coupon"] * cp["bought"]
m = cp.groupby("coupon")["net_margin"].mean()
print(f"Everyone: {1000 * (m[1] - m[0]):.0f} dollars per 1,000 customers")
g = cp.groupby(["lapsed", "coupon"])["net_margin"].mean().unstack()
print((1000 * (g[1] - g[0])).round(0).rename("gain_per_1000_mailed").to_string())
# truth from the simulation: lift 5 points (lapsed) and 0 (active), average order $64
tr_lapsed = 1000 * (0.05 * 0.40 * 64 - 8 * (0.06 + 0.05))
tr_active = 1000 * (0 - 8 * 0.22)
print(f"True expected gain per 1,000: everyone {0.3 * tr_lapsed + 0.7 * tr_active:.0f}, "
      f"lapsed {tr_lapsed:.0f}, active {tr_active:.0f}")

# ---------------------------------------------------------------
hr("18. Four-headline banner test: fixed split, epsilon-greedy, Thompson sampling")
true_rate = np.array([0.030, 0.033, 0.036, 0.034])   # headlines A to D; C is best
names, K, best = np.array(["A", "B", "C", "D"]), 4, 2


def thompson_probs(clicks, shows, draws=2000):
    sims = rng.beta(1 + clicks, 1 + shows - clicks, size=(draws, K))
    return np.bincount(sims.argmax(axis=1), minlength=K) / draws


def run_policy(policy, eps=0.10, batches=40, batch_size=1000):
    clicks, shows = np.zeros(K), np.zeros(K)
    for b in range(batches):
        if policy == "fixed":
            p = np.full(K, 1 / K)
        elif policy == "egreedy":
            rate = np.where(shows > 0, clicks / np.maximum(shows, 1), 0)
            lead = rng.choice(np.flatnonzero(rate == rate.max()))
            p = np.full(K, eps / K); p[lead] += 1 - eps
        else:
            p = thompson_probs(clicks, shows)
        n = rng.multinomial(batch_size, p)
        y = rng.binomial(n, true_rate)
        shows += n; clicks += y
    obs = clicks / np.maximum(shows, 1)
    return dict(clicks=int(clicks.sum()), regret=shows.sum() * true_rate.max() - (shows * true_rate).sum(),
                share_best=shows[best] / shows.sum(), winner=int(obs.argmax()), obs=obs)


rng = np.random.default_rng(1601)
for pol in ["fixed", "egreedy", "thompson"]:
    w = run_policy(pol)
    print(f"{pol:<9} clicks {w['clicks']:5d}  regret {w['regret']:6.1f}  "
          f"share to C {100 * w['share_best']:5.1f}%  winner {names[w['winner']]} "
          f"(observed {100 * w['obs'][w['winner']]:.2f}%, true {100 * true_rate[w['winner']]:.2f}%)")

# Table 16.2 (the chapter shows the expression; its display is the table)
rng = np.random.default_rng(1602)
runs = pd.DataFrame([{"design": pol, **run_policy(pol)} for pol in ["fixed", "egreedy", "thompson"]
                     for _ in range(500)])
runs["picked_best"] = runs["winner"] == best
print(runs.groupby("design", sort=False)[["regret", "share_best", "picked_best"]].mean().round(3))

# The same runs with a log of every batch, for the checks below and Figure 16.3
batches, batch_size = 40, 1000
def run_policy_log(policy, eps=0.10):
    clicks, shows = np.zeros(K), np.zeros(K)
    log = []
    for b in range(1, batches + 1):
        if policy == "fixed":
            p = np.full(K, 1 / K)
        elif policy == "egreedy":
            rate = np.where(shows > 0, clicks / np.maximum(shows, 1), 0)
            lead = rng.choice(np.flatnonzero(rate == rate.max()))
            p = np.full(K, eps / K); p[lead] += 1 - eps
        else:
            p = thompson_probs(clicks, shows)
        n = rng.multinomial(batch_size, p)
        y = rng.binomial(n, true_rate)
        shows += n; clicks += y
        log.append(pd.DataFrame({"batch": b, "arm": names, "prob": p, "n": n, "y": y}))
    obs = clicks / np.maximum(shows, 1)
    w = int(obs.argmax())
    return dict(log=pd.concat(log), clicks=int(clicks.sum()),
                regret=shows.sum() * true_rate.max() - (shows * true_rate).sum(),
                share_best=shows[best] / shows.sum(), winner=w, obs=obs, shows=shows)


rng = np.random.default_rng(1601)
worked = {pol: run_policy_log(pol) for pol in ["fixed", "egreedy", "thompson"]}
th = worked["thompson"]
print(pd.DataFrame({"arm": names, "true_pct": 100 * true_rate, "shown": th["shows"].astype(int),
                    "observed_pct": (100 * th["obs"]).round(2)}).to_string(index=False))
tl = th["log"]
early = tl[tl.batch <= 10].groupby("arm")[["n", "y"]].sum()
print("Thompson run, batches 1-10: views and observed rate (%) per headline")
print(early.assign(rate=(100 * early.y / early.n).round(2)).to_string())
print("Thompson run, views of each headline in batches 1-10, 11-20, 21-30, 31-40:")
print(tl.assign(quarter=(tl.batch - 1) // 10 + 1).pivot_table(
    index="arm", columns="quarter", values="n", aggfunc="sum").to_string())

rng = np.random.default_rng(1602)
rows = []
for pol in ["fixed", "egreedy", "thompson"]:
    for r in range(500):
        w = run_policy_log(pol)
        obs, win = w["obs"], w["winner"]
        others = np.delete(np.arange(K), win)
        runner = others[obs[others].argmax()]
        rows.append({"policy": pol, "regret": w["regret"], "share_best": w["share_best"],
                     "picked_best": win == best,
                     "winner_gap": obs[win] - true_rate[win],
                     "loser_gap": np.mean(obs[others] - true_rate[others]),
                     "reported_lead": obs[win] - obs[runner],
                     "true_lead": true_rate[win] - true_rate[runner]})
many = pd.DataFrame(rows)
summ = many.groupby("policy", sort=False).agg(
    mean_regret=("regret", "mean"), share_best=("share_best", "mean"),
    picked_best=("picked_best", "mean"), winner_over_pts=("winner_gap", "mean"),
    loser_under_pts=("loser_gap", "mean"), reported_lead_pts=("reported_lead", "mean"),
    true_lead_pts=("true_lead", "mean"))
for col in ["winner_over_pts", "loser_under_pts", "reported_lead_pts", "true_lead_pts"]:
    summ[col] = 100 * summ[col]
print(summ.round(3).to_string())

# Figure 16.3: average cumulative regret over 200 runs per design
rng = np.random.default_rng(1603)
labels = {"fixed": "Fixed equal split", "egreedy": "Epsilon-greedy (10%)",
          "thompson": "Thompson sampling"}
styles = {"fixed": "-", "egreedy": "--", "thompson": ":"}
fig, ax = plt.subplots(figsize=(6.5, 4), facecolor="white")
for pol in ["fixed", "egreedy", "thompson"]:
    curves = []
    for r in range(200):
        d = run_policy_log(pol)["log"]
        reg = d["n"] * (true_rate.max() - np.tile(true_rate, batches))
        curves.append(reg.groupby(d["batch"]).sum().cumsum().to_numpy())
    ax.plot(np.arange(1, batches + 1), np.mean(curves, axis=0), styles[pol], color="black",
            linewidth=1.6, label=labels[pol])
ax.set_xlabel("Banner views (thousands)", fontsize=11)
ax.set_ylabel("Expected clicks lost (cumulative regret)", fontsize=11)
ax.legend(frameon=False, loc="upper left", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig16_3_regret_py.png", dpi=246, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------
hr("19. Seasonal banner test: naive comparison")
d = pd.read_csv("data/banner_season.csv")
alloc = d.groupby("batch")["pB"].first()
print("Share of traffic to B in batches 1, 10, 20, 30:", alloc[[1, 10, 20, 30]].round(3).tolist())
print(f"Rates: A {100 * d.y[d.arm == 0].mean():.2f}  B {100 * d.y[d.arm == 1].mean():.2f}")
print(f"Click rate in batches 1-10 and 21-30: {100 * d.y[d.batch <= 10].mean():.2f} "
      f"{100 * d.y[d.batch > 20].mean():.2f}")

hr("20. Seasonal banner test: weighted and within-batch estimates")


def estimates(d):
    naive = d.y[d.arm == 1].mean() - d.y[d.arm == 0].mean()
    w1 = d.arm / d.pB                      # banner B views
    w0 = (1 - d.arm) / (1 - d.pB)          # banner A views
    ipw = (w1 * d.y).sum() / w1.sum() - (w0 * d.y).sum() / w0.sum()
    by = d.groupby("batch").apply(lambda b: pd.Series(
        {"diff": b.y[b.arm == 1].mean() - b.y[b.arm == 0].mean(), "n": len(b)}))
    within = (by["diff"] * by["n"]).sum() / by["n"].sum()
    return pd.Series({"naive": naive, "ipw": ipw, "within_batch": within})


e = estimates(d)
print(f"Estimated lift (points): naive {100 * e.naive:.2f}  IPW {100 * e.ipw:.2f}  "
      f"within-batch {100 * e.within_batch:.2f}  true 0.30")

# 300 repetitions of the season, simulated fresh
base = np.linspace(0.030, 0.050, 30)


def run_drift(floor_p=0.05, n2=2000):
    clicks, shows = np.zeros(2), np.zeros(2)
    rows = []
    for b in range(30):
        sims = rng.beta(1 + clicks, 1 + shows - clicks, size=(2000, 2))
        pB = min(max(np.mean(sims[:, 1] > sims[:, 0]), floor_p), 1 - floor_p)
        arm = rng.binomial(1, pB, n2)
        y = rng.binomial(1, base[b] + 0.003 * arm)
        shows += [np.sum(arm == 0), np.sum(arm == 1)]
        clicks += [y[arm == 0].sum(), y[arm == 1].sum()]
        rows.append(pd.DataFrame({"batch": b + 1, "arm": arm, "y": y, "pB": pB}))
    return pd.concat(rows, ignore_index=True)


rng = np.random.default_rng(1605)
reps = pd.DataFrame([estimates(run_drift()) for _ in range(300)])
print("300 repetitions, mean and sd of estimated lift in points:")
print((100 * reps.agg(["mean", "std"])).round(3))

# ---------------------------------------------------------------
hr("Exercise snippet (planted error): daily rows treated as independent")
daily = pd.read_csv("data/store_daily.csv")
bm = daily[daily.period == "before"].groupby("store_id")["units"].mean().rename("b")
dd = daily[daily.period == "during"].join(bm, on="store_id")
dd["d"] = dd["units"] - dd["b"]
res = stats.ttest_ind(dd.d[dd.promo == 1], dd.d[dd.promo == 0], equal_var=False)
print(res.confidence_interval(0.95))
