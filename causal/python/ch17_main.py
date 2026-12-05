# Chapter 17: What Caused That? Main analyses in Python.
# Each section below is one code block in the chapter, in reading order.
# Run from inside the causal folder: python3 python/ch17_main.py
import warnings
warnings.filterwarnings("ignore")

# ---- 01_did ----
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from econml.dml import CausalForestDML
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

pct = lambda b: 100 * (np.exp(b) - 1)      # log difference to percent
rem = pd.read_csv("data/remodel.csv")
rem["log_sales"] = np.log(rem["sales"])
rem["post"] = (rem["week"] >= 53).astype(int)
ra = rem[rem.group.isin(["remodel_2025", "other"])].copy()

# Difference-in-differences by hand, from four group means
m = ra.groupby(["group", "post"])["log_sales"].mean()
d_t = m["remodel_2025", 1] - m["remodel_2025", 0]
d_c = m["other", 1] - m["other", 0]
print(f"Change remodeled {d_t:.3f}, change other {d_c:.3f}, "
      f"DiD {d_t - d_c:.3f} log = {pct(d_t - d_c):.1f} percent")

# The same estimate as a regression with store and week fixed effects
fit = smf.ols("log_sales ~ remodeled + C(store_id) + C(week)", data=ra).fit(
    cov_type="cluster", cov_kwds={"groups": ra["store_id"]})
b, se = fit.params["remodeled"], fit.bse["remodeled"]
print(f"Regression DiD: {b:.4f} (SE {se:.4f}), {pct(b):.1f} percent")

# ---- 02_event ----
# Gap in each quarter relative to the quarter before the remodel (quarter -1)
def event_study(d):
    d = d.copy()
    d["q"] = np.floor((d["week"] - 53) / 13).astype(int)
    treat = d["group"] == "remodel_2025"
    terms = []
    for k in [-4, -3, -2, 0, 1, 2, 3]:
        name = f"ev_m{-k}" if k < 0 else f"ev_{k}"
        d[name] = (treat & (d["q"] == k)).astype(int)
        terms.append(name)
    f = smf.ols("log_sales ~ " + " + ".join(terms) + " + C(store_id) + C(week)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["store_id"]})
    return pd.DataFrame({"quarter": [-4, -3, -2, 0, 1, 2, 3],
                         "est": f.params[terms].round(3).values,
                         "se": f.bse[terms].round(3).values})

print(event_study(ra).to_string(index=False))

# ---- 03_did2026 ----
truth = pd.read_csv("data/truth.csv").set_index("quantity")["value"]
rb = rem[rem.group.isin(["remodel_2025", "remodel_2026"])].copy()
fit2 = smf.ols("log_sales ~ remodeled + C(store_id) + C(week)", data=rb).fit(
    cov_type="cluster", cov_kwds={"groups": rb["store_id"]})
b2, se2 = fit2.params["remodeled"], fit2.bse["remodeled"]
print(f"DiD vs 2026 stores: {b2:.4f} (SE {se2:.4f}), {pct(b2):.1f} percent; "
      f"truth {truth['remodel_effect_pct']:.1f} percent")

# Quarterly gaps against the 2026 stores
print(event_study(rb).to_string(index=False))

# ---- 04_slopes ----
# Weekly growth in 2024 (weeks 1 to 52), by group: slope of log sales on week
y24 = rem[rem.week <= 52]
slopes = y24.groupby("group").apply(
    lambda d: 100 * np.polyfit(d["week"], d["log_sales"], 1)[0])
print(slopes.round(3).rename("weekly_growth_pct").reset_index().to_string(index=False))

# ---- 05_twfe ----
roll = pd.read_csv("data/app_rollout.csv")
roll["log_sales"] = np.log(roll["sales"])
tw = smf.ols("log_sales ~ app + C(region) + C(week)", data=roll).fit(
    cov_type="cluster", cov_kwds={"groups": roll["region"]})
print(f"TWFE: {tw.params['app']:.4f} (SE {tw.bse['app']:.4f}) = {pct(tw.params['app']):.1f} percent")
print(f"Truth: first 30 weeks {truth['app_att_first30_pct']:.1f} percent; "
      f"all treated weeks {truth['app_att_all_pct']:.1f} percent")

# ---- 06_late ----
# Second wave against the already-treated first wave, weeks 31 to 90
le = roll[roll.adopt_week.isin([31, 61]) & roll.week.between(31, 90)].copy()
le["late_post"] = ((le.adopt_week == 61) & (le.week >= 61)).astype(int)
bad = smf.ols("log_sales ~ late_post + C(region) + C(week)", data=le).fit()
print(f"Wave 61 versus already-treated wave 31 (weeks 31-90): "
      f"{bad.params['late_post']:.4f} = {pct(bad.params['late_post']):.1f} percent")

# ---- 07_gt ----
y = roll.groupby(["adopt_week", "week"])["log_sales"].mean()
waves = sorted(roll.adopt_week.unique())
rows = []
for g in waves:
    for t in range(g, roll.week.max() + 1):
        ctrl = [c for c in waves if c > t]          # not yet treated at week t
        if not ctrl:
            continue
        ctrl_change = np.mean([y[c, t] - y[c, g - 1] for c in ctrl])
        rows.append((g, t, t - g, (y[g, t] - y[g, g - 1]) - ctrl_change))
gt = pd.DataFrame(rows, columns=["wave", "week", "e", "att"])

# Average by weeks since adoption (e) over the first 30 weeks
by_e = gt[gt.e <= 29].groupby("e")["att"].agg(att="mean", n_waves="size")
first30 = by_e["att"].mean()
print(f"Group-time estimate, first 30 weeks: {first30:.4f} = {pct(first30):.1f} percent "
      f"(truth {truth['app_att_first30_pct']:.1f})")
show = by_e.loc[[0, 9, 19, 29]].reset_index()
show["att"] = show["att"].round(4)
show["true"] = 0.0025 * (show["e"] + 1)
print(show.to_string(index=False))

# ---- 08_synth ----
mk = pd.read_csv("data/markets.csv")
mk["log_sales"] = np.log(mk["sales"])
Y = mk.pivot(index="week", columns="market", values="log_sales")
pre = Y.index < 79

def synth_weights(y1, Y0):
    # Nonnegative weights summing to one that minimize the pre-period squared gap
    J = Y0.shape[1]
    res = minimize(lambda w: np.sum((y1 - Y0 @ w) ** 2), np.full(J, 1 / J),
                   jac=lambda w: -2 * Y0.T @ (y1 - Y0 @ w), method="SLSQP",
                   bounds=[(0, 1)] * J, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-15, "maxiter": 1000})
    return res.x

y1 = Y["M01"].values
donors = Y.drop(columns="M01")
w = pd.Series(synth_weights(y1[pre], donors.values[pre]), index=donors.columns)
print(w[w > 0.01].sort_values(ascending=False).map("{:.3f}".format).to_frame("weight").T.to_string(index=False))
gap = y1 - donors.values @ w.values
print(f"Pre-period fit (RMSE, log): {np.sqrt(np.mean(gap[pre] ** 2)):.4f}")
print(f"Synthetic control effect: {gap[~pre].mean():.4f} = {pct(gap[~pre].mean()):.1f} percent "
      f"(truth {truth['campaign_effect_pct']:.1f})")

# Simple difference-in-differences against the average of all donors
avg = donors.mean(axis=1).values
did_avg = (y1[~pre].mean() - y1[pre].mean()) - (avg[~pre].mean() - avg[pre].mean())
print(f"DiD against the average of all 24 markets: {did_avg:.4f} = {pct(did_avg):.1f} percent")

# Placebo test: treat each market in turn as if it had run the campaign
ratio = {}
for mkt in Y.columns:
    others = Y.drop(columns=mkt).values
    g = Y[mkt].values - others @ synth_weights(Y[mkt].values[pre], others[pre])
    ratio[mkt] = np.sqrt(np.mean(g[~pre] ** 2)) / np.sqrt(np.mean(g[pre] ** 2))
ratio = pd.Series(ratio).sort_values(ascending=False)
print(f"Westbury post/pre ratio {ratio['M01']:.1f}; rank {list(ratio.index).index('M01') + 1} of {len(ratio)}")

# ---- 09_rdglobal ----
gs = pd.read_csv("data/gold_status.csv")
gs["x"] = gs["spend_2025"] - 1000
glob = smf.ols("spend_2026 ~ gold + x", data=gs).fit(cov_type="HC1")
print(f"Global straight line, all members: {glob.params['gold']:.1f} (SE {glob.bse['gold']:.1f})")

# ---- 10_rdlocal ----
def local_fit(d, h):
    s = d[d["x"].abs() <= h].copy()
    s["wt"] = 1 - s["x"].abs() / h                   # triangular weights
    f = smf.wls("spend_2026 ~ gold * x", data=s, weights=s["wt"]).fit(cov_type="HC1")
    return f.params["gold"], f.bse["gold"], len(s)

tab = pd.DataFrame([(h, *local_fit(gs, h)) for h in [50, 100, 200, 400, 800]],
                   columns=["bandwidth", "est", "se", "n"]).round(1)
print(tab.to_string(index=False))

# ---- 11_counts ----
below = gs.spend_2025.between(950, 1000, inclusive="left").sum()
above = gs.spend_2025.between(1000, 1050, inclusive="left").sum()
print(f"Members $950-999: {below}; $1000-1049: {above}")

# ---- 12_tlearner ----
cp = pd.read_csv("data/coupon_test.csv").merge(
    pd.read_csv("data/coupon_true_effects.csv"), on="customer_id")
feats = ["tenure_years", "past_spend", "visits_90d", "app_user", "deal_share"]
tr = cp[cp.split == "train"]
ho = cp[cp.split == "test"].copy()

# T-learner: one forest for members with the coupon, one for members without
def forest():
    return RandomForestRegressor(n_estimators=500, max_features=2, min_samples_leaf=5,
                                 random_state=1, n_jobs=-1)
rf1 = forest().fit(tr.loc[tr.coupon == 1, feats], tr.loc[tr.coupon == 1, "spend_30d"])
rf0 = forest().fit(tr.loc[tr.coupon == 0, feats], tr.loc[tr.coupon == 0, "spend_30d"])
ho["cate"] = rf1.predict(ho[feats]) - rf0.predict(ho[feats])
print(f"T-learner: corr(pred, true) = {ho.cate.corr(ho.true_effect):.2f}; "
      f"sd pred {ho.cate.std():.1f} vs sd true {ho.true_effect.std():.1f}")
print(f"Share predicted negative {100 * (ho.cate < 0).mean():.1f}% vs truly negative "
      f"{100 * (ho.true_effect < 0).mean():.1f}%")

# ---- 13_calib ----
# Calibration: predicted versus observed effect within fifths of the estimate
def calibration(d, col):
    d = d.assign(fifth=pd.qcut(d[col], 5, labels=[1, 2, 3, 4, 5]))
    return d.groupby("fifth", observed=True).apply(lambda s: pd.Series({
        "predicted": s[col].mean(),
        "observed": s.loc[s.coupon == 1, "spend_30d"].mean() - s.loc[s.coupon == 0, "spend_30d"].mean(),
        "true": s.true_effect.mean(),
        "n": len(s)})).round(1).astype({"n": int})

# Targeting: true average effect for the 40 percent with the largest estimates
def targeting(d, col, share=0.4):
    k = int(np.ceil(share * len(d)))
    print(f"True average effect: everyone {d.true_effect.mean():.2f}; "
          f"top 40% by estimate {d.nlargest(k, col).true_effect.mean():.2f}; "
          f"best possible 40% {d.true_effect.nlargest(k).mean():.2f}")

print(calibration(ho, "cate"))
targeting(ho, "cate")

# ---- 14_cforest ----
cf = CausalForestDML(model_y=RandomForestRegressor(min_samples_leaf=20, random_state=1),
                     model_t=RandomForestRegressor(min_samples_leaf=20, random_state=1),
                     n_estimators=500, random_state=1)
cf.fit(tr["spend_30d"], tr["coupon"].astype(float), X=tr[feats])
ho["cate_cf"] = cf.effect(ho[feats])
print(f"Causal forest: corr(pred, true) = {ho.cate_cf.corr(ho.true_effect):.2f}; "
      f"sd pred {ho.cate_cf.std():.1f} vs sd true {ho.true_effect.std():.1f}")
print(calibration(ho, "cate_cf"))
targeting(ho, "cate_cf")
