# Chapter 17: the same analyses in Python, for comparison with R.
# Run from inside the causal folder after analysis_causal.R.
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
pct = lambda b: 100 * (np.exp(b) - 1)
out = {}

# 1. Remodel: difference-in-differences against the 2026 stores, clustered by store
rem = pd.read_csv("data/remodel.csv")
rem["log_sales"] = np.log(rem["sales"])
rb = rem[rem.group.isin(["remodel_2025", "remodel_2026"])].copy()
m = smf.ols("log_sales ~ remodeled + C(store_id) + C(week)", data=rb).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(rb["store_id"])[0]})
print(f"DiD vs 2026 stores: {m.params['remodeled']:.4f} (SE {m.bse['remodeled']:.4f}) = {pct(m.params['remodeled']):.1f}%")
out["did_2026_pct"] = pct(m.params["remodeled"])
out["did_2026_se"] = m.bse["remodeled"]

# 2. Staggered rollout: two-way fixed effects and group-time comparisons
roll = pd.read_csv("data/app_rollout.csv")
roll["log_sales"] = np.log(roll["sales"])
tw = smf.ols("log_sales ~ app + C(region) + C(week)", data=roll).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(roll["region"])[0]})
print(f"TWFE: {tw.params['app']:.4f} (SE {tw.bse['app']:.4f}) = {pct(tw.params['app']):.1f}%")
out["twfe_app_pct"] = pct(tw.params["app"])
my = roll.groupby(["adopt_week", "week"])["log_sales"].mean()
cohorts = sorted(roll.adopt_week.unique())
rows = []
for g in cohorts:
    for t in range(g, roll.week.max() + 1):
        ctrl = [c for c in cohorts if c > t]
        if not ctrl:
            continue
        cc = np.mean([my[(c, t)] - my[(c, g - 1)] for c in ctrl])
        rows.append((g, t, t - g, (my[(g, t)] - my[(g, g - 1)]) - cc))
gt = pd.DataFrame(rows, columns=["cohort", "week", "e", "att"])
first30 = gt[gt.e <= 29].groupby("e")["att"].mean().mean()
print(f"Group-time, first 30 weeks: {first30:.4f} = {pct(first30):.1f}%")
out["gt_first30_pct"] = pct(first30)

# 3. Synthetic control for Westbury
mk = pd.read_csv("data/markets.csv")
mk["log_sales"] = np.log(mk["sales"])
Y = mk.pivot(index="week", columns="market", values="log_sales")
pre = Y.index < 79
y1 = Y["M01"].values
Y0 = Y.drop(columns="M01").values
J = Y0.shape[1]
obj = lambda w: np.sum((y1[pre] - Y0[pre] @ w) ** 2)
res = minimize(obj, np.full(J, 1 / J), method="SLSQP", bounds=[(0, 1)] * J,
               constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
w = res.x
gap = y1 - Y0 @ w
print("Largest weights:", dict(sorted(zip(Y.drop(columns="M01").columns, np.round(w, 3)),
                                      key=lambda kv: -kv[1])[:5]))
print(f"Pre RMSE {np.sqrt(np.mean(gap[pre] ** 2)):.4f}; effect {gap[~pre].mean():.4f} = {pct(gap[~pre].mean()):.1f}%")
out["synth_pct"] = pct(gap[~pre].mean())

# 4. Gold status: global line and local linear at $100
gs = pd.read_csv("data/gold_status.csv")
gs["x"] = gs.spend_2025 - 1000
glob = smf.ols("spend_2026 ~ gold + x", data=gs).fit(cov_type="HC1")
print(f"Global line: {glob.params['gold']:.1f} (SE {glob.bse['gold']:.1f})")
out["rd_global"] = glob.params["gold"]
s = gs[gs.x.abs() <= 100].copy()
s["w"] = 1 - s.x.abs() / 100
loc = smf.wls("spend_2026 ~ gold * x", data=s, weights=s["w"]).fit(cov_type="HC1")
print(f"Local linear, $100: {loc.params['gold']:.1f} (SE {loc.bse['gold']:.1f})")
out["rd_bw100"] = loc.params["gold"]

# 5. Coupon test: T-learner with scikit-learn defaults, and a causal forest
cp = pd.read_csv("data/coupon_test.csv").merge(pd.read_csv("data/coupon_true_effects.csv"), on="customer_id")
cate_r = pd.read_csv("data/cate_r.csv")
ho = cp[cp.customer_id.isin(cate_r.customer_id)].merge(cate_r, on="customer_id")
tr = cp[~cp.customer_id.isin(cate_r.customer_id)]
feats = ["tenure_years", "past_spend", "visits_90d", "app_user", "deal_share"]
rf1 = RandomForestRegressor(random_state=1).fit(tr.loc[tr.coupon == 1, feats], tr.loc[tr.coupon == 1, "spend_30d"])
rf0 = RandomForestRegressor(random_state=1).fit(tr.loc[tr.coupon == 0, feats], tr.loc[tr.coupon == 0, "spend_30d"])
ho["cate_py"] = rf1.predict(ho[feats]) - rf0.predict(ho[feats])
print(f"T-learner (sklearn defaults): corr {np.corrcoef(ho.cate_py, ho.true_effect)[0, 1]:.2f}, "
      f"sd {ho.cate_py.std():.1f}; R ranger corr {np.corrcoef(ho.cate_r, ho.true_effect)[0, 1]:.2f}, sd {ho.cate_r.std():.1f}")
out["tlearner_corr"] = np.corrcoef(ho.cate_py, ho.true_effect)[0, 1]
out["tlearner_sd"] = ho.cate_py.std()
try:
    from econml.dml import CausalForestDML
    cf = CausalForestDML(model_y=RandomForestRegressor(min_samples_leaf=20, random_state=1),
                         model_t=RandomForestRegressor(min_samples_leaf=20, random_state=1),
                         discrete_treatment=False, n_estimators=500, random_state=1)
    cf.fit(tr["spend_30d"], tr["coupon"].astype(float), X=tr[feats])
    ho["cate_cf"] = cf.effect(ho[feats])
    print(f"Causal forest: corr {np.corrcoef(ho.cate_cf, ho.true_effect)[0, 1]:.2f}, sd {ho.cate_cf.std():.1f}; "
          f"true sd {ho.true_effect.std():.1f}")
    out["cforest_corr"] = np.corrcoef(ho.cate_cf, ho.true_effect)[0, 1]
    out["cforest_sd"] = ho.cate_cf.std()
    ho["q"] = pd.qcut(ho.cate_cf, 5, labels=False)
    cal = ho.groupby("q").apply(lambda d: pd.Series({
        "predicted": d.cate_cf.mean(),
        "observed": d.loc[d.coupon == 1, "spend_30d"].mean() - d.loc[d.coupon == 0, "spend_30d"].mean(),
        "true": d.true_effect.mean()}))
    print(cal.round(1))
except Exception as e:
    print("econml not available:", e)

pd.DataFrame({"quantity": list(out), "value": list(out.values())}).to_csv("data/py_results.csv", index=False)
