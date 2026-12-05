# Chapter 4: What Drives Sales? Main analysis in Python.
# Kestrel Valley Snacks (fictional, simulated data).
# Run from inside the regression/ folder: python3 python/ch04_main.py
# Each numbered block is one prompt of the chapter; blocks marked (text) compute
# numbers the prose states without showing code.
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 20)


def hr(x):
    print("\n==========", x, "==========")


truth = pd.read_csv("data/true_model.csv").set_index("parameter")["value"]

# ---- Opening case (text): store averages, price only ----
hr("Opening case (text)")
sy_open = pd.read_csv("data/store_year.csv")
m0 = smf.ols("np.log(avg_units) ~ np.log(avg_price)", data=sy_open).fit()
print("elasticity", round(m0.params.iloc[1], 3), "se", round(m0.bse.iloc[1], 3),
      "p", "%.2g" % m0.pvalues.iloc[1])

# ---- 1. Simple regression on weekly data ----
hr("1. Simple regression")
weekly = pd.read_csv("data/weekly_sales.csv")
m_simple = smf.ols("units ~ price", data=weekly).fit()
print(m_simple.summary2().tables[1].iloc[:, :4].round(3))
print("Residual SE:", round(m_simple.scale ** 0.5, 1), " R-squared:", round(m_simple.rsquared, 4))
print("(text) mean units:", round(weekly["units"].mean(), 1))

# ---- 2. Multiple regression in levels ----
hr("2. Multiple regression in levels")
m_lev = smf.ols("units ~ price + display + feature + ad_spend + income_k + region + holiday",
                data=weekly).fit()
print(m_lev.summary2().tables[1].iloc[:, :4].round(3))
print(f"Residual SE: {m_lev.scale ** 0.5:.2f}  R-squared: {m_lev.rsquared:.4f}  "
      f"adjusted: {m_lev.rsquared_adj:.4f}  F: {m_lev.fvalue:.0f} on "
      f"{m_lev.df_model:.0f} and {m_lev.df_resid:.0f} df")

# ---- 3. Store-level models: price only, then price and income ----
hr("3. Store level, with and without income")
sy = pd.read_csv("data/store_year.csv")
m_open = smf.ols("np.log(avg_units) ~ np.log(avg_price)", data=sy).fit()
m_inc = smf.ols("np.log(avg_units) ~ np.log(avg_price) + np.log(income_k)", data=sy).fit()
side = pd.concat({"price only": pd.DataFrame({"coef": m_open.params, "se": m_open.bse}),
                  "price and income": pd.DataFrame({"coef": m_inc.params, "se": m_inc.bse})},
                 axis=1)
print(side.round(3))
print("(text) corr of log price and log income:",
      round(np.corrcoef(np.log(sy["avg_price"]), np.log(sy["income_k"]))[0, 1], 3))

# ---- 4. Confidence intervals ----
hr("4. Confidence intervals")
ci = m_lev.conf_int()
ci.columns = ["lower", "upper"]
print(ci.loc[["price", "display", "feature"]].round(2))

# ---- 5. Log model, default region reference ----
hr("5. Log model")
weekly["lp"] = np.log(weekly["price"] / 3.99)
weekly["li"] = np.log(weekly["income_k"] / 65)
m_log = smf.ols("np.log(units) ~ lp + display + feature + np.log1p(ad_spend) + li"
                " + region + holiday", data=weekly).fit()
print(m_log.summary2().tables[1].iloc[:, :4].round(4))
print("Residual SE:", round(m_log.scale ** 0.5, 4), " R-squared:", round(m_log.rsquared, 4))
print("(text) display lift %:", round(100 * (np.exp(m_log.params["display"]) - 1), 1),
      " feature %:", round(100 * (np.exp(m_log.params["feature"]) - 1), 1),
      " holiday %:", round(100 * (np.exp(m_log.params["holiday"]) - 1), 1),
      " doubling 1+ad %:", round(100 * (2 ** m_log.params["np.log1p(ad_spend)"] - 1), 1))

# ---- 6. Residuals by fitted-value fifth ----
hr("6. Residual spread by fitted-value fifth")
for name, m in [("Levels model", m_lev), ("Log model", m_log)]:
    res = pd.DataFrame({"fit": m.fittedvalues, "res": m.resid})
    res["fifth"] = pd.qcut(res["fit"], 5, labels=False) + 1    # fifths by fitted value
    print(name)
    print(res.groupby("fifth").agg(mean_fit=("fit", "mean"), sd_res=("res", "std"),
                                   mean_res=("res", "mean")).round(3))

# ---- 6b. Region rows of the log model (Midwest is the reference) ----
hr("6b. Region rows")
print(m_log.summary2().tables[1].iloc[:, :4].round(4).filter(like="region", axis=0))

# ---- 7. West as the reference region ----
hr("7. West reference")
weekly["region_w"] = pd.Categorical(weekly["region"],
                                    categories=["West", "Midwest", "Northeast", "South"])
m_logw = smf.ols("np.log(units) ~ lp + display + feature + np.log1p(ad_spend) + li"
                 " + region_w + holiday", data=weekly).fit()
print(m_logw.summary2().tables[1].filter(like="region_w", axis=0).iloc[:, :3].round(4))
print("(text) South minus West from default model:",
      round(m_log.params["region[T.South]"] - m_log.params["region[T.West]"], 3),
      " max fitted difference:", float(np.abs(m_log.fittedvalues - m_logw.fittedvalues).max()))

# ---- 8. Interaction model (Table 4.2) ----
hr("8. Interaction model")
m_int = smf.ols("np.log(units) ~ lp * display + feature + np.log1p(ad_spend) + li"
                " + region_w + holiday", data=weekly).fit()
names = {"lp": "log_price", "display": "display", "lp:display": "disp_x_price",
         "feature": "feature", "np.log1p(ad_spend)": "log1p_ad", "li": "log_income",
         "region_w[T.Northeast]": "region_NE", "region_w[T.Midwest]": "region_MW",
         "region_w[T.South]": "region_S", "holiday": "holiday"}
print(pd.DataFrame({"estimate": m_int.params[list(names)].round(3),
                    "std_error": m_int.bse[list(names)].round(3),
                    "true": truth[list(names.values())].to_numpy()}))
b = m_int.params
print(f"Price elasticity off display {b['lp']:.2f}, on display {b['lp'] + b['lp:display']:.2f}; "
      f"display lift at $3.99: {100 * (np.exp(b['display']) - 1):.0f} percent")
print("R-squared:", round(m_int.rsquared, 4), " sigma:", round(m_int.scale ** 0.5, 4))
print("(text) elasticity on display:", round(b["lp"] + b["lp:display"], 3))
for p in [2.99, 3.99, 4.99]:
    lift = np.exp(b["display"] + b["lp:display"] * np.log(p / 3.99)) - 1
    print(f"(text) display lift at ${p}: {100 * lift:.0f} percent")
print("(text) 10 percent cut: shelf", round(100 * (0.9 ** b["lp"] - 1), 1),
      " display", round(100 * (0.9 ** (b["lp"] + b["lp:display"]) - 1), 1))
m_unc = smf.ols("np.log(units) ~ np.log(price) * display + feature + np.log1p(ad_spend) + li"
                " + region_w + holiday", data=weekly).fit()
print("(text) uncentered display coefficient:", round(m_unc.params["display"], 3))

# ---- 9. Cook's distance, store level ----
hr("9. Cook's distance")
cd = m_inc.get_influence().cooks_distance[0]
top = sy.assign(cooks_d=cd.round(3)).nlargest(3, "cooks_d")    # three largest
print(top[["store_id", "region", "income_k", "avg_units", "avg_price", "cooks_d"]])
print("(text) S121 actual / predicted units:",
      round(float(np.exp(m_inc.resid[sy["store_id"] == "S121"].iloc[0])), 1))

# ---- 10. Without the flagship, then with region ----
hr("10. Without S121")
sy2 = sy[sy["store_id"] != "S121"]
m_inc2 = smf.ols("np.log(avg_units) ~ np.log(avg_price) + np.log(income_k)", data=sy2).fit()
m_reg2 = smf.ols("np.log(avg_units) ~ np.log(avg_price) + np.log(income_k) + region",
                 data=sy2).fit()
rows = ["np.log(avg_price)", "np.log(income_k)"]
side = pd.concat({"without S121": pd.DataFrame({"coef": m_inc2.params, "se": m_inc2.bse}),
                  "with region": pd.DataFrame({"coef": m_reg2.params, "se": m_reg2.bse})},
                 axis=1)
print(side.loc[rows].round(3))

# ---- 11. Collinearity (text) and the ten stored samples ----
hr("11. Collinearity")
X = pd.DataFrame(m_logw.model.exog, columns=m_logw.model.exog_names).drop(columns="Intercept")
vif = {c: 1 / (1 - smf.ols(f"Q('{c}') ~ " + " + ".join(f"Q('{o}')" for o in X.columns if o != c),
                           data=X).fit().rsquared) for c in ["display", "feature"]}
print("(text) VIF:", {k: round(v, 2) for k, v in vif.items()},
      " corr(display, feature):", round(weekly["display"].corr(weekly["feature"]), 3),
      " share of display weeks featured:",
      round(weekly.loc[weekly["display"] == 1, "feature"].mean(), 3))
rows = []
for i in range(1, 11):
    d = weekly[weekly[f"sample_{i}"] == 1]                      # one stored sample
    m = smf.ols("np.log(units) ~ lp + display + feature + np.log1p(ad_spend) + li"
                " + region_w + holiday", data=d).fit()
    rows.append({"display": m.params["display"], "feature": m.params["feature"]})
sub = pd.DataFrame(rows)
sub["sum"] = sub["display"] + sub["feature"]
print(sub.agg(["min", "max"]).round(3))

# ---- 12. Prediction for a new store-week ----
hr("12. Prediction for a new store-week")
newwk = pd.DataFrame({"lp": [np.log(3.49 / 3.99)], "display": [1], "feature": [1],
                      "ad_spend": [25], "li": [np.log(70 / 65)], "region_w": ["West"],
                      "holiday": [0]})
pred = m_int.get_prediction(newwk).summary_frame(alpha=0.05)
print(pred[["mean", "mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"]].round(4))
smear = np.exp(m_int.resid).mean()
print("(text) median", round(np.exp(pred["mean"].iloc[0])), " smearing", round(smear, 4),
      " mean", round(np.exp(pred["mean"].iloc[0]) * smear),
      " CI", np.round(np.exp(pred[["mean_ci_lower", "mean_ci_upper"]].values[0]) * smear),
      " PI", np.round(np.exp(pred[["obs_ci_lower", "obs_ci_upper"]].values[0])))
mu_true = (truth["intercept"] + truth["log_price"] * newwk["lp"][0] + truth["display"]
           + truth["feature"] + truth["disp_x_price"] * newwk["lp"][0]
           + truth["log1p_ad"] * np.log1p(25) + truth["log_income"] * newwk["li"][0])
print("(text) true mean units:", round(float(np.exp(mu_true + truth["sigma"] ** 2 / 2))))

# ---- 13. Advertising extrapolation (text) ----
hr("13. Advertising extrapolation (text)")
print("ad range:", weekly["ad_spend"].min(), weekly["ad_spend"].max(),
      " levels ad coefficient:", round(m_lev.params["ad_spend"], 3))
base = dict(lp=0.0, price=3.99, display=0, feature=0, li=0.0, income_k=65,
            region_w="West", region="West", holiday=0)
grid = pd.DataFrame([dict(base, ad_spend=a) for a in [0, 20, 40, 80, 120]])
out = pd.DataFrame({"ad_spend": grid["ad_spend"],
                    "levels_model": m_lev.predict(grid).round(1),
                    "log1p_model": (np.exp(m_int.predict(grid)) * smear).round(1),
                    "truth": np.exp(truth["intercept"] + truth["log1p_ad"] * np.log1p(grid["ad_spend"])
                                    + truth["sigma"] ** 2 / 2).round(1)})
print(out)
print("gain 40->120: levels", round(out.levels_model[4] - out.levels_model[2], 1),
      " log1p", round(out.log1p_model[4] - out.log1p_model[2], 1),
      " truth", round(out.truth[4] - out.truth[2], 1))

# ---- 13b. Advertising gains shown in the What Went Wrong box ----
hr("13b. Advertising gains")
smear = np.exp(m_int.resid).mean()          # smearing factor for predictions from logs
base = dict(lp=0.0, price=3.99, display=0, feature=0, li=0.0, income_k=65,
            region_w="West", region="West", holiday=0)
grid = pd.DataFrame([dict(base, ad_spend=a) for a in [40, 120]])   # $4,000 and $12,000
gain = pd.Series({
    "levels model": np.diff(m_lev.predict(grid))[0],
    "log(1 + advertising) model": np.diff(np.exp(m_int.predict(grid)) * smear)[0],
    "true response": np.diff(np.exp(truth["intercept"] + truth["log1p_ad"] * np.log1p(grid["ad_spend"])
                                    + truth["sigma"] ** 2 / 2))[0]})
print("Gain in bags per store-week from $4,000 to $12,000 of weekly advertising:")
print(gain.round(1).to_string())

# ---- 14. Same Analysis in R: array-style Python versions (Table 4.3) ----
hr("14. Array-style versions")
w = weekly.assign(log1p_ad=np.log1p(weekly["ad_spend"]),
                  lp_display=weekly["lp"] * weekly["display"])
cols = ["lp", "display", "feature", "log1p_ad", "li", "holiday", "lp_display"]
X_all = sm.add_constant(pd.concat([w[cols], pd.get_dummies(w["region"], dtype=float)], axis=1))
with warnings.catch_warnings(record=True) as caught:      # keep the warning statsmodels issues
    warnings.simplefilter("always")
    m_all = sm.OLS(np.log(w["units"]), X_all).fit()       # all four region dummies and a constant
print("Warning:", caught[0].message)
X_nc = pd.concat([w[cols], pd.get_dummies(w["region"], drop_first=True, dtype=float)], axis=1)
m_nc = sm.OLS(np.log(w["units"]), X_nc).fit()             # first region dropped, no constant

def key_numbers(m, names):
    p = m.params.rename(names)
    return [p["lp"], p["display"], p["log1p_ad"], p["South"],
            p["South"] - p.get("West", 0), p.get("const", np.nan), m.rsquared]

formula_names = {"np.log1p(ad_spend)": "log1p_ad", "region_w[T.South]": "South",
                 "Intercept": "const"}
print(pd.DataFrame({"formula": key_numbers(m_int, formula_names),
                    "get_dummies + add_constant": key_numbers(m_all, {}),
                    "drop_first, no constant": key_numbers(m_nc, {})},
                   index=["price elasticity", "display", "log(1 + advertising)", "South",
                          "South minus West", "constant", "R-squared"]).round(3).to_string())

# ---- Figures ----
# About 1600 pixels wide (6.5 inches at 246 dpi), white background, no title.
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False})


def save_flat(fig, path):
    # Save, then flatten to RGB on white so no transparency remains.
    from PIL import Image
    fig.savefig(path, dpi=246)
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)

# Figure 4.2: residuals against fitted values, logs (left) and levels (right)
rng = np.random.default_rng(1)
pick = rng.choice(len(weekly), 1500, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
for ax, (name, m) in zip(axes, [("Model in logs", m_log), ("Model in levels", m_lev)]):
    r = m.resid / m.resid.std()
    ax.scatter(m.fittedvalues.iloc[pick], r.iloc[pick], s=5, alpha=0.3, color="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Fitted value")
    ax.set_title(name, fontsize=13)
axes[0].set_ylabel("Residual (standardized)")
fig.tight_layout()
save_flat(fig, "figures/fig4_2_residuals_py.png")

# Figure 4.3: predicted units against price, on and off display
pg = pd.DataFrame({"price": np.round(np.arange(2.79, 4.99 + 1e-9, 0.05), 2)})
fig, ax = plt.subplots(figsize=(6.5, 4))
for disp, label, ls in [(0, "Not on display", "-"), (1, "On display (with feature)", "--")]:
    g = pg.assign(lp=np.log(pg["price"] / 3.99), display=disp, feature=disp, ad_spend=20,
                  li=0.0, region_w="West", holiday=0)
    ax.plot(g["price"], np.exp(m_int.predict(g)) * smear, color="black", linestyle=ls,
            linewidth=2, label=label)
ax.set_xlabel("Shelf price ($)")
ax.set_ylabel("Predicted units per store-week")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
save_flat(fig, "figures/fig4_3_price_display_py.png")

# Figure 4.4: advertising extrapolation
ag = pd.DataFrame([dict(base, ad_spend=a) for a in np.arange(0, 121, 2)])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.axvspan(weekly["ad_spend"].min(), weekly["ad_spend"].max(), color="0.9")
ax.plot(ag["ad_spend"], m_lev.predict(ag), color="black", linestyle="-", linewidth=2,
        label="Straight-line model")
ax.plot(ag["ad_spend"], np.exp(m_int.predict(ag)) * smear, color="black", linestyle="--",
        linewidth=2, label="Model in log(1 + ad)")
ax.plot(ag["ad_spend"], np.exp(truth["intercept"] + truth["log1p_ad"] * np.log1p(ag["ad_spend"])
                               + truth["sigma"] ** 2 / 2),
        color="0.45", linestyle=":", linewidth=2.5, label="True response")
ax.text(weekly["ad_spend"].max() / 2, ax.get_ylim()[1], "range of\nthe data",
        ha="center", va="top")
ax.set_xlabel("Weekly local advertising (hundreds of dollars)")
ax.set_ylabel("Units per store-week")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
save_flat(fig, "figures/fig4_4_ad_extrapolation_py.png")
print("\nfigures written")
