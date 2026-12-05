# Chapter 8: Whom Should We Target? Main analyses in Python.
# Thistlewood Pantry (fictional, simulated data).
# Run from the chapter folder: python3 python/ch08_main.py
# File paths are relative to the chapter folder (data/..., figures/...), as in the chapter.
# Each numbered block is one code block of the chapter, in order; sections marked
# (text) compute numbers the prose states without showing code. Plain ASCII.
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 20)

FIG_DIR = "figures"


def hr(x):
    print("\n==========", x, "==========")


truth = pd.read_csv("data/truth_customers_reader.csv")   # true values from the simulation
customers = pd.read_csv("data/customers.csv")

# ---- 1. Recency, frequency, and monetary scores (first version) ----
hr("1. Scores by quintile")
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

orders = pd.read_csv("data/orders.csv", parse_dates=["order_date"])
analysis_date = pd.Timestamp("2025-09-30")

cust = (orders.groupby("customer_id")
        .agg(last_order=("order_date", "max"), first_order=("order_date", "min"),
             n_orders=("order_id", "size"), spend=("order_total", "sum"))
        .reset_index())
cust["recency_days"] = (analysis_date - cust["last_order"]).dt.days

def quintile(x):
    # rank the values, then cut the ranks into five equal groups (1 = lowest)
    return pd.qcut(x.rank(method="first"), 5, labels=False) + 1

scored = cust.copy()
scored["R"] = quintile(-scored["recency_days"])
scored["F"] = quintile(scored["n_orders"])
scored["M"] = quintile(scored["spend"])

# (text) every score holds 1,200 customers
print(scored[["R", "F", "M"]].apply(lambda s: s.value_counts().sort_index()))

# ---- 2. Order counts against frequency scores ----
hr("2. Cross-tabulation")
print(pd.crosstab(scored["n_orders"].clip(upper=6), scored["F"]))

# ---- (text) What Went Wrong: the same scoring on a re-sorted file ----
hr("(text) row order and ties")
def score_counts(d):
    d = d.copy()
    d["R"] = quintile(-d["recency_days"])
    d["F"] = quintile(d["n_orders"])
    d["M"] = quintile(d["spend"])
    return d

ra = customers.set_index("customer_id")["resort_a"]
rb = customers.set_index("customer_id")["resort_b"]
v1a = score_counts(cust)
v1b = score_counts(cust.assign(pos=cust.customer_id.map(ra)).sort_values("pos")).sort_values("customer_id")
print("F score changes with row order:", (v1a["F"].values != v1b["F"].values).sum())

mailing0 = pd.read_csv("data/test_mailing.csv")
def mail_decision(d):
    m = d.merge(mailing0, on="customer_id")
    c = (m[m.mailed == 1].groupby(["R", "F", "M"])["ordered"].mean() > 1 / 18).rename("mail")
    out = d.merge(c.reset_index(), on=["R", "F", "M"], how="left")
    return out.set_index("customer_id")["mail"].fillna(False).sort_index()
print("Customers whose mailing decision flips:",
      (mail_decision(v1a) != mail_decision(v1b)).sum())

# ---- 2b. Re-sorting the file (shown before the first What Went Wrong box) ----
hr("2b. Re-sorting the file")
customers = pd.read_csv("data/customers.csv")      # resort_a, resort_b: the file in two other row orders
mailing = pd.read_csv("data/test_mailing.csv")

def rescore(d, f, m, order=None):             # the same scoring, with the rows in another order
    if order:
        pos = d["customer_id"].map(customers.set_index("customer_id")[order])
        d = d.assign(pos=pos).sort_values("pos")
    d = d.assign(R=quintile(-d["recency_days"]), F=quintile(d[f]), M=quintile(d[m]))
    return d.sort_values("customer_id").reset_index(drop=True)

def mail_flag(d):                             # the cell rule of the next section
    m = d.merge(mailing, on="customer_id").query("mailed == 1")
    rate = m.groupby(["R", "F", "M"])["ordered"].mean().rename("rate").reset_index()
    return d.merge(rate, on=["R", "F", "M"], how="left")["rate"].gt(1 / 18)

a, b = rescore(cust, "n_orders", "spend"), rescore(cust, "n_orders", "spend", "resort_a")
print("Count-based scores, re-sorted file: F changes", (a["F"] != b["F"]).sum(),
      " mailing decisions changed", (mail_flag(a) != mail_flag(b)).sum())
yrs = (analysis_date - cust["first_order"]).dt.days / 365.25
rt = cust.assign(opy=cust["n_orders"] / yrs, spy=cust["spend"] / yrs)
a, b = rescore(rt, "opy", "spy"), rescore(rt, "opy", "spy", "resort_b")
print("Distinct values of orders per year:", rt["opy"].nunique())
print("Rate-based scores, re-sorted file: F changes", (a["F"] != b["F"]).sum(),
      " R changes", (a["R"] != b["R"]).sum())

# ---- 3. Rates instead of counts ----
hr("3. Rates")
cust["years"] = (analysis_date - cust["first_order"]).dt.days / 365.25
cust["orders_per_year"] = cust["n_orders"] / cust["years"]
cust["spend_per_year"] = cust["spend"] / cust["years"]

scored = cust.copy()
scored["R"] = quintile(-scored["recency_days"])
scored["F"] = quintile(scored["orders_per_year"])
scored["M"] = quintile(scored["spend_per_year"])

# (text) re-sorting the file now
def score_rates(d):
    d = d.copy()
    d["R"] = quintile(-d["recency_days"])
    d["F"] = quintile(d["orders_per_year"])
    d["M"] = quintile(d["spend_per_year"])
    return d
v2b = score_rates(cust.assign(pos=cust.customer_id.map(rb)).sort_values("pos")).sort_values("customer_id")
print("rates: F changes", (scored["F"].values != v2b["F"].values).sum(),
      " R changes", (scored["R"].values != v2b["R"].values).sum())
print("distinct values of orders per year:", cust["orders_per_year"].nunique())

# (text) short tenure
hr("(text) short tenure")
short = cust["years"] < 0.25
print("tenure under 3 months:", short.sum(), " with one order:", (short & (cust.n_orders == 1)).sum())
print(cust.sort_values("orders_per_year", ascending=False)
      [["customer_id", "n_orders", "first_order", "orders_per_year"]].head(3))
top5 = scored["F"] == 5
print("top fifth with tenure under 3 months:", (top5 & short).sum(),
      " their median orders:", scored.loc[top5 & short, "n_orders"].median())
# (their true ordering rates, column rate of data/truth_customers_reader.csv, are for Exercise 17)

# ---- 4. Cells from the test mailing ----
hr("4. Cells")
mailing = pd.read_csv("data/test_mailing.csv")
breakeven = 1.00 / 18

mailed = scored.merge(mailing, on="customer_id").query("mailed == 1")
cells = (mailed.groupby(["R", "F", "M"])["ordered"]
         .agg(n="size", resp="sum").reset_index())
cells["rate"] = cells["resp"] / cells["n"]
cells["mail"] = cells["rate"] > breakeven
chosen = mailed.merge(cells.loc[cells["mail"], ["R", "F", "M"]], on=["R", "F", "M"])

def profit(d):
    return 18 * d["ordered"].sum() - 1 * len(d)

print("Break-even response rate:", round(breakeven, 4))
print("cells with customers:", len(cells), " cells marked mail:", cells["mail"].sum(),
      " cells under 20 customers:", (cells["n"] < 20).sum())
print("Mailed group: n", len(mailed), " responses", mailed["ordered"].sum(),
      " rate", round(mailed["ordered"].mean(), 3))
print("Chosen cells: n", len(chosen), " responses", chosen["ordered"].sum(),
      " share of responders", round(chosen["ordered"].sum() / mailed["ordered"].sum(), 3))
print("Profit mail chosen (test):", profit(chosen), " mail all:", profit(mailed))

# (text) cells
hr("(text) cells")
ci = cells.set_index(["R", "F", "M"])
print(ci.loc[[(5, 5, 5), (1, 1, 1), (4, 2, 4), (3, 2, 5), (5, 3, 1)]])
print("share of mailed in chosen cells: %.3f" % (len(chosen) / len(mailed)))
print("recency 1 cells:", (cells.R == 1).sum(), "marked", cells[cells.R == 1].mail.sum(),
      "| recency 2 cells:", (cells.R == 2).sum(), "marked", cells[cells.R == 2].mail.sum())
print(cells[(cells.R == 1) & cells.mail])

# ---- 5. Propensity models ----
hr("5. Propensity models")
lines = pd.read_csv("data/order_lines.csv")
products = pd.read_csv("data/products.csv")
cat = (lines.merge(products[["product_id", "category"]], on="product_id")
       .merge(orders[["order_id", "customer_id"]], on="order_id"))
cat["pasta"] = cat["category"] == "Pasta and Sauces"
cat["cookware"] = cat["category"] == "Cookware"
shares = cat.groupby("customer_id")[["pasta", "cookware"]].mean().add_prefix("share_")

feat = cust.merge(shares.reset_index(), on="customer_id").merge(mailing, on="customer_id")
feat["tenure_years"] = feat["years"]
feat["avg_order"] = feat["spend"] / feat["n_orders"]
X = ["recency_days", "tenure_years", "orders_per_year", "n_orders",
     "avg_order", "share_pasta", "share_cookware"]
build_t = feat.query("half == 'build' and mailed == 1")
eval_t = feat.query("half == 'eval' and mailed == 1").copy()

logit = smf.logit("ordered ~ " + " + ".join(X), data=build_t).fit(disp=0)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=25, random_state=11)
rf.fit(build_t[X], build_t["ordered"])
eval_t["p_logit"] = logit.predict(eval_t)
eval_t["p_rf"] = rf.predict_proba(eval_t[X])[:, 1]

def gains(d, score, k=10):
    d = d.sort_values(score, ascending=False, kind="stable").reset_index(drop=True)
    d["decile"] = np.ceil((d.index + 1) / len(d) * k).astype(int)
    g = d.groupby("decile")["ordered"].agg(n="size", rate="mean", resp="sum")
    g["cum_share"] = g["resp"].cumsum() / g["resp"].sum()
    g["lift"] = g["rate"] / d["ordered"].mean()
    return g.round(3)

print("Gains, logistic regression (evaluation half, mailed customers)")
print(gains(eval_t, "p_logit"))
print("AUC logistic: %.3f  random forest: %.3f"
      % (roc_auc_score(eval_t["ordered"], eval_t["p_logit"]),
         roc_auc_score(eval_t["ordered"], eval_t["p_rf"])))

# (text) propensity
hr("(text) propensity")
print(logit.summary2().tables[1].round(4))
print("odds ratio per day: %.4f  ; a year (358 days more than a week) %.3f"
      % (np.exp(logit.params["recency_days"]), np.exp(logit.params["recency_days"] * 358)))
print("mean response, evaluation mailed: %.3f" % eval_t["ordered"].mean())
g_rf = gains(eval_t, "p_rf")
print("Gains, random forest"); print(g_rf)
g_l = gains(eval_t, "p_logit")

# ---- 6. Mailed versus held out by recency score ----
hr("6. Held out by recency")
print(scored.merge(mailing, on="customer_id")
      .groupby(["R", "mailed"])["ordered"].agg(n="size", rate="mean").round(3))
hr("(text) true lift by recency score")
tl = scored.merge(truth, on="customer_id")
print((tl.groupby("R")["p_lift"].mean() * 100).round(1))

# ---- 7. Uplift models ----
hr("7. Uplift models")
feat["lrec"] = np.log1p(feat["recency_days"])         # log of days since last order
feat["lfreq"] = np.log(feat["orders_per_year"])
build_all = feat.query("half == 'build'")

# (1) two-model approach: separate regressions for mailed and held-out customers
fml = "ordered ~ " + " + ".join(X)
m_t = smf.logit(fml, data=build_all.query("mailed == 1")).fit(disp=0)
m_c = smf.logit(fml, data=build_all.query("mailed == 0")).fit(disp=0)
feat["uplift_two"] = m_t.predict(feat) - m_c.predict(feat)

# (2) one regression with every measure interacted with the mailing
m_int = smf.logit("ordered ~ (lrec + lfreq + I(lrec**2)) * mailed", data=build_all).fit(disp=0)

def pred_uplift(m, d):
    return m.predict(d.assign(mailed=1)) - m.predict(d.assign(mailed=0))

feat["uplift_int"] = pred_uplift(m_int, feat)

hr("(text) uplift building half")
bc = build_all.query("mailed == 0")
print("held-out customers in building half:", len(bc), " ordered:", bc["ordered"].sum())
print(m_int.summary2().tables[1].round(3))

hr("7b. Interaction model versus separate regressions")
fml3 = "ordered ~ lrec + lfreq + I(lrec**2)"
m_t3 = smf.logit(fml3, data=build_all.query("mailed == 1")).fit(disp=0)
m_c3 = smf.logit(fml3, data=build_all.query("mailed == 0")).fit(disp=0)
up_separate = m_t3.predict(feat) - m_c3.predict(feat)
print((up_separate - feat["uplift_int"]).abs().max())   # largest gap over all 6,000 customers

# ---- 8. Qini comparison on the evaluation half ----
hr("8. Qini")
ev = feat.query("half == 'eval'").copy()
ev["propensity"] = logit.predict(ev)
rng = np.random.default_rng(3)
ev["random"] = rng.random(len(ev))

def qini(d, score, shares=(0.1, 0.3, 0.5, 1.0)):
    d = d.sort_values(score, ascending=False, kind="stable")
    out = []
    for s in shares:
        top = d.head(round(s * len(d)))
        n_t, n_c = top["mailed"].sum(), (1 - top["mailed"]).sum()
        out.append(top.loc[top.mailed == 1, "ordered"].sum()
                   - top.loc[top.mailed == 0, "ordered"].sum() * n_t / n_c)
    return out

qi = pd.DataFrame({"share": [0.1, 0.3, 0.5, 1.0]})
for name, col in [("two_model", "uplift_two"), ("interaction", "uplift_int"),
                  ("propensity", "propensity"), ("random", "random")]:
    qi[name] = qini(ev, col)
print("Incremental orders among treated customers in the top share (evaluation half)")
print(qi.round(1).to_string(index=False))

hr("(text) Qini at every tenth")
all_sh = tuple(np.round(np.arange(0.1, 1.01, 0.1), 1))
qa = pd.DataFrame({"share": all_sh})
for name, col in [("two_model", "uplift_two"), ("interaction", "uplift_int"),
                  ("propensity", "propensity"), ("random", "random")]:
    qa[name] = qini(ev, col, all_sh)
print(qa.round(1).to_string(index=False))
print("expected for a random ranking at 30 percent: %.1f" % (0.3 * qa["random"].iloc[-1]))
print("held-out customers in evaluation half:", (ev.mailed == 0).sum())

# ---- 8a. Table 8.1 from the reader truth file (shown before the table) ----
hr("8a. Table 8.1")
truth = pd.read_csv("data/truth_customers_reader.csv")   # true chance of ordering without, true uplift
allc = feat.merge(truth, on="customer_id")
allc["p_logit"], allc["p_rf"] = logit.predict(allc), rf.predict_proba(allc[X])[:, 1]

def top(score, share):                            # the highest-scoring share of all customers
    return (score.rank(ascending=False, method="first") <= share * len(allc)).to_numpy()

policies = {"Mail everyone": np.ones(len(allc), bool),
            "Top 30 percent by propensity (logistic)": top(allc.p_logit, 0.3),
            "Top 30 percent by propensity (random forest)": top(allc.p_rf, 0.3),
            "Recency score 4 or 5": (quintile(-allc.recency_days) >= 4).to_numpy(),
            "Top 30 percent by two-model uplift": top(allc.uplift_two, 0.3),
            "Two-model uplift above break-even": (allc.uplift_two > 1 / 18).to_numpy(),
            "Interaction-model uplift above break-even": (allc.uplift_int > 1 / 18).to_numpy(),
            "Top 30 percent by interaction-model uplift": top(allc.uplift_int, 0.3),
            "True uplift above break-even (unknowable)": (allc.p_lift > 1 / 18).to_numpy()}
t81 = pd.DataFrame([{"rule": name, "mailed": int(sel.sum()),
                     "incremental_orders": round(float(allc.p_lift[sel].sum()), 1),
                     "incremental_profit": round(float(18 * allc.p_lift[sel].sum() - sel.sum()))}
                    for name, sel in policies.items()])
print(t81.to_string(index=False))

# ---- 8b. Median recency and true values of the top shares (shown before the What Went Wrong box) ----
hr("8b. Top 30 percent and true values")
for col, label in [("p_logit", "logistic"), ("p_rf", "random forest")]:
    print(f"Top 30 percent by {label}: median days since last order "
          f"{allc.recency_days[top(allc[col], 0.3)].median():.0f}")
t10 = top(allc.p_logit, 0.1)                       # top tenth by propensity
print(f"Top tenth by propensity: true chance without the catalog {100 * allc.p_base[t10].mean():.1f}%,"
      f" true uplift {100 * allc.p_lift[t10].mean():.1f} points")
print(f"Correlation of propensity with the true baseline {allc.p_logit.corr(allc.p_base):.2f},"
      f" with the true uplift {allc.p_logit.corr(allc.p_lift):.2f}")

# ---- (text) Table 8.1: true incremental profit of each rule ----
hr("(text) Table 8.1")
allc = feat.merge(truth[["customer_id", "p_base", "p_lift"]], on="customer_id")
allc["propensity"] = logit.predict(allc)
allc["rf_prop"] = rf.predict_proba(allc[X])[:, 1]
n_all = len(allc)

def rule_value(sel):
    sel = np.asarray(sel)
    inc = allc["p_lift"].values[sel].sum()
    return pd.Series({"mailed": sel.sum(), "incremental_orders": round(inc, 1),
                      "incremental_profit": round(inc * 18 - sel.sum() * 1)})

def top_share(score, s):
    return (score.rank(ascending=False, method="first") <= s * n_all).values

rules_t = pd.DataFrame({
    "mail_everyone": rule_value(np.ones(n_all, bool)),
    "top30_propensity": rule_value(top_share(allc["propensity"], 0.3)),
    "top30_rf": rule_value(top_share(allc["rf_prop"], 0.3)),
    "recency_4_or_5": rule_value((quintile(-allc["recency_days"]) >= 4).values),
    "top30_two_model": rule_value(top_share(allc["uplift_two"], 0.3)),
    "two_model_above": rule_value((allc["uplift_two"] > 1 / 18).values),
    "top30_interaction": rule_value(top_share(allc["uplift_int"], 0.3)),
    "interaction_above": rule_value((allc["uplift_int"] > 1 / 18).values),
    "true_best": rule_value((allc["p_lift"] > 1 / 18).values)}).T
print(rules_t)
print("Correlation of propensity with true uplift: %.3f  with true baseline: %.3f"
      % (np.corrcoef(allc.propensity, allc.p_lift)[0, 1], np.corrcoef(allc.propensity, allc.p_base)[0, 1]))
top10 = top_share(allc["propensity"], 0.1)
print("top tenth by propensity: true baseline %.3f  true lift %.3f"
      % (allc.p_base[top10].mean(), allc.p_lift[top10].mean()))
t30l = top_share(allc["propensity"], 0.3); t30r = top_share(allc["rf_prop"], 0.3)
print("median days since last order, top 30 percent: logistic %.0f  forest %.0f"
      % (allc.recency_days[t30l].median(), allc.recency_days[t30r].median()))
print("overlap of logistic and forest top 30 percent:", (t30l & t30r).sum())

# true cell rule
cell_rule = scored.merge(cells.loc[cells["mail"], ["R", "F", "M"]], on=["R", "F", "M"])
cr = truth.set_index("customer_id").loc[cell_rule.customer_id]
print("cell rule: customers %d  true incremental profit %.0f"
      % (len(cr), cr.p_lift.sum() * 18 - len(cr)))
r45 = rules_t.loc["recency_4_or_5"]
print("mail all and recency 4-5 profits:", rules_t.loc["mail_everyone", "incremental_profit"],
      r45["incremental_profit"])

# (text) the planted error: response of mailed customers by uplift tenth
hr("(text) response of mailed customers by uplift tenth")
ev2 = ev.merge(truth[["customer_id", "p_base", "p_lift"]], on="customer_id")
ev2["up_dec"] = pd.qcut(ev2["uplift_int"].rank(ascending=False, method="first"), 10, labels=False) + 1
print(ev2[ev2.mailed == 1].groupby("up_dec")["ordered"].agg(["size", "mean"]).round(3))
b10 = ev2[ev2.up_dec == 10]
print("bottom tenth: median days %.0f  median orders/yr %.1f  true baseline %.3f  true lift %.3f"
      % (b10.recency_days.median(), b10.orders_per_year.median(), b10.p_base.mean(), b10.p_lift.mean()))

# ---- 8c. Response by tenth of predicted uplift (shown before the second What Went Wrong box) ----
hr("8c. Response by uplift tenth")
ev["tenth"] = pd.qcut(ev["uplift_int"].rank(ascending=False, method="first"), 10, labels=False) + 1
print("Response rate of mailed customers by tenth of predicted uplift (1 = highest):")
print(ev.query("mailed == 1").groupby("tenth")["ordered"].mean().round(3).to_string())
low = ev[ev["tenth"] == 10].merge(truth, on="customer_id")
print(f"Bottom tenth: median days since last order {low['recency_days'].median():.0f},"
      f" median orders per year {low['orders_per_year'].median():.1f}")
print(f"Bottom tenth, true values: chance without the catalog {100 * low.p_base.mean():.1f}%,"
      f" uplift {100 * low.p_lift.mean():.1f} points")

# (text) Figure 8.3: profit curves
hr("(text) profit curves")
def curve(score):
    o = np.argsort(-score.values, kind="stable")
    return np.cumsum(allc["p_lift"].values[o] * 18 - 1)
cv = {"Propensity to order": curve(allc["propensity"]),
      "Modeled uplift": curve(allc["uplift_int"]),
      "True uplift (unknowable)": curve(allc["p_lift"])}
for k, v in cv.items():
    print("%-26s best %.0f at %d  minimum %.0f at %d" % (k, v.max(), v.argmax() + 1, v.min(), v.argmin() + 1))
cp = cv["Propensity to order"]
print("propensity curve turns positive after", np.where((cp > 0) & (np.arange(n_all) > cp.argmin()))[0][0] + 1)

# ---- Figures 8.1 to 8.3 (the random forest differs from the R version) ----
# Saved as *_py.png, 1600 pixels wide, white background, large labels.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from PIL import Image
plt.rcParams.update({"font.size": 14, "axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 15})

def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)   # flatten any transparency

fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="white")
for g, lab, ls in [(g_l, "Logistic regression", "-"), (g_rf, "Random forest", "--")]:
    ax.plot([0] + list(g.index * 10), [0] + list(g["cum_share"] * 100), ls, marker="o",
            markersize=6, linewidth=2, color="black", label=lab)
ax.plot([0, 100], [0, 100], color="grey", linewidth=1)
ax.set_xlabel("Percent of mailed customers contacted, highest scores first")
ax.set_ylabel("Percent of orders captured")
ax.legend(loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, "fig8_1_gains_py.png")

# Figure 8.2: share ordering by recency score, mailed versus held out
h = scored.merge(mailing, on="customer_id").groupby(["R", "mailed"])["ordered"].mean().unstack()
fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="white")
x = np.arange(1, 6)
ax.bar(x - 0.19, h[0] * 100, width=0.36, color="0.7", label="Held out")
ax.bar(x + 0.19, h[1] * 100, width=0.36, color="0.25", label="Mailed")
ax.set_xticks(x)
ax.set_xlabel("Recency score (5 = most recent)")
ax.set_ylabel("Percent who ordered within 30 days")
ax.legend(loc="upper left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, "fig8_2_holdout_py.png")

# Figure 8.3: true incremental profit by number mailed
fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="white")
for (lab, v), ls in zip(cv.items(), ["-", "--", ":"]):
    ax.plot(np.arange(1, n_all + 1), v, ls, linewidth=2, color="black", label=lab)
ax.axhline(0, color="grey", linewidth=1)
ax.set_xlabel("Customers mailed, in order of the ranking")
ax.set_ylabel("True incremental profit ($)")
ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax.legend(loc="lower right", frameon=False, handlelength=2.5)
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, "fig8_3_profit_curves_py.png")

# ---- 9. Item-based recommender, as the assistant first built it ----
hr("9. Recommender")
purch = lines.merge(orders[["order_id", "customer_id", "order_date"]], on="order_id")
B = pd.crosstab(purch["customer_id"], purch["product_id"]).clip(upper=1)   # 1 = bought
Bm = B.to_numpy()

norms = np.sqrt(Bm.sum(axis=0))
S = Bm.T @ Bm / np.outer(norms, norms)    # cosine similarity of every pair
np.fill_diagonal(S, 0)                    # a product is not its own neighbor
scores = Bm @ S                           # summed similarity to items owned

# ---- 10. Most similar to fresh pasta ----
hr("10. Most similar to fresh pasta")
names = products.set_index("product_id")["product"]
print("Most similar to fresh pasta:")
top3 = np.argsort(-S[11])[:3]             # row 11 is product 12, fresh pasta
print(pd.Series(S[11, top3], index=names[B.columns[top3]].values).round(3))

# ---- 11. The assistant's evaluation ----
hr("11. Naive evaluation")
S_all = Bm.T @ Bm / np.outer(norms, norms)       # diagonal left at 1
rec = np.argsort(-(Bm @ S_all), axis=1)[:, :3]   # top three, owned products included
hit = Bm[np.arange(len(Bm))[:, None], rec].max(axis=1) == 1
print("Naive hit rate (same purchases used to build and to check):", hit.mean())

# ---- 12. Held-out evaluation ----
hr("12. Held-out evaluation")
def holdout(cutoff, end):
    # purchase table before the cutoff; first-time purchases from cutoff to end
    before = purch[purch["order_date"] < cutoff]
    after = purch[(purch["order_date"] >= cutoff) & (purch["order_date"] <= end)]
    Bt = pd.crosstab(before["customer_id"], before["product_id"]).clip(upper=1)
    Bt = Bt.reindex(columns=range(1, 31), fill_value=0)
    seen = before[["customer_id", "product_id"]].drop_duplicates()
    new = (after[["customer_id", "product_id"]].drop_duplicates()
           .merge(seen, how="left", indicator=True).query("_merge == 'left_only'"))
    new = new[new["customer_id"].isin(Bt.index)]
    return Bt, new.groupby("customer_id")["product_id"].apply(set)

def hit_rate(score, Bt, new, k=3):
    rows = Bt.index.get_indexer(new.index)
    s = np.asarray(score, dtype=float)[rows]
    s[Bt.to_numpy()[rows] == 1] = -np.inf             # never recommend what they own
    top = Bt.columns.to_numpy()[np.argsort(-s, axis=1, kind="stable")[:, :k]]
    return np.mean([len(set(t) & b) > 0 for t, b in zip(top, new)])

Bt, new = holdout(pd.Timestamp("2025-04-01"), analysis_date)
Btm = Bt.to_numpy()
nt = np.sqrt(Btm.sum(axis=0))
St = Btm.T @ Btm / np.outer(nt, nt)
np.fill_diagonal(St, 0)
best_sellers = np.tile(Btm.sum(axis=0), (len(Btm), 1))
rng = np.random.default_rng(2)

print("Customers evaluated:", len(new))
print("Held-out hit rate, collaborative filtering:", round(hit_rate(Btm @ St, Bt, new), 3))
print("Held-out hit rate, best sellers:", round(hit_rate(best_sellers, Bt, new), 3))
print("Held-out hit rate, random:", round(hit_rate(rng.random(Btm.shape), Bt, new), 3))

hr("(text) recommender checks")
print("customers with purchases before cutoff:", len(Bt))
print("C00110:", purch[purch.customer_id == "C00110"].merge(products, on="product_id")
      .sort_values("order_date")[["order_date", "product"]].to_string(index=False))
# (the true-preference ceiling, 72.5 percent, comes from the simulation; the true preferences are not in the reader files)
# planted-error exercise: similarities from all purchases, owned products excluded
print("exercise leak (similarities from all purchases):",
      round(hit_rate(Btm @ np.where(np.eye(30) == 1, 0, S), Bt, new), 3))

# ---- 13. Matrix factorization ----
hr("13. Matrix factorization")
def svd_fit(Bt):
    Bm = Bt.to_numpy()
    mu = Bm.mean(axis=0)                             # each product's purchase rate
    U, d, Vt = np.linalg.svd(Bm - mu, full_matrices=False)
    return lambda k: U[:, :k] * d[:k] @ Vt[:k] + mu  # rank-k reconstruction

recon = svd_fit(Bt)
Bv, new_v = holdout(pd.Timestamp("2024-10-01"), pd.Timestamp("2025-03-31"))
recon_v = svd_fit(Bv)
ranks = [0, 2, 4, 6, 8, 12, 20, 29]
res = pd.DataFrame({
    "rank": ranks,
    "train_error": [((Btm - recon(k)) ** 2).mean() for k in ranks],
    "validation_hit": [hit_rate(recon_v(k), Bv, new_v) for k in ranks],
    "heldout_hit": [hit_rate(recon(k), Bt, new) for k in ranks]})
print(res.round({"train_error": 4, "validation_hit": 3, "heldout_hit": 3}).to_string(index=False))
k_best = res.loc[res["validation_hit"].idxmax(), "rank"]
print("Rank chosen on validation data:", k_best)
print("Held-out hit rate, item-based:", round(hit_rate(Btm @ St, Bt, new), 3),
      " factorization at chosen rank:", round(hit_rate(recon(k_best), Bt, new), 3))

hr("(text) factors")
mu_t = Btm.mean(axis=0)
U, d, Vt = np.linalg.svd(Btm - mu_t, full_matrices=False)
for f in range(2):
    o = np.argsort(Vt[f])
    print("Factor", f + 1, "one end:", list(names.values[o[:3]]), "| other end:", list(names.values[o[-3:]]))
print("variation explained by 6 and 20 factors: %.3f %.3f"
      % ((d[:6] ** 2).sum() / (d ** 2).sum(), (d[:20] ** 2).sum() / (d ** 2).sum()))
print("held-out hit at 20 factors:", round(hit_rate(recon(20), Bt, new), 3))

# ---- 14. Association rules for pairs of products ----
hr("14. Baskets")
baskets = lines[["order_id", "product_id"]].drop_duplicates()
n_baskets = baskets["order_id"].nunique()
n_item = baskets["product_id"].value_counts()
pairs = (baskets.merge(baskets, on="order_id", suffixes=("_a", "_b"))
         .query("product_id_a != product_id_b")
         .groupby(["product_id_a", "product_id_b"]).size()
         .rename("n_both").reset_index())
rules = pairs.assign(a=pairs["product_id_a"].map(names), b=pairs["product_id_b"].map(names),
                     support=pairs["n_both"] / n_baskets,
                     confidence=pairs["n_both"] / pairs["product_id_a"].map(n_item))
rules["lift"] = rules["confidence"] / (rules["product_id_b"].map(n_item) / n_baskets)
cols = ["a", "b", "n_both", "support", "confidence", "lift"]
print(rules.sort_values("lift", ascending=False, kind="stable")[cols]
      .head(4).round(3).to_string(index=False))

# ---- 15. Minimum support ----
hr("15. Minimum support")
print(rules.query("support >= 0.01").sort_values("lift", ascending=False, kind="stable")[cols]
      .head(4).round(3).to_string(index=False))

hr("(text) baskets")
print("orders:", n_baskets, " lines:", len(lines), " products per order: %.2f" % (len(lines) / n_baskets))
print("order 8:", list(lines[lines.order_id == 8].product_id.map(names)))
print("pairs:", len(rules) // 2, " with support >= 1 percent:", (rules.support >= 0.01).sum() // 2,
      " with support >= 0.5 percent:", (rules.support >= 0.005).sum() // 2)

# ---- 16. The display experiment ----
hr("16. Display test")
dt = pd.read_csv("data/display_test.csv")
print(dt.groupby("display_together")["sauce_units"].agg(weeks="size", mean_units="mean"))
shown = dt.loc[dt["display_together"] == 1, "sauce_units"]
usual = dt.loc[dt["display_together"] == 0, "sauce_units"]
t = stats.ttest_ind(shown, usual, equal_var=False)
ci = t.confidence_interval()
print(f"Difference (display minus no display): {shown.mean() - usual.mean():.1f}"
      f"  95% CI: {ci.low:.1f} {ci.high:.1f}  p = {t.pvalue:.3f}")
