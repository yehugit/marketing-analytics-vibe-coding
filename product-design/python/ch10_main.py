# Chapter 10: What Should We Build? Main analysis in Python.
# Run from the chapter folder: python3 python/ch10_main.py
# Blocks marked "#### doc block" appear in the chapter in this order; the rest
# computes numbers quoted in the prose, Figure 10.2, and checks (not shown in the chapter).
import numpy as np
import pandas as pd
from scipy.optimize import minimize

#### doc block 1: the likelihood
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import pymc as pm                                    # used in python/ch10_hb.py
import arviz as az

def probs(b, X, task):
    v = X @ b
    ev = np.exp(v - v.max())                         # one constant for every row: avoids overflow
    return ev / np.bincount(task, weights=ev)[task]  # divide by the sum within each task

def neg_ll(b, X, y, task):
    return -np.sum(np.log(probs(b, X, task)[y == 1]))

#### doc block 2: pooled conditional logit
cbc = pd.read_csv("data/cbc_choices.csv")
cbc["price_usd"] = cbc["price"].str.replace("[$,]", "", regex=True).astype(float)  # "$1,500" becomes 1500
# dummy variables (bases: Halverton, 40 miles, hub motor, 62 pounds), price in $100s
X = pd.DataFrame({"rivetta": cbc.brand == "Rivetta", "corwin": cbc.brand == "Corwin",
                  "range70": cbc.range == 70, "range100": cbc.range == 100,
                  "middrive": cbc.motor == "Mid-drive", "light": cbc.weight == 50}).astype(float)
X["price100"] = cbc.price_usd / 100
y = cbc["chosen"].to_numpy()
task = cbc.groupby(["resp", "task"]).ngroup().to_numpy()   # one id per respondent-task pair

def fit_logit(X):
    # maximize the likelihood; standard errors from its curvature at the maximum
    Xv = X.to_numpy()
    b = minimize(neg_ll, np.zeros(Xv.shape[1]), args=(Xv, y, task), method="BFGS").x
    p = probs(b, Xv, task)
    xbar = np.column_stack([np.bincount(task, weights=p * Xv[:, j]) for j in range(Xv.shape[1])])
    info = (Xv * p[:, None]).T @ Xv - xbar.T @ xbar
    return pd.DataFrame({"term": X.columns, "estimate": b, "se": np.sqrt(np.diag(np.linalg.inv(info)))})

m_dol = fit_logit(X)
print("Pooled model, price in $100s")
print(m_dol.round({"estimate": 4, "se": 5}).to_string(index=False))

#### doc block 2b: true part-worths (Table 10.2)
truth = pd.read_csv("data/true_partworths.csv").set_index("segment")
tab = truth.drop(columns="share").T[["Population average", "Commuters", "Weekenders"]]
tab.insert(0, "estimate", m_dol.set_index("term")["estimate"].round(2))
print(tab.to_string())

#### doc block 3: attribute importance
# price as dummies for $1,500 and $2,400 (base $900)
X_dum = X.drop(columns="price100")
X_dum["p1500"] = (cbc.price_usd == 1500).astype(float)
X_dum["p2400"] = (cbc.price_usd == 2400).astype(float)
pw = fit_logit(X_dum).set_index("term")["estimate"]
# range of each attribute's part-worths, base level counted as zero
def spread(*levels):
    return max(0, *levels) - min(0, *levels)
rng = pd.Series({"Brand": spread(pw.rivetta, pw.corwin), "Range": spread(pw.range70, pw.range100),
                 "Motor": spread(pw.middrive), "Weight": spread(pw.light),
                 "Price": spread(pw.p1500, pw.p2400)})
print("Attribute importance (percent of summed ranges)")
print((100 * rng / rng.sum()).round(1).to_string())

#### doc block 4: price labels as categories (the planted error)
# price labels as categories, one dummy per label after the first
M = pd.get_dummies(cbc["price"], prefix="price", drop_first=True).astype(float)
X_lab = pd.concat([X.drop(columns="price100"), M], axis=1)
m_lab = fit_logit(X_lab)
print(m_lab.iloc[6:].round({"estimate": 4, "se": 4}).to_string(index=False))
# dollars per utility point: tested price range over the $2,400 part-worth
b_lab = m_lab.set_index("term")["estimate"]
dpp_lab = (2400 - 900) / abs(b_lab["price_$2,400"])
print(f"\nDollars per utility point, labels model (assumed base $900): ${dpp_lab:.0f}")
print(f"WTP for 100 vs 40 miles, labels model: ${b_lab['range100'] * dpp_lab:.0f}")

#### doc block 4b: corrected base (What Went Wrong box)
dpp_dum = (2400 - 900) / abs(pw["p2400"])        # base $900, as intended
print(f"Dollars per utility point, base $900: ${dpp_dum:.0f}; "
      f"WTP for 100 vs 40 miles: ${pw['range100'] * dpp_dum:.0f}")

#### doc block 5: the E-step
def e_step(B, pi_k):
    # log-likelihood of each respondent's 12 choices under each class
    L = np.column_stack([np.bincount(rid[y == 1], weights=np.log(probs(B[k], Xv, task)[y == 1]))
                         for k in range(K)])
    L = L + np.log(pi_k)
    post = np.exp(L - L.max(axis=1, keepdims=True))
    return post / post.sum(axis=1, keepdims=True)    # one row per respondent: class probabilities

#### doc block 6: latent class logit by EM
# respondent index 0..499, and a likelihood with a weight per row
Xv, rid, K = X.to_numpy(), cbc.groupby("resp").ngroup().to_numpy(), 2
def neg_ll_w(b, w):
    p = probs(b, Xv, task)
    return -np.sum(w[y == 1] * np.log(p[y == 1]))
# start from the pooled estimates, pulled apart, with equal class sizes
pooled = m_dol["estimate"].to_numpy()
B = np.vstack([pooled * [1, 1, 1.4, 1.4, 0.7, 1.4, 0.6], pooled * [1, 1, 0.6, 0.6, 1.4, 0.6, 1.6]])
pi_k = np.array([0.5, 0.5])
for it in range(60):
    post = e_step(B, pi_k)                           # E-step, as above
    pi_k = post.mean(axis=0)                         # class sizes
    # M-step: each class's logit, every respondent weighted by class probability
    for k in range(K):
        B[k] = minimize(neg_ll_w, B[k], args=(post[rid, k],), method="BFGS").x
order = np.argsort(-B[:, 3])                         # range-loving class first
B, pi_k, post = B[order], pi_k[order], post[:, order]
lc = pd.DataFrame(B, columns=X.columns).round(3)
lc.insert(0, "share", pi_k.round(3))
lc.insert(0, "class", ["Class 1", "Class 2"])
print(lc.to_string(index=False))
# check against each rider's true segment
ind = pd.read_csv("data/true_individual.csv")
seg = ind["segment"].to_numpy()
print("Share of true Commuters assigned to Class 1:", round((post[seg == "Commuters", 0] > 0.5).mean(), 3),
      " Share of true Weekenders assigned to Class 2:", round((post[seg == "Weekenders", 1] > 0.5).mean(), 3))
wtp = lambda b: -b[3] / b[6] * 100
print(f"WTP for 100 vs 40 miles: Class 1 ${wtp(B[0]):.0f}, Class 2 ${wtp(B[1]):.0f}")

#### doc block 7: market simulator
# one row per product, coded like the choice data
def prod(name, brand, range_mi, motor, weight, price):
    return dict(product=name, brand=brand, range=range_mi, motor=motor, weight=weight, price_usd=price)
base = pd.DataFrame([prod("Halverton Commute 70", "Halverton", 70, "Mid-drive", 62, 1500),
                     prod("Rivetta Range 100", "Rivetta", 100, "Hub", 50, 2400),
                     prod("Corwin Basic", "Corwin", 40, "Hub", 62, 900)])
def code(d):
    return np.column_stack([d.brand == "Rivetta", d.brand == "Corwin", d.range == 70, d.range == 100,
                            d.motor == "Mid-drive", d.weight == 50, d.price_usd / 100]).astype(float)
# logit shares: each product's exponentiated utility over the sum across products
def shares(mk, b):
    e = np.exp(code(mk) @ b)
    return e / e.sum()
def sim_all(mk):
    lc_s = pi_k[0] * shares(mk, B[0]) + pi_k[1] * shares(mk, B[1])   # weighted by class size
    V = ind[X.columns].to_numpy() @ code(mk).T                         # each rider's true utilities
    P = np.exp(V) / np.exp(V).sum(axis=1, keepdims=True)
    return pd.DataFrame({"product": mk["product"], "pooled": (100 * shares(mk, pooled)).round(1),
                         "latent_class": (100 * lc_s).round(1), "true": (100 * P.mean(axis=0)).round(1)})
s0 = sim_all(base)
print(s0.to_string(index=False))

#### doc block 7b: share points lost to the Commute 100 (Table 10.3)
c100 = prod("Halverton Commute 100", "Halverton", 100, "Mid-drive", 50, 2400)
s2 = sim_all(pd.concat([base, pd.DataFrame([c100])], ignore_index=True))
cols = ["pooled", "latent_class", "true"]
lost = (s0[cols] - s2[cols].iloc[:3]).round(1)     # share points each bike loses
lost.insert(0, "product", base["product"])
print(lost.to_string(index=False))

#### doc block 8: an identical second model
# the same bike under a second name
sport = prod("Halverton Commute 70 Sport", "Halverton", 70, "Mid-drive", 62, 1500)
dup = pd.concat([base, pd.DataFrame([sport])], ignore_index=True)
s1 = sim_all(dup)
print(s1[["product", "pooled", "latent_class"]].to_string(index=False))

#### doc block 8b: calibrated forecast (What Went Wrong box, Table 10.4)
past = pd.read_csv("data/past_launches.csv")      # 15 past launches
top3 = ["Definitely", "Probably", "Might"]
w = np.linalg.lstsq(past[top3], past["trial"], rcond=None)[0]            # conversion weights
rep = np.linalg.lstsq(past[["stated_repeat"]], past["observed_repeat"], rcond=None)[0][0]
share = pd.read_csv("data/concept_test.csv")["intention"].value_counts(normalize=True)
hh, aware, avail, stated = 30e6, 0.45, 0.65, 0.55
reach = aware * avail
trial = pd.Series({"Top two boxes at face value": (share["Definitely"] + share["Probably"]) * reach,
                   "Calibrated to past launches": (w * share[top3]).sum() * reach,
                   # the simulation's true conversion rates and repeat factor
                   "Truth": (np.array([0.42, 0.14, 0.04, 0.01]) * share[top3 + ["Probably not"]]).sum() * reach})
repeat = pd.Series([stated, stated * rep, 0.40 * stated], index=trial.index)
print("Conversion weights:", w.round(2), " repeat factor:", round(rep, 2))
print(pd.DataFrame({"trial_pct": (100 * trial).round(1), "trial_households_m": (hh * trial / 1e6).round(2),
                    "repeat_share": repeat.round(3),
                    "long_run_share_pct": (100 * trial * repeat).round(2)}).to_string())

#### end of doc blocks
# ---------------------------------------------------------------- numbers quoted in the prose
print("\n==== prose numbers (not shown in the chapter) ====")
import statsmodels.api as sm
cl = sm.ConditionalLogit(y, X.to_numpy(), groups=task).fit(disp=0)
print("check, packaged conditional logit (Newton):", np.round(cl.params, 4), np.round(cl.bse, 5))
print("rows:", len(cbc), " respondent-task pairs:", task.max() + 1,
      " rows per pair:", sorted(set(np.bincount(task).tolist())),
      " chosen per pair:", sorted(set(np.bincount(task, weights=y).astype(int).tolist())))
Xa = X.to_numpy()
b = m_dol.set_index("term")["estimate"]
task_only = cbc["task"].to_numpy() - 1                     # the mistake: task column alone
wrong = minimize(neg_ll, np.zeros(7), args=(Xa, y, task_only), method="BFGS").x
print("task column alone:", np.round(wrong, 4), " WTP", round(-wrong[3] / wrong[6] * 100),
      "vs", round(-b.range100 / b.price100 * 100))
print("dummies model:", pw.round(4).to_dict())
print("WTP range100 $%.0f, middrive $%.0f, light $%.0f" %
      tuple(-b[k] / b.price100 * 100 for k in ["range100", "middrive", "light"]))
truth = pd.read_csv("data/true_partworths.csv")
ind_wtp = -ind.range100 / ind.price100 * 100
print("true mean of individual WTP $%.0f, median $%.0f, ratio of true averages $%.0f" %
      (ind_wtp.mean(), ind_wtp.median(), -truth.range100[2] / truth.price100[2] * 100))
dpp_dum = 1500 / abs(pw.p2400)
print("correct base $900: dollars per point $%.0f, WTP $%.0f" % (dpp_dum, pw.range100 * dpp_dum))
print("true segment WTP:", (-truth.range100 / truth.price100 * 100).round(0).tolist())
print("combined Halverton with the Sport: pooled %.1f, latent class %.1f" %
      (s1.pooled[0] + s1.pooled[3], s1.latent_class[0] + s1.latent_class[3]))

# Table 10.3: premium long-range model
new = pd.concat([base, pd.DataFrame([prod("Halverton Commute 100", "Halverton", 100, "Mid-drive", 50, 2400)])],
                ignore_index=True)
s2 = sim_all(new)
print(s2.to_string(index=False))
lost = (s0[["pooled", "latent_class", "true"]] - s2[["pooled", "latent_class", "true"]].iloc[:3]).round(1)
lost.insert(0, "product", base["product"])
print("Table 10.3, share points lost:\n" + lost.to_string(index=False))


# ---------------------------------------------------------------- pretest market (Table 10.4)
past = pd.read_csv("data/past_launches.csv")
w = sm.OLS(past["trial"], past[["Definitely", "Probably", "Might"]]).fit().params
rep_ratio = sm.OLS(past["observed_repeat"], past[["stated_repeat"]]).fit().params.iloc[0]
print("\nconversion weights", w.round(3).to_dict(), " repeat factor", round(rep_ratio, 3))
boxes = ["Definitely", "Probably", "Might", "Probably not", "Definitely not"]
share = pd.read_csv("data/concept_test.csv")["intention"].value_counts(normalize=True).reindex(boxes)
print("intention shares", share.round(3).to_dict())
households, awareness, avail, stated_repeat = 30e6, 0.45, 0.65, 0.55
true_conv = np.array([0.42, 0.14, 0.04, 0.01, 0]); true_repeat = 0.40 * stated_repeat
naive = (share["Definitely"] + share["Probably"]) * awareness * avail
calib = (w * share[["Definitely", "Probably", "Might"]]).sum() * awareness * avail
true_trial = (true_conv * share.to_numpy()).sum() * awareness * avail
tab = pd.DataFrame({"approach": ["Top two boxes at face value", "Calibrated to past launches", "Simulation truth"],
                    "trial_pct": (100 * np.array([naive, calib, true_trial])).round(1),
                    "trial_households_m": (households * np.array([naive, calib, true_trial]) / 1e6).round(2),
                    "repeat_share": np.round([stated_repeat, stated_repeat * rep_ratio, true_repeat], 3),
                    "long_run_share_pct": (100 * np.array([naive * stated_repeat, calib * stated_repeat * rep_ratio,
                                                           true_trial * true_repeat])).round(2)})
print(tab.to_string(index=False))

# ---------------------------------------------------------------- Figure 10.2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
vals = {"Pooled logit": [s0.pooled[0], s1.pooled[0] + s1.pooled[3]],
        "Latent class logit": [s0.latent_class[0], s1.latent_class[0] + s1.latent_class[3]]}
fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
xpos = np.arange(2)
for i, (lab, v) in enumerate(vals.items()):
    bars = ax.bar(xpos + (i - 0.5) * 0.35, v, width=0.35, label=lab, color=["#555555", "#aaaaaa"][i])
    for bar, val in zip(bars, v):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=3)
ax.axhline(s0.pooled[0], linestyle="--", color="black", linewidth=1)
ax.set_xticks(xpos, ["One model", "Two identical models"], fontsize=14)
ax.tick_params(axis="y", labelsize=12)
ax.set_ylabel("Halverton total share (%)", fontsize=14)
ax.set_ylim(0, 72)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=13)
fig.tight_layout()
fig.savefig("figures/fig10_2_duplicate_py.png", dpi=267, facecolor="white")
from PIL import Image
Image.open("figures/fig10_2_duplicate_py.png").convert("RGB").save("figures/fig10_2_duplicate_py.png")  # no transparency
print("saved figures/fig10_2_duplicate_py.png")
