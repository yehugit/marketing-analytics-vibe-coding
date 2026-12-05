"""Chapter 20: Can AI Stand In for Customers? Main analysis in Python.
Run from the chapter folder (ai-customers): python3 python/ch20_main.py
data/population_truth.csv is the simulated population (the truth). It ships with the
reader data because the chapter prints the truth it compares against; in practice no
analyst would have it. The conjoint truth from the simulation is hard-coded below."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option("display.width", 120)

# ---- Block: mean, sd, se, 95 percent interval of the synthetic survey ----
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from statsmodels.discrete.conditional_models import ConditionalLogit

ss = pd.read_csv("data/synthetic_survey.csv")
w = ss["wtp_answer"]
se = w.std() / np.sqrt(len(w))
print(f"mean {w.mean():.3f}  sd {w.std():.3f}  se {se:.4f}")
print(f"95% interval: {w.mean() - 1.96 * se:.2f} to {w.mean() + 1.96 * se:.2f}")

# ---- Block: four sources side by side ----
hs = pd.read_csv("data/human_survey.csv")
ssb = pd.read_csv("data/synthetic_survey_20000.csv")
pop = pd.read_csv("data/population_truth.csv")   # the truth: known here, never in practice
sources = {"Synthetic, 2,000 personas": ss["wtp_answer"],
           "Synthetic, 20,000 personas": ssb["wtp_answer"],
           "Human survey, 1,200": hs["wtp_answer"],
           "Truth (population)": pop["wtp"]}
summ = pd.DataFrame({k: {"mean": v.mean(), "sd": v.std(), "se": v.std() / np.sqrt(len(v))}
                     for k, v in sources.items()}).T
summ.loc["Truth (population)", "se"] = np.nan
print(summ.round({"mean": 2, "sd": 3, "se": 5}))

# ---- Block: demand curve and best price for the synthetic survey ----
grid = np.round(np.arange(2.49, 6.50, 0.25), 2)
def share_at(w, p):
    return (np.asarray(w) >= p).mean()
profit = [(p - 1.80) * share_at(ss["wtp_answer"], p) for p in grid]
print(grid[np.argmax(profit)])

# ---- Block: recommended price from each source, judged against the truth ----
def best(w):
    return grid[np.argmax([(p - 1.80) * share_at(w, p) for p in grid])]
def true_profit(p):
    return 1000 * (p - 1.80) * share_at(pop["wtp"], p)
answers = {"Synthetic survey": ss["wtp_answer"], "Human survey": hs["wtp_answer"], "Truth": pop["wtp"]}
rec = pd.DataFrame([{"source": k, "price": best(v),
                     "predicted_buy_share": share_at(v, best(v)),
                     "true_buy_share": share_at(pop["wtp"], best(v)),
                     "true_profit_per_1000": true_profit(best(v))} for k, v in answers.items()])
rec["true_profit_per_1000"] = rec["true_profit_per_1000"].round().astype(int)
print(rec.round(3).to_string(index=False))

# ---- Figure 20.1: demand curves (same numbers as before; redrawn in Python) ----
plt.rcParams.update({"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 5.5))
for (lab, v), ls, col in zip([("Synthetic (2,000 personas)", ss["wtp_answer"]),
                              ("Human survey (1,200)", hs["wtp_answer"]),
                              ("Truth (population)", pop["wtp"])], ["-", "--", ":"],
                             ["#c8102e", "#1f4e79", "black"]):
    ax.plot(grid, [share_at(v, p) for p in grid], ls, color=col, lw=2.6, label=lab)
ax.axvline(3.99, color="grey", lw=1.2)
ax.text(4.04, 0.03, "$3.99", color="grey", fontsize=15, va="bottom")
ax.set_xlabel("Price ($)")
ax.set_ylabel("Share who would buy")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig("figures/fig20_1_demand_curves_py.png", dpi=200, facecolor="white")
plt.close(fig)

# ---- Block: mean WTP by age group ----
by_age = pd.DataFrame({"Synthetic": ss.groupby("age")["wtp_answer"].mean(),
                       "Human survey": hs.groupby("age")["wtp_answer"].mean(),
                       "Truth": pop.groupby("age")["wtp"].mean()}).T
print("Mean WTP by age group:")
print(by_age.round(2))
print(f"Gap, 18-34 minus 55+: {(by_age['18-34'] - by_age['55+']).round(2).to_dict()}")

# ---- Block (What Went Wrong box): share aged 18-34 who would pay $4.99 ----
young_ss = ss.loc[ss["age"] == "18-34", "wtp_answer"]
young_pop = pop.loc[pop["age"] == "18-34", "wtp"]
print(f"Share aged 18-34 who would pay $4.99: synthetic {share_at(young_ss, 4.99):.3f}, "
      f"truth {share_at(young_pop, 4.99):.3f}")

# ---- Block: order effect ----
ssr = pd.read_csv("data/synthetic_survey_reversed.csv")
hsr = pd.read_csv("data/human_survey_reversed.csv")
print("---- Order effect: high-to-low listing minus low-to-high ----")
print(f"Synthetic: {ssr['wtp_answer'].mean() - ss['wtp_answer'].mean():.2f}   "
      f"Human: {hsr['wtp_answer'].mean() - hs['wtp_answer'].mean():.2f}")

# ---- Block: validation against the pilot, calibration, prices ----
pilot = pd.read_csv("data/human_pilot.csv")
def cells(d):
    return d.groupby(["age", "income"])["wtp_answer"].agg(m="mean", n="size")
cmp = cells(ss).join(cells(pilot), lsuffix="_syn", rsuffix="_pilot", how="inner")
print("---- Synthetic versus pilot, nine age-by-income cells ----")
print(f"Correlation of cell means: {cmp['m_syn'].corr(cmp['m_pilot']):.2f}")
print(f"Mean difference (synthetic - pilot): {ss['wtp_answer'].mean() - pilot['wtp_answer'].mean():.2f}")
print(f"Ratio of person-level sd (pilot / synthetic): {pilot['wtp_answer'].std() / ss['wtp_answer'].std():.2f}")
# calibration line: pilot cell means on synthetic cell means, weighted by pilot cell size
fit = smf.wls("m_pilot ~ m_syn", data=cmp, weights=cmp["n_pilot"]).fit()
print(f"Calibration slope {fit.params['m_syn']:.2f}, intercept {fit.params['Intercept']:.2f}")
# calibrated answers: each persona's cell mean through the line, plus the pilot's person-level
# spread, restored with 50 random draws per persona
cm = fit.predict(pd.DataFrame({"m_syn": ss.groupby(["age", "income"])["wtp_answer"].transform("mean")}))
resid_sd = np.sqrt(max(pilot["wtp_answer"].var() - cm.var(), 0))
rng = np.random.default_rng(20)
cal = np.repeat(cm.to_numpy(), 50) + rng.normal(0, resid_sd, 50 * len(ss))
young, old = np.repeat(ss["age"] == "18-34", 50), np.repeat(ss["age"] == "55+", 50)
print(f"Calibrated gap, 18-34 minus 55+: {cal[young].mean() - cal[old].mean():.2f}")
print(f"Calibrated predicted profit per 1,000 at 3.74 and 3.99: "
      f"{1000 * 1.94 * share_at(cal, 3.74):.0f}, {1000 * 2.19 * share_at(cal, 3.99):.0f}")
prices = {"Synthetic, uncalibrated": best(ss["wtp_answer"]), "Synthetic, calibrated": best(cal),
          "Pilot alone (200)": best(pilot["wtp_answer"]), "Human survey (1,200)": best(hs["wtp_answer"]),
          "Truth": best(pop["wtp"])}
for k, p in prices.items():
    print(f"{k:<24} price {p:.2f}  true profit per 1,000 {true_profit(p):.0f}")

# ---- Block: published versus new studies ----
v = pd.read_csv("data/validation_studies.csv")
print("---- Agreement between synthetic and human effects ----")
for t in ["published", "novel"]:
    d = v[v["type"] == t]
    print(f"{t:<9} correlation {d['synthetic_effect'].corr(d['human_effect']):.2f}, "
          f"mean absolute error {(d['synthetic_effect'] - d['human_effect']).abs().mean():.2f}")

# ---- Block: conjoint, conditional logit with each task as a choice set ----
X_COLS = ["size16", "sweet", "organic", "price"]
def fit_choice(d):
    task = d["resp"].astype(str) + "_" + d["task"].astype(str)   # one choice task = one group of rows
    return ConditionalLogit(d["chosen"], d[X_COLS], groups=task).fit(disp=0)
h = fit_choice(pd.read_csv("data/cbc_human.csv"))
s = fit_choice(pd.read_csv("data/cbc_synthetic.csv"))
def wtp(b):
    return -b[["size16", "sweet", "organic"]] / b["price"]
print(pd.DataFrame({"human": h.params, "human_se": h.bse, "synthetic": s.params, "synthetic_se": s.bse}).round(2))
print(pd.DataFrame({"human": wtp(h.params), "synthetic": wtp(s.params)}).round(3))

# truth for the conjoint (the simulation's true coefficients)
b_true = pd.Series({"size16": 0.45, "sweet": 0.30, "organic": 0.55, "price": -1.40})
print("True WTP:", wtp(b_true).round(3).to_dict())

# ---- Market shares for three bottles (used in the R comparison table) ----
profiles = pd.DataFrame([[1, 1, 1, 4.49], [0, 0, 0, 3.49], [1, 1, 0, 3.99]], columns=X_COLS,
                        index=["organic_sweet_16", "basic_12", "sweet_16"])
u = profiles @ h.params
print("Shares from the human conditional logit:", (np.exp(u) / np.exp(u).sum()).round(3).tolist())
rng = np.random.default_rng(1)
R = 200000
B = b_true.to_numpy() + rng.normal(size=(R, 4)) * np.array([0.4, 0.5, 0.4, 0.5])
E = np.exp(B @ profiles.to_numpy().T)
print("True expected shares:", (E / E.sum(axis=1, keepdims=True)).mean(axis=0).round(3).tolist())

# ---- Block (section Same Analysis in R): Python side of Table 20.4 ----
P = pd.DataFrame([[1, 1, 1, 4.49], [0, 0, 0, 3.49], [1, 1, 0, 3.99]], columns=X_COLS)
u = np.exp(P @ h.params)
f3 = lambda x: ", ".join(f"{v:.3f}" for v in x)
print(f"Conditional logit: organic WTP {-h.params['organic'] / h.params['price']:.3f}; shares {f3(u / u.sum())}")
d = pd.read_csv("data/cbc_human.csv")
lr = LogisticRegression(C=np.inf, tol=1e-10).fit(d[X_COLS], d["chosen"])   # no penalty, as in R
b, pr = lr.coef_[0], lr.predict_proba(P)[:, 1]
print(f"Row-level logistic: organic WTP {-b[2] / b[3]:.3f}; probabilities {f3(pr)} (sum {pr.sum():.3f})")
print("Conditional logit, more digits:", h.params.round(4).to_dict(), "organic WTP", round(wtp(h.params)["organic"], 4))

# ---- Block: AI shopping agents ----
rng = np.random.default_rng(2025)
n = 20000
others = np.array([99, 105, 100, 102])                 # rivals B, C, D, E
rating = np.array([4.5, 4.2, 4.6, 4.0, 4.4])           # A, B, C, D, E
e_h = rng.gumbel(size=(n, 5)); e_a = rng.gumbel(size=(n, 5))       # random taste shocks
consider = np.argsort(rng.random((n, 5)), axis=1)[:, :2]   # the two retailers each human checks
order = np.argsort(rng.random((n, 5)), axis=1)             # the listing order each agent sees
pos_bonus = np.array([1.2, 0.5, 0.2, 0, 0])                # agent's bonus by listed position
def share_a(p_a, agent_share, a_first=False):
    price = np.concatenate([[p_a], others])
    mask = np.full((n, 5), -np.inf); np.put_along_axis(mask, consider, 0, axis=1)
    human = np.argmax(-0.06 * price + 0.6 * rating + e_h + mask, axis=1)
    o = order.copy()
    if a_first:                                            # move A (column 0) to the top of every list
        o = np.array([np.r_[0, r[r != 0]] for r in order])
    bonus = np.zeros((n, 5)); np.put_along_axis(bonus, o, pos_bonus, axis=1)
    agent = np.argmax(-0.30 * price + 1.0 * rating + bonus + 0.5 * e_a, axis=1)
    is_agent = np.arange(n) < round(agent_share * n)
    return np.mean(np.where(is_agent, agent, human) == 0)
grid_a = np.arange(85, 116)
rows = []
for s_ag in [0, 0.25, 0.5, 0.75]:
    sh = np.array([share_a(p, s_ag) for p in grid_a])
    i = np.where(grid_a == 100)[0][0]
    rows.append({"agent_share": s_ag, "share_at_100": sh[i],
                 "elasticity_at_100": (sh[i + 1] - sh[i - 1]) / sh[i] / (2 / 100),
                 "best_price": grid_a[np.argmax((grid_a - 80) * sh)],
                 "profit_at_best": ((grid_a - 80) * sh).max()})
res = pd.DataFrame(rows)
print("---- Retailer A as the share of shoppers using agents rises ----")
print(res.round(3).to_string(index=False))
p_old = res.loc[0, "best_price"]
print(f"Last year's price ${p_old}: profit per shopper now {(p_old - 80) * share_a(p_old, 0.5):.2f}")
print(f"A's share at $100, half agents: rotating order {share_a(100, 0.5):.3f}, "
      f"A always listed first {share_a(100, 0.5, a_first=True):.3f}")

# ---- Figure 20.3: elasticity as agents spread ----
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(res["agent_share"], -res["elasticity_at_100"], "-o", color="#c8102e", lw=2.6, ms=10)
for x, y in zip(res["agent_share"], -res["elasticity_at_100"]):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=15)
ax.set_xlabel("Share of shoppers using an AI agent")
ax.set_ylabel("Price elasticity of retailer A's demand\n(absolute value)")
ax.set_xticks(res["agent_share"])
ax.set_ylim(0, 26)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig("figures/fig20_3_agent_elasticity_py.png", dpi=200, facecolor="white")
plt.close(fig)

# ---- Instructor check for Exercises 8 and 9 (not shown in the chapter) ----
sh_first = np.array([share_a(p, 0.5, a_first=True) for p in grid_a])
print(f"Ex 8: A always first: best price {grid_a[np.argmax((grid_a - 80) * sh_first)]}, "
      f"profit per shopper {((grid_a - 80) * sh_first).max():.2f}")
rating_saved = rating.copy(); rating = np.full(5, 4.3)
sh_flat = np.array([share_a(p, 0.5) for p in grid_a])
print(f"Ex 9: equal ratings: share at $100 {sh_flat[grid_a == 100][0]:.3f}, "
      f"best price {grid_a[np.argmax((grid_a - 80) * sh_flat)]}")
rating = rating_saved

# ---- Flatten the figures to plain RGB on white (no transparency) ----
from PIL import Image
for f in ["figures/fig20_1_demand_curves_py.png", "figures/fig20_3_agent_elasticity_py.png"]:
    im = Image.open(f).convert("RGBA")
    bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); bg.save(f)
