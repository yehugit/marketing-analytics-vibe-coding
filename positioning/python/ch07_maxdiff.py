# Chapter 7: best-worst scaling (section "What Matters Most: Best-Worst Scaling").
# Run from the chapter folder (positioning): python python/ch07_maxdiff.py
# Code between "# >>> doc block" and "# <<<" is printed in the chapter, in order.
# Needs the imports of the chapter's first block (repeated here so the file runs alone).
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 120, "display.max_columns", None)


def section(title):
    print("\n" + "#" * 8, title, "#" * 8)


section("Block mx1: stated importance")
# >>> doc block mx1
imp = pd.read_csv("data/importance.csv")
mean_imp = imp.drop(columns="respondent_id").mean().sort_values(ascending=False)
print("Average importance, 1 to 7:")
print(mean_imp.round(2).to_string())
print(f"Share of all ratings that are 5 or higher: {(imp.drop(columns='respondent_id') >= 5).mean().mean():.2f}")
# <<<

section("Block mx2: best-minus-worst counts")
# >>> doc block mx2
md = pd.read_csv("data/maxdiff.csv")
seg = pd.read_csv("data/preferences.csv").groupby("respondent_id")["segment"].first()
md["segment"] = md["respondent_id"].map(seg)


def bw_counts(d):
    g = d.groupby("item")
    return (g["best"].sum() - g["worst"].sum()) / g.size()   # best minus worst, per time shown


counts = pd.DataFrame({"all": bw_counts(md),
                       "health": bw_counts(md[md.segment == "health"]),
                       "taste": bw_counts(md[md.segment == "taste"])})
print("Times each item was shown, per respondent:", md.groupby(["respondent_id", "item"]).size().unique())
print(counts.sort_values("all", ascending=False).round(2))
# <<<

section("Block mx3: best-worst logit")
# >>> doc block mx3
items = sorted(md["item"].unique())
ref = "easy_to_find"                                          # score fixed at 0
free = [i for i in items if i != ref]


def bw_logit(d):
    d = d.sort_values(["respondent_id", "task"])
    code = d["item"].map({it: k for k, it in enumerate(free + [ref])}).to_numpy().reshape(-1, 4)
    best = d["best"].to_numpy().reshape(-1, 4) == 1          # one row per task, four items shown
    worst = d["worst"].to_numpy().reshape(-1, 4) == 1

    def neg_loglik(beta):
        u = np.append(beta, 0.0)[code]                        # score of each item shown
        ll_best = u[best] - np.log(np.exp(u).sum(axis=1))     # best: picked among all four
        u_rest = np.where(best, np.nan, -u)                   # worst: picked among the other three,
        ll_worst = -u[worst] - np.log(np.nansum(np.exp(u_rest), axis=1))   # lower score more likely
        return -(ll_best.sum() + ll_worst.sum())

    fit = minimize(neg_loglik, np.zeros(len(free)), method="BFGS")
    b = pd.Series(np.append(fit.x, 0.0), index=free + [ref])
    share = 100 * np.exp(b) / np.exp(b).sum()                 # share of preference, percent
    return b, share


res = {s: bw_logit(md if s == "all" else md[md.segment == s]) for s in ["all", "health", "taste"]}
scores = pd.DataFrame({s: res[s][0] for s in res})
shares = pd.DataFrame({s: res[s][1] for s in res})
print("Scores (easy_to_find = 0):")
print(scores.sort_values("all", ascending=False).round(2), end="\n\n")
print("Share of preference, percent:")
print(shares.sort_values("all", ascending=False).round(1))
# <<<

section("Block mx4: check against the truth")
# >>> doc block mx4
truth = pd.read_csv("data/maxdiff_truth.csv").set_index("item")
for s in ["health", "taste"]:
    print(f"{s}: correlation of estimated scores with true scores "
          f"{scores[s].corr(truth[s]):.3f}")
rank = pd.DataFrame({"rating rank": mean_imp.rank(ascending=False),
                     "best-worst rank": scores["all"].rank(ascending=False),
                     "true rank": truth["all"].rank(ascending=False)}).astype(int)
print(rank.sort_values("true rank"))
# <<<

# ---- prose numbers ----
print("\n(prose) rating range:", mean_imp.min().round(2), mean_imp.max().round(2))
print("(prose) corr ratings with truth(all):", round(mean_imp.corr(truth["all"]), 3),
      " best-worst all vs truth all:", round(scores["all"].corr(truth["all"]), 3))
print("(prose) corr counts vs logit scores:", {s: round(counts[s].corr(scores[s]), 3) for s in res})
print("(prose) health share low_sugar/strong_fizz; taste:", shares.loc[["low_sugar","bold_flavor","recyclable"]].round(1).to_dict())

# ---- Figure 7.6: stated importance vs best-worst shares by motive ----
order = shares["all"].sort_values().index
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharey=True)   # sized for a 7x10 page
axes[0].barh(order, mean_imp[order], color="#9aa5b1")
axes[0].set_xlim(1, 7); axes[0].set_xlabel("Average importance rating (1 to 7)", fontsize=8.5)
axes[0].set_title("Rating scale: everything matters", fontsize=9)
yy = np.arange(len(order))
axes[1].barh(yy - 0.2, shares.loc[order, "health"], height=0.4, color="#1d5e48", label="Health-motivated")
axes[1].barh(yy + 0.2, shares.loc[order, "taste"], height=0.4, color="#f2a46e", edgecolor="#9c4a1a", lw=0.5, label="Taste-motivated")
axes[1].set_xlabel("Share of preference from best-worst choices (%)", fontsize=8.5)
axes[1].set_title("Best-worst scaling: trade-offs by motive", fontsize=9)
axes[1].legend(frameon=False, loc="lower right", fontsize=8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].set_yticks(yy); axes[0].set_yticklabels([o.replace("_", " ") for o in order])
fig.tight_layout()
fig.savefig("figures/fig7_6_bestworst_py.png", dpi=300, facecolor="white")
print("saved figure")
