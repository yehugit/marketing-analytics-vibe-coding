# Chapter 7: factor analysis of individual ratings (section "The Opinions Behind the Ratings").
# Run from the chapter folder (positioning): python python/ch07_factor.py
# Code between "# >>> doc block" and "# <<<" is printed in the chapter, in order.
# Needs the imports of the chapter's first block (repeated here so the file runs alone).
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import FactorAnalysis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 120, "display.max_columns", None)


def section(title):
    print("\n" + "#" * 8, title, "#" * 8)


section("Block fa1: factors in the raw ratings")
# >>> doc block fa1
ratings = pd.read_csv("data/ratings.csv")
cols8 = ["natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
         "premium_feel", "good_value"]                      # the eight 1-to-7 ratings


def factor_report(X, title):
    Z = (X - X.mean()) / X.std()                             # standardize each rating
    eig = np.linalg.eigvalsh(Z.corr())[::-1]                 # largest first
    k = int((eig > 1).sum())                                 # factors with a value above 1
    fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=0).fit(Z)
    load = pd.DataFrame(fa.components_.T, index=X.columns,
                        columns=[f"F{j + 1}" for j in range(k)])
    load["uniqueness"] = fa.noise_variance_
    print(title)
    print("Variation each successive factor could account for:", np.round(eig, 2))
    print(load.round(2), end="\n\n")
    return fa, Z


fa_raw, Z_raw = factor_report(ratings[cols8], "Raw ratings")
# <<<

section("Block fa2: respondents' rating habits")
# >>> doc block fa2
resp_avg = ratings.groupby("respondent_id")[cols8].mean().mean(axis=1)   # each person's average over 64 ratings
q = resp_avg.quantile([0, 0.25, 0.5, 0.75, 1]).round(2).tolist()
print("Respondents' average rating, lowest, quartiles, highest:", q)
r_corr = ratings[cols8].corr()
print(f"Correlation of natural with sweet: {r_corr.loc['natural', 'sweet']:.2f}")
print(f"Correlation of premium_feel with good_value: {r_corr.loc['premium_feel', 'good_value']:.2f}")
# <<<

section("Block fa3: factors after removing each respondent's average")
# >>> doc block fa3
person_mean = ratings[cols8].mean(axis=1).groupby(ratings["respondent_id"]).transform("mean")
centered = ratings[cols8].sub(person_mean, axis=0)          # each rating minus that person's average
fa_c, Z_c = factor_report(centered, "Ratings centered on each respondent's average")
# <<<

section("Block fa4: brand positions from factor scores")
# >>> doc block fa4
truth = pd.read_csv("data/true_positions.csv").set_index("brand")
pos = pd.DataFrame(fa_c.transform(Z_c), columns=["F1", "F2"])
pos["brand"] = ratings["brand"]
pos = pos.groupby("brand").mean().loc[truth.index]           # average factor score of each brand
print(pos.join(truth[["wholesome", "premium"]]).round(2))
print(f"F1 vs true wholesome: {pos.F1.corr(truth.wholesome):.3f}   "
      f"F2 vs true premium: {pos.F2.corr(truth.premium):.3f}")
print("Map distances vs true distances:",
      round(np.corrcoef(pdist(pos), pdist(truth[["wholesome", "premium"]]))[0, 1], 3))
# <<<

# ---- prose numbers: the raw two-factor map, for comparison ----
fa_raw2 = FactorAnalysis(n_components=2, rotation="varimax", random_state=0).fit(Z_raw)
pr = pd.DataFrame(fa_raw2.transform(Z_raw), columns=["F1", "F2"])
pr["brand"] = ratings["brand"]
pr = pr.groupby("brand").mean().loc[truth.index]
print("\n(prose) raw 2-factor loadings:\n",
      pd.DataFrame(fa_raw2.components_.T, index=cols8).round(2))
print("(prose) raw 2-factor map distance corr:",
      round(np.corrcoef(pdist(pr), pdist(truth[["wholesome", "premium"]]))[0, 1], 3))
print("(prose) raw 2-factor axes vs truth:\n", pr.join(truth[["wholesome", "premium"]]).corr().round(2).loc[["F1", "F2"], ["wholesome", "premium"]])
print("(prose) rows per respondent:", ratings.groupby("respondent_id").size().unique())

# ---- prose numbers: brand averages on the raw three-factor solution ----
p3 = pd.DataFrame(fa_raw.transform(Z_raw), columns=["F1", "F2", "F3"])
p3["brand"] = ratings["brand"]
p3 = p3.groupby("brand").mean().loc[truth.index]
print("(prose) raw 3-factor brand averages:\n", p3.round(2))
print("(prose) corr of brand averages F1 vs F2 (raw):", round(p3.F1.corr(p3.F2), 3))
print("(prose) raw F1 vs wholesome, F2 vs wholesome, F3 vs premium:",
      round(p3.F1.corr(truth.wholesome), 3), round(p3.F2.corr(truth.wholesome), 3), round(p3.F3.corr(truth.premium), 3))

# ---- Figure 7.4: brand positions, raw three-factor solution (F1, F2) vs centered ----
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))   # sized for a 7x10 page
for ax, P, ttl, xl, yl in [
        (axes[0], p3, "Raw ratings: the two factors reported as separate", "Factor 1: \"healthiness\" (low = healthy)", "Factor 2: \"indulgence\" (low = indulgent)"),
        (axes[1], pos, "Centered on each respondent's average",
         "Factor 1: indulgent (right) vs wholesome (left)", "Factor 2: premium (up) vs value (down)")]:
    ax.scatter(P.F1, P.F2, s=50, color="#1f5f8b")
    for b, row in P.iterrows():
        off = (5, -11) if (P is p3 and b == "Larkspring") else (5, 4)   # keep two close labels apart
        ax.annotate(b, (row.F1, row.F2), xytext=off, textcoords="offset points", fontsize=8.5)
    ax.axhline(0, color="#bbbbbb", lw=0.8); ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel(yl, fontsize=8.5); ax.set_title(ttl, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

fig.savefig("figures/fig7_4_factor_maps_py.png", dpi=300, facecolor="white")
print("saved figure")
