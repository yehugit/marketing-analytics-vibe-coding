# Chapter 7: perceptual maps for Fernhollow Beverages (Python main code).
# Run from the chapter folder (positioning): python python/ch07_main.py
# The code between "# >>> doc block" and "# <<<" lines is the code printed in the
# chapter, in order; everything else computes numbers quoted in the prose,
# the figures, and figures/fig7_maps.csv (the data behind the live charts).
# No random steps: every method below is deterministic. Plain ASCII only.
import os

FIG = "figures"


def section(title):
    print("\n" + "#" * 8, title, "#" * 8)


section("Block 1: brand means")
# >>> doc block 1
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.manifold import MDS

pd.set_option("display.width", 120, "display.max_columns", None)   # show all columns

ratings = pd.read_csv("data/ratings.csv")
cols9 = ["natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
         "premium_feel", "good_value", "fizz"]
brand_means = ratings.groupby("brand")[cols9].mean()   # eight brands by nine attributes
print(brand_means.round(2))
# <<<
print("\n(prose) SD of each attribute across the 2,400 rows:", ratings[cols9].std().round(2).to_dict())
print("(prose) SD of the brand means:", brand_means.std().round(2).to_dict())

section("Block 2: unscaled principal components")
# >>> doc block 2
def summary(p, k):   # spread and share of variance of the first k components
    share = p.explained_variance_ratio_
    return pd.DataFrame({"Standard deviation": np.sqrt(p.explained_variance_[:k]),
                         "Proportion of variance": share[:k],
                         "Cumulative proportion": share.cumsum()[:k]},
                        index=[f"PC{i + 1}" for i in range(k)]).T.round(3)


pca_raw = PCA().fit(brand_means)    # components of the brand means as they are
print(summary(pca_raw, 3), end="\n\n")
print(pd.DataFrame(pca_raw.components_[:2].T, index=cols9, columns=["PC1", "PC2"]).round(2))
# <<<

section("Block 2b: checks for the first What Went Wrong box")
# >>> doc block 2b
truth = pd.read_csv("data/true_positions.csv").set_index("brand")
sd = brand_means.std()                                   # spread of each attribute's brand means
ratio = sd["fizz"] ** 2 / sd.drop("fizz") ** 2           # fizz variance relative to each other attribute
raw = pd.DataFrame(pca_raw.transform(brand_means)[:, :2], index=brand_means.index, columns=["PC1", "PC2"])
print("Standard deviation of the brand means:")
print(sd.round(2).to_string())
print(f"Fizz variance is {ratio.min():.0f} to {ratio.max():.0f} times that of each other attribute")
print(f"Unscaled PC1 vs fizz: {raw.PC1.corr(brand_means.fizz):.3f}"
      f"   PC2 vs true wholesome: {raw.PC2.corr(truth.wholesome):.3f}")
print("Map distances vs true distances:",
      round(np.corrcoef(pdist(raw), pdist(truth.loc[raw.index, ["wholesome", "premium"]]))[0, 1], 3))
# <<<
scores_raw = pd.DataFrame(pca_raw.transform(brand_means)[:, :2],
                          index=brand_means.index, columns=["PC1", "PC2"])

section("Block 3: standardized principal components")
# >>> doc block 3
Z = (brand_means - brand_means.mean()) / brand_means.std()   # standardize each attribute
pca = PCA().fit(Z)
print(summary(pca, 4), end="\n\n")
print(pd.DataFrame(pca.components_[:3].T, index=cols9, columns=["PC1", "PC2", "PC3"]).round(2))
# <<<

section("Block 4: scores and true positions")
# >>> doc block 4
truth = pd.read_csv("data/true_positions.csv").set_index("brand")
scores = pd.DataFrame(pca.transform(Z)[:, :2], index=Z.index, columns=["PC1", "PC2"])
m = scores.join(truth[["wholesome", "premium"]])
print(m.sort_values("PC1").round(3))
# <<<

# ---- Prose numbers for the standardized map and the first What Went Wrong box ----

brands_file = list(truth.index)
true_d_file = pdist(truth[["wholesome", "premium"]])


def dcor(P):   # P in the file's brand order
    return round(np.corrcoef(pdist(np.asarray(P, dtype=float)), true_d_file)[0, 1], 3)


def axis_cors(sc, cols):
    j = sc.join(truth)
    return pd.DataFrame({c: [j[k].corr(j[c]) for k in sc.columns] for c in cols},
                        index=sc.columns).round(3)


print("\n(prose) standardized axes vs truth:\n", axis_cors(scores, ["wholesome", "premium"]))
print("(prose) unscaled axes vs truth and fizz:\n", axis_cors(scores_raw, ["wholesome", "premium", "fizz"]))
print("(prose) distance correlation: standardized", dcor(scores.loc[brands_file]),
      "; unscaled", dcor(scores_raw.loc[brands_file]))
cols8 = cols9[:-1]
pca8 = PCA().fit(Z[cols8])     # standardizing is per column, so Z without fizz is the 8-column Z
scores8 = pd.DataFrame(pca8.transform(Z[cols8])[:, :2], index=Z.index, columns=["PC1", "PC2"])
print("(prose) without fizz: variance", pca8.explained_variance_ratio_[:3].round(3))
print(pd.DataFrame(pca8.components_[:2].T, index=cols8, columns=["PC1", "PC2"]).round(2))
print(axis_cors(scores8, ["wholesome", "premium"]))
print("(prose) without fizz distance correlation", dcor(scores8.loc[brands_file]))
print("(prose) fizz vs true premium across brands:", round(truth.fizz.corr(truth.premium), 3))

section("Block 5: joint map projections")
# >>> doc block 5
A = pd.DataFrame(pca.components_[:2].T, index=cols9, columns=["PC1", "PC2"])
a = A.loc["natural"]                                       # direction of the natural arrow
j = pd.DataFrame({
    "actual_mean": brand_means["natural"],
    "projection": scores @ a / np.sqrt((a ** 2).sum()),         # projection onto the arrow
    "distance_to_tip": np.sqrt(((scores - 3 * a) ** 2).sum(axis=1))})   # tip drawn at 3x
j["rank_actual"] = j.actual_mean.rank(ascending=False).astype(int)
j["rank_projection"] = j.projection.rank(ascending=False).astype(int)
j["rank_tip"] = j.distance_to_tip.rank().astype(int)
print(j.sort_values("rank_actual").round(2))
# <<<

section("Block 5b: checks for the joint map What Went Wrong box")
# >>> doc block 5b
print(f"Marrowbay from center: {np.sqrt((scores.loc['Marrowbay'] ** 2).sum()):.2f}"
      f"   natural tip from center: {np.sqrt(((3 * a) ** 2).sum()):.2f}")
for attr in ["natural", "premium_feel"]:
    tip_dist = np.sqrt(((scores - 3 * A.loc[attr]) ** 2).sum(axis=1))
    print(attr, "- rank correlation, closeness to tip vs actual mean:",
          round(brand_means[attr].corr(-tip_dist, method="spearman"), 3))
# <<<


def joint(attr):
    a = A.loc[attr]
    jj = pd.DataFrame({"actual": brand_means[attr],
                       "proj": scores @ a / np.sqrt((a ** 2).sum()),
                       "tip": np.sqrt(((scores - 3 * a) ** 2).sum(axis=1))})
    return (round(jj.actual.rank().corr(jj.proj.rank()), 3),
            round(jj.actual.rank().corr(-jj.tip.rank()), 3))


for at in ["natural", "premium_feel", "good_value", "fizz"]:
    print("(prose)", at, "rank correlation projection, tip:", joint(at))
fit = (A ** 2 * pca.explained_variance_[:2]).sum(axis=1)
print("(prose) share of each attribute's variance shown by the map:", fit.round(3).to_dict())
an, sw_ = A.loc["natural"], A.loc["sweet"]
print("(prose) angle natural-sweet:",
      round(np.degrees(np.arccos(an @ sw_ / np.sqrt((an ** 2).sum() * (sw_ ** 2).sum()))), 1),
      "; brand-mean correlation", round(brand_means.natural.corr(brand_means.sweet), 3))
print("(prose) Marrowbay from center:", round(np.sqrt((scores.loc["Marrowbay"] ** 2).sum()), 2),
      "; natural tip from center:", round(3 * np.sqrt((A.loc["natural"] ** 2).sum()), 2))

section("Block 6: dissimilarity matrix")
# >>> doc block 6
dissim = pd.read_csv("data/dissimilarity.csv")
brands = ["Larkspring", "Tidewick", "Fennoway", "Halcyra",
          "Marrowbay", "Coralith", "Silvane", "Quenby"]
D = dissim.groupby(["brand_a", "brand_b"])["dissimilarity"].mean()
Dm = pd.DataFrame(0.0, index=brands, columns=brands)
for (b1, b2), d in D.items():
    Dm.loc[b1, b2] = d          # above the diagonal
    Dm.loc[b2, b1] = d          # and below it
print(Dm.round(1))
# <<<
assert brands == brands_file
print("(prose) symmetric:", np.allclose(Dm, Dm.T), "; zero diagonal:", (np.diag(Dm) == 0).all(),
      "; judgments per pair:", dissim.groupby(["brand_a", "brand_b"]).size().unique())

section("Block 7: multidimensional scaling")
# >>> doc block 7
def classical_mds(D, k=2):   # classical scaling, computed directly from the matrix
    D = np.asarray(D, dtype=float)
    n = len(D)
    J = np.eye(n) - 1 / n                          # centering matrix
    vals, vecs = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    top = np.argsort(vals)[::-1][:k]
    fit = vals[top].sum() / np.abs(vals).sum()     # goodness of fit
    return vecs[:, top] * np.sqrt(vals[top]), fit


cmd, fit = classical_mds(Dm)
iso = MDS(n_components=2, metric_mds=False, metric="precomputed",
          init="classical_mds").fit(Dm.values)   # nonmetric, started from the classical map
print("Classical scaling goodness of fit:", round(fit, 3))
print("Nonmetric scaling stress (percent):", round(100 * iso.stress_, 2))
cmd = pd.DataFrame(cmd, index=brands, columns=["dim1", "dim2"])
print(cmd.round(2))
# <<<
print("(prose) distance correlation: classical", dcor(cmd), "; nonmetric", dcor(iso.embedding_))
# Upper half only (Exercise 14 and the paragraph before the matrix)
upper = np.triu(Dm.values)
bad, bad_fit = classical_mds(upper)
print("(prose) upper half only: classical map distance correlation", dcor(bad),
      "; coordinates of first brand", bad[0].round(2))
try:
    MDS(n_components=2, metric="precomputed", init="classical_mds").fit(upper)
except ValueError as e:
    print("(prose) iterative scaling on upper half:", e)

section("Block 8: property fitting")
# >>> doc block 8
print(brand_means.join(cmd).corr().loc[cols9, ["dim1", "dim2"]].round(2))
# <<<

section("Block 9: switching")
# >>> doc block 9
purch = pd.read_csv("data/purchases.csv").sort_values(["household_id", "trip"])
purch["next_brand"] = purch.groupby("household_id")["brand"].shift(-1)
sw = purch.dropna(subset=["next_brand"])              # one row per transition
N = pd.crosstab(sw.brand, sw.next_brand).loc[brands, brands]   # repeats on the diagonal
S = N.values.copy()
np.fill_diagonal(S, 0)                                # keep only the switches
sym = S + S.T                                         # switches in either direction
d = sym.max() - sym                                   # more switching = closer
np.fill_diagonal(d, 0)
map_raw, _ = classical_mds(d)
# Tidewick's competitors, with true distances for checking
true_d = pd.DataFrame(squareform(pdist(truth.loc[brands, ["wholesome", "premium"]])),
                      index=brands, columns=brands)
tw = pd.DataFrame({"raw_switches": sym[brands.index("Tidewick")],
                   "true_distance": true_d["Tidewick"].round(2)}, index=brands)
print(tw.drop("Tidewick").sort_values("raw_switches", ascending=False))
# <<<

section("Block 9b: checks for the switching What Went Wrong box")
# >>> doc block 9b
top = pd.DataFrame(sym, index=brands, columns=brands).idxmax()   # most frequent switching partner
closest = true_d.replace(0, np.inf).idxmin()                      # true closest competitor
print("Map distances vs true distances:",
      round(np.corrcoef(pdist(map_raw), squareform(true_d.values))[0, 1], 3))
print("Most frequent partner is the true closest for", (top == closest).sum(), "of 8 brands")
# <<<
print("(prose) transitions:", len(sw), "; repeat share:", round((sw.brand == sw.next_brand).mean(), 3))
print("(prose) raw-count map distance correlation:", dcor(map_raw))
print("(prose) market shares:", purch.brand.value_counts(normalize=True).loc[brands].round(3).to_dict())

section("Block 10: switching index")
# >>> doc block 10
E = np.outer(S.sum(axis=1), S.sum(axis=0)) / S.sum()   # expected switches if only size mattered
L = S / E                                              # switching index
np.fill_diagonal(L, np.nan)                            # no index for repeat purchases
Ls = pd.DataFrame((L + L.T) / 2, index=brands, columns=brands)   # average the two directions
d_lift = -np.log(Ls.values)                            # higher index = closer
d_lift = d_lift - np.nanmin(d_lift)                    # closest pair 0 apart
np.fill_diagonal(d_lift, 0)
map_lift, _ = classical_mds(d_lift)
print(Ls["Tidewick"].drop("Tidewick").sort_values(ascending=False).round(2))
# <<<
print("(prose) index map distance correlation:", dcor(map_lift))
raw_top = [pd.Series(sym[i], index=brands).drop(brands[i]).idxmax() for i in range(8)]
idx_top = [Ls.iloc[i].drop(brands[i]).idxmax() for i in range(8)]
true_nn = [true_d.iloc[i].drop(brands[i]).idxmin() for i in range(8)]
print("(prose) closest competitor correct: raw", sum(a == b for a, b in zip(raw_top, true_nn)),
      "of 8; index", sum(a == b for a, b in zip(idx_top, true_nn)), "of 8")
r_raw = [pd.Series(sym[i], index=brands).drop(brands[i]).corr(-true_d.iloc[i].drop(brands[i]), method="spearman") for i in range(8)]
r_idx = [Ls.iloc[i].drop(brands[i]).corr(-true_d.iloc[i].drop(brands[i]), method="spearman") for i in range(8)]
print("(prose) average rank correlation of competitor ordering: raw", round(np.mean(r_raw), 2),
      "; index", round(np.mean(r_idx), 2))

section("Block 11: preferences")
# >>> doc block 11
prefs = pd.read_csv("data/preferences.csv")
pm = prefs.pivot_table(index="brand", columns="segment", values="preference", aggfunc="mean")
pm["all"] = prefs.groupby("brand")["preference"].mean()
print(pm.round(2))
# <<<
pf = pm.join(brand_means.fizz)
print("(prose) preference vs fizz: all", round(pf["all"].corr(pf.fizz), 3),
      "; health", round(pf.health.corr(pf.fizz), 3), "; taste", round(pf.taste.corr(pf.fizz), 3))
print("(prose) share by segment:",
      prefs.drop_duplicates("respondent_id").segment.value_counts(normalize=True).round(3).to_dict())

section("Block 12: preference vector and ideal points")
# >>> doc block 12
pooled = smf.ols("pref ~ PC1 + PC2", data=scores.join(pm["all"].rename("pref"))).fit()
print(f"Pooled preference vector: PC1 {pooled.params['PC1']:.3f}, PC2 {pooled.params['PC2']:.3f};"
      f" R-squared {pooled.rsquared:.3f}")
for seg in ["health", "taste"]:
    f = smf.ols("pref ~ PC1 + PC2 + I(PC1**2 + PC2**2)",
                data=scores.join(pm[seg].rename("pref"))).fit()
    ideal = -f.params[["PC1", "PC2"]] / (2 * f.params.iloc[3])
    print(f"Segment {seg}: R-squared {f.rsquared:.3f}; ideal point on map (PC1, PC2) = "
          f"({ideal['PC1']:.2f}, {ideal['PC2']:.2f})")
# <<<

section("Block 13: text map, raw counts")
# >>> doc block 13
reviews = pd.read_csv("data/reviews.csv")
tokens = reviews.text.str.split().explode()
DTM = pd.crosstab(tokens.index, tokens)                  # reviews x words
U, s, Vt = np.linalg.svd(DTM, full_matrices=False)       # latent semantic analysis
Mraw = pd.DataFrame(U[:, :2] * s[:2]).groupby(reviews.brand.values).mean().loc[brands]
length = DTM.sum(axis=1).groupby(reviews.brand.values).mean().loc[brands]
true_pairs = pdist(truth.loc[brands, ["wholesome", "premium"]])
print("Top words on dimension 1:", " ".join(DTM.columns[np.argsort(-abs(Vt[0]))[:6]]))
print("Correlation of map distances with true distances:",
      round(np.corrcoef(pdist(Mraw), true_pairs)[0, 1], 3))
print("Correlation of brand dimension-1 position with mean review length:",
      round(np.corrcoef(Mraw[0], length)[0, 1], 3))
# <<<

section("Block 13b: checks for the text map What Went Wrong box")
# >>> doc block 13b
U0, s0, _ = np.linalg.svd(DTM - DTM.mean(), full_matrices=False)   # raw counts, centered
Mc = pd.DataFrame(U0[:, :2] * s0[:2]).groupby(reviews.brand.values).mean().loc[brands]
print("True distance, Fennoway to Quenby:", round(true_d.loc["Fennoway", "Quenby"], 2))
print("Share of reviews containing each word:")
print((DTM[["summer", "bubbles", "store", "sparkling"]] > 0).mean().round(2).to_string(header=False))
print("Centered raw counts, map distances vs true distances:",
      round(np.corrcoef(pdist(Mc), true_pairs)[0, 1], 3))
# <<<
Uc, sc, _ = np.linalg.svd(DTM - DTM.mean(), full_matrices=False)
Mrc = pd.DataFrame(Uc[:, :2] * sc[:2]).groupby(reviews.brand.values).mean().loc[brands]
print("(prose) raw counts, centered: distance correlation", dcor(Mrc))
print("(prose) reviews per brand:", reviews.brand.value_counts().loc[brands].to_dict())
print("(prose) mean length:", length.round(1).to_dict())
print("(prose) share of reviews containing the top words:",
      (DTM > 0).mean().sort_values(ascending=False).head(8).round(2).to_dict())

section("Block 14: text map, tf-idf")
# >>> doc block 14
idf = np.log(len(DTM) / (DTM > 0).sum())                # generic words get weights near zero
TF = DTM * idf
TF = TF.div(np.sqrt((TF ** 2).sum(axis=1)), axis=0)     # each review has length 1
U, s, Vt = np.linalg.svd(TF - TF.mean(), full_matrices=False)   # center, then decompose
Mtf = pd.DataFrame(U[:, :2] * s[:2]).groupby(reviews.brand.values).mean().loc[brands]
survey = PCA(n_components=2).fit_transform(Z.drop(columns="fizz").loc[brands])  # survey map
show = lambda w: "  ".join(f"{x} {idf[x]:.3f}" for x in w)
print("idf of generic words:    ", show(["sparkling", "water", "drink", "taste"]))
print("idf of descriptive words:", show(["natural", "sweet", "luxury", "cheap"]))
print("Top words on dimension 1:", " ".join(TF.columns[np.argsort(-abs(Vt[0]))[:6]]))
print("Top words on dimension 2:", " ".join(TF.columns[np.argsort(-abs(Vt[1]))[:6]]))
print("Correlation of map distances with true distances:",
      round(np.corrcoef(pdist(Mtf), true_pairs)[0, 1], 3))
print("Correlation of text-map distances with survey-map distances:",
      round(np.corrcoef(pdist(Mtf), pdist(survey))[0, 1], 3))
# <<<

tt = truth.loc[brands]
print("(prose) text axes vs truth:",
      [[round(np.corrcoef(Mtf[k], tt[c])[0, 1], 3) for c in ["wholesome", "premium"]] for k in [0, 1]])

# ===== Figures and the chart data =====
section("Figures")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "axes.facecolor": "white"})


def label_map(ax, P, names, title=None):
    P = np.asarray(P, dtype=float)
    ax.scatter(P[:, 0], P[:, 1], s=18, color="#33415c")
    for (x, y), nm in zip(P, names):
        ax.annotate(nm, (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=0)
    if title:
        ax.set_title(title, fontsize=10)
    ax.margins(0.15)


fig, ax = plt.subplots(figsize=(6, 4.5))
label_map(ax, scores_raw, scores_raw.index)
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_1_unscaled_map_py.png"), dpi=300)

fig, ax = plt.subplots(figsize=(6.5, 5))
label_map(ax, scores, scores.index)
offsets = {"natural": (6, -10, "left"), "healthy": (6, -1, "left"), "low_sugar": (6, 8, "left"),
           "good_value": (-6, 4, "right"), "fizz": (-6, -8, "right"), "premium_feel": (6, -6, "left")}
for at, (x, y) in (A * 3).iterrows():
    ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="grey"))
    dx, dy, ha = offsets.get(at, (-6 if x < 0 else 6, 0, "right" if x < 0 else "left"))
    ax.annotate(at.replace("_", " "), (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=7.5, color="#444444", ha=ha, va="center")
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_2_standardized_map_py.png"), dpi=300)

fig, axs = plt.subplots(1, 2, figsize=(8, 3.7))
label_map(axs[0], map_raw, brands, "Raw switching counts")
label_map(axs[1], map_lift, brands, "Switching relative to size")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_3_switching_maps_py.png"), dpi=300)

fig, axs = plt.subplots(1, 2, figsize=(8, 3.7))
label_map(axs[0], Mraw, brands, "Raw word counts")
label_map(axs[1], Mtf, brands, "tf-idf, normalized, centered")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_4_text_maps_py.png"), dpi=300)


def rows(fig_, panel, kind, labels, P):
    P = np.asarray(P, dtype=float)
    return pd.DataFrame({"fig": fig_, "panel": panel, "kind": kind, "label": list(labels),
                         "x": P[:, 0].round(3), "y": P[:, 1].round(3)})


out = pd.concat([
    rows("7.1", "Unscaled ratings", "brand", scores_raw.index, scores_raw),
    rows("7.2", "Standardized ratings", "brand", scores.index, scores),
    rows("7.2", "Standardized ratings", "attribute", cols9, A * 3),
    rows("7.3", "Raw switching counts", "brand", brands, map_raw),
    rows("7.3", "Switching relative to size", "brand", brands, map_lift),
    rows("7.4", "Raw word counts", "brand", brands, Mraw),
    rows("7.4", "tf-idf, normalized, centered", "brand", brands, Mtf)])
out.to_csv(os.path.join(FIG, "fig7_maps.csv"), index=False)
print("Wrote four figures and fig7_maps.csv")

# The R section shows two Python shortcut blocks; they reassign A and scores, so they run last.
section("Block 15: Same Analysis in R, Python column of Table 7.2")
# >>> doc block 15
from sklearn.preprocessing import StandardScaler

lib = pd.DataFrame(PCA().fit_transform(StandardScaler().fit_transform(brand_means)),
                   index=brand_means.index)                             # library's standardizer
print("Halcyra on component 1, library's standardizer:", round(lib.loc["Halcyra", 0], 3))
print("Component 2 vs true premium:", round(m.PC2.corr(m.premium), 3))
dcor = lambda P: round(np.corrcoef(pdist(P), true_pairs)[0, 1], 3)    # map distances vs truth
print("Classical scaling:", dcor(cmd))
for seed in [0, 1]:
    mds = MDS(n_components=2, metric="precomputed", random_state=seed, n_init=1, init="random")
    coords = mds.fit_transform(Dm.values)
    print(f"Metric scaling, one random start (seed {seed}):", dcor(coords))
nmds = MDS(n_components=2, metric_mds=False, metric="precomputed", random_state=0, n_init=1, init="random")
print("Nonmetric scaling, one random start (seed 0):", dcor(nmds.fit_transform(Dm.values)))
print("Nonmetric scaling, classical start:", dcor(iso.embedding_))
# <<<

section("Block 16: Same Analysis in R, Python column of Table 7.3")
# >>> doc block 16
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

A = TfidfVectorizer().fit_transform(reviews.text)
scores = TruncatedSVD(n_components=2, random_state=0).fit_transform(A)
brand_map = pd.DataFrame(scores).groupby(reviews.brand.values).mean()
pcs = PCA(n_components=2).fit_transform(A.toarray())               # centered instead
pc_map = pd.DataFrame(pcs).groupby(reviews.brand.values).mean()
print("TfidfVectorizer defaults, then TruncatedSVD:", dcor(brand_map.loc[brands]))
print("TfidfVectorizer defaults, then principal components:", dcor(pc_map.loc[brands]))
# <<<
