# Chapter 6: Who Are Our Customers? Main analysis in Python.
# Ferncastle Outfitters (fictional, simulated data). Plain ASCII only.
# Run from inside the segmentation/ folder: python3 python/ch06_main.py
# Each numbered block is the code under one prompt of the chapter (data paths
# prefixed with data/, figures saved to figures/). Blocks marked (text) compute
# numbers the prose states without showing code. Random algorithms use
# random_state=0; the BIC subsamples are stored in data/ferncastle_customers.csv
# (subsample_250, subsample_500, subsample_1000; see add_subsample_columns.R).
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
# Doc's first block: the chapter's imports in one group
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import norm                       # used in python/ch06_mixreg.py
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def hr(x):
    print("\n==========", x, "==========")


def ari(a, b):
    return round(adjusted_rand_score(a, b), 3)


def lca(Y, K, starts=20, iters=500, tol=1e-8, seed=611):
    """Latent class model for 0/1 answers, fitted by EM from several random starts.
    Returns the best fit: log-likelihood, class shares, yes-probabilities,
    membership probabilities and BIC (lower is better)."""
    n, J = Y.shape
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        pi = np.full(K, 1 / K)
        p = rng.uniform(0.2, 0.8, size=(K, J))
        ll_old = -np.inf
        for it in range(iters):
            logf = Y @ np.log(p).T + (1 - Y) @ np.log(1 - p).T + np.log(pi)
            mx = logf.max(axis=1, keepdims=True)
            ll = float(np.sum(mx[:, 0] + np.log(np.exp(logf - mx).sum(axis=1))))
            post = np.exp(logf - mx)
            post = post / post.sum(axis=1, keepdims=True)    # membership probabilities
            pi = post.mean(axis=0)                           # class shares
            p = np.clip((post.T @ Y) / post.sum(axis=0)[:, None], 1e-4, 1 - 1e-4)
            if ll - ll_old < tol:
                break
            ll_old = ll
        if best is None or ll > best["ll"]:
            best = {"ll": ll, "pi": pi, "p": p, "post": post}
    best["bic"] = -2 * best["ll"] + ((K - 1) + K * J) * np.log(n)
    return best

# ---- 1. Customers by has_kids and income_band ----
hr("1. Customers by has_kids and income_band")
customers = pd.read_csv("data/ferncastle_customers.csv")
counts = pd.crosstab(customers["has_kids"], customers["income_band"])
print(counts)
print("Total:", counts.values.sum(), "  Rows in file:", len(customers))


# ---- 2. Seasonal ratio ----
hr("2. Seasonal ratio")
monthly = pd.read_csv("data/ferncastle_monthly.csv")
season = monthly["month"].map(lambda m: "summer" if m in (6, 7, 8)
                              else "winter" if m in (12, 1, 2) else "other")
units = monthly.pivot_table(index="group", columns=season, values="units", aggfunc="sum")
units["ratio"] = (units["summer"] / units["winter"]).round(2)
print(units)

print("(text) December share of gift card units:",
      round(monthly.query("group == 'Gift cards' and month == 12")["units"].sum()
            / monthly.query("group == 'Gift cards'")["units"].sum(), 3))
gc = monthly.query("group == 'Gift cards'").set_index(["year", "month"])["units"]
print("(text) Gift cards Dec 2024, Jan 2025, Dec 2025:", gc[(2024, 12)], gc[(2025, 1)], gc[(2025, 12)],
      " Dec-Jan change %:", round(100 * (gc[(2025, 1)] / gc[(2024, 12)] - 1), 1),
      " Dec-Dec change %:", round(100 * (gc[(2025, 12)] / gc[(2024, 12)] - 1), 1))
# Figure 6.1: monthly units by product group, one line style per group
monthly["date"] = pd.to_datetime(dict(year=monthly["year"], month=monthly["month"], day=1))
fig, ax = plt.subplots(figsize=(7, 3.6))
for (g, d), ls, mk in zip(monthly.groupby("group"), ["-", "--", ":"], ["o", "^", "s"]):
    ax.plot(d["date"], d["units"], linestyle=ls, marker=mk, markersize=3, color="black", label=g)
ax.set_ylabel("Units sold per month")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylim(bottom=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig("figures/fig6_1_monthly_units.png", dpi=300, facecolor="white")
plt.close(fig)

# ---- 3. Trip spending by age group ----
hr("3. Trip spending by age group")
trips = pd.read_csv("data/ferncastle_trips.csv")
trips["age_group"] = pd.cut(trips["age"], bins=[24, 34, 44, 54, 65],
                            labels=["25-34", "35-44", "45-54", "55-65"])
print(trips.groupby("age_group", observed=True)["trip_spend"]
      .agg(bookings="size", avg_spend="mean").round().astype(int))


# ---- 4. Trip spending by age group and party ----
hr("4. Trip spending by age group and party")
print(trips.pivot_table(index="age_group", columns="party", values="trip_spend",
                        aggfunc="mean", observed=True).round().astype(int))

cells = trips.groupby(["age_group", "party"], observed=True).size()
print("(text) bookings per age-party cell:", cells.min(), "to", cells.max())
print("(text) correlation of age and spend, all / solo / family:",
      round(trips["age"].corr(trips["trip_spend"]), 3),
      round(trips.query("party == 'Solo'")["age"].corr(trips.query("party == 'Solo'")["trip_spend"]), 3),
      round(trips.query("party == 'Family'")["age"].corr(trips.query("party == 'Family'")["trip_spend"]), 3))
# Figure 6.2: average trip spending by age group, all bookings and by party
avg_all = trips.groupby("age_group", observed=True)["trip_spend"].mean()
avg_party = trips.pivot_table(index="age_group", columns="party", values="trip_spend",
                              aggfunc="mean", observed=True)
fig, ax = plt.subplots(figsize=(6, 3.6))
xs = range(len(avg_all))
ax.plot(xs, avg_all.values, "s-", color="black", label="All bookings")
ax.plot(xs, avg_party["Family"].values, "o--", color="black", label="Family")
ax.plot(xs, avg_party["Solo"].values, "^:", color="black", label="Solo")
ax.set_xticks(list(xs)); ax.set_xticklabels(avg_all.index.astype(str))
ax.set_ylim(0, 2800)
ax.set_xlabel("Age group"); ax.set_ylabel("Average spending per trip ($)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig("figures/fig6_2_trip_spend.png", dpi=300, facecolor="white")
plt.close(fig)

# ---- 5. Family tent purchase rates ----
hr("5. Family tent purchase rates")
tent = customers.groupby(["has_kids", "income_band"]).agg(
    households=("bought_family_tent", "size"),
    buyers=("bought_family_tent", lambda s: (s == "Yes").sum()))
tent["buy_rate"] = (100 * tent["buyers"] / tent["households"]).round(1)
print(tent)

yes_tent = customers["bought_family_tent"] == "Yes"
print("(text) buy rate by has_kids:", (100 * yes_tent.groupby(customers["has_kids"]).mean()).round(1).to_dict())
print("(text) buy rate by income_band:", (100 * yes_tent.groupby(customers["income_band"]).mean()).round(1).to_dict())
print("(text) share of tent buyers with children:",
      round(100 * (customers.loc[yes_tent, "has_kids"] == "Yes").mean(), 1))

# ---- 6. Unscaled k-means ----
hr("6. Unscaled k-means")
cols = ["annual_spend", "orders", "share_footwear",
        "share_camping", "share_holiday", "age"]
X = customers[cols]
km_raw = KMeans(n_clusters=4, n_init=25, random_state=0).fit(X)


# ---- 7. Profile of the unscaled clusters ----
hr("7. Profile of the unscaled clusters")
cluster_raw = pd.Series(km_raw.labels_, name="cluster")
prof_raw = X.groupby(cluster_raw).mean()
prof_raw["size"] = cluster_raw.value_counts()
print(prof_raw.sort_values("annual_spend").round(2).to_string())


# ---- 8. Unscaled clusters vs true segments ----
hr("8. Unscaled clusters vs true segments")
truth = pd.read_csv("data/ferncastle_true_segments.csv")
print(pd.crosstab(cluster_raw, truth["true_segment"]))

print("(text) standard deviations:", X.std().round(3).to_dict())
centers = km_raw.cluster_centers_
sizes = np.bincount(km_raw.labels_)
bss = ((centers - X.mean().values) ** 2 * sizes[:, None]).sum(axis=0)
print("(text) share of between-cluster SS by field:", dict(zip(cols, (bss / bss.sum()).round(4))))
print("(text) ARI unscaled vs truth:", ari(truth["true_segment"], km_raw.labels_))
print("(text) unscaled within SS, Python:", round(km_raw.inertia_))
r_lab = pd.read_csv("data/r_kmeans_labels.csv")   # not used for text; R comparison below
# What the distance sees: two pairs of customers, raw vs scaled
cu = customers.set_index("customer_id")[cols]
sdv = cu.std()
def sqd(a, b, s=None):
    d = cu.loc[a] - cu.loc[b]
    if s is not None:
        d = d / s
    return (d ** 2).round(3)
for a, b in [("C1591", "C0318"), ("C0053", "C0949")]:
    raw, sc = sqd(a, b), sqd(a, b, sdv)
    print("(text)", a, b, "raw total", round(raw.sum(), 1), "age part", raw["age"],
          " scaled total", round(sc.sum(), 2), " scaled parts", sc.to_dict())
r1 = sqd("C0053", "C0949").sum() / sqd("C1591", "C0318").sum()
print("(text) ratio of raw squared distances:", round(r1))
Xb = X.copy(); Xb["annual_spend"] = np.log(Xb["annual_spend"])
Xb2 = Xb.assign(has_kids=(customers["has_kids"] == "Yes").astype(float),
                income_high=(customers["income_band"] == "High").astype(float))
from sklearn.preprocessing import StandardScaler as _SS
from sklearn.cluster import KMeans as _KM
k1 = _KM(n_clusters=4, n_init=25, random_state=0).fit(_SS().fit_transform(Xb))
k2 = _KM(n_clusters=4, n_init=25, random_state=0).fit(_SS().fit_transform(Xb2))
print("(text) ARI six fields:", ari(truth["true_segment"], k1.labels_),
      " with has_kids and income added:", ari(truth["true_segment"], k2.labels_))

# ---- 9. Scaled k-means ----
hr("9. Scaled k-means")
Z = StandardScaler().fit_transform(X)
km = KMeans(n_clusters=4, n_init=25, random_state=0).fit(Z)

print("(text) ARI scaled vs truth:", ari(truth["true_segment"], km.labels_))
print(pd.crosstab(pd.Series(km.labels_, name="cluster"), truth["true_segment"]))

# ---- 10. Log spending, scaled, k-means ----
hr("10. Log spending, scaled, k-means")
X_log = X.copy()
X_log["annual_spend"] = np.log(X_log["annual_spend"])
Z = StandardScaler().fit_transform(X_log)
km = KMeans(n_clusters=4, n_init=25, random_state=0).fit(Z)

print("(text) annual_spend median, mean, max:", round(X["annual_spend"].median()),
      round(X["annual_spend"].mean()), round(X["annual_spend"].max()))

# ---- 11. Log-spend clusters vs true segments ----
hr("11. Log-spend clusters vs true segments")
cluster = pd.Series(km.labels_, name="cluster")
print(pd.crosstab(cluster, truth["true_segment"]))

print("(text) ARI log-spend vs truth:", ari(truth["true_segment"], km.labels_),
      " within SS:", round(km.inertia_, 1))

# ---- 12. Choosing k ----
hr("12. Choosing k")
rows = []
for k in range(2, 9):
    fit = KMeans(n_clusters=k, n_init=25, random_state=0).fit(Z)
    rows.append({"k": k, "within_ss": round(fit.inertia_),
                 "avg_silhouette": round(silhouette_score(Z, fit.labels_), 3)})
choose = pd.DataFrame(rows)
print(choose.to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
ax[0].plot(choose["k"], choose["within_ss"], "o-", color="black")
ax[0].set(xlabel="Number of clusters", ylabel="Total within-cluster sum of squares")
ax[1].plot(choose["k"], choose["avg_silhouette"], "o-", color="black")
ax[1].set(xlabel="Number of clusters", ylabel="Average silhouette width")
fig.tight_layout()
fig.savefig("figures/fig6_3_elbow_silhouette.png", dpi=200)

w = choose.set_index("k")["within_ss"]
print("(text) drop 2->3:", w[2] - w[3], " drop 3->4:", w[3] - w[4])
km3 = KMeans(n_clusters=3, n_init=25, random_state=0).fit(Z)
print(pd.crosstab(pd.Series(km3.labels_, name="k3_cluster"), truth["true_segment"]))
p4 = customers.groupby(km.labels_).agg(spend=("annual_spend", "mean"),
                                       kids=("has_kids", lambda s: (s == "Yes").mean()))
print("(text) four-cluster spend and share with kids:"); print(p4.round(3))
# One start or many: 20 seeds, one start each, two starting rules
rows = []
for s in range(20):                     # one start per run, 20 seeds, two rules for the start
    for init in ["k-means++", "random"]:
        f = KMeans(n_clusters=4, init=init, n_init=1, random_state=s).fit(Z)
        rows.append({"init": init, "within_ss": round(f.inertia_),
                     "ari": round(adjusted_rand_score(truth["true_segment"], f.labels_), 3)})
runs = pd.DataFrame(rows)
runs["at_best"] = runs["within_ss"] == runs["within_ss"].min()
print(runs.groupby(["init", "at_best"]).agg(
    runs=("ari", "size"), within_min=("within_ss", "min"), within_max=("within_ss", "max"),
    ari_min=("ari", "min"), ari_max=("ari", "max")))
print("(text) default KMeans (one k-means++ start), seeds 0-4:",
      [(round(KMeans(n_clusters=4, random_state=s).fit(Z).inertia_),
        ari(truth["true_segment"], KMeans(n_clusters=4, random_state=s).fit(Z).labels_)) for s in range(5)])

# ---- 13. Hierarchical clustering, Ward linkage ----
hr("13. Hierarchical clustering, Ward linkage")
hc = linkage(Z, method="ward")
hc4 = fcluster(hc, t=4, criterion="maxclust")

print("(text) Ward sizes:", np.bincount(hc4)[1:].tolist(),
      " ARI vs truth:", ari(truth["true_segment"], hc4), " ARI vs k-means:", ari(km.labels_, hc4))
hs = fcluster(linkage(Z, method="single"), t=4, criterion="maxclust")
print("(text) single linkage sizes:", np.bincount(hs)[1:].tolist(), " ARI:", ari(truth["true_segment"], hs))
hd = fcluster(linkage(Z), t=4, criterion="maxclust")
print("(text) default linkage (exercise):", np.bincount(hd)[1:].tolist(), " ARI:", ari(truth["true_segment"], hd))
print("(text) number of pairwise distances:", len(Z) * (len(Z) - 1) // 2)
from scipy.cluster.hierarchy import dendrogram
fig, ax = plt.subplots(figsize=(8, 4.5))
dn = dendrogram(hc, no_labels=True, color_threshold=hc[-4, 2], above_threshold_color="black", ax=ax)
for coll in ax.collections:
    coll.set_color("black")
ax.axhline((hc[-4, 2] + hc[-3, 2]) / 2, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Customers"); ax.set_ylabel("Merge height (Ward linkage)")
fig.tight_layout()
fig.savefig("figures/fig6_4_dendrogram.png", dpi=200, facecolor="white")
plt.close(fig)

# ---- 14. Gaussian mixtures, 1 to 8 segments ----
hr("14. Gaussian mixtures, 1 to 8 segments")
fits = {g: GaussianMixture(n_components=g, random_state=0).fit(Z) for g in range(1, 9)}
bic = pd.Series({g: fit.bic(Z) for g, fit in fits.items()}).round(1)
print("BIC for each number of segments (lower is better):")
print(bic.to_frame().T.to_string(index=False))
best = bic.idxmin()
print("Chosen: G =", best)
print("ARI chosen model vs truth:",
      round(adjusted_rand_score(truth["true_segment"], fits[best].predict(Z)), 3))

lab8 = fits[8].predict(Z)
print(pd.crosstab(pd.Series(lab8, name="component"), truth["true_segment"]))
for j in range(8):
    ev = np.linalg.eigvalsh(fits[8].covariances_[j]).min()
    if ev < 1e-4:
        o = customers.loc[lab8 == j, "orders"]
        print("(text) component", j, "size", (lab8 == j).sum(), "min variance %.1e" % ev,
              " orders values:", sorted(o.unique().tolist()),
              " true segments:", truth.loc[lab8 == j, "true_segment"].value_counts().to_dict())
print("(text) customers with exactly one order:", (customers["orders"] == 1).sum())
print("(text) distinct values of orders:", customers["orders"].nunique(),
      " share_holiday at floor or ceiling:", customers["share_holiday"].isin([0.01, 0.99]).sum())
for nn in [250, 500, 1000, 2000]:
    rows_ = customers[f"subsample_{nn}"] == 1 if nn < 2000 else customers["orders"] > -1
    Zs = Z[rows_.to_numpy()]
    b = [GaussianMixture(n_components=g, random_state=0).fit(Zs).bic(Zs) for g in range(1, 9)]
    print("(text) subsample n =", len(Zs), " BIC chooses G =", int(np.argmin(b)) + 1, " BIC:", np.round(b, 1).tolist())
print("(text) BIC choice by random_state, full data:",
      {s: int(np.argmin([GaussianMixture(n_components=g, random_state=s).fit(Z).bic(Z) for g in range(1, 9)])) + 1
       for s in range(5)})
# Doc block: the counts in the What Went Wrong box
lab8 = fits[8].predict(Z)
print(pd.crosstab(pd.Series(lab8, name="component"), truth["true_segment"]))
print("Distinct values of orders:", customers["orders"].nunique(),
      "  holiday share at floor or ceiling:", customers["share_holiday"].isin([0.01, 0.99]).sum())
print("ARI, four-component mixture vs truth:",
      round(adjusted_rand_score(truth["true_segment"], fits[4].predict(Z)), 3))
for nn in [250, 500, 1000]:                     # stored random subsamples
    Zs = Z[(customers[f"subsample_{nn}"] == 1).to_numpy()]
    b = [GaussianMixture(n_components=g, random_state=0).fit(Zs).bic(Zs) for g in range(1, 9)]
    print(f"Subsample of {nn}: BIC chooses G = {int(np.argmin(b)) + 1}")
print("BIC choice on the full file, seeds 0 to 4:",
      [int(np.argmin([GaussianMixture(n_components=g, random_state=s).fit(Z).bic(Z)
                      for g in range(1, 9)])) + 1 for s in range(5)])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(bic.index, bic.values, "o-", color="black")
ax.axvline(4, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Number of mixture components"); ax.set_ylabel("BIC (lower is better)")
fig.tight_layout()
fig.savefig("figures/fig6_5_mixture_bic.png", dpi=200, facecolor="white")
plt.close(fig)

# ---- 15. Four-segment mixture: membership probabilities ----
hr("15. Four-segment mixture: membership probabilities")
m4 = GaussianMixture(n_components=4, random_state=0).fit(Z)
post = m4.predict_proba(Z)          # membership probabilities, one column per segment
maxp = pd.Series(post.max(axis=1))
print("Customers by highest membership probability:")
print(pd.cut(maxp, [0, 0.6, 0.8, 0.95, 1], include_lowest=True).value_counts(sort=False))
hard = np.bincount(post.argmax(axis=1))
soft = post.sum(axis=0).round(1)
print("Hard counts:", hard, "  Sum of probabilities:", soft)

print("(text) ARI four-segment mixture vs truth:", ari(truth["true_segment"], m4.predict(Z)))
print("(text) customers with highest probability 0.8 or less:", (maxp <= 0.8).sum())
print("(text) mixture ten starts at k = 4:")
g10 = GaussianMixture(n_components=4, n_init=10, random_state=0).fit(Z)
l10 = g10.predict(Z)
print("   log-likelihood", round(g10.score(Z) * len(Z), 1), " one start:", round(m4.score(Z) * len(Z), 1),
      " ARI", ari(truth["true_segment"], l10), " sizes", np.bincount(l10).tolist())

# ---- 16. Latent class models ----
hr("16. Latent class models")
survey = pd.read_csv("data/ferncastle_survey.csv")
Y = survey.drop(columns="respondent_id").to_numpy()   # 1,500 x 8 array of answers
fits_lc = [lca(Y, K) for K in range(1, 6)]
print(pd.DataFrame({"classes": range(1, 6),
                    "loglik": [round(f["ll"], 1) for f in fits_lc],
                    "BIC": [round(f["bic"], 1) for f in fits_lc]}).to_string(index=False))
f3 = fits_lc[2]
ord3 = np.argsort(-f3["pi"])                          # largest class first
profile = pd.DataFrame(f3["p"][ord3].round(2), columns=survey.columns[1:])
profile.insert(0, "share", f3["pi"][ord3].round(3))
print(profile.to_string())


# ---- 17. Latent classes: hard vs soft sizes ----
hr("17. Latent classes: hard vs soft sizes")
post3 = f3["post"][:, ord3]                  # membership probabilities, largest class first
modal = post3.argmax(axis=1)
survey_truth = pd.read_csv("data/ferncastle_survey_truth.csv")
names = ["Performance seekers", "Value hunters", "Casual browsers"]
hard = np.bincount(modal, minlength=3)
print(pd.DataFrame({"class": names,
                    "hard_count": hard,
                    "hard_share": (hard / len(Y)).round(3),
                    "soft_share": post3.mean(axis=0).round(3),
                    "true_share": survey_truth["true_class"].value_counts(normalize=True)
                                  [names].round(3).values}).to_string(index=False))

maxp3 = post3.max(axis=1)
print("(text) respondents by highest class probability:",
      pd.Series(pd.cut(maxp3, [0, 0.6, 0.8, 0.95, 1], include_lowest=True)).value_counts(sort=False).to_dict())
true_idx = survey_truth["true_class"].map({n: i for i, n in enumerate(names)}).to_numpy()
correct = modal == true_idx
print("(text) share assigned to true class: all", round(correct.mean(), 3),
      " max prob < 0.6:", round(correct[maxp3 < 0.6].mean(), 3),
      " max prob >= 0.8:", round(correct[maxp3 >= 0.8].mean(), 3))
print("(text) smallest class: hard", (modal == 2).sum(), " soft", round(post3[:, 2].sum(), 1),
      " true", (true_idx == 2).sum())

# Doc block: figures in the latent-class What Went Wrong box
maxp3 = post3.max(axis=1)
true_idx = survey_truth["true_class"].map({c: i for i, c in enumerate(names)}).to_numpy()
correct = modal == true_idx
print("Respondents with no class probability above 0.6:", (maxp3 <= 0.6).sum())
print("Share assigned to their true class: highest probability 0.6 or less",
      round(correct[maxp3 <= 0.6].mean(), 3), "  0.8 or more", round(correct[maxp3 >= 0.8].mean(), 3))
print("True casual browsers:", (true_idx == 2).sum())

# ---- 18. Purchase embedding ----
hr("18. Purchase embedding")
purchases = pd.read_csv("data/ferncastle_purchases.csv").merge(
    pd.read_csv("data/ferncastle_products.csv"), on="product_id")
M = purchases.pivot_table(index="customer_id", columns="product_name",
                          values="units", aggfunc="sum", fill_value=0)
P = M.to_numpy() / M.to_numpy().sum()            # M: 2,000 x 60 table of units
expected = np.outer(P.sum(axis=1), P.sum(axis=0))
S = (P - expected) / np.sqrt(expected)
U, d, Vt = np.linalg.svd(S, full_matrices=False)
emb = U[:, :3] * d[:3]                           # three coordinates per customer
km_emb = KMeans(n_clusters=4, n_init=25, random_state=0).fit(emb)
print("Share of variation in first 6 dimensions:", (d[:6] ** 2 / (d ** 2).sum()).round(3))
print("Correlation of dimension 1 scores with total units bought:",
      round(np.corrcoef(U[:, 0], M.sum(axis=1))[0, 1], 3))
print("ARI, k-means on the 3-dimension residual embedding vs truth:",
      round(adjusted_rand_score(truth["true_segment"], km_emb.labels_), 3))

Mv = M.to_numpy()
print("(text) purchase rows:", len(purchases), " matrix:", Mv.shape, " zero share:", round((Mv == 0).mean(), 3),
      " median units:", np.median(Mv.sum(axis=1)), " customers in same order as truth:",
      (M.index == truth["customer_id"]).all())
L = np.log1p(Mv)
U0, d0, _ = np.linalg.svd(L - L.mean(axis=0), full_matrices=False)
print("(text) log counts: corr dim 1 with units:", round(np.corrcoef(U0[:, 0], Mv.sum(axis=1))[0, 1], 3))
km0 = KMeans(n_clusters=4, n_init=25, random_state=0).fit(U0[:, :3] * d0[:3])
print("(text) log-count embedding ARI:", ari(truth["true_segment"], km0.labels_))
load1 = pd.Series(Vt[0], index=M.columns).sort_values()
print("(text) ends of dimension 1:", load1.head(4).round(3).to_dict(), load1.tail(4).round(3).to_dict())
for q in [1, 2, 3, 4, 5, 6]:
    f = KMeans(n_clusters=4, n_init=25, random_state=0).fit(U[:, :q] * d[:q])
    print("(text) dims", q, "ARI", round(adjusted_rand_score(truth["true_segment"], f.labels_), 4))
fig, ax = plt.subplots(figsize=(7, 5.5))
for k, (mk, gr) in enumerate(zip(["o", "^", "s", "x"], ["0.1", "0.35", "0.6", "0.0"])):
    sel = km_emb.labels_ == k
    ax.scatter(emb[sel, 0], emb[sel, 1], s=8, marker=mk, color=gr, label=f"Cluster {k}")
ax.set_xlabel("Dimension 1"); ax.set_ylabel("Dimension 2")
ax.legend(frameon=False, markerscale=2)
fig.tight_layout()
fig.savefig("figures/fig6_6_purchase_embedding.png", dpi=200, facecolor="white")
plt.close(fig)

# ---- 19. Top sellers by segment ----
hr("19. Top sellers by segment")
cl = km_emb.labels_
units_by = M.groupby(cl).sum()                   # units by segment and product
for k in units_by.index:
    top_units = units_by.loc[k].sort_values(ascending=False).index[:4]
    print(f"Cluster {k} (n={(cl == k).sum()})  top units: {', '.join(top_units)}")


# ---- 20. Lift by segment ----
hr("20. Lift by segment")
share_in = units_by.div(units_by.sum(axis=1), axis=0)
share_all = M.sum() / M.to_numpy().sum()
for k in units_by.index:
    lift = (share_in.loc[k] / share_all)[units_by.loc[k] >= 20]
    top_lift = lift.sort_values(ascending=False).index[:4]
    print(f"Cluster {k}  top lift: {', '.join(top_lift)}")

print(pd.crosstab(pd.Series(km_emb.labels_, name="cluster"), truth["true_segment"]))

# ---- 21. Segment profiles in original units ----
hr("21. Segment profiles in original units")
segment = pd.Series(km.labels_, name="cluster")   # log-spend k-means from above
prof = X.groupby(segment).mean()                  # X: the six fields in original units
prof["size"] = segment.value_counts()
print(prof.round(2).to_string())


# ---- 22. Fields left out of the clustering ----
hr("22. Fields left out of the clustering")
customers["cluster"] = km.labels_
yes = lambda s: round(100 * (s == "Yes").mean())
print(customers.groupby("cluster").agg(
    size=("cluster", "size"), pct_kids=("has_kids", yes),
    pct_tent=("bought_family_tent", yes),
    median_spend=("annual_spend", lambda s: round(s.median()))))

share = customers.groupby("cluster")["annual_spend"].agg(["size", "sum"])
print("(text) percent of customers and of spending:")
print((100 * share / share.sum()).round(1))
pd.DataFrame({"customer_id": customers["customer_id"], "py_cluster": km.labels_}).to_csv(
    "data/py_kmeans_labels.csv", index=False)
seg = customers.groupby("cluster").agg(spend=("annual_spend", "sum"), orders_sum=("orders", "sum"),
                                       orders=("orders", "mean"), size=("orders", "size"))
seg["spend_per_order"] = seg["spend"] / seg["orders_sum"]
print("(text) bubble chart data:"); print(seg.round(2))
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(seg["orders"], seg["spend_per_order"], s=seg["size"] * 5, color="0.7", edgecolor="black")
for k, r in seg.iterrows():
    ax.annotate(f"Cluster {k}", (r["orders"], r["spend_per_order"]), textcoords="offset points",
                xytext=(0, 46), ha="center", fontsize=9)
ax.set_xlim(0, 11); ax.set_ylim(0, 300)
ax.set_xlabel("Average orders per year"); ax.set_ylabel("Spending per order ($)")
fig.tight_layout()
fig.savefig("figures/fig6_7_segment_bubbles.png", dpi=300, facecolor="white")
plt.close(fig)

# ---- (text) What This Analysis Cannot Tell You: data with no segments ----
hr("No-segment data (text)")
noseg = pd.read_csv("data/ferncastle_noseg.csv")
Zn = StandardScaler().fit_transform(noseg)
km_n = KMeans(n_clusters=4, n_init=25, random_state=0).fit(Zn)
print("(text) sizes:", np.bincount(km_n.labels_).tolist())
print(noseg.groupby(km_n.labels_).mean().round(2))
sil_n = {k: round(silhouette_score(Zn, KMeans(n_clusters=k, n_init=25, random_state=0).fit(Zn).labels_), 3)
         for k in range(2, 7)}
print("(text) silhouette by k, no-segment data:", sil_n)

# ---- (text) Figures for the translation section: Python settings ----
hr("Translation comparisons (text)")
print("(text) largest-BIC choice (wrong rule):", bic.idxmax())

