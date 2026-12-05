# Chapter 6 figures for the book (Python versions of Figures 6.1 to 6.7). Plain ASCII.
# Run from inside the segmentation/ folder: python3 python/ch06_figures_py.py
# Same data and settings as python/ch06_main.py (random_state=0); larger type
# for print, white background, no titles, about 1600 pixels wide.
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage, dendrogram

plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white"})
W = 8.0      # inches; saved at 200 dpi = 1600 pixels wide


def save(fig, name):
    fig.tight_layout()
    fig.savefig("figures/" + name, dpi=200, facecolor="white", transparent=False)
    plt.close(fig)
    from PIL import Image
    im = Image.open("figures/" + name).convert("RGBA")
    flat = Image.new("RGB", im.size, "white")
    flat.paste(im, mask=im.split()[3])
    flat.save("figures/" + name)


customers = pd.read_csv("data/ferncastle_customers.csv")
monthly = pd.read_csv("data/ferncastle_monthly.csv")
trips = pd.read_csv("data/ferncastle_trips.csv")
fields = ["annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age"]
X = customers[fields]
X_log = X.copy()
X_log["annual_spend"] = np.log(X_log["annual_spend"])
Z = StandardScaler().fit_transform(X_log)

# Figure 6.1: monthly units by product group
monthly["date"] = pd.to_datetime(dict(year=monthly["year"], month=monthly["month"], day=1))
fig, ax = plt.subplots(figsize=(W, 4.6))
for (g, d), ls, mk in zip(monthly.groupby("group"), ["-", "--", ":"], ["o", "^", "s"]):
    ax.plot(d["date"], d["units"], linestyle=ls, marker=mk, markersize=5, linewidth=1.8,
            color="black", label=g)
ax.set_ylabel("Units sold per month")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylim(bottom=0)
ax.set_xlim(pd.Timestamp("2022-12-01"), pd.Timestamp("2025-12-31"))
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig6_1_monthly_units_py.png")

# Figure 6.2: average trip spending by age group, all bookings and by party
trips["age_group"] = pd.cut(trips["age"], bins=[24, 34, 44, 54, 65],
                            labels=["25-34", "35-44", "45-54", "55-65"])
avg_all = trips.groupby("age_group", observed=True)["trip_spend"].mean()
avg_party = trips.pivot_table(index="age_group", columns="party", values="trip_spend",
                              aggfunc="mean", observed=True)
fig, ax = plt.subplots(figsize=(W, 4.8))
xs = range(len(avg_all))
ax.plot(xs, avg_all.values, "s-", color="black", markersize=8, linewidth=2, label="All bookings")
ax.plot(xs, avg_party["Family"].values, "o--", color="black", markersize=8, linewidth=2, label="Family")
ax.plot(xs, avg_party["Solo"].values, "^:", color="black", markersize=8, linewidth=2, label="Solo")
ax.set_xticks(list(xs)); ax.set_xticklabels(avg_all.index.astype(str))
ax.set_ylim(0, 2800)
ax.set_xlabel("Age group"); ax.set_ylabel("Average spending per trip ($)")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig6_2_trip_spend_py.png")

# Figure 6.3: elbow and silhouette, k = 2 to 8
rows = []
for k in range(2, 9):
    fit = KMeans(n_clusters=k, n_init=25, random_state=0).fit(Z)
    rows.append({"k": k, "within_ss": fit.inertia_, "sil": silhouette_score(Z, fit.labels_)})
choose = pd.DataFrame(rows)
print(choose.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(W, 4.2))
ax[0].plot(choose["k"], choose["within_ss"], "o-", color="black", markersize=7, linewidth=2)
ax[0].set(xlabel="Number of clusters", ylabel="Within-cluster sum of squares")
ax[1].plot(choose["k"], choose["sil"], "o-", color="black", markersize=7, linewidth=2)
ax[1].set(xlabel="Number of clusters", ylabel="Average silhouette width")
for a in ax:
    a.set_xticks(range(2, 9))
save(fig, "fig6_3_elbow_silhouette_py.png")

# Figure 6.4: Ward dendrogram with the four-cluster cut
hc = linkage(Z, method="ward")
fig, ax = plt.subplots(figsize=(W, 4.6))
dendrogram(hc, no_labels=True, color_threshold=0, above_threshold_color="black", ax=ax)
for coll in ax.collections:
    coll.set_color("black"); coll.set_linewidth(0.6)
ax.axhline((hc[-4, 2] + hc[-3, 2]) / 2, color="gray", linestyle="--", linewidth=2)
ax.set_xlabel("Customers"); ax.set_ylabel("Merge height (Ward linkage)")
save(fig, "fig6_4_dendrogram_py.png")

# Figure 6.5: BIC for 1 to 8 mixture components (lower is better), seed 0
bic = pd.Series({g: GaussianMixture(n_components=g, random_state=0).fit(Z).bic(Z) for g in range(1, 9)})
print("BIC:", bic.round(1).tolist())
fig, ax = plt.subplots(figsize=(W, 4.6))
ax.plot(bic.index, bic.values, "o-", color="black", markersize=7, linewidth=2)
ax.axvline(4, color="gray", linestyle="--", linewidth=1.5)
ax.set_xticks(range(1, 9))
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax.set_xlabel("Number of mixture components"); ax.set_ylabel("BIC (lower is better)")
save(fig, "fig6_5_mixture_bic_py.png")

# Figure 6.6: purchase embedding, first two dimensions, by k-means cluster
purchases = pd.read_csv("data/ferncastle_purchases.csv").merge(
    pd.read_csv("data/ferncastle_products.csv"), on="product_id")
M = purchases.pivot_table(index="customer_id", columns="product_name",
                          values="units", aggfunc="sum", fill_value=0)
P = M.to_numpy() / M.to_numpy().sum()
expected = np.outer(P.sum(axis=1), P.sum(axis=0))
S = (P - expected) / np.sqrt(expected)
U, d, Vt = np.linalg.svd(S, full_matrices=False)
emb = U[:, :3] * d[:3]
km_emb = KMeans(n_clusters=4, n_init=25, random_state=0).fit(emb)
print("embedding cluster sizes:", np.bincount(km_emb.labels_).tolist())
fig, ax = plt.subplots(figsize=(W, 6.2))
for k, (mk, gr) in enumerate(zip(["o", "^", "s", "x"], ["0.1", "0.4", "0.65", "0.0"])):
    sel = km_emb.labels_ == k
    ax.scatter(emb[sel, 0], emb[sel, 1], s=16, marker=mk, color=gr, label=f"Cluster {k}")
ax.set_xlabel("Dimension 1"); ax.set_ylabel("Dimension 2")
ax.legend(frameon=False, markerscale=2.2)
save(fig, "fig6_6_purchase_embedding_py.png")

# Figure 6.7: bubble chart of the four log-spend k-means segments
km = KMeans(n_clusters=4, n_init=25, random_state=0).fit(Z)
c = customers.assign(cluster=km.labels_)
seg = c.groupby("cluster").agg(spend=("annual_spend", "sum"), orders_sum=("orders", "sum"),
                               orders=("orders", "mean"), size=("orders", "size"))
seg["spend_per_order"] = seg["spend"] / seg["orders_sum"]
print(seg.round(2))
fig, ax = plt.subplots(figsize=(W, 5.4))
ax.scatter(seg["orders"], seg["spend_per_order"], s=seg["size"] * 6, color="0.7", edgecolor="black")
for k, r in seg.iterrows():
    dy = -48 if k == 0 else 40                    # cluster 0's label below, clear of cluster 1
    ax.annotate(f"Cluster {k} ({int(r['size'])})", (r["orders"], r["spend_per_order"]),
                textcoords="offset points", xytext=(0, dy), ha="center", va="center", fontsize=15)
ax.set_xlim(0, 11); ax.set_ylim(0, 300)
ax.set_xlabel("Average orders per year"); ax.set_ylabel("Spending per order ($)")
save(fig, "fig6_7_segment_bubbles_py.png")
