# Chapter 4: the same segmentation in Python (scikit-learn), compared with R.
# Ferncastle Outfitters (fictional, simulated data). Plain ASCII only.
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

customers = pd.read_csv("data/ferncastle_customers.csv")
truth = pd.read_csv("data/ferncastle_true_segments.csv")
r_labels = pd.read_csv("data/r_kmeans_labels.csv")

cols = ["annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age"]
X = customers[cols].copy()
X["annual_spend"] = np.log(X["annual_spend"])

Z = StandardScaler().fit_transform(X)
r_style = (X - X.mean()) / X.std()          # pandas std divides by n - 1, like R's scale()
print("Ratio of R-style to StandardScaler values:",
      round(float((r_style.values / Z)[0, 0]), 6))

print("\n== KMeans with default settings, five random_state values ==")
for rs in [0, 1, 2, 3, 4]:
    km = KMeans(n_clusters=4, random_state=rs).fit(Z)
    print("random_state", rs, " inertia", round(km.inertia_),
          " ARI vs truth", round(adjusted_rand_score(truth["true_segment"], km.labels_), 3))

km25 = KMeans(n_clusters=4, n_init=25, random_state=0).fit(Z)
print("\nn_init=25: inertia", round(km25.inertia_),
      " ARI vs truth", round(adjusted_rand_score(truth["true_segment"], km25.labels_), 3))

# naive comparison of labels with R's labels
naive = np.mean(km25.labels_ + 1 == r_labels["r_cluster"].values)
print("Share of customers with the same cluster number in R and Python:", round(naive, 3))
print("ARI between R and Python labels:",
      round(adjusted_rand_score(r_labels["r_cluster"], km25.labels_), 3))
print("\nCross-tab, R cluster (rows) by Python cluster (columns):")
print(pd.crosstab(r_labels["r_cluster"], km25.labels_))
print("\nPython cluster sizes:", np.bincount(km25.labels_).tolist())
