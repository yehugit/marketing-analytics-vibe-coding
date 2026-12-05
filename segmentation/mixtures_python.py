# Chapter 6 additions, Python translation: Gaussian mixtures with scikit-learn.
# Run from inside the segmentation folder. Plain ASCII only.
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

cust = pd.read_csv("data/ferncastle_customers.csv")
truth = pd.read_csv("data/ferncastle_true_segments.csv")["true_segment"]
vars_ = ["annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age"]
X = cust[vars_].copy()
X["annual_spend"] = np.log(X["annual_spend"])
Z = (X - X.mean()) / X.std(ddof=1)

rows = []
for k in range(1, 9):
    gm = GaussianMixture(n_components=k, covariance_type="full", random_state=606).fit(Z)
    rows.append((k, gm.bic(Z)))
bic = pd.DataFrame(rows, columns=["k", "bic_sklearn"])
print(bic.round(1).to_string(index=False))
print("Chosen by smallest BIC (scikit-learn convention):", int(bic.loc[bic.bic_sklearn.idxmin(), "k"]))
print("Chosen by largest BIC (mclust convention applied by mistake):", int(bic.loc[bic.bic_sklearn.idxmax(), "k"]))

for n_init in (1, 10):
    gm4 = GaussianMixture(n_components=4, covariance_type="full", n_init=n_init, random_state=1).fit(Z)
    lab = gm4.predict(Z)
    print("k = 4, n_init =", n_init, " log-likelihood:", round(gm4.score(Z) * len(Z), 1),
          " ARI vs truth:", round(adjusted_rand_score(truth, lab), 3),
          " sizes:", np.bincount(lab).tolist())
    for k in range(4):
        ev = np.linalg.eigvalsh(gm4.covariances_[k]).min()
        if ev < 1e-4:
            vals = cust.loc[lab == k, "orders"].unique()
            print("   component", k, "has a near-zero variance (", round(ev, 7),
                  "); its customers all have orders =", vals.tolist())
