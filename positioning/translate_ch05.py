# Chapter 7: the perceptual maps translated into Python.
# Run sim_ch05.R and analysis_ch05.R first. Plain ASCII only.
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import MDS

ratings = pd.read_csv("data/ratings.csv")
dissim = pd.read_csv("data/dissimilarity.csv")
truth = pd.read_csv("data/true_positions.csv").set_index("brand")

cols9 = ["natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
         "premium_feel", "good_value", "fizz"]
X = ratings.groupby("brand")[cols9].mean().sort_index()

# Standardized PCA, the way an assistant usually writes it
Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=2).fit(Z)
scores = pd.DataFrame(pca.transform(Z), index=X.index, columns=["PC1", "PC2"])
print("Variance explained:", np.round(pca.explained_variance_ratio_, 3))
print("Loadings (first two components):")
print(pd.DataFrame(pca.components_.T, index=cols9, columns=["PC1", "PC2"]).round(2))
print("Brand scores:")
print(scores.round(3))
print("Ratio of standard deviations, R scale() versus StandardScaler:",
      round(X["natural"].std(ddof=1) / X["natural"].std(ddof=0), 4))

# Correlations with truth
t = truth.loc[X.index]
print("Correlation of PC1 with true wholesome:", round(np.corrcoef(scores.PC1, t.wholesome)[0, 1], 3))
print("Correlation of PC2 with true premium:", round(np.corrcoef(scores.PC2, t.premium)[0, 1], 3))

# Mean dissimilarity matrix
brands = list(truth.index)
D = dissim.groupby(["brand_a", "brand_b"])["dissimilarity"].mean()
Dm = pd.DataFrame(0.0, index=brands, columns=brands)
for (a, b), v in D.items():
    Dm.loc[a, b] = v
    Dm.loc[b, a] = v

def dist(P):
    P = np.asarray(P)
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(P), 1)]

true_d = dist(truth[["wholesome", "premium"]].values)

# Classical MDS, written out (what R's cmdscale does)
n = len(brands)
J = np.eye(n) - np.ones((n, n)) / n
B = -0.5 * J @ (Dm.values ** 2) @ J
vals, vecs = np.linalg.eigh(B)
idx = np.argsort(vals)[::-1][:2]
cmd = vecs[:, idx] * np.sqrt(vals[idx])
print("Classical MDS, distance correlation with truth:", round(np.corrcoef(dist(cmd), true_d)[0, 1], 3))

# scikit-learn MDS: metric SMACOF by default, random start
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = {}
    for seed in [0, 1, 2]:
        mds = MDS(n_components=2, metric="precomputed", random_state=seed, n_init=1, init="random")
        P = mds.fit_transform(Dm.values)
        res[seed] = P
        print("sklearn metric MDS seed", seed, "stress", round(mds.stress_, 4),
              "first brand coords", np.round(P[0], 2),
              "distance correlation", round(np.corrcoef(dist(P), true_d)[0, 1], 3))
    nm = MDS(n_components=2, metric_mds=False, metric="precomputed", random_state=0, n_init=1, init="random")
    Pn = nm.fit_transform(Dm.values)
    print("sklearn nonmetric MDS stress", round(nm.stress_, 4),
          "distance correlation", round(np.corrcoef(dist(Pn), true_d)[0, 1], 3))
    msgs = sorted(set(str(x.message)[:160] for x in w))
    for m in msgs:
        print("WARNING:", m)

# The fix: start from the classical solution, or use several random starts
for kw in [dict(init="classical_mds"), dict(init="random", n_init=10)]:
    for mm in [True, False]:
        mds = MDS(n_components=2, metric_mds=mm, metric="precomputed", random_state=0, **kw)
        P = mds.fit_transform(Dm.values)
        print("fix", kw, "metric_mds", mm, "stress", round(mds.stress_, 4),
              "distance correlation", round(np.corrcoef(dist(P), true_d)[0, 1], 3))
