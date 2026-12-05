# Chapter 7: Python-only rows of Tables 7.2 and 7.3 (library defaults that change results).
# Run from the chapter folder (positioning): python python/ch07_translation_check.py
# Plain ASCII only.
import os
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import MDS
from sklearn.feature_extraction.text import TfidfVectorizer
import sklearn

print("scikit-learn", sklearn.__version__)
truth = pd.read_csv("data/true_positions.csv").set_index("brand")
brands = list(truth.index)
true_d = pdist(truth[["wholesome", "premium"]])
dcor = lambda P: round(np.corrcoef(pdist(np.asarray(P)), true_d)[0, 1], 3)

# 1. Standardizing with StandardScaler (n) instead of the n - 1 standard deviation
ratings = pd.read_csv("data/ratings.csv")
cols9 = ["natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
         "premium_feel", "good_value", "fizz"]
X = ratings.groupby("brand")[cols9].mean()
sc = PCA(2).fit_transform(StandardScaler().fit_transform(X))
print("StandardScaler scores, Halcyra PC1:", round(sc[list(X.index).index("Halcyra"), 0], 3),
      "; ratio sqrt(8/7):", round(np.sqrt(8 / 7), 4))

# 2. Iterative scaling from one random start (the library's current default)
dissim = pd.read_csv("data/dissimilarity.csv")
D = dissim.groupby(["brand_a", "brand_b"])["dissimilarity"].mean()
Dm = pd.DataFrame(0.0, index=brands, columns=brands)
for (a, b), d in D.items():
    Dm.loc[a, b] = d
    Dm.loc[b, a] = d
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for seed in [0, 1]:
        P = MDS(n_components=2, metric="precomputed", random_state=seed, n_init=1,
                init="random").fit_transform(Dm.values)
        print("metric, one random start, seed", seed, ": distance correlation", dcor(P))
    P = MDS(n_components=2, metric_mds=False, metric="precomputed", random_state=0, n_init=1,
            init="random").fit_transform(Dm.values)
    print("nonmetric, one random start, seed 0: distance correlation", dcor(P))
    P = MDS(n_components=2, metric="precomputed", random_state=0).fit_transform(Dm.values)
    print("library default start, seed 0: distance correlation", dcor(P))
    for msg in sorted(set(str(x.message)[:200] for x in w)):
        print("WARNING:", msg)
P = MDS(n_components=2, metric="precomputed", init="classical_mds").fit_transform(Dm.values)
print("metric, classical start: distance correlation", dcor(P))

# 3. The text map with the library's tf-idf defaults
reviews = pd.read_csv("data/reviews.csv")
bm = lambda V: pd.DataFrame(V).groupby(reviews.brand.values).mean().loc[brands].values
tv = TfidfVectorizer()
A = tv.fit_transform(reviews.text)
idf = pd.Series(tv.idf_, index=tv.get_feature_names_out())
print("library idf, generic:", idf[["sparkling", "water", "drink", "taste"]].round(3).to_dict())
print("library idf, descriptive:", idf[["natural", "sweet", "luxury", "cheap"]].round(3).to_dict())
print("defaults + TruncatedSVD:", dcor(bm(TruncatedSVD(2, random_state=0).fit_transform(A))))
print("defaults + principal components:", dcor(bm(PCA(2).fit_transform(A.toarray()))))
