# Chapter 7: the review-text map translated into Python.
# Run sim_ch07_reviews.R first. Plain ASCII only.
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA

reviews = pd.read_csv("data/reviews.csv")
truth = pd.read_csv("data/true_positions.csv")
brands = list(truth.brand)

def dist(P):
    P = np.asarray(P)
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(P), 1)]
true_d = dist(truth[["wholesome", "premium"]].values)

def brand_map(V):
    return pd.DataFrame(V).groupby(reviews.brand.values).mean().loc[brands].values

def report(label, V):
    print(f"{label:58s} distance correlation with truth: {np.corrcoef(dist(brand_map(V)), true_d)[0, 1]:.3f}")

# 1. The usual recipe: TfidfVectorizer with defaults, then TruncatedSVD
tv = TfidfVectorizer()
A = tv.fit_transform(reviews.text)
idf = pd.Series(tv.idf_, index=tv.get_feature_names_out())
print("scikit-learn idf, generic words:", idf[["sparkling", "water", "drink", "taste"]].round(3).to_dict())
print("scikit-learn idf, descriptive words:", idf[["natural", "sweet", "luxury", "cheap"]].round(3).to_dict())
report("TfidfVectorizer defaults + TruncatedSVD (no centering)", TruncatedSVD(2, random_state=0).fit_transform(A))
report("TfidfVectorizer defaults + PCA (centered)", PCA(2).fit_transform(A.toarray()))

# 2. Matching R: idf = log(N / df), no +1, then normalize and center
cv = CountVectorizer()
C = cv.fit_transform(reviews.text).toarray().astype(float)
N = C.shape[0]
idf_r = np.log(N / (C > 0).sum(0))
T = C * idf_r
T = T / np.sqrt((T ** 2).sum(1, keepdims=True))
report("R-style idf + normalize + PCA (centered)", PCA(2).fit_transform(T))

# 3. Raw counts, the planted error
report("Raw counts + TruncatedSVD", TruncatedSVD(2, random_state=0).fit_transform(C))
