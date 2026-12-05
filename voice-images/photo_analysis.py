# photo_analysis.py
# Three analyses of the Pennhallow Market photos:
#   1. checking a background measure against coders
#   2. a photo-quality score and price
#   3. predicting quick sales from pixels, with two ways to split the data
# Plain ASCII only.

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split, GroupShuffleSplit

pf = pd.read_csv(os.path.join("data", "photo_features.csv"))
lst = pd.read_csv(os.path.join("data", "listings.csv"))
coders = pd.read_csv(os.path.join("data", "coder_labels.csv"))   # human coders, 150 photos

# 1. Background measure versus human coders ------------------------------
chk = pf.merge(coders, on="photo_id")
chk["v1_white"] = (chk["white_border_share"] > 0.5).astype(int)
chk["v2_plain"] = (chk["border_sd"] < 2).astype(int)
for v in ["v1_white", "v2_plain"]:
    print("%s: agreement %.3f, kappa %.3f" % (v, accuracy_score(chk["coder_plain_bg"], chk[v]),
                                              cohen_kappa_score(chk["coder_plain_bg"], chk[v])))
miss = chk[(chk["coder_plain_bg"] == 1) & (chk["v1_white"] == 0)]
hit = chk[(chk["coder_plain_bg"] == 1) & (chk["v1_white"] == 1)]
print("Plain backgrounds missed by v1: %d, mean brightness %.1f (vs %.1f for those caught)"
      % (len(miss), miss["brightness"].mean(), hit["brightness"].mean()))
# Benchmark: version 2 against each coder, beside the coders' agreement with each other
for a, b in [("coder_a", "coder_b"), ("v2_plain", "coder_a"), ("v2_plain", "coder_b")]:
    print("%-8s vs %-8s kappa %.3f" % (a, b, cohen_kappa_score(chk[a], chk[b])))

# 2. Photo quality score and price ---------------------------------------
ls = pf.groupby("listing_id")[["brightness", "white_border_share"]].mean().reset_index()
ls = ls.merge(lst, on="listing_id")
z = lambda x: (x - x.mean()) / x.std()
ls["photo_score"] = (z(ls["brightness"]) + z(ls["white_border_share"])) / 2
m1 = smf.ols("price ~ photo_score", data=ls).fit()
m2 = smf.ols("price ~ photo_score + seller_professional", data=ls).fit()
print("\nPrice on photo score:            slope %.2f (se %.2f)" % (m1.params["photo_score"], m1.bse["photo_score"]))
print("Adding professional-seller flag: slope %.2f (se %.2f)" % (m2.params["photo_score"], m2.bse["photo_score"]))
print("Correlation of photo score with professional seller: %.2f" % ls["photo_score"].corr(ls["seller_professional"]))

# 3. Predicting quick sales from pixels ----------------------------------
def pixels(fn):
    img = Image.open(os.path.join("data", "photos", fn)).convert("RGB").resize((12, 12))
    return np.asarray(img, dtype=float).ravel() / 255

X = np.vstack([pixels(f) for f in pf["photo_id"]])
y = pf.merge(lst, on="listing_id")["sold_within_7_days"].values
groups = pf["listing_id"].values
print("\nShare of photos whose listing sold within 7 days: %.3f" % y.mean())

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=16)
rf = RandomForestClassifier(n_estimators=300, random_state=16).fit(Xtr, ytr)
print("Random split by photo:   test accuracy %.3f" % accuracy_score(yte, rf.predict(Xte)))

tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=16).split(X, y, groups))
rf2 = RandomForestClassifier(n_estimators=300, random_state=16).fit(X[tr], y[tr])
print("Split by listing:        test accuracy %.3f" % accuracy_score(y[te], rf2.predict(X[te])))
print("Majority-class baseline in that test set: %.3f" % max(y[te].mean(), 1 - y[te].mean()))
