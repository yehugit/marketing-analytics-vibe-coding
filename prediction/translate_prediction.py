# translate_prediction.py
# Chapter 5: the same prediction and forecasting analyses in Python, run from inside the prediction folder.
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict

m = pd.read_csv("data/members.csv")
test_ids = set(pd.read_csv("data/test_ids.csv").member_id)
is_test = m.member_id.isin(test_ids)
X = m.drop(columns=["member_id", "baby_next90", "split", "fold", "sample800"]); y = m.baby_next90
Xtr, Xte, ytr, yte = X[~is_test], X[is_test], y[~is_test], y[is_test]

print("Accuracy of predicting 'no' for everyone:", round(accuracy_score(yte, np.zeros(len(yte))), 4))

# Random forest with scikit-learn defaults (fully grown trees)
rf = RandomForestClassifier(n_estimators=500, random_state=5, n_jobs=-1).fit(Xtr, ytr)
p_rf = rf.predict_proba(Xte)[:, 1]
top = p_rf >= np.quantile(p_rf, 0.9)
print(f"sklearn forest (defaults): AUC {roc_auc_score(yte, p_rf):.3f}; top decile predicted {p_rf[top].mean():.3f}, actual {yte[top].mean():.3f}; distinct scores {len(np.unique(p_rf))}")
rf10 = RandomForestClassifier(n_estimators=500, min_samples_leaf=10, random_state=5, n_jobs=-1).fit(Xtr, ytr)
p10 = rf10.predict_proba(Xte)[:, 1]; top10 = p10 >= np.quantile(p10, 0.9)
print(f"sklearn forest (leaf size 10, like ranger): AUC {roc_auc_score(yte, p10):.3f}; top decile predicted {p10[top10].mean():.3f}, actual {yte[top10].mean():.3f}")

# Lasso logistic regression: unscaled versus scaled features
signal = {"age", "lotion_unscented", "supplements", "soap_scent_free", "cotton_balls", "washcloths", "hand_sanitizer"}
for label, model in [("unscaled", LogisticRegressionCV(Cs=20, cv=5, penalty="l1", solver="liblinear", scoring="roc_auc", max_iter=5000)),
                     ("scaled", make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=20, cv=5, penalty="l1", solver="liblinear", scoring="roc_auc", max_iter=5000)))]:
    model.fit(Xtr, ytr)
    lr = model if label == "unscaled" else model[-1]
    kept = [c for c, b in zip(X.columns, lr.coef_[0]) if abs(b) > 1e-8]
    print(f"lasso ({label}): AUC {roc_auc_score(yte, model.predict_proba(Xte)[:, 1]):.3f}, keeps {len(kept)} features, "
          f"{len(set(kept) & signal)} of 7 true signals, {len(set(kept) - signal)} noise features")

# Forecasting forest: how the choice of folds changes the error estimate
wk = pd.read_csv("data/weekly_sales.csv")
wk["lag1"] = wk.sales.shift(1); wk["lag52"] = wk.sales.shift(52)
d = wk.dropna().reset_index(drop=True)
F = ["week", "week_of_year", "lag1", "lag52"]
def mape(a, f): return 100 * np.mean(np.abs(a - f) / a)
reg = RandomForestRegressor(n_estimators=500, random_state=9, n_jobs=-1)
for label, cv in [("KFold(5), shuffled", KFold(5, shuffle=True, random_state=51)),
                  ("KFold(5), default (no shuffle)", KFold(5)),
                  ("TimeSeriesSplit(5)", TimeSeriesSplit(5))]:
    if label.startswith("TimeSeries"):
        errs = []
        for tr_i, te_i in cv.split(d):
            f = RandomForestRegressor(n_estimators=500, random_state=9, n_jobs=-1).fit(d.loc[tr_i, F], d.sales[tr_i])
            errs.append(mape(d.sales[te_i].values, f.predict(d.loc[te_i, F])))
        print(f"{label}: {np.mean(errs):.2f}%")
    else:
        pred = cross_val_predict(reg, d[F], d.sales, cv=cv)
        print(f"{label}: {mape(d.sales.values, pred):.2f}%")
# Honest test: train through 2024, recursive forecast of 2025
tr = d[d.week <= 156]; hold = wk[wk.week > 156].copy()
f = RandomForestRegressor(n_estimators=500, random_state=9, n_jobs=-1).fit(tr[F], tr.sales)
prev = wk.sales[wk.week == 156].values[0]; fc = []
for _, row in hold.iterrows():
    row = row.copy(); row["lag1"] = prev
    prev = f.predict(pd.DataFrame([row[F]]))[0]; fc.append(prev)
print(f"Forest trained through 2024, forecasting 2025: {mape(hold.sales.values, np.array(fc)):.2f}%")
