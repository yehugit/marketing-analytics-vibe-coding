# Chapter 9: Python version of the churn model (clean features).
# Run from inside the customer-value folder:  python3 churn_translation.py
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

s24 = pd.read_csv("data/churn_2024.csv")
s25 = pd.read_csv("data/churn_2025.csv")
test = s25[s25.offer == 0]

def features(d):
    return pd.DataFrame({
        "first_renewal": (d.tenure == 1).astype(int),
        "second_renewal": (d.tenure == 2).astype(int),
        "years_after_2": np.maximum(d.tenure - 2, 0),
        "books_12m": d.books_12m, "months_since": d.months_since_purchase,
        "autorenew": d.autorenew, "discount_join": d.discount_join,
        "service_contacts": d.service_contacts, "logins_q4": d.logins_q4})

X, y, Xt, yt = features(s24), s24.churned, features(test), test.churned

sm_fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    sk_default = LogisticRegression().fit(X, y)
    msgs = [str(x.message)[:60] for x in w]
sk_none = LogisticRegression(C=np.inf, max_iter=2000).fit(X, y)

out = pd.DataFrame({"statsmodels": sm_fit.params.values,
                    "sklearn_default": np.r_[sk_default.intercept_, sk_default.coef_[0]],
                    "sklearn_no_penalty": np.r_[sk_none.intercept_, sk_none.coef_[0]]},
                   index=["intercept"] + list(X.columns)).round(3)
print(out)
print("warnings from default fit:", msgs)
for nm, m in [("statsmodels", None), ("sklearn_default", sk_default), ("sklearn_no_penalty", sk_none)]:
    p = sm_fit.predict(sm.add_constant(Xt)) if m is None else m.predict_proba(Xt)[:, 1]
    cut = np.quantile(p, 0.9)
    print(f"{nm:20s} AUC {roc_auc_score(yt, p):.3f}  top-decile lift {yt[p >= cut].mean() / yt.mean():.2f}")
# a common slip: taking column 0 of predict_proba, the probability of NOT churning
p_wrong = sk_none.predict_proba(Xt)[:, 0]
print(f"column 0 by mistake    AUC {roc_auc_score(yt, p_wrong):.3f}")

# the default penalty matters more in small samples: the first 400 members
Xs, ys = X.iloc[:400], y.iloc[:400]
small = pd.DataFrame({"statsmodels": sm.Logit(ys, sm.add_constant(Xs)).fit(disp=0).params.values,
                      "sklearn_default": np.r_[LogisticRegression().fit(Xs, ys).intercept_,
                                               LogisticRegression().fit(Xs, ys).coef_[0]]},
                     index=["intercept"] + list(X.columns)).round(3)
print("\nFirst 400 members only:")
print(small)
