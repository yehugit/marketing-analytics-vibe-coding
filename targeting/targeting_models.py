# targeting_models.py -- Python translation of targeting_models.R (propensity
# model) and mf_recommend.R (factorization). Run from this folder. Plain ASCII.
import numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")

orders = pd.read_csv("data/orders.csv", parse_dates=["order_date"])
lines = pd.read_csv("data/order_lines.csv")
products = pd.read_csv("data/products.csv")
mailing = pd.read_csv("data/test_mailing.csv")
analysis_date = pd.Timestamp("2025-09-30")

cat = (lines.merge(products[["product_id", "category"]], on="product_id")
       .merge(orders[["order_id", "customer_id"]], on="order_id"))
share = cat.groupby("customer_id").agg(
    share_pasta=("category", lambda c: (c == "Pasta and Sauces").mean()),
    share_cookware=("category", lambda c: (c == "Cookware").mean())).reset_index()
f = orders.groupby("customer_id").agg(last=("order_date", "max"), first=("order_date", "min"),
                                      n_orders=("order_id", "size"), spend=("order_total", "sum")).reset_index()
f["recency_days"] = (analysis_date - f["last"]).dt.days
f["tenure_years"] = (analysis_date - f["first"]).dt.days / 365.25
f["orders_per_year"] = f["n_orders"] / f["tenure_years"]
f["avg_order"] = f["spend"] / f["n_orders"]
f = f.merge(share, on="customer_id").merge(mailing, on="customer_id")

# the build/evaluate split is stored in test_mailing.csv (column half), as R drew it
X = ["recency_days", "tenure_years", "orders_per_year", "n_orders", "avg_order",
     "share_pasta", "share_cookware"]
bt = f[(f.half == "build") & (f.mailed == 1)]
et = f[(f.half == "eval") & (f.mailed == 1)]

sk = LogisticRegression(max_iter=5000).fit(bt[X], bt["ordered"])          # default: penalized
sk0 = LogisticRegression(penalty=None, max_iter=5000).fit(bt[X], bt["ordered"])
sm = smf.logit("ordered ~ " + " + ".join(X), data=bt).fit(disp=0)
print("coefficient on share_cookware: statsmodels %.4f  sklearn default %.4f  sklearn no penalty %.4f"
      % (sm.params["share_cookware"], sk.coef_[0][X.index("share_cookware")],
         sk0.coef_[0][X.index("share_cookware")]))
print("coefficient on recency_days: statsmodels %.5f  sklearn default %.5f"
      % (sm.params["recency_days"], sk.coef_[0][X.index("recency_days")]))
print("AUC on evaluation half: statsmodels %.3f  sklearn default %.3f"
      % (roc_auc_score(et["ordered"], sm.predict(et)),
         roc_auc_score(et["ordered"], sk.predict_proba(et[X])[:, 1])))
# equal AUC does not mean the same customers: compare the top 30 percent of the file directly
k = round(0.3 * len(f))
top_unpen = set(f.customer_id.values[np.argsort(-sm.predict(f).values)[:k]])
top_default = set(f.customer_id.values[np.argsort(-sk.predict_proba(f[X])[:, 1])[:k]])
print("top 30 percent of the file: %d customers, %d chosen by both fits" % (k, len(top_unpen & top_default)))

# ---- factorization ----
cutoff = pd.Timestamp("2025-04-01")
pl = lines.merge(orders[["order_id", "customer_id", "order_date"]], on="order_id")
train = pl[pl.order_date < cutoff][["customer_id", "product_id"]].drop_duplicates()
test = pl[pl.order_date >= cutoff][["customer_id", "product_id"]].drop_duplicates()
ids = sorted(train.customer_id.unique()); pos = {c: i for i, c in enumerate(ids)}
B = np.zeros((len(ids), 30))
B[train.customer_id.map(pos).values, train.product_id.values - 1] = 1
nb = test[test.customer_id.isin(pos)].merge(train, how="left", indicator=True)
nb = nb[nb["_merge"] == "left_only"]
groups = nb.groupby("customer_id").product_id.apply(set)
rows = np.array([pos[c] for c in groups.index])

def hit(scores):
    s = scores[rows].copy(); s[B[rows] == 1] = -np.inf
    top = np.argsort(-s, axis=1, kind="stable")[:, :3] + 1
    return np.mean([len(set(t) & g) > 0 for t, g in zip(top, groups.values)])

mu = B.mean(axis=0)
U, d, Vt = np.linalg.svd(B - mu, full_matrices=False)
k = 6
print("held-out hit, centered SVD rank 6 (as in R): %.3f" % hit(U[:, :k] * d[:k] @ Vt[:k] + mu))
ts = TruncatedSVD(n_components=k, random_state=0).fit(B)
print("held-out hit, TruncatedSVD rank 6 on the raw matrix: %.3f"
      % hit(ts.transform(B) @ ts.components_))
