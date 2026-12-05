# ch06_translation.py -- Python translation of the Chapter 6 analyses
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

orders = pd.read_csv("data/orders.csv", parse_dates=["order_date"])
lines = pd.read_csv("data/order_lines.csv")
products = pd.read_csv("data/products.csv")
analysis_date = pd.Timestamp("2025-09-30")

# ---- 1. quintile scores ----
cust = (orders.groupby("customer_id")
        .agg(last_order=("order_date", "max"), first_order=("order_date", "min"),
             n_orders=("order_id", "size"), spend=("order_total", "sum"))
        .reset_index())
cust["recency_days"] = (analysis_date - cust["last_order"]).dt.days
cust["years"] = (analysis_date - cust["first_order"]).dt.days / 365.25
cust["orders_per_year"] = cust["n_orders"] / cust["years"]

try:
    pd.qcut(cust["n_orders"], 5, labels=False)
except ValueError as e:
    print("qcut on order counts:", e)
f_drop = pd.qcut(cust["n_orders"], 5, labels=False, duplicates="drop") + 1
print("qcut with duplicates='drop': groups =", f_drop.nunique())
print(f_drop.value_counts().sort_index().to_string())
f_rank = pd.qcut(cust["n_orders"].rank(method="first"), 5, labels=False) + 1
print("rank(method='first') then qcut: group sizes", f_rank.value_counts().sort_index().tolist())
f_cont = pd.qcut(cust["orders_per_year"], 5, labels=False) + 1
print("qcut on orders per year: group sizes", f_cont.value_counts().sort_index().tolist())

# ---- 2. item-based recommendations, held-out hit rate ----
cutoff = pd.Timestamp("2025-04-01")
pl = lines.merge(orders[["order_id", "customer_id", "order_date"]], on="order_id")
train = pl[pl.order_date < cutoff][["customer_id", "product_id"]].drop_duplicates()
test = pl[pl.order_date >= cutoff][["customer_id", "product_id"]].drop_duplicates()
B = pd.crosstab(train.customer_id, train.product_id).clip(upper=1)
B = B.reindex(columns=range(1, 31), fill_value=0)
S = cosine_similarity(B.T.values)
np.fill_diagonal(S, 0)
scores = B.values @ S
scores[B.values == 1] = -np.inf
new = test.merge(train, how="left", indicator=True)
new = new[(new._merge == "left_only") & new.customer_id.isin(B.index)]
nb = new.groupby("customer_id").product_id.apply(set)
idx = [B.index.get_loc(c) for c in nb.index]

def hit_rate(score_mat, kind):
    top = np.argsort(-score_mat[idx], axis=1, kind=kind)[:, :3] + 1
    return np.mean([len(set(t) & b) > 0 for t, b in zip(top, nb.values)])

print("customers evaluated:", len(idx))
print("hit rate, stable sort:", round(hit_rate(scores, "stable"), 3))
print("hit rate, default sort:", round(hit_rate(scores, "quicksort"), 3))

# ---- 3. association rules ----
from mlxtend.frequent_patterns import apriori, association_rules
basket = pd.crosstab(lines.order_id, lines.product_id).clip(upper=1).astype(bool)
basket.columns = products.set_index("product_id").loc[basket.columns, "product"].values
try:
    fi = apriori(basket, use_colnames=True)          # default min_support = 0.5
    print("frequent itemsets with default min_support:", len(fi))
except Exception as e:
    print("apriori default:", e)
fi = apriori(basket, min_support=0.001, use_colnames=True, max_len=2)
rules = association_rules(fi, metric="lift", min_threshold=1)
rules["a"] = rules.antecedents.apply(lambda s: list(s)[0])
rules["b"] = rules.consequents.apply(lambda s: list(s)[0])
print(rules.sort_values("lift", ascending=False)[["a", "b", "support", "confidence", "lift"]]
      .head(2).round(3).to_string(index=False))
r = rules[(rules.a == "Fresh pasta") & (rules.b == "Pasta sauce")]
print("Fresh pasta -> Pasta sauce:", r[["support", "confidence", "lift"]].round(3).to_string(index=False, header=False))
